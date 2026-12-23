#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A realtime WebSocket session must survive a frame header that arrives in pieces.

RFC 6455 gives a frame no alignment on the transport, and the socket read behind it may return
fewer bytes than were asked for: cpp-httplib's SocketStream hands back only what its 4 KiB buffer
holds. Until 0.63.0 the frame parser read each header field with a single read() and treated a short
return as a malformed frame, so a header straddling a buffer boundary ended the session with no
close frame and no log. That is issue #72, and it is why a client under load saw 26 of 36 streams
reset while the server logged nothing.

This is the reporter's repro (a lead frame shifts the alignment, then 64 frames go out in one burst),
run against a live `serve`. It needs no GPU and no model beyond a streaming ASR GGUF.

The check is per-event: every reply echoes the `prompt` of the event it answers, so the set of
prompts received must equal the set sent. Counting replies alone would hide a reordered or
duplicated answer.

  Realigned   50 of 648 alignments lost the session before the 0.63.0 bump; 648 of 648 pass after.
              Verified both ways by swapping third_party/cpp-httplib/httplib.h and rebuilding.

Usage:
    realtime_ws_alignment_test.py --binary <nemo-speech> --asr-model <gguf> [--alignments 0-647]
"""

import argparse
import base64
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time

PATH = "/v1/audio/transcriptions/realtime"
FRAME_BYTES = 640
PAD = "p"


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def wait_for_health(port: int, deadline: float) -> None:
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"server did not start listening on port {port}")


class Client:
    """A WebSocket client that keeps the bytes its handshake read past the HTTP response.

    The 101 response and the first frame usually arrive in the same TCP segment, so the bytes after
    the header terminator are the beginning of `session.created`. Dropping them desynchronizes the
    frame stream in a way that looks exactly like a server fault and is not one.
    """

    def __init__(self, port: int, timeout: float):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        self.sock.settimeout(timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.pending = b""
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall(
            (
                f"GET {PATH} HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\n"
                "Sec-WebSocket-Version: 13\r\n\r\n"
            ).encode()
        )
        buffer = b""
        while b"\r\n\r\n" not in buffer:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("closed during the handshake")
            buffer += chunk
        head, _, self.pending = buffer.partition(b"\r\n\r\n")
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise RuntimeError("handshake rejected")

    def send(self, data: bytes) -> None:
        self.sock.sendall(data)

    def recv_exactly(self, count: int) -> bytes:
        if self.pending:
            take = self.pending[:count]
            self.pending = self.pending[len(take) :]
            count -= len(take)
            if not count:
                return take
            return take + self.recv_exactly(count)
        out = b""
        while len(out) < count:
            chunk = self.sock.recv(count - len(out))
            if not chunk:
                raise ConnectionError("closed mid-frame")
            out += chunk
        return out

    def read_frame(self):
        header = self.recv_exactly(2)
        opcode = header[0] & 0x0F
        length = header[1] & 0x7F
        if length == 126:
            length = struct.unpack("!H", self.recv_exactly(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", self.recv_exactly(8))[0]
        return opcode, self.recv_exactly(length)

    def close(self) -> None:
        self.sock.close()


def client_frame(opcode: int, payload: bytes) -> bytes:
    mask = os.urandom(4)
    length = len(payload)
    if length < 126:
        header = struct.pack("!BB", 0x80 | opcode, 0x80 | length)
    elif length < 65536:
        header = struct.pack("!BBH", 0x80 | opcode, 0x80 | 126, length)
    else:
        header = struct.pack("!BBQ", 0x80 | opcode, 0x80 | 127, length)
    return header + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))


def event_payload(tag: str, size: int) -> bytes:
    """A valid session.update of exactly `size` bytes whose prompt starts with `tag`.

    The padding rides in the prompt, so the `session.updated` reply echoes back something that
    identifies which event was answered.
    """
    empty = json.dumps(
        {"type": "session.update", "session": {"language": "en", "prompt": ""}}
    ).encode()
    room = size - len(empty)
    if room < len(tag):
        raise ValueError(f"{tag!r} does not fit in a {size}-byte event")
    payload = json.dumps(
        {
            "type": "session.update",
            "session": {"language": "en", "prompt": tag + PAD * (room - len(tag))},
        }
    ).encode()
    if len(payload) != size:
        raise ValueError(f"{tag!r}: built {len(payload)} bytes, wanted {size}")
    return payload


def lead_for_shift(shift: int):
    """A frame that leaves the next header `shift` bytes into the stream, or b"" if unreachable.

    Two shapes, because a valid session.update is ~73 bytes and the small alignments need finer
    granularity: a ping of `shift - 6` bytes reaches 6..131 exactly and its pong is skipped, and a
    padded session.update reaches 78 and up. A masked frame costs 6 bytes of overhead below a
    126-byte payload and 8 from there, so a handful of sizes have no exact form.
    """
    if shift <= 0:
        return b"", ""
    if 6 <= shift <= 131:
        frame = client_frame(0x9, b"x" * (shift - 6))
        if len(frame) == shift:
            return frame, ""
    for overhead in (8, 6):
        payload_len = shift - overhead
        if (payload_len < 126) != (overhead == 6):
            continue
        try:
            frame = client_frame(0x1, event_payload("L", payload_len))
        except ValueError:
            continue
        if len(frame) == shift:
            return frame, "L"
    return b"", ""


def run_alignment(port: int, alignment: int, frames: int, timeout: float):
    sent: list[str] = []
    received: list[str] = []
    client = Client(port, timeout)
    try:
        burst = b""
        lead, lead_prompt = lead_for_shift(alignment)
        if lead:
            burst += lead
            if lead_prompt:
                sent.append(lead_prompt)
        for index in range(frames):
            burst += client_frame(0x1, event_payload(f"f{index}", FRAME_BYTES))
            sent.append(f"f{index}")
        client.send(burst)

        created = False
        while len(received) < len(sent):
            opcode, payload = client.read_frame()
            if opcode == 0x9:
                client.send(client_frame(0xA, payload))
                continue
            if opcode == 0x8:
                return False, (
                    f"server closed after {len(received)} of {len(sent)} events "
                    f"(missing {sent[len(received):][:5]})"
                )
            if opcode != 0x1:
                continue
            parsed = json.loads(payload)
            kind = parsed.get("type")
            if kind == "session.created":
                created = True
            elif kind == "session.updated":
                prompt = parsed.get("session", {}).get("prompt", "").rstrip(PAD) or "EMPTY"
                expected = sent[len(received)]
                if prompt != expected:
                    return False, (
                        f"out-of-order or duplicate event at index {len(received)}: "
                        f"got {prompt!r}, expected {expected!r}"
                    )
                received.append(prompt)
            elif kind == "error":
                return False, f"server error event: {json.dumps(parsed)[:160]}"
        if not created:
            return False, "no session.created"
        return True, f"{len(received)}/{len(sent)} events"
    except (ConnectionError, socket.timeout, json.JSONDecodeError, UnicodeDecodeError) as error:
        return False, (
            f"after {len(received)} of {len(sent)} events: {type(error).__name__}: {error}"
        )
    finally:
        client.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--asr-model", required=True)
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument(
        "--alignments",
        default=None,
        help="explicit ranges, e.g. 0-647 or 129,130,153 (default: the smoke set)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="sweep all 648 alignments (minutes); the default smoke set runs in seconds",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.alignments:
        if "-" in args.alignments:
            first, last = args.alignments.split("-", 1)
            alignments = list(range(int(first), int(last) + 1))
        else:
            alignments = [int(v) for v in args.alignments.split(",") if v.strip()]
    elif args.full:
        alignments = list(range(0, 648))
    else:
        # The default is the inner loop: fast enough to run on every change, and every entry is an
        # alignment that loses the session on cpp-httplib 0.50.1, so a revert of the bump fails it
        # immediately. These numbers come from a full 648 sweep against a 0.50.1 `serve`, which
        # dropped 49 of 648; the spread keeps different buffer offsets represented.
        alignments = [0, 129, 130, 131, 135, 153, 177, 201, 323, 361, 447, 555, 623]

    port = free_port()
    log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
    process = subprocess.Popen(
        [
            args.binary,
            "serve",
            "--asr-model",
            args.asr_model,
            "--asr.batching.max_batch_size",
            "1",
            "--device",
            "cpu",
            "--port",
            str(port),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        wait_for_health(port, time.monotonic() + 180)
        failed = []
        for alignment in alignments:
            ok, detail = run_alignment(port, alignment, args.frames, args.timeout)
            if ok:
                if args.verbose:
                    print(f"ok: alignment {alignment}: {detail}", flush=True)
            else:
                failed.append(alignment)
                print(f"FAIL: alignment {alignment}: {detail}", flush=True)
        if failed:
            print(
                f"FAIL: dropped frames at {len(failed)} of {len(alignments)} alignments: "
                f"{failed[:20]}",
                flush=True,
            )
            return 1
        print(f"PASS: {len(alignments)} alignments, every frame received", flush=True)
        return 0
    finally:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
        log.close()
        os.unlink(log.name)


if __name__ == "__main__":
    sys.exit(main())
