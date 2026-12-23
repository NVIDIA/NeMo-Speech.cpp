#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Realtime WebSocket sessions must not starve the rest of the HTTP API.

A realtime WebSocket session is long-lived: it keeps the worker that accepted it for as long as the
client stays connected. Those sessions and plain HTTP requests share one bounded worker pool, so
without headroom enough idle sessions consume every worker and wedge the entire API -- `/v1/models`
stops answering and new WebSocket handshakes never complete. That is a server-level "hangs forever"
defect in the same family as issue #49.

This test boots a real `serve` process and asserts, with bounded waits so a wedge fails the test
instead of hanging it:

  Phase 1 (regression, default configuration)
    * plain HTTP keeps answering as concurrent realtime sessions are added, up to and past the
      number of HTTP workers;
    * a new WebSocket handshake keeps completing at each of those levels;
    * realtime transcription still finalizes -- `.completed` *and*
      `input_audio_buffer.committed` -- for 0.5/1.0/2.0/5.0 s utterances while the other sessions
      sit idle;
    * every session closing leaves the server answering normally.

  Phase 2 (admission control, `http.max-realtime-sessions`)
    * a session beyond the configured ceiling is refused promptly with a
      `resource_exhausted` error event rather than silently consuming a worker.

The client is standard library only (raw masked frames), so the test adds no Python dependencies and
mirrors how a minimal WebSocket client behaves on the wire.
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
import wave

REALTIME_PATH = "/v1/audio/transcriptions/realtime"
FRAME_BYTES = 3200  # 100 ms of 16 kHz mono PCM16


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--asr-model", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=300)
    # Bounded waits: a starved server must fail the test, never hang it.
    parser.add_argument("--http-timeout", type=float, default=5.0)
    parser.add_argument("--handshake-timeout", type=float, default=5.0)
    parser.add_argument("--commit-timeout", type=float, default=30.0)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--phase",
        choices=("all", "pool", "admission", "write-failure"),
        default="all",
        help="Run one phase only (for diagnosis)",
    )
    return parser.parse_args()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def log(message: str) -> None:
    print(f"realtime_pool: {message}", flush=True)


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def read_wav_prefix(path: str, seconds: float) -> bytes:
    with wave.open(path, "rb") as source:
        require(source.getnchannels() == 1, f"{path} must be mono")
        require(source.getsampwidth() == 2, f"{path} must be 16-bit PCM")
        rate = source.getframerate()
        frames = source.readframes(int(seconds * rate))
    wanted = int(seconds * rate) * 2
    if len(frames) < wanted:
        frames += b"\x00" * (wanted - len(frames))
    return frames


class WebSocket:
    """Minimal RFC 6455 client: masked frames, ping/pong, bounded reads."""

    def __init__(
        self,
        port: int,
        path: str = REALTIME_PATH,
        timeout: float = 5.0,
        receive_buffer: int = 0,
    ):
        self.timeout = timeout
        self.buffer = b""
        self.sock = socket.socket()
        if receive_buffer:
            # A small receive window makes a server-side write block, then time out.
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, receive_buffer)
        self.sock.settimeout(timeout)
        self.sock.connect(("127.0.0.1", port))
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall(
            (
                f"GET {path} HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\n"
                "Sec-WebSocket-Version: 13\r\n"
                "\r\n"
            ).encode()
        )
        while b"\r\n\r\n" not in self.buffer:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("connection closed during the WebSocket handshake")
            self.buffer += chunk
        head, self.buffer = self.buffer.split(b"\r\n\r\n", 1)
        status = head.split(b"\r\n")[0]
        if b"101" not in status:
            raise RuntimeError(f"WebSocket handshake refused: {status.decode(errors='replace')}")

    def send(self, payload, opcode: int = 0x1) -> None:
        if isinstance(payload, str):
            payload = payload.encode()
        mask = os.urandom(4)
        header = bytearray([0x80 | opcode])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < (1 << 16):
            header.append(0x80 | 126)
            header += struct.pack("!H", length)
        else:
            header.append(0x80 | 127)
            header += struct.pack("!Q", length)
        masked = bytes(byte ^ mask[index % 4] for index, byte in enumerate(payload))
        self.sock.sendall(bytes(header) + mask + masked)

    def _fill(self, count: int) -> None:
        while len(self.buffer) < count:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("connection closed by the server")
            self.buffer += chunk

    def _read_frame(self, deadline: float):
        """Return (opcode, payload), or None when the deadline passes first."""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            self.sock.settimeout(min(self.timeout, remaining))
            try:
                self._fill(2)
            except socket.timeout:
                return None
            opcode = self.buffer[0] & 0x0F
            length = self.buffer[1] & 0x7F
            offset = 2
            if length == 126:
                self._fill(4)
                length = struct.unpack("!H", self.buffer[2:4])[0]
                offset = 4
            elif length == 127:
                self._fill(10)
                length = struct.unpack("!Q", self.buffer[2:10])[0]
                offset = 10
            self._fill(offset + length)
            payload = self.buffer[offset : offset + length]
            self.buffer = self.buffer[offset + length :]
            return opcode, payload

    def recv(self, timeout: float = 5.0):
        """Next JSON event, or None on a bounded timeout. Raises when the server closes."""
        deadline = time.monotonic() + timeout
        while True:
            frame = self._read_frame(deadline)
            if frame is None:
                return None
            opcode, payload = frame
            if opcode == 0x9:  # ping
                self.send(payload, opcode=0xA)
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode == 0x8:  # close
                raise ConnectionError("the server closed the session")
            return json.loads(payload)

    def close(self) -> None:
        try:
            self.send(b"", opcode=0x8)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


def http_status(port: int, path: str, timeout: float) -> int:
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(
            f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode()
        )
        chunks = []
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
    head = b"".join(chunks).split(b"\r\n\r\n", 1)[0]
    return int(head.split(b"\r\n")[0].split()[1])


def open_session(port: int, timeout: float):
    """Open a realtime session and return it after `session.updated`, parked and idle."""
    websocket = WebSocket(port, timeout=timeout)
    created = websocket.recv(timeout)
    require(created is not None, "no session.created")
    if created.get("type") == "error":
        websocket.close()
        return created
    require(created.get("type") == "session.created", f"session.created: {created}")
    websocket.send(
        json.dumps(
            {"type": "session.update", "session": {"sample_rate": 16000, "language": "en-US"}}
        )
    )
    while True:
        event = websocket.recv(timeout)
        require(event is not None, "no session.updated")
        if event.get("type") == "session.updated":
            return websocket
        require(event.get("type") != "error", f"session.update rejected: {event}")


def commit_utterance(port: int, pcm: bytes, timeout: float) -> dict:
    """Stream PCM in 100 ms frames, commit, and require both completion events."""
    websocket = open_session(port, timeout)
    require(isinstance(websocket, WebSocket), f"session refused: {websocket}")
    try:
        for offset in range(0, len(pcm), FRAME_BYTES):
            websocket.send(pcm[offset : offset + FRAME_BYTES], opcode=0x2)
        started = time.monotonic()
        websocket.send(json.dumps({"type": "input_audio_buffer.commit"}))
        completed = committed = None
        completed_event = None
        while time.monotonic() - started < timeout:
            remaining = timeout - (time.monotonic() - started)
            event = websocket.recv(min(0.5, max(0.05, remaining)))
            if event is None:
                continue
            kind = event.get("type", "")
            if kind == "error":
                raise RuntimeError(f"commit failed: {event.get('error')}")
            if kind == "input_audio_buffer.committed":
                committed = time.monotonic() - started
            elif kind.endswith(".completed"):
                completed = time.monotonic() - started
                completed_event = event
            # The server emits `.completed` before `input_audio_buffer.committed`, so both flags
            # are checked after every event.
            if completed is not None and committed is not None:
                return {
                    "completed": completed,
                    "committed": committed,
                    "event": completed_event,
                }
        raise RuntimeError(
            f"no input_audio_buffer.committed + .completed within {timeout:.1f}s "
            f"(committed={committed}, completed={completed})"
        )
    finally:
        websocket.close()


def require_http(port: int, held: int, timeout: float) -> None:
    started = time.monotonic()
    try:
        status = http_status(port, "/v1/models", timeout)
    except (socket.timeout, OSError) as error:
        raise RuntimeError(
            f"GET /v1/models did not answer while {held} realtime sessions were open "
            f"(waited {time.monotonic() - started:.1f}s): {error!r}"
        ) from error
    require(status == 200, f"GET /v1/models returned {status} with {held} sessions open")


def require_handshake(port: int, held: int, timeout: float) -> None:
    started = time.monotonic()
    try:
        session = open_session(port, timeout)
    except (socket.timeout, OSError, ConnectionError, RuntimeError) as error:
        raise RuntimeError(
            f"a new WebSocket handshake did not complete while {held} realtime sessions were "
            f"open (waited {time.monotonic() - started:.1f}s): {error!r}"
        ) from error
    require(
        isinstance(session, WebSocket), f"handshake refused while {held} sessions held: {session}"
    )
    session.close()


class Server:
    """A real `serve` process, with the startup and teardown the tests need."""

    def __init__(self, args: argparse.Namespace, extra: list[str]):
        self.timeout = args.timeout
        self.port = free_port()
        self.log = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
        self.process = subprocess.Popen(
            [
                args.binary,
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--threads",
                str(args.threads),
                "--no-warmup",
                "--asr-model",
                args.asr_model,
                *extra,
            ],
            stdout=self.log,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )

    def output(self) -> str:
        self.log.flush()
        self.log.seek(0)
        return self.log.read()

    def __enter__(self) -> "Server":
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"server exited during startup ({self.process.returncode}):\n{self.output()}"
                )
            try:
                if http_status(self.port, "/ready", 2.0) == 200:
                    return self
            except (socket.timeout, OSError):
                pass
            time.sleep(0.1)
        self.stop()
        raise RuntimeError("server did not become ready")

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=30)
        if not self.log.closed:
            self.log.close()

    def __exit__(self, *_) -> None:
        self.stop()


def pool_regression(args: argparse.Namespace, audio: dict) -> None:
    """Phase 1: many idle realtime sessions must not starve HTTP or new sessions."""
    held = []
    # Go past the worker count: that is the level at which the shared pool wedged.
    levels = args.threads + 4
    with Server(args, []) as server:
        port = server.port
        try:
            # Baseline: the realtime path itself works before any session is held.
            for seconds in (0.5, 1.0, 2.0, 5.0):
                commit_utterance(port, audio[seconds], args.commit_timeout)
            log("baseline commits at 0.5/1.0/2.0/5.0 s: ok")

            for index in range(levels):
                session = open_session(port, args.handshake_timeout)
                require(
                    isinstance(session, WebSocket),
                    f"realtime session {index + 1} of {levels} was refused: {session}",
                )
                held.append(session)
                require_http(port, len(held), args.http_timeout)
                require_handshake(port, len(held), args.handshake_timeout)
                if args.verbose:
                    log(f"held {len(held)}/{levels} sessions: HTTP and handshake still answer")

            # Transcription still finalizes while the other sessions sit idle.
            for seconds in (0.5, 1.0, 2.0, 5.0):
                result = commit_utterance(port, audio[seconds], args.commit_timeout)
                require(
                    result["event"].get("transcript") is not None,
                    f"missing transcript for {seconds}s with {len(held)} sessions held",
                )
                if seconds >= 1.0:
                    require(
                        result["event"]["transcript"].strip() != "",
                        f"empty transcript for {seconds}s with {len(held)} sessions held",
                    )
            log(f"commits still finalize with {len(held)} sessions held: ok")

            # Releasing every session must restore the server fully.
            for session in held:
                session.close()
            held = []
            deadline = time.monotonic() + args.http_timeout
            while time.monotonic() < deadline:
                try:
                    if http_status(port, "/v1/models", args.http_timeout) == 200:
                        break
                except (socket.timeout, OSError):
                    pass
                time.sleep(0.05)
            else:
                raise RuntimeError(
                    "server did not answer GET /v1/models after every session closed"
                )
            require(server.process.poll() is None, f"server exited:\n{server.output()}")
            log("server healthy after every session closed: ok")
        finally:
            for session in held:
                session.close()


def admission(args: argparse.Namespace) -> None:
    """Phase 2: sessions past the configured ceiling are refused, not silently admitted."""
    capacity = 2
    with Server(args, ["--http.max-realtime-sessions", str(capacity)]) as server:
        port = server.port
        held = []
        try:
            for _ in range(capacity):
                session = open_session(port, args.handshake_timeout)
                require(
                    isinstance(session, WebSocket),
                    f"session within the {capacity}-session ceiling was refused: {session}",
                )
                held.append(session)
            over = WebSocket(port, timeout=args.handshake_timeout)
            try:
                event = over.recv(args.handshake_timeout)
                require(event is not None, "over-capacity session produced no event")
                require(
                    event.get("type") == "error",
                    f"over-capacity session should be refused with an error event: {event}",
                )
                require(
                    event.get("error", {}).get("code") == "resource_exhausted",
                    f"over-capacity refusal code: {event.get('error')}",
                )
            finally:
                over.close()
            # The refusal must not have cost the API its responsiveness.
            require_http(port, len(held), args.http_timeout)
            log(f"session {capacity + 1} of {capacity} refused with resource_exhausted: ok")
        finally:
            for session in held:
                session.close()


def write_failure(args: argparse.Namespace) -> None:
    """Phase 3: a failed write is reported and logged, never turned into silence.

    The server's `socket.send()` fails once the peer's receive window stays shut past
    `--write-timeout`. A client that stops reading normally cannot fill the buffers with small
    realtime events, but `session.update` makes the server echo the entire session object back, so a
    handful of large updates produce megabytes of server-to-client traffic from a few small client
    writes. Before the fix this simply ended the session with no diagnostic at all -- the same
    "deltas, then silence, no `.completed`" shape the issue reports.

    The assertion is on the server's own diagnostic, which is deterministic here; whether the client
    receives the best-effort error event depends on whether its socket is still writable.
    """
    updates = 60
    prompt_bytes = 100_000
    with Server(args, ["--http.write-timeout", "2"]) as server:
        port = server.port
        # A small receive window makes the server's write block, then time out.
        websocket = WebSocket(port, timeout=180.0, receive_buffer=2048)
        created = websocket.recv(30)
        require(created.get("type") == "session.created", f"session.created: {created}")

        prompt = "context " * (prompt_bytes // 8)
        for index in range(updates):
            try:
                websocket.send(
                    json.dumps(
                        {
                            "type": "session.update",
                            "session": {
                                "sample_rate": 16000,
                                "language": "en-US",
                                "prompt": prompt + f" #{index}",
                            },
                        }
                    )
                )
            except OSError:
                break  # the server already gave up on this session
        # Let the server's write block and time out against the closed receive window.
        time.sleep(10)
        websocket.close()

        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if "could not write to the client" in server.output():
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(
                "a failed realtime write produced no server-side diagnostic:\n" + server.output()
            )
        log("failed realtime write logged with its stage: ok")

        # The wedged session must not have taken the server down with it.
        require_http(port, 1, args.http_timeout)
        require(server.process.poll() is None, f"server exited:\n{server.output()}")
        log("server healthy after a failed write: ok")


def main() -> int:
    args = parse_args()
    audio = {seconds: read_wav_prefix(args.audio, seconds) for seconds in (0.5, 1.0, 2.0, 5.0)}
    if args.phase in ("all", "pool"):
        pool_regression(args, audio)
    if args.phase in ("all", "admission"):
        admission(args)
    if args.phase in ("all", "write-failure"):
        write_failure(args)
    log("PASS")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RuntimeError as error:
        log(f"FAIL: {error}")
        sys.exit(1)
