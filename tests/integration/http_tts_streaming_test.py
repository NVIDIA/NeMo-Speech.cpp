#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Streaming text-to-speech over HTTP (POST /v1/audio/speech with stream_format).

Starts `nemo-speech serve` with a TTS model and checks:
  * the whole-clip response is unchanged when stream_format is absent;
  * stream_format "audio" (WAV with an unknown-length header, and raw PCM) and "sse"
    (speech.audio.delta ... speech.audio.done with usage) deliver the same audio as the whole clip;
  * invalid requests fail with a 400 JSON error before any streaming starts;
  * a client that disconnects mid-stream does not disturb the server;
  * concurrent streamed requests all complete;
  * the official OpenAI Python SDK can stream both formats (when `openai` is installed);
  * with --tts.preempt (a second server), a stream superseded by a newer request does not complete
    (no speech.audio.done; an audio body without its final chunk) while the newer one does.

Usage: http_tts_streaming_test.py --binary nemo-speech --tts-model phonon.gguf
       [--codec-model C --tokenizer-dir D] [--deterministic]
--deterministic: the model's output is reproducible across requests (Phonon's default seed), so the
streamed audio must equal the whole clip byte for byte; otherwise only lengths are compared.
"""
import argparse
import base64
import http.client
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

TEXT = "The quick brown fox jumps over the lazy dog, and then it runs far away into the forest."


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(port, body, read=True):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    conn.request("POST", "/v1/audio/speech", json.dumps(body), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    if not read:
        return conn, resp
    data = resp.read()
    conn.close()
    return resp, data


def pcm_of_wav(data):
    require(data[:4] == b"RIFF" and data[8:12] == b"WAVE", "not a WAV body")
    return data[44:], struct.unpack("<I", data[24:28])[0]


def sse_events(data):
    events = []
    for block in data.split(b"\n\n"):
        for line in block.split(b"\n"):
            if line.startswith(b"data:"):
                events.append(json.loads(line[5:].strip()))
    return events


def sse_audio(events, what):
    """The audio of a complete SSE speech stream: deltas only, then speech.audio.done with usage
    (an `error` event or a missing done fails)."""
    kinds = [e.get("type") for e in events]
    require(
        "error" not in kinds,
        f"{what}: error event {[e for e in events if e.get('type') == 'error']}",
    )
    require(kinds and kinds[-1] == "speech.audio.done", f"{what}: last event {kinds[-1:]}")
    require(set(kinds[:-1]) == {"speech.audio.delta"}, f"{what}: event types {set(kinds)}")
    require(len(kinds) > 2, f"{what}: expected several audio deltas")
    usage = events[-1].get("usage", {})
    require(
        usage.get("input_tokens", 0) > 0 and usage.get("output_tokens", 0) > 0,
        f"{what}: usage {usage}",
    )
    return b"".join(base64.b64decode(e["audio"]) for e in events[:-1])


def start_server(args, extra=()):
    """Starts `nemo-speech serve`; returns (process, port, log) once /ready answers 200."""
    port = free_port()
    command = [
        args.binary,
        "serve",
        "--tts-model",
        args.tts_model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tts.max-streams",
        "8",
        *extra,
    ]
    if args.codec_model:
        command += ["--codec-model", args.codec_model]
    if args.tokenizer_dir:
        command += ["--tokenizer-dir", args.tokenizer_dir]
    log = tempfile.TemporaryFile()
    server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + args.timeout
        while True:
            require(server.poll() is None, "server exited during startup")
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", "/ready")
                if c.getresponse().status == 200:
                    break
            except OSError:
                pass
            require(time.monotonic() < deadline, "server did not become ready")
            time.sleep(0.5)
    except Exception:
        stop_server(server, log)
        raise
    return server, port, log


def stop_server(server, log, failed=False):
    if failed:
        log.seek(0)
        sys.stderr.write(log.read().decode(errors="replace")[-4000:])
    server.terminate()
    try:
        server.wait(30)
    except subprocess.TimeoutExpired:
        server.kill()


def check_preemption(port, stream_format):
    """Under tts.preempt, a newer request supersedes a stream in progress: the old stream must
    not complete, the newer request must."""
    what = f"preempted {stream_format} stream"
    conn, resp = post(
        port, {"input": TEXT * 20, "response_format": "pcm", "stream_format": stream_format}, False
    )
    require(resp.status == 200, f"{what}: HTTP {resp.status}")
    first = resp.read1(65536)
    require(first, f"{what}: no data before the newer request")
    newer = []

    def send_newer():
        try:
            r, d = post(
                port, {"input": "Newest request.", "response_format": "pcm", "stream_format": "sse"}
            )
            require(r.status == 200, f"newer request: HTTP {r.status}")
            newer.append(len(sse_audio(sse_events(d), "newer request")))
        except Exception as e:  # noqa: BLE001 - reported below
            newer.append(f"newer request: {e}")

    t = threading.Thread(target=send_newer)
    t.start()
    rest, truncated = b"", False
    try:
        rest = resp.read()
    except http.client.IncompleteRead as e:
        rest, truncated = e.partial, True
    conn.close()
    t.join(300)
    require(not t.is_alive(), "newer request did not finish")
    if stream_format == "sse":
        kinds = [e.get("type") for e in sse_events(first + rest)]
        require("speech.audio.done" not in kinds, f"{what}: completed with speech.audio.done")
        require(kinds and kinds[-1] == "error", f"{what}: last event {kinds[-1:]}")
    else:
        require(truncated, f"{what}: the audio body ended cleanly")
    require(newer and isinstance(newer[0], int) and newer[0] > 0, f"{newer}")


def check_same_audio(reference, streamed, deterministic, what):
    if deterministic:
        require(streamed == reference, f"{what}: audio differs from the whole-clip response")
    else:
        # Different requests sample differently: compare durations within 50%.
        require(
            0.5 * len(reference) <= len(streamed) <= 1.5 * len(reference),
            f"{what}: {len(streamed)} audio bytes vs {len(reference)} in the whole clip",
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--tts-model", required=True)
    ap.add_argument("--codec-model")
    ap.add_argument("--tokenizer-dir")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()

    server, port, log = start_server(args)
    failed = True
    try:
        # Whole clip (no stream_format): unchanged behaviour, exact WAV sizes.
        resp, wav = post(port, {"input": TEXT, "response_format": "wav"})
        require(
            resp.status == 200 and resp.getheader("Content-Type") == "audio/wav",
            f"whole clip: HTTP {resp.status}",
        )
        reference, rate = pcm_of_wav(wav)
        require(struct.unpack("<I", wav[40:44])[0] == len(reference), "whole clip: WAV data size")
        require(len(reference) > 0, "whole clip: no audio")
        print(f"ok: whole clip, {len(reference) / 2 / rate:.2f} s at {rate} Hz")

        # stream_format "audio", WAV: chunked, unknown-length header, same audio.
        resp, data = post(port, {"input": TEXT, "response_format": "wav", "stream_format": "audio"})
        require(resp.status == 200, f"stream audio wav: HTTP {resp.status}")
        require(
            (resp.getheader("Transfer-Encoding") or "").lower() == "chunked",
            "stream audio wav: not chunked",
        )
        require(resp.getheader("Content-Type") == "audio/wav", "stream audio wav: content type")
        require(
            data[4:8] == b"\xff\xff\xff\xff" and data[40:44] == b"\xff\xff\xff\xff",
            "stream audio wav: header sizes are not 0xFFFFFFFF",
        )
        streamed, streamed_rate = pcm_of_wav(data)
        require(streamed_rate == rate, "stream audio wav: sample rate")
        check_same_audio(reference, streamed, args.deterministic, "stream audio wav")
        print("ok: stream_format=audio, wav")

        # stream_format "audio", PCM.
        resp, data = post(port, {"input": TEXT, "response_format": "pcm", "stream_format": "audio"})
        require(
            resp.status == 200 and resp.getheader("Content-Type") == "audio/pcm",
            f"stream audio pcm: HTTP {resp.status}",
        )
        check_same_audio(reference, data, args.deterministic, "stream audio pcm")
        print("ok: stream_format=audio, pcm")

        # stream_format "sse": deltas then done (with usage), same audio.
        resp, data = post(port, {"input": TEXT, "response_format": "pcm", "stream_format": "sse"})
        require(
            resp.status == 200 and resp.getheader("Content-Type") == "text/event-stream",
            f"stream sse: HTTP {resp.status}",
        )
        events = sse_events(data)
        audio = sse_audio(events, "stream sse")
        check_same_audio(reference, audio, args.deterministic, "stream sse")
        print(f"ok: stream_format=sse, {len(events) - 1} deltas")

        # Errors are reported before streaming starts.
        for body, what in (
            ({"input": TEXT, "stream_format": "bogus"}, "unknown stream_format"),
            ({"input": TEXT, "stream_format": "audio", "voice": "NoSuchVoice"}, "unknown voice"),
            ({"input": "", "stream_format": "sse"}, "empty input"),
            ({"input": TEXT, "stream_format": "audio", "response_format": "mp3"}, "mp3"),
        ):
            resp, data = post(port, body)
            require(resp.status == 400, f"{what}: HTTP {resp.status}")
            require("error" in json.loads(data), f"{what}: no JSON error body")
        print("ok: invalid requests fail with 400 before streaming")

        # A client that disconnects mid-stream does not disturb the server.
        conn, resp = post(port, {"input": TEXT * 20, "stream_format": "audio"}, read=False)
        require(resp.status == 200, "disconnect: HTTP status")
        resp.read1(1024)
        conn.close()
        resp, data = post(port, {"input": "Still serving.", "stream_format": "audio"})
        require(resp.status == 200 and len(data) > 44, "request after a disconnect failed")
        print("ok: mid-stream disconnect")

        # Concurrent streamed requests: each must complete (a clean chunked body; an SSE stream
        # ending in speech.audio.done) with about the whole clip's length of audio.
        results = []

        def one(i):
            fmt = "sse" if i % 2 else "audio"
            what = f"concurrent {fmt} #{i}"
            try:
                r, d = post(port, {"input": TEXT, "response_format": "pcm", "stream_format": fmt})
                require(r.status == 200, f"{what}: HTTP {r.status}")
                audio = sse_audio(sse_events(d), what) if fmt == "sse" else d
                # Lengths only: batched requests are not compared bit for bit here.
                check_same_audio(reference, audio, False, what)
                results.append(True)
            except Exception as e:  # noqa: BLE001 - reported by the require below
                results.append(str(e))

        threads = [threading.Thread(target=one, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        require(
            len(results) == 8 and all(r is True for r in results), f"concurrent streams: {results}"
        )
        print("ok: 8 concurrent streamed requests")

        # The official OpenAI SDK.
        try:
            from openai import OpenAI
        except ImportError:
            print("skip: openai package not installed")
        else:
            client = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="unused")
            with client.audio.speech.with_streaming_response.create(
                model="tts", voice="alloy", input=TEXT, response_format="pcm", stream_format="audio"
            ) as response:
                sdk_audio = b"".join(response.iter_bytes())
            check_same_audio(reference, sdk_audio, args.deterministic, "OpenAI SDK audio")
            with client.audio.speech.with_streaming_response.create(
                model="tts", voice="alloy", input=TEXT, response_format="pcm", stream_format="sse"
            ) as response:
                events = [json.loads(l[5:]) for l in response.iter_lines() if l.startswith("data:")]
            sdk_audio = sse_audio(events, "OpenAI SDK sse")
            check_same_audio(reference, sdk_audio, args.deterministic, "OpenAI SDK sse")
            print("ok: OpenAI SDK streaming (audio, sse)")
        failed = False
    finally:
        stop_server(server, log, failed)

    server, port, log = start_server(args, ("--tts.preempt",))
    failed = True
    try:
        for stream_format in ("sse", "audio"):
            check_preemption(port, stream_format)
        print("ok: tts.preempt ends a superseded stream without completing it")
        failed = False
    finally:
        stop_server(server, log, failed)
    print("all HTTP TTS streaming checks passed")


if __name__ == "__main__":
    main()
