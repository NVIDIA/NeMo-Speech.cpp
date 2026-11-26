#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Client and load tester for the NeMo-Speech HTTP text-to-speech API (POST /v1/audio/speech).

Single request (writes the audio, prints time to first audio and chunk timing):

    http_tts_client.py --text "Hello from Phonon." --voice Easton --stream audio -o hello.wav
    http_tts_client.py --text "Hello." --stream sse --format pcm -o hello.pcm
    http_tts_client.py --text "Hello." --openai          # through the official OpenAI SDK

Load test (N concurrent requests, each kept in flight on its own connection):

    http_tts_client.py --input lines.txt --concurrency 64 --requests 256 --stream audio --json out.json

--stream: "audio" (chunked audio body), "sse" (server-sent events), or "none" (the whole clip in
one response). Metrics are measured at the client:
  TTFA      request sent -> first audio bytes (after the WAV header)
  ICL       gaps between successive arrivals of audio data
  headroom  min over arrivals of (audio received before it) - (time since the first audio):
            how far the stream stays ahead of real-time playback started at its first audio
  RTFx      aggregate = total audio / wall time; per request = audio / request duration
Only the standard library is needed; --openai needs the `openai` package.
"""
import argparse
import base64
import http.client
import json
import os
import statistics
import struct
import sys
import threading
import time
import urllib.parse


def pct(values, q):
    if not values:
        return float("nan")
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


class Stream:
    """Accumulates the audio bytes of one response and timestamps every arrival of audio."""

    def __init__(self, fmt, rate):
        self.fmt, self.rate = fmt, rate
        self.header = b""  # WAV header bytes not yet complete
        self.audio = bytearray()
        self.arrivals = []  # (time, audio bytes so far)

    def feed(self, data, now):
        if self.fmt == "wav" and len(self.header) < 44:
            need = 44 - len(self.header)
            self.header += data[:need]
            data = data[need:]
            if len(self.header) == 44:
                self.rate = struct.unpack("<I", self.header[24:28])[0]
        if data:
            self.audio += data
            # One server chunk can arrive in several reads (TCP segments, read1 sizes); reads
            # within 2 ms of the previous arrival are the same chunk.
            if self.arrivals and now - self.arrivals[-1][0] < 0.002:
                self.arrivals[-1] = (self.arrivals[-1][0], len(self.audio))
            else:
                self.arrivals.append((now, len(self.audio)))

    def seconds(self, nbytes=None):
        return (len(self.audio) if nbytes is None else nbytes) / (2.0 * self.rate)


def synthesize(conn, path, headers, body, fmt, rate, sse):
    """One request; returns (t_sent, Stream). Raises on HTTP errors and SSE error events."""
    t0 = time.monotonic()
    conn.request("POST", path, json.dumps(body), headers)
    resp = conn.getresponse()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:300]!r}")
    stream = Stream(fmt, rate)
    pending = b""
    while True:
        data = resp.read1(65536)
        if not data:
            break
        now = time.monotonic()
        if not sse:
            stream.feed(data, now)
            continue
        pending += data
        while b"\n\n" in pending:
            event, pending = pending.split(b"\n\n", 1)
            for line in event.split(b"\n"):
                if not line.startswith(b"data:"):
                    continue
                payload = json.loads(line[5:].strip())
                kind = payload.get("type")
                if kind == "speech.audio.delta":
                    stream.feed(base64.b64decode(payload["audio"]), now)
                elif kind == "error":
                    raise RuntimeError(f"stream error: {payload.get('error')}")
    return t0, stream


def metrics(t0, stream):
    if not stream.arrivals:
        return None
    t_first = stream.arrivals[0][0]
    gaps, slack = [], []
    for k in range(1, len(stream.arrivals)):
        t, _ = stream.arrivals[k]
        gaps.append(1e3 * (t - stream.arrivals[k - 1][0]))
        before = stream.arrivals[k - 1][1]  # audio received before this arrival
        slack.append(1e3 * (stream.seconds(before) - (t - t_first)))
    return {
        "ttfa_ms": 1e3 * (t_first - t0),
        "gaps": gaps,
        "min_slack_ms": min(slack) if slack else None,
        "audio_s": stream.seconds(),
        "duration_s": stream.arrivals[-1][0] - t0,
        "arrivals": len(stream.arrivals),
    }


def request_body(args, text, voice):
    body = {"model": args.model, "input": text, "voice": voice, "response_format": args.format}
    if args.stream != "none":
        body["stream_format"] = args.stream
    if args.sample_rate:
        body["sample_rate"] = args.sample_rate
    if args.language:
        body["language"] = args.language
    return body


def connect(url):
    u = urllib.parse.urlparse(url)
    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    return cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=600)


def headers(args):
    h = {"Content-Type": "application/json"}
    if args.api_key:
        h["Authorization"] = f"Bearer {args.api_key}"
    return h


def write_output(path, fmt, stream):
    if fmt == "wav":
        import wave

        with wave.open(path, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(stream.rate)
            w.writeframes(bytes(stream.audio))
    else:
        with open(path, "wb") as f:
            f.write(stream.audio)


def single(args):
    text = args.text or open(args.input, encoding="utf-8").readline().strip()
    if args.openai:
        return single_openai(args, text)
    conn = connect(args.url)
    t0, stream = synthesize(
        conn,
        "/v1/audio/speech",
        headers(args),
        request_body(args, text, args.voice),
        args.format,
        args.sample_rate or 24000,
        args.stream == "sse",
    )
    m = metrics(t0, stream)
    if m is None:
        sys.exit("no audio received")
    print(
        f"{m['audio_s']:.2f} s of audio in {m['arrivals']} arrival(s); time to first audio "
        f"{m['ttfa_ms']:.1f} ms; total {1e3 * m['duration_s']:.1f} ms"
        + (
            f"; worst gap {max(m['gaps']):.1f} ms, min headroom {m['min_slack_ms']:.1f} ms"
            if m["gaps"]
            else ""
        )
    )
    if args.output:
        write_output(args.output, args.format, stream)
        print(f"wrote {args.output}")


def single_openai(args, text):
    from openai import OpenAI

    client = OpenAI(base_url=args.url.rstrip("/") + "/v1", api_key=args.api_key or "unused")
    extra = {}
    if args.stream != "none":
        extra["stream_format"] = args.stream
    t0 = time.monotonic()
    stream = Stream(args.format, args.sample_rate or 24000)
    with client.audio.speech.with_streaming_response.create(
        model=args.model,
        voice=args.voice or "alloy",
        input=text,
        response_format=args.format,
        **extra,
    ) as response:
        if args.stream == "sse":
            for line in response.iter_lines():
                if line.startswith("data:"):
                    payload = json.loads(line[5:].strip())
                    if payload.get("type") == "speech.audio.delta":
                        stream.feed(base64.b64decode(payload["audio"]), time.monotonic())
        else:
            for chunk in response.iter_bytes():
                stream.feed(chunk, time.monotonic())
    m = metrics(t0, stream)
    print(
        f"OpenAI SDK: {m['audio_s']:.2f} s of audio, time to first audio {m['ttfa_ms']:.1f} ms, "
        f"{m['arrivals']} arrival(s)"
    )
    if args.output:
        write_output(args.output, args.format, stream)
        print(f"wrote {args.output}")


def _run_requests(args, lines, voices, indices, threads):
    """Runs the requests `indices` with `threads` concurrent connections; returns the records."""
    path, hdr = "/v1/audio/speech", headers(args)
    lock, results, queue = threading.Lock(), [], list(indices)

    def worker():
        conn = connect(args.url)
        while True:
            with lock:
                if not queue:
                    break
                i = queue.pop(0)
            body = request_body(args, lines[i % len(lines)], voices[i % len(voices)])
            try:
                t0, stream = synthesize(
                    conn,
                    path,
                    hdr,
                    body,
                    args.format,
                    args.sample_rate or 24000,
                    args.stream == "sse",
                )
                rec = metrics(t0, stream) or {"error": "no audio"}
                if "error" not in rec:
                    rec["t_end"] = t0 + rec["duration_s"]
            except Exception as e:  # noqa: BLE001 - record, reconnect, continue
                rec = {"error": str(e)}
                conn.close()
                conn = connect(args.url)
            with lock:
                results.append(rec)
        conn.close()

    pool = [threading.Thread(target=worker) for _ in range(threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    return results


def _proc_main(args, lines, voices, indices, threads, start_evt, out_q):
    start_evt.wait()
    out_q.put(_run_requests(args, lines, voices, indices, threads))


def _run_round(args, lines, voices, count):
    """`count` requests over --concurrency streams spread across --procs processes (Python threads
    in one process cannot keep up with many fast streams, especially SSE)."""
    import multiprocessing as mp

    procs = max(1, min(args.procs or 16, args.concurrency))
    streams = [list(range(s, count, args.concurrency)) for s in range(args.concurrency)]
    ctx = mp.get_context("fork")
    out_q, start_evt = ctx.Queue(), ctx.Event()
    workers = []
    for p in range(procs):
        mine = streams[p::procs]
        if not mine:
            continue
        indices = sorted(i for st in mine for i in st)
        workers.append(
            ctx.Process(
                target=_proc_main, args=(args, lines, voices, indices, len(mine), start_evt, out_q)
            )
        )
    for w in workers:
        w.start()
    time.sleep(0.2)  # let the processes start
    start = time.monotonic()  # CLOCK_MONOTONIC: shared by the processes on Linux
    start_evt.set()
    results = []
    for _ in workers:
        results.extend(out_q.get())
    for w in workers:
        w.join()
    ends = [r["t_end"] for r in results if "t_end" in r]
    return results, (max(ends) - start) if ends else 0.0


def load(args):
    lines = [l.strip() for l in open(args.input, encoding="utf-8") if l.strip()]
    voices = (args.voice or "").split(",")
    n = args.requests or max(4 * args.concurrency, 200)
    for _ in range(args.warmup):
        _run_round(args, lines, voices, args.concurrency)
    results, wall = _run_round(args, lines, voices, n)
    ok = [r for r in results if "error" not in r]
    streamed = args.stream != "none"  # a whole-clip response has no chunk timing to measure
    gaps = [g for r in ok for g in r["gaps"]] if streamed else []
    slack = [r["min_slack_ms"] for r in ok if r["min_slack_ms"] is not None] if streamed else []
    audio = sum(r["audio_s"] for r in ok)
    out = {
        "concurrency": args.concurrency,
        "requests": n,
        "stream": args.stream,
        "ok": len(ok),
        "failed": len(results) - len(ok),
        "aggregate_rtfx": audio / wall if wall else 0.0,
        "per_request_rtfx_mean": (
            statistics.mean(r["audio_s"] / r["duration_s"] for r in ok) if ok else 0
        ),
        "ttfa_ms": {
            k: pct([r["ttfa_ms"] for r in ok], q)
            for k, q in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99), ("max", 1.0))
        },
        "icl_ms": (
            {k: pct(gaps, q) for k, q in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99), ("max", 1.0))}
            if streamed
            else None
        ),
        "headroom_ms": min(slack) if slack else None,
        "errors": sorted({r["error"] for r in results if "error" in r})[:5],
    }
    line = (
        f"c={args.concurrency} stream={args.stream} ok={out['ok']}/{n} "
        f"RTFx {out['aggregate_rtfx']:.0f} per-req {out['per_request_rtfx_mean']:.1f} "
        f"TTFA p95/p99 {out['ttfa_ms']['p95']:.1f}/{out['ttfa_ms']['p99']:.1f}"
    )
    if streamed:
        headroom = out["headroom_ms"]
        line += (
            f" ICL p95/p99 {out['icl_ms']['p95']:.1f}/{out['icl_ms']['p99']:.1f}"
            f" headroom {'n/a' if headroom is None else f'{headroom:.1f}'} ms"
        )
    if out["failed"]:
        line += f" errors {out['errors']}"
    print(line)
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--url", default=os.environ.get("NEMO_SPEECH_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--api-key", default=os.environ.get("NEMO_SPEECH_HTTP_API_KEY", ""))
    ap.add_argument(
        "--model", default="tts", help="sent as `model` (the server uses its loaded model)"
    )
    ap.add_argument("--text", help="text to speak (single request)")
    ap.add_argument(
        "--input", help="file of lines: first line (single request) or all lines (load test)"
    )
    ap.add_argument(
        "--voice", default="", help="voice; a comma-separated list rotates in a load test"
    )
    ap.add_argument("--language", default="")
    ap.add_argument("--format", choices=("wav", "pcm"), default="wav")
    ap.add_argument("--sample-rate", type=int, default=0, help="output rate (default: the model's)")
    ap.add_argument("--stream", choices=("audio", "sse", "none"), default="audio")
    ap.add_argument("-o", "--output", help="write the audio here (single request)")
    ap.add_argument("--openai", action="store_true", help="single request through the OpenAI SDK")
    ap.add_argument(
        "--concurrency", type=int, default=0, help="load test with N concurrent requests"
    )
    ap.add_argument(
        "--requests", type=int, default=0, help="load test requests (default max(4N, 200))"
    )
    ap.add_argument("--warmup", type=int, default=1, help="load test warm-up rounds of N requests")
    ap.add_argument(
        "--procs", type=int, default=0, help="load test client processes (default min(16, N))"
    )
    ap.add_argument("--json", help="load test results as JSON")
    args = ap.parse_args()
    if not args.text and not args.input:
        ap.error("--text or --input is required")
    if args.concurrency > 0:
        if not args.input:
            ap.error("a load test needs --input")
        load(args)
    else:
        single(args)


if __name__ == "__main__":
    main()
