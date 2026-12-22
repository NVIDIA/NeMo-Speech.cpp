# TTS clients

## `http_tts_client.py`

A client and load tester for the HTTP text-to-speech endpoint (`POST /v1/audio/speech`) of
`nemo-speech serve`, with or without streaming (`stream_format`). It needs only the Python
standard library; `--openai` uses the official `openai` package.

Start a server first, for example with [Phonon](../../docs/tts/configuration.md#phonon):

```bash
nemo-speech serve --tts-model phonon-31m-en.q8_0.gguf --tts.max-streams 256 --port 8080
```

### One request

```bash
# Streamed WAV (chunked transfer), saved to hello.wav
python3 clients/tts/http_tts_client.py --text "Hello from Phonon." --voice Easton \
    --stream audio -o hello.wav

# Server-sent events, raw PCM
python3 clients/tts/http_tts_client.py --text "Hello." --stream sse --format pcm -o hello.pcm

# The whole clip in one response (no stream_format)
python3 clients/tts/http_tts_client.py --text "Hello." --stream none -o hello.wav

# Through the OpenAI Python SDK (pip install openai)
python3 clients/tts/http_tts_client.py --text "Hello." --stream audio --openai -o hello.wav
```

It prints the audio duration, the time to first audio, the number of chunk arrivals, the worst
gap between them, and the headroom (how far the audio stays ahead of real-time playback).

A streamed request succeeds only when the stream completes: an SSE stream must end with
`speech.audio.done` (an `error` event, or a stream that ends without `done`, is a failure), and a
chunked audio body must end with its final chunk. A failed request exits with an error and writes
no output file; in a load test it counts as failed.

### Load test

```bash
python3 clients/tts/http_tts_client.py --input lines.txt --voice Easton \
    --concurrency 256 --stream audio --format pcm --sample-rate 24000 --json results.json
```

- `--concurrency N` keeps N requests in flight, each on its own connection, taking lines of
  `--input` in order. A comma-separated `--voice` list rotates voices per request.
- `--requests` sets the number of measured requests (default: 4·N, at least 200), after
  `--warmup` rounds of N requests (default 1).
- The streams are spread over `--procs` client processes (default: up to 16), because one Python
  process cannot keep up with many fast streams, especially SSE, which needs base64 decoding.

Reported, measured at the client:

| Metric | Meaning |
|---|---|
| RTFx | aggregate: total audio seconds / wall time; per request: audio / request duration |
| TTFA p95 / p99 | request sent → first audio bytes (after the WAV header) |
| ICL p95 / p99 | gaps between successive chunk arrivals (streamed modes only) |
| headroom | worst margin by which a stream's audio arrived ahead of real-time playback started at its first audio (streamed modes only); negative means a gap in playback |

With `--format pcm`, pass `--sample-rate` (the model's rate, for example 24000 for Phonon) so the
client can compute audio durations; with `wav` it reads the rate from the header.

### Settings

| Option | Default | |
|---|---|---|
| `--url` | `$NEMO_SPEECH_URL` or `http://127.0.0.1:8080` | server address |
| `--api-key` | `$NEMO_SPEECH_HTTP_API_KEY` | sent as `Authorization: Bearer` |
| `--format` | `wav` | `wav` or `pcm` |
| `--stream` | `audio` | `audio`, `sse`, or `none` |
| `--language`, `--sample-rate` | server defaults | passed through |

The endpoint's request and streaming formats are described in the
[HTTP API reference](../../docs/api.md#streaming).
