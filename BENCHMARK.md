# Benchmarks

## Speech recognition (Nemotron Speech Streaming)

Nemotron Speech Streaming EN 0.6B, cache-aware streaming, LibriSpeech
test-clean (2,620 utterances, 5.4 h).

### GeForce RTX 4090

| Engine | Chunk | Compute per chunk (ms)<br>avg · p99 | Throughput (RTFX) | WER |
|---|:---:|:---:|:---:|:---:|
| NeMo-Speech.cpp (Q8_0) | 1.12 s | **3.4** · 4.6 | **238.4×** | 2.51% |
| NeMo (FP32) | 1.12 s | 21.2 · 23.1 | 49.3× | 2.32% |
| NeMo-Speech.cpp (Q8_0) | 160 ms | **2.3** · 2.8 | **66.6×** | 2.66% |
| NeMo (FP32) | 160 ms | 20.7 · 22.7 | 7.6× | 2.69% |

### DGX Spark (GB10)

| Engine | Chunk | Compute per chunk (ms)<br>avg · p99 | Throughput (RTFX) | WER |
|---|:---:|:---:|:---:|:---:|
| NeMo-Speech.cpp (Q8_0) | 1.12 s | **6.6** · 8.6 | **120.4×** | 2.50% |
| NeMo (FP32) | 1.12 s | 20.4 · 21.7 | 50.9× | 2.32% |
| NeMo-Speech.cpp (Q8_0) | 160 ms | **4.7** · 5.4 | **32.2×** | 2.64% |
| NeMo (FP32) | 160 ms | 18.9 · 19.7 | 8.4× | 2.69% |

### CPU

Intel Core i7-11700K, 8 threads for both engines, on a 100-utterance subset of test-clean (13.3 min).

| Engine | Chunk | Compute per chunk (ms)<br>avg · p99 | Throughput (RTFX) | WER |
|---|:---:|:---:|:---:|:---:|
| NeMo-Speech.cpp (Q8_0) | 1.12 s | **42.7** · 56.4 | **19.2×** | 3.10% |
| NeMo (FP32) | 1.12 s | 187.9 · 211.6 | 5.6× | 2.96% |
| NeMo-Speech.cpp (Q8_0) | 160 ms | **27.0** · 28.9 | **5.6×** | 3.00% |
| NeMo (FP32) | 160 ms | 103.5 · 112.5 | 1.5× | 3.14% |

## Speech recognition and translation (Canary)

RTX A4500, F32 GGUFs with full FP32 math (token-identical to NeMo). Offline
requests on a 14.2 s English clip through the recognizer
(`tools/bench_asr_batching offline ... --concurrency 1,8 --batching`).

| Model | Concurrency | Throughput (RTFX) | Latency (ms)<br>p50 · p95 |
|---|:---:|:---:|:---:|
| canary-1b-flash | 1 | 67.2× | 207 · 211 |
| canary-1b-flash | 8 | **206.5×** | 546 · 559 |
| canary-1b | 1 | 20.2× | 702 · 706 |
| canary-1b | 8 | **110.5×** | 1023 · 1034 |

Static batching (`aed_dump run --mode static --batch 8`, 63 mixed ASR/AST
tasks of 3-15 s on canary-1b-flash) is 2.57× faster than serial decoding; every
mode returns the same tokens.

LibriSpeech test-clean / test-other (5.4 h each, sorted by duration),
canary-1b-flash, 32 decode rows, `aed_dump run`. RTFx excludes model load and
includes the CPU mel. "Exact" keeps every batch token-identical to serial
decoding (full FP32 for f32, one encoder pass per segment for f16 and q8_0);
"fast" is `exact_batching` off (TF32, batched encoding for every weight type;
see `docs/development/batching.md`). The encoder runs on its own GPU stream
(`encoder_stream`, the default), overlapping the decoder steps. Outside full FP32
it runs attention on tensor cores, fuses its F16 projections with their bias,
activation, residual add and the following LayerNorm, and runs the convolution
module and the subsampling stages as single kernels.

| Model, math | In-flight | Static | WER (%) | Peak GPU |
|---|---:|---:|---|---:|
| f32, exact | 316× / 320× | 309× / 314× | 1.50 / 2.89 | 13.5 GB |
| f32, fast | 823× / 814× | 787× / 782× | 1.50 / 2.89 | 11.6 GB |
| f16, exact | 599× / 567× | 599× / 568× | 1.49 / 2.88 | 6.4 GB |
| f16, fast | **1308× / 1306×** | 1258× / 1255× | 1.49 / 2.89 | 9.9 GB |
| q8_0, exact | 426× / 411× | 426× / 411× | 1.49 / 2.90 | 6.0 GB |
| q8_0, fast | 701× / 700× | 677× / 677× | 1.49 / 2.88 | 9.1 GB |

## Speech synthesis (MagpieTTS)

MagpieTTS Multilingual 357M v2607, streaming.

### GeForce RTX 4090

| Engine | Time to first audio (ms)<br>avg · p99 | Inter-chunk latency (ms)<br>avg · p99 | Throughput (RTFX) |
|---|:---:|:---:|:---:|
| NeMo-Speech.cpp (Q8_0) | **8.6** · 9.4 | **2.9** · 3.1 | **59.8×** |
| NeMo (FP32) | 129.3 · 137.0 | 123.5 · 131.7 | 1.5× |

By input length:

| Input | Time to first audio (ms)<br>avg · p99 | Throughput (RTFX) | NeMo (FP32): time to first audio (ms)<br>avg · p99 | NeMo (FP32): throughput (RTFX) |
|---|:---:|:---:|:---:|:---:|
| Short (8 words) | **8.4** · 9.8 | **56.5×** | 126.0 · 127.9 | 1.5× |
| Medium (55 words) | **9.0** · 10.3 | **54.3×** | 127.1 · 131.1 | 1.5× |
| Long (258 words) | **10.1** · 11.0 | **56.0×** | 127.1 · 128.2 | 1.5× |

### Concurrent requests (in-flight batching), RTX A4500

With `--tts.max-batch-size N` (or `bench tts --max-batch-size N`), up to N
concurrent requests share batched decoder steps; see
[TTS in-flight batching](docs/development/tts-batching.md). The inputs are the
same LJSpeech sentences, with 30 requests per concurrency level. Throughput is
total audio over wall time; latency is client-side and includes queueing.

| `max-batch-size` | Concurrency | Throughput (RTFX) | Time to first audio (ms)<br>avg · p99 | Inter-chunk latency (ms)<br>avg · p99 |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 1 | 34.3× | 15.7 · 25.1 | 5.0 · 9.4 |
| 1 | 4 | 34.2× | 493.8 · 2367.7 | 5.1 · 9.5 |
| 1 | 8 | 34.0× | 1078.6 · 3055.0 | 5.1 · 9.5 |
| 8 | 1 | 34.9× | 20.4 · 27.3 | 4.8 · 5.8 |
| 8 | 4 | **62.2×** | **45.3** · 79.8 | 10.6 · 40.7 |
| 8 | 8 | **73.4×** | **70.2** · 188.4 | 17.7 · 80.9 |

### DGX Spark (GB10)

| Engine | Time to first audio (ms)<br>avg · p99 | Inter-chunk latency (ms)<br>avg · p99 | Throughput (RTFX) |
|---|:---:|:---:|:---:|
| NeMo-Speech.cpp (Q8_0) | **16.8** · 18.1 | **5.8** · 25.5 | **30.0×** |
| NeMo (FP32) | 87.3 · 95.5 | 86.7 · 92.8 | 2.1× |

By input length:

| Input | Time to first audio (ms)<br>avg · p99 | Throughput (RTFX) | NeMo (FP32): time to first audio (ms)<br>avg · p99 | NeMo (FP32): throughput (RTFX) |
|---|:---:|:---:|:---:|:---:|
| Short (8 words) | **18.6** · 23.2 | **27.9×** | 86.6 · 87.3 | 2.2× |
| Medium (55 words) | **16.3** · 17.8 | **27.5×** | 90.4 · 91.8 | 2.0× |
| Long (258 words) | **18.4** · 19.2 | **28.3×** | 90.1 · 91.2 | 2.0× |

### CPU

Intel Core i7-11700K, 8 threads for both engines.

| Engine | Time to first audio (ms)<br>avg · p99 | Inter-chunk latency (ms)<br>avg · p99 | Throughput (RTFX) |
|---|:---:|:---:|:---:|
| NeMo-Speech.cpp (Q8_0) | **203.4** · 238.2 | **63.8** · 86.8 | **2.72×** |
| NeMo (FP32) | 659.8 · 679.1 | 665.0 · 761.6 | 0.28× |

By input length:

| Input | Time to first audio (ms)<br>avg · p99 | Throughput (RTFX) | NeMo (FP32): time to first audio (ms)<br>avg · p99 | NeMo (FP32): throughput (RTFX) |
|---|:---:|:---:|:---:|:---:|
| Short (8 words) | **191.0** · 208.2 | **2.58×** | 659.7 · 663.8 | 0.28× |
| Medium (55 words) | **199.2** · 233.1 | **2.60×** | 663.3 · 666.5 | 0.27× |
| Long (258 words) | **216.4** · 229.9 | **2.61×** | 686.5 · 697.9 | 0.27× |

## Speech synthesis (Phonon)

Phonon 31M and 40M English ([gradium/phonon-31m-en](https://huggingface.co/gradium/phonon-31m-en),
[gradium/phonon-40m-en](https://huggingface.co/gradium/phonon-40m-en)), streaming, compared with
the reference runtime [xn-ptts](https://github.com/gradium-ai/xn-ptts).

### RTX A4500

| Model | Engine | Time to first audio (ms)<br>avg · p95 | Throughput (RTFX) | WER |
|---|---|:---:|:---:|:---:|
| 31M | NeMo-Speech.cpp (Q8_0) | **1.5** · 2.0 | **211.2×** | 1.23% |
| 31M | xn-ptts (BF16) | 2.9 · 3.1 | 44.1× | 1.23% |
| 40M | NeMo-Speech.cpp (Q8_0) | **1.9** · 2.6 | **167.2×** | 1.23% |
| 40M | xn-ptts (BF16) | 3.6 · 3.7 | 38.7× | 1.23% |

### Concurrent requests (in-flight batching, RTX A4500)

Concurrent requests share every flow-LM step and Mimi decode, with up to 16 streams by default.
Every request's latents are bit-identical to running it alone, and every level shows zero
output mismatches.

| Model | Concurrent requests | Aggregate throughput (RTFX) | Per-request RTFX (mean) | Time to first audio (ms)<br>avg · p95 |
|---|:---:|:---:|:---:|:---:|
| 31M | 1 | 208.3× | 208.1× | 1.6 · 2.3 |
| 31M | 4 | 385.7× | 98.2× | 3.8 · 7.2 |
| 31M | 16 | **466.7×** | 40.8× | 11.6 · 15.9 |
| 40M | 1 | 162.0× | 161.7× | 2.0 · 3.0 |
| 40M | 4 | 316.0× | 80.4× | 4.3 · 8.3 |
| 40M | 16 | **431.5×** | 30.4× | 14.7 · 20.0 |

Through the Riva gRPC server, with 16 parallel `SynthesizeOnline` streams of 31M measured by the
client:
- aggregate throughput 514× RTF;
- time to first audio 13.1 ms on average;
- every stream stays ahead of real-time playback (at least 58 ms of slack);
- WER unchanged at 1.23%.

### CPU

AMD Ryzen 9 7900, the RTX A4500 host's CPU. NeMo-Speech.cpp uses its default split (6 threads
for the flow LM, 12 for the Mimi decoder); xn-ptts uses its fastest setting from a sweep of
4, 6, 8 and 12 threads (12).

| Model | Engine | Time to first audio (ms)<br>avg · p95 | Throughput (RTFX) | WER |
|---|---|:---:|:---:|:---:|
| 31M | NeMo-Speech.cpp (Q8_0) | **7.2** · 8.2 | **51.4×** | 1.23% |
| 31M | xn-ptts (Q8_0) | 12.8 · 16.5 | 24.5× | 1.23% |
| 40M | NeMo-Speech.cpp (Q8_0) | **9.6** · 12.6 | **44.2×** | 1.23% |
| 40M | xn-ptts (Q8_0) | 16.8 · 21.6 | 21.5× | 1.23% |

## Devices

### GeForce RTX 4090

| | |
|---|---|
| System | GeForce RTX 4090 (128 SMs, 24 GB), Intel Core i7-11700K (16 threads), 128 GB RAM |
| Software | Ubuntu 24.04, NVIDIA driver 595.84, CUDA 13.2 |
| Build | Release, `-DCMAKE_CUDA_ARCHITECTURES=89` |
| NeMo | NeMo 3.1 (`main`), PyTorch 2.12.1 (CUDA 13.2), TF32 matmuls |

### CPU

Intel Core i7-11700K, the RTX 4090 host's CPU, with the same build and software, run with `--device cpu`.

| | |
|---|---|
| System | Intel Core i7-11700K (8 cores, 16 threads, AVX-512), 128 GB RAM |
| Threads | 8 for both engines: `--asr.backend.threads 8` / `--tts.threads 8`; NeMo `torch.set_num_threads(8)` |

### RTX A4500

| | |
|---|---|
| System | NVIDIA RTX A4500 (46 SMs, 20 GB), AMD Ryzen 9 7900 (12 cores, 24 threads, AVX-512), 64 GB RAM |
| Software | Ubuntu 24.04, NVIDIA driver 595.84, CUDA 13.3 |
| Build | Release, `cuda-tts` preset, `-DCMAKE_CUDA_ARCHITECTURES=86` |
| xn-ptts | `6f42148`, Rust 1.99, `--features hf` (CPU) and `--features hf,cuda` (CUDA) |

### DGX Spark (GB10)

| | |
|---|---|
| System | GB10 GPU (48 SMs), 20-core Arm CPU, 128 GB unified memory |
| Software | Ubuntu 24.04, NVIDIA driver 580.126.09, CUDA 13.0 |
| Build | Release, `-DCMAKE_CUDA_ARCHITECTURES=121` |
| NeMo | NeMo 3.1, PyTorch 2.11 (CUDA 13.0), TF32 matmuls |

## Methodology

Precision is shown per engine. NeMo-Speech.cpp runs Q8_0 GGUF weights; NeMo runs
FP32, which was faster than BF16 here.

### Speech recognition

| | |
|---|---|
| Model | Nemotron Speech Streaming EN 0.6B |
| Chunks | 1.12 s (`--asr.streaming.rnnt_right_context 13`), 160 ms (`1`) |
| Metrics | Compute per chunk is the time to process one chunk; NeMo's excludes feature extraction, which its streaming example runs per utterance. Throughput is audio duration over wall time; NeMo's likewise excludes feature extraction. WER uses the Whisper English normalizer. |
| CPU subset | Every 26th utterance of test-clean (100 utterances, 40 speakers, 13.3 min) |
| Trials | RTX 4090 and CPU: NeMo-Speech.cpp average of three, NeMo one |

```bash
OUT_DIR=datasets scripts/asr/prepare_librispeech.sh test-clean

nemo-speech bench asr datasets/librispeech-test-clean -r --mode stream -c 1 -n 1 \
  --model nemotron-speech-streaming-en-0.6b.q8_0.gguf \
  --asr.streaming.rnnt_right_context 13 --save hyp/
```

Score `hyp/` against `datasets/librispeech-test-clean/transcripts.json` with the
Whisper English normalizer.

### Speech synthesis

| | |
|---|---|
| Models | MagpieTTS Multilingual 357M v2607 (Q8_0, [converted locally](docs/tts/models.md#magpietts-token-generator)), NeMo NanoCodec 22 kHz (F16) |
| Synthesis | `en-US`, default voice, seed 1, 22.05 kHz audio in 186 ms chunks (4 codec frames) |
| Inputs | The 10 LJSpeech sentences of the Riva TTS performance reports ([`ljs_audio_text_test_filelist_small.txt`](test_files/tts/ljs_audio_text_test_filelist_small.txt), 20 requests); by length, [`test_files/tts/bench`](test_files/tts/bench) (5 requests per input) |
| Metrics | Latencies at the client from the streaming audio callback; throughput is audio duration over wall time |
| Trials | NeMo-Speech.cpp: average of three; NeMo: one |

NeMo audio is decoded in 4-frame chunks as codes are produced.

```bash
nemo-speech bench tts --text-file test_files/tts/ljs_audio_text_test_filelist_small.txt \
  --per-stream 20 --magpie-model magpie.q8_0.gguf --codec-model nanocodec.gguf \
  --tokenizer-dir tokenizer/

nemo-speech bench tts test_files/tts/bench -n 5 \
  --magpie-model magpie.q8_0.gguf --codec-model nanocodec.gguf --tokenizer-dir tokenizer/
```

### Speech synthesis (Phonon)

| | |
|---|---|
| Models | Phonon 31M / 40M English, converted from `model.safetensors` to Q8_0 (`convert_model.py <dir> --outtype q8_0 --voices-dir <phonon-voices>`: flow-LM and flow-head linears Q8_0, Mimi F32); xn-ptts runs `model.q8.gguf` on the CPU and `model.safetensors` (BF16) on CUDA, which supports no other weight format |
| Synthesis | `en`, voice Easton (`en_us_Easton` from [gradium/phonon-voices](https://huggingface.co/gradium/phonon-voices)), temperature 0.3, 24 kHz; seed 1 for `nemo-speech bench tts` (its default; `--seed` takes at most 2147483647) and 4242424242424242 for `phonon-tts` (its default, which the WAVs scored for WER come from) |
| Inputs | The first 10 lines of the English MiniMax TTS multilingual test set (46 s of audio), sequential requests, 2 warmup requests, 3 passes |
| Metrics | Throughput is total audio duration over total generation wall time across the passes; time to first audio runs from the request to the first PCM callback. WER: Whisper large-v3 transcripts scored with the Whisper English normalizer ([`scripts/tts/eval_tts_wer.py`](scripts/tts/eval_tts_wer.py)). On these 10 sentences every configuration of both engines has the same two transcript differences ("comes down *a* simple" heard as "to", "got a" as "gotta"), so WER only shows that neither engine regresses. |

```bash
nemo-speech bench tts --text-file english-first10.txt --model phonon-31m-en.q8_0.gguf \
  --voice Easton -n 3 --warmup 2 --device cuda

# Per-utterance WAVs and timings (tools/phonon-tts, built with -DNEMO_SPEECH_BUILD_TOOLS=ON)
mkdir -p audio
phonon-tts --model phonon-31m-en.q8_0.gguf --input english-first10.txt --voice Easton \
  --warmup 2 --passes 3 --out-dir audio/ [--cpu]
python scripts/tts/eval_tts_wer.py --audio-dir audio/ --refs english-first10.txt

# Concurrent requests: 30 requests (the 10 lines x 3) per level
nemo-speech bench tts --text-file english-first10.txt --model phonon-31m-en.q8_0.gguf \
  --voice Easton -c 1,4,16 -n 3 --warmup 2 --device cuda
```
