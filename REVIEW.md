# Review checklist

CodeRabbit and Greptile use this file as their review rules. Contributors and maintainers can use it too.

NeMo-Speech.cpp is a C++17 speech runtime (ASR, SpeechLM, diarization, TTS, translation, VoiceChat, text normalization) built on ggml from a pinned `llama.cpp` submodule, with a C SDK, CLI, HTTP/WebSocket and gRPC servers, and Python GGUF converters. It has CPU, CUDA, Metal and Vulkan support, with portable release archives for Linux, macOS and Windows across `x86_64` and `arm64`. Most custom kernels and the `llama.cpp` patch series target the CUDA backend. Supported hardware spans discrete GPUs, integrated/unified-memory (iGPU/UMA) platforms where CPU and GPU share memory (DGX Spark, RTX Spark, Jetson, Apple Silicon), and CPU-only hosts.

## What to report

- Priority: correctness, then performance, then portability, then maintainability.
- Report only problems that the change introduces or makes reachable.
- For each problem, name the input, configuration, backend or platform that reaches it, the concrete impact (wrong output, crash or abort, race, resource leak or waste, or latency regression), the file and line, and the fix. Do not report speculative issues without a reachable path.
- If a change makes unchanged surrounding or called code run more often or under new runtime conditions, audit that unchanged code too and attach the comment to the changed line that altered its reachability.
- State a defect or say nothing. Do not ask the author to verify, consider or ensure something.
- Write one comment for each problem. If it occurs in more than one place, list the other places in the same comment.
- Do not post praise, and do not restate what the code does.
- Do not report formatting, naming, missing docstrings, or anything `.pre-commit-config.yaml` already checks.

## Look past the diff

Most missed bugs sit outside the changed hunks.

- Read the full function around each change, its callers, and the helpers it calls.
- Trace state across layers. If a change adds or updates state (counters, timestamps, caches, flags, buffers or backend handles), find every path that reads, writes, resets, copies or borrows it across `src/`, `server/`, `kernels/`, `patches/` and `llama.cpp`. Include fallbacks, error paths, concurrent threads and requests, and callers that use underlying streams, graphs or buffers directly and bypass wrapper entry points.
- Check parallel and sibling paths for symmetry. When a change fixes a failure, moves a precondition check, or updates behavior in one place, inspect the parallel implementations. Examples: paired model stages, fast path and fallback, streaming and offline, HTTP/WebSocket and gRPC routes, `conversion/` and the C++ model loaders, Linux/macOS and Windows scripts, patched and unpatched ggml. Report siblings that keep the bug or run setup in a different order.

## Correctness and concurrency

- Look for wrong results, crashes, memory errors, races, integer/buffer overflows, and uninitialized or stale state.
- Look for edge cases: empty or very short inputs, boundary sizes, partial tiles/batches/chunks, masked or multi-speaker/multi-sequence state, and numerical instability.
- Fallback paths must produce results consistent with fast paths, and streaming results must not depend on chunk size unless documented.
- Multiple sessions, pipelines or backend instances can run concurrently in one process, or share one physical device across threads. Distinguish per-request, per-session, per-backend, device-wide and process-wide state. Update related shared fields atomically, under one lock or one atomic protocol.
- Validate preconditions before side effects. Checks that can reject a request, model or fast path (input/upload limits, shapes, quantization/data types, hardware capabilities) must run before allocations, full-input decoding, weight repacking/conversion, file writes, and global/device-wide settings. If they run later, the rejected path must undo every side effect.

## Failures at run time

- Process-terminating checks must not be reachable from recoverable runtime conditions. Such checks are `CUDA_CHECK`, `GGML_ASSERT`, `GGML_ABORT`, `abort`, and uncaught exceptions across C API or thread boundaries. Recoverable conditions include out of memory, resource exhaustion, failed runtime compilation or instantiation, bad client input, and missing files.
- Libraries and servers must fall back or return an error to the caller instead of terminating the process. On unified-memory (iGPU/UMA) systems, CPU and GPU share physical memory, so device allocations and runtime setup can fail mid-run long after startup succeeded.
- Clean up sticky error state on recovery paths. When a backend or OS call fails and the code recovers or falls back, clear thread-local sticky error state (for example `cudaGetLastError()`), so that a later check does not fail on the stale error.

## Performance

- On hot paths, look for added host-device or cross-thread synchronization, per-chunk or per-step allocations, redundant conversions or repacks, and extra host-device or cross-backend copies.
- Also look for silent CPU op fallbacks, caches that fail to hit or that invalidate all entries at once, and locks or stream waits that serialize work that ran in parallel before.

## Portability, packaging and ABI

- Look for assumptions tied to one GPU architecture, SM count, memory model (discrete vs. iGPU/UMA), CPU ISA (`x86_64` vs. `arm64`), backend, OS or compiler.
- Report a hardware limit or architecture feature that the code assumes and does not query at run time, an architecture-specific instruction or kernel without a guard, and a fast path with no working fallback.
- Unpatched builds (`-DNEMO_SPEECH_GGML_PATCHED=OFF`, the `metal-*` and `vulkan-*` presets) compile without `patches/`. Report code that uses a patched op or API outside a `NEMO_SPEECH_GGML_PATCHED` guard, and a preset in `CMakePresets.json` that sets the option to the wrong value for its backend.
- Report a GGUF tensor name, shape, quantization layout or metadata key that the change alters in the Python converters (`conversion/`, `convert_model.py`) or in the C++ loaders, but not in both.
- Public headers in `include/nemo_speech/*.h` define a `dlopen`-compatible C ABI. Report a reordered struct field, an unguarded struct size change, or a changed signature.
- The `c_api.map` linker scripts in `src/` set which symbols the C ABI libraries export. Report a change that stops the export of a public `nemo_speech_*` symbol or that exports internal symbols.
- Report compiler-specific code (extensions, attributes or builtins) without a path for GCC, Clang, Apple Clang and MSVC, and a new runtime dependency that the Linux, macOS and Windows release archives do not bundle.

## Maintainability and reuse

Give a maintainability comment only when you can point to the code: the helper to reuse, the second copy, or the item that is not used.

- Reuse before you add. Search `src/common/` and `src/runtime/ggml/` for a helper that does the same work. Report new code that duplicates one, and name the helper.
- Report a block that the change copies with small edits. Ask for one shared function. This includes the same logic repeated across models, backends, and the HTTP and gRPC servers.
- Keep one source of truth. Report a constant, default, limit, tensor name or environment variable that the change defines in a second place.
- Keep platform and backend branches in one place, behind one helper or interface. Report `#ifdef` or backend checks that the change spreads across call sites.
- Report what the change makes unused: dead code, unreachable branches, and unused parameters, flags and options.

## patches/

- Each `.patch` file in `patches/` modifies `llama.cpp` or `ggml` at the pinned commit of the `llama.cpp` submodule, applied in `patches/series` order. Review the patched code as compiled source code, not plain diff text.
- Inspect the full target function and struct in `llama.cpp/`, search all other `patches/*.patch` files in `patches/series` that touch the same file, struct or API, and check every caller in `src/`, `server/`, `kernels/` and `include/`.
- If the `llama.cpp/` checkout is empty, fetch `https://raw.githubusercontent.com/ggml-org/llama.cpp/<pin>/<file>`, where `<pin>` is the commit that the `llama.cpp` submodule points to (`git ls-tree HEAD llama.cpp` prints it). If that fails, use the context lines of the patch and the earlier patches that change the same function.
- Report an op whose `supports_op` or dispatch check accepts a case that the kernel does not handle.

## kernels/

- `kernels/cuda/` holds the project's CUDA custom ops and graph-fusion passes. ggml-cuda calls them through the hooks that `patches/` adds to `ggml-cuda.h` (`ggml_cuda_register_custom_op`, `ggml_cuda_register_fusion_pass`). The kernels use the public ggml headers and the callbacks of `ggml_cuda_custom_op_ctx` only.
- Report kernel code that includes a ggml-internal header, or that copies a ggml-cuda helper for which the context has a callback.
- Report a `supports` function that accepts a case that its compute function does not handle.
- Report a kernel copied from llama.cpp or ggml whose file header does not name its origin, or that `THIRD_PARTY_NOTICES.md` does not list.
- The allocator reuses buffers, so the output of a fusion can share memory with an input that the fused nodes still read. Report a fusion pass that can overwrite such an input and has no guard for it (the `check_fusion_memory_ranges` callback).
- `kernels/cpu/` holds the CPU functions of the custom ops that also run on the CPU backend (`ggml_cpu_register_custom_op`). Report a CPU `supports` function that accepts a case that its compute function does not handle.
- Report an op or a pass that `kernels/cuda/registry.cu` does not list. The registry removes the listed ones when the library that holds the kernels is unloaded.

## Docs and benchmarks

- Report a documented number, environment variable, default, API payload or CLI flag that does not match the code.
- Report a benchmark that compares unlike conditions, such as different inputs, warm-up or hardware.
- If a change alters a default, flag, API or runtime behavior, report documentation in `docs/`, `README.md` or `BENCHMARK.md` that no longer matches it.
