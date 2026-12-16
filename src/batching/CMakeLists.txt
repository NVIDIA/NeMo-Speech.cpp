# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Model-agnostic batching for autoregressive decoders (docs/development/batching.md): request and
# backend interfaces, slot pool, in-flight scheduler, static runner, finisher pool and async prefill
# worker (header-only templates), and the per-slot K/V caches (an object library linked into each
# pipeline's shared library).
add_library(nemo_speech_batching INTERFACE)
target_include_directories(nemo_speech_batching INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/..>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
)
target_link_libraries(nemo_speech_batching INTERFACE nemo_speech_common)

add_library(nemo_speech_batching_kv OBJECT slot_ring_cache.cpp slot_memory.cpp)
set_target_properties(nemo_speech_batching_kv PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(nemo_speech_batching_kv PUBLIC nemo_speech_batching nemo_speech_runtime_ggml ggml)

# The streaming stage after the decoder steps (stream_stage.*), for models that link it.
find_package(Threads REQUIRED)
add_library(nemo_speech_batching_stream OBJECT stream_stage.cpp)
set_target_properties(nemo_speech_batching_stream PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(nemo_speech_batching_stream PUBLIC nemo_speech_batching Threads::Threads)
