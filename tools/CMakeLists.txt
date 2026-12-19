# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NEMO_SPEECH_BUILD_ASR OR NEMO_SPEECH_BUILD_DIAR)
    find_package(Threads REQUIRED)

    add_executable(check_backend_coverage check_backend_coverage.cpp)
    target_link_libraries(check_backend_coverage PRIVATE nemo_speech_asr)

    # Canary (AED) diagnostics and the parity driver of its acceptance harness.
    add_executable(aed_dump aed_dump.cpp)
    target_link_libraries(aed_dump PRIVATE nemo_speech_asr Threads::Threads)

    add_executable(bench_asr_batching bench_asr_batching.cpp)
    target_link_libraries(bench_asr_batching PRIVATE nemo_speech_asr Threads::Threads)
    if(GGML_CUDA)
        target_link_libraries(bench_asr_batching PRIVATE CUDA::cudart)
    endif()
endif()

if(NEMO_SPEECH_BUILD_TTS)
    add_executable(phonon-tts phonon_tts.cpp)
    target_link_libraries(phonon-tts PRIVATE nemo_speech_tts)

    add_executable(phonon-mimi-bench phonon_mimi_bench.cpp)
    target_link_libraries(phonon-mimi-bench PRIVATE nemo_speech_tts)

    # Compares the ggml flow step against the fused CUDA step; without the ggml patches
    # FlowBatch::create() always builds the CUDA step, so there would be nothing to compare.
    if(GGML_CUDA AND NEMO_SPEECH_GGML_PATCHED)
        find_package(CUDAToolkit REQUIRED)
        add_executable(phonon-flow-bench phonon_flow_bench.cpp)
        target_link_libraries(phonon-flow-bench PRIVATE nemo_speech_tts CUDA::cudart)
    endif()

    add_executable(nanocodec nanocodec.cpp)
    target_link_libraries(nanocodec PRIVATE nemo_speech_tts_nanocodec_obj)
    if(GGML_CUDA)
        find_package(CUDAToolkit REQUIRED)
        target_link_libraries(nanocodec PRIVATE CUDA::cuda_driver)
    endif()
endif()
