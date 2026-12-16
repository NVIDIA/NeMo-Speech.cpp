# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(test_ctc_offline test_ctc_offline.cpp)
target_link_libraries(test_ctc_offline PRIVATE nemo_speech_asr)

add_executable(test_ctc_streaming test_ctc_streaming.cpp)
target_link_libraries(test_ctc_streaming PRIVATE nemo_speech_asr)

add_executable(test_rnnt_streaming test_rnnt_streaming.cpp)
target_link_libraries(test_rnnt_streaming PRIVATE nemo_speech_asr)

add_executable(test_cache_stream_geometry test_cache_stream_geometry.cpp)
target_link_libraries(test_cache_stream_geometry PRIVATE nemo_speech_asr)
target_compile_definitions(test_cache_stream_geometry PRIVATE
    NEMO_SPEECH_TEST_FILES_DIR="${CMAKE_SOURCE_DIR}/test_files")
# Keep this separate from TEST_ASR_MODEL, which can also point to a CTC model.
add_test(NAME cache_stream_geometry
    COMMAND test_cache_stream_geometry $ENV{NEMO_SPEECH_TEST_CACHE_AWARE_RNNT_MODEL})

add_executable(test_gguf_mmap_loader test_gguf_mmap_loader.cpp)
target_link_libraries(test_gguf_mmap_loader PRIVATE nemo_speech_asr)
# Synthetic-GGUF cases always run; NEMO_SPEECH_TEST_ASR_MODEL (if set) adds a full-model compare.
add_test(NAME gguf_mmap_loader COMMAND test_gguf_mmap_loader $ENV{NEMO_SPEECH_TEST_ASR_MODEL})
set_tests_properties(gguf_mmap_loader PROPERTIES SKIP_RETURN_CODE 77)

# Multi-threaded crosstalk / deadlock stress test for the shared cache-aware
# encoder Session driven by many per-stream SessionStates at once.
find_package(Threads REQUIRED)
add_executable(test_transducer_offline test_transducer_offline.cpp)
target_link_libraries(test_transducer_offline PRIVATE nemo_speech_asr Threads::Threads)
add_executable(test_rnnt_concurrency test_rnnt_concurrency.cpp)
target_link_libraries(test_rnnt_concurrency PRIVATE nemo_speech_asr Threads::Threads)

add_executable(test_vad test_vad.cpp)
target_link_libraries(test_vad PRIVATE nemo_speech_asr)

add_executable(test_endpointer test_endpointer.cpp)
target_link_libraries(test_endpointer PRIVATE nemo_speech_asr)
add_test(NAME endpointer_policy COMMAND test_endpointer)

add_executable(test_postproc test_postproc.cpp)
target_link_libraries(test_postproc PRIVATE nemo_speech_asr Threads::Threads)
add_test(NAME asr_postprocessing COMMAND test_postproc)

add_executable(test_audio_resampler test_audio_resampler.cpp)
target_link_libraries(test_audio_resampler PRIVATE nemo_speech_common)

add_executable(test_audio_decoder test_audio_decoder.cpp)
target_link_libraries(test_audio_decoder PRIVATE nemo_speech_common)

add_executable(test_decoders test_decoders.cpp)
target_link_libraries(test_decoders PRIVATE nemo_speech_asr)
add_test(NAME decoders COMMAND test_decoders)

add_executable(test_joint_parity test_joint_parity.cpp)
target_link_libraries(test_joint_parity PRIVATE nemo_speech_asr)
add_test(NAME joint_parity COMMAND test_joint_parity)

# Do not link sentencepiece directly; it is provided by nemo_speech_asr.
add_executable(test_oov_boost test_oov_boost.cpp)
target_link_libraries(test_oov_boost PRIVATE nemo_speech_asr)

add_executable(test_pnc test_pnc.cpp)
target_link_libraries(test_pnc PRIVATE nemo_speech_asr)

add_executable(test_sortformer_parity test_sortformer_parity.cpp)
target_link_libraries(test_sortformer_parity PRIVATE nemo_speech_asr)

add_executable(test_diar_streaming test_diar_streaming.cpp)
target_link_libraries(test_diar_streaming PRIVATE nemo_speech_asr)

add_executable(test_diar_state test_diar_state.cpp)
target_link_libraries(test_diar_state PRIVATE nemo_speech_asr)
add_test(NAME diar_state COMMAND test_diar_state)

add_executable(test_mel_features test_mel_features.cpp)
target_link_libraries(test_mel_features PRIVATE nemo_speech_asr Threads::Threads)
add_test(NAME mel_features COMMAND test_mel_features)

add_executable(test_diar_recognizer test_diar_recognizer.cpp)
target_link_libraries(test_diar_recognizer PRIVATE nemo_speech_asr)

# The presenter is CLI code; compile it in directly so tests need no CLI target.
add_executable(test_live_transcript test_live_transcript.cpp
    ${CMAKE_SOURCE_DIR}/app/live_transcript.cpp)
target_include_directories(test_live_transcript PRIVATE ${CMAKE_SOURCE_DIR}/app)
target_link_libraries(test_live_transcript PRIVATE nemo_speech_asr)
add_test(NAME live_transcript COMMAND test_live_transcript)

add_executable(test_batching test_batching.cpp)
target_link_libraries(test_batching PRIVATE nemo_speech_asr Threads::Threads)

# C ABI tests. asr_c_smoke is compiled as C (proves include/nemo_speech/asr.h
# is valid C) and links only the C ABI lib; asr_c_dlopen loads it at runtime.
add_executable(asr_c_smoke ${CMAKE_SOURCE_DIR}/tests/c/asr_c_smoke.c)
target_link_libraries(asr_c_smoke PRIVATE nemo_speech_asr_c)
# The C ABI .so links nemo_speech_asr PRIVATE (it hides the C++/CUDA ABI), so
# the CUDA::cuda_driver stub that runtime_ggml re-links PUBLIC doesn't reach this
# executable. Without it, ld can't resolve libggml-cuda's NEEDED libcuda.so.1 in
# a driver-less build container. Add the stub directly (same fix as runtime_ggml).
if(GGML_CUDA)
    target_link_libraries(asr_c_smoke PRIVATE CUDA::cuda_driver)
endif()

add_executable(asr_c_dlopen ${CMAKE_SOURCE_DIR}/tests/c/asr_c_dlopen.c)
target_link_libraries(asr_c_dlopen PRIVATE ${CMAKE_DL_LIBS})

# Skinny-Q8 dispatch (the skinny-Q8 ggml patch) must give the same bits before and after a weight is
# repacked. The kernel exists only in the patched CUDA ggml. Skips itself (exit 77) without a GPU.
if(GGML_CUDA AND NEMO_SPEECH_GGML_PATCHED)
    add_executable(test_skinny_q8_dispatch test_skinny_q8_dispatch.cpp)
    # Links ggml directly, so runtime_ggml's PUBLIC CUDA::cuda_driver stub doesn't
    # reach it; link the stub here to resolve libggml-cuda's libcuda.so.1 NEEDED entry.
    target_link_libraries(test_skinny_q8_dispatch PRIVATE ggml CUDA::cuda_driver)
    add_test(NAME skinny_q8_dispatch COMMAND test_skinny_q8_dispatch)
    set_tests_properties(skinny_q8_dispatch PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()

# A failed lazy offline-ASR init must leave the model retryable. The test interposes
# ggml_backend_buft_alloc_buffer (the allocation entry point Session::setup() reaches)
# to fail one device allocation, then requires the next offline request to work instead
# of dereferencing the half-built path. Needs a transducer GGUF and, for interposition,
# ELF; skips (77) without either.
add_executable(test_offline_init_retry test_offline_init_retry.cpp)
target_link_libraries(test_offline_init_retry PRIVATE nemo_speech_asr)
if(NOT WIN32 AND NOT APPLE)
    # Let the executable define ggml_backend_buft_alloc_buffer for the shared ggml libs.
    target_link_options(test_offline_init_retry PRIVATE -Wl,--export-dynamic)
endif()
add_test(NAME offline_init_retry
    COMMAND test_offline_init_retry $ENV{NEMO_SPEECH_TEST_RNNT_OFFLINE_MODEL})
set_tests_properties(offline_init_retry PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
