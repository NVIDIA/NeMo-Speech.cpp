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

add_executable(test_speechlm_json test_speechlm_json.cpp)
target_link_libraries(test_speechlm_json PRIVATE nemo_speech_asr)
add_test(NAME speechlm_json COMMAND test_speechlm_json)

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

# Canary (AED) through the C ABI: transcription, streaming and native speech translation.
# Registered when the build is configured with a Canary GGUF and a 16 kHz WAV.
set(NEMO_SPEECH_TEST_AED_MODEL "" CACHE FILEPATH
    "Canary GGUF for the asr_c_smoke_aed test (empty: not registered)")
set(NEMO_SPEECH_TEST_AED_AUDIO "${CMAKE_SOURCE_DIR}/test_files/asr/wav/test/jfk.wav" CACHE FILEPATH
    "16 kHz mono WAV for the asr_c_smoke_aed test")
if(NEMO_SPEECH_TEST_AED_MODEL)
    if(GGML_CUDA)
        set(_aed_smoke_gpu 0)
    else()
        set(_aed_smoke_gpu -1)
    endif()
    add_test(NAME asr_c_smoke_aed
             COMMAND asr_c_smoke ${NEMO_SPEECH_TEST_AED_MODEL} ${NEMO_SPEECH_TEST_AED_AUDIO}
                     ${_aed_smoke_gpu} de)
    set_tests_properties(asr_c_smoke_aed PROPERTIES TIMEOUT 600)
endif()

# Audio, rendering, advanced config, cancellation, introspection, bulk words, interim control
# and live diarization through the C ABI; with model arguments it also recognizes.
add_executable(asr_c_extended ${CMAKE_SOURCE_DIR}/tests/c/asr_c_extended.c)
target_link_libraries(asr_c_extended PRIVATE nemo_speech_asr_c)
target_compile_definitions(asr_c_extended PRIVATE NEMO_SPEECH_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
if(UNIX)
    target_link_libraries(asr_c_extended PRIVATE m)
endif()
if(GGML_CUDA)
    target_link_libraries(asr_c_extended PRIVATE CUDA::cuda_driver)
endif()
add_test(NAME asr_c_extended COMMAND asr_c_extended)

add_executable(asr_c_dlopen ${CMAKE_SOURCE_DIR}/tests/c/asr_c_dlopen.c)
target_link_libraries(asr_c_dlopen PRIVATE ${CMAKE_DL_LIBS})
add_dependencies(asr_c_dlopen nemo_speech_asr_c)
add_test(NAME asr_c_dlopen COMMAND asr_c_dlopen $<TARGET_FILE:nemo_speech_asr_c>)

# Binaries built against earlier headers: the by-value nemo_speech_asr_recognition_options_default()
# they call returns their (shorter) layout and writes nothing past it.
add_executable(test_asr_c_abi_compat test_asr_c_abi_compat.cpp)
target_link_libraries(test_asr_c_abi_compat PRIVATE nemo_speech_asr_c)
if(GGML_CUDA)
    target_link_libraries(test_asr_c_abi_compat PRIVATE CUDA::cuda_driver)
endif()
add_test(NAME asr_c_abi_compat COMMAND test_asr_c_abi_compat)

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

# Canary (AED) requests on the shared batching library, with a scripted backend (no model).
add_executable(test_aed_batch_scheduler test_aed_batch_scheduler.cpp)
target_link_libraries(test_aed_batch_scheduler PRIVATE nemo_speech_asr Threads::Threads)
add_test(NAME asr_aed_batch_scheduler COMMAND test_aed_batch_scheduler)
set_tests_properties(asr_aed_batch_scheduler PROPERTIES TIMEOUT 120)
