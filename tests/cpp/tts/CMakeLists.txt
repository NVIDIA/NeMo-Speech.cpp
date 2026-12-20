# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(Threads REQUIRED)

add_executable(test_magpietts_file test_magpietts_file.cpp)
target_link_libraries(test_magpietts_file PRIVATE nemo_speech_tts_magpietts)

add_executable(test_magpietts_attention_prior test_magpietts_attention_prior.cpp)
target_link_libraries(test_magpietts_attention_prior PRIVATE nemo_speech_tts_magpietts)

add_executable(test_magpietts_longform_context test_magpietts_longform_context.cpp)
target_link_libraries(test_magpietts_longform_context PRIVATE nemo_speech_tts_magpietts)
add_test(NAME magpietts_longform_context COMMAND test_magpietts_longform_context)

add_executable(test_magpietts_frame_stacking test_magpietts_frame_stacking.cpp)
target_link_libraries(test_magpietts_frame_stacking PRIVATE nemo_speech_tts_magpietts)
add_test(NAME magpietts_frame_stacking COMMAND test_magpietts_frame_stacking)

add_executable(test_nanocodec_decode_guard test_nanocodec_decode_guard.cpp)
target_link_libraries(test_nanocodec_decode_guard PRIVATE nemo_speech_tts_nanocodec)
add_test(NAME nanocodec_decode_guard COMMAND test_nanocodec_decode_guard)

# Needs a real graph and a real allocator, so it links ggml directly rather than
# testing the kernel in isolation -- the bug it guards is invisible to a
# kernel-level test. The fusion and its guard only exist in the patched ggml, so
# against a stock submodule this would pass without exercising anything. Skips
# itself (exit 77) without a GPU backend.
if(GGML_CUDA AND NEMO_SPEECH_GGML_PATCHED)
    add_executable(test_nanocodec_half_snake_fusion test_nanocodec_half_snake_fusion.cpp)
    # Links ggml directly, so runtime_ggml's PUBLIC CUDA::cuda_driver stub doesn't
    # reach it; add it so libggml-cuda's NEEDED libcuda.so.1 resolves without a driver.
    target_link_libraries(test_nanocodec_half_snake_fusion PRIVATE ggml CUDA::cuda_driver)
    add_test(
        NAME nanocodec_half_snake_fusion
        COMMAND test_nanocodec_half_snake_fusion)
    set_tests_properties(nanocodec_half_snake_fusion PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()

# In-flight batching: the batched decoder step against the serial decoder (needs a model:
# NEMO_SPEECH_TEST_TTS_MODEL, skipped otherwise). The slot pool and scheduler tests live in
# tests/cpp/batching (shared library).
if(NEMO_SPEECH_GGML_PATCHED)
    add_executable(test_magpietts_batch_decoder test_magpietts_batch_decoder.cpp)
    target_link_libraries(test_magpietts_batch_decoder PRIVATE nemo_speech_tts_magpietts)
    add_test(NAME magpietts_batch_decoder COMMAND test_magpietts_batch_decoder)
    set_tests_properties(magpietts_batch_decoder PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    # End to end: concurrent requests, slot reuse, cancellation (needs the model, codec and
    # tokenizer: NEMO_SPEECH_TEST_TTS_MODEL / _CODEC_MODEL / _TOKENIZER_DIR).
    add_executable(test_magpietts_batch_engine test_magpietts_batch_engine.cpp)
    target_link_libraries(test_magpietts_batch_engine PRIVATE nemo_speech_tts_magpietts Threads::Threads)
    add_test(NAME magpietts_batch_engine COMMAND test_magpietts_batch_engine --check --slots 4)
    add_test(NAME magpietts_batch_stateless_codec
             COMMAND test_magpietts_batch_engine --slots 4 --no-stateful-codec)
    add_test(NAME magpietts_batch_cpu_fp32_lt
             COMMAND test_magpietts_batch_engine --slots 2 --n 2 --cpu-fp32-lt)
    add_test(NAME magpietts_batch_cuda_graph_sampling
             COMMAND test_magpietts_batch_engine --slots 2 --n 2 --cuda-graph-sampling)
    set_tests_properties(magpietts_batch_engine magpietts_batch_stateless_codec
                         magpietts_batch_cpu_fp32_lt magpietts_batch_cuda_graph_sampling
                         PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
    # Batch invariance of the CUDA step, including the graph fallback.
    add_executable(test_magpietts_batch_fused test_magpietts_batch_fused.cpp)
    target_link_libraries(test_magpietts_batch_fused PRIVATE nemo_speech_tts_magpietts)
    add_test(NAME magpietts_batch_fused COMMAND test_magpietts_batch_fused --rows 1,3,8 --steps 16)
    add_test(NAME magpietts_batch_fused_no_cfg
             COMMAND test_magpietts_batch_fused --no-cfg --rows 17,32 --steps 4)
    add_test(NAME magpietts_batch_top_k
             COMMAND test_magpietts_batch_fused --large-top-k --rows 8 --steps 16)
    add_test(NAME magpietts_batch_graph_invariance
             COMMAND test_magpietts_batch_fused --graphs --rows 1,4,17 --steps 16)
    add_test(NAME magpietts_batch_graph_invariance_no_cfg
             COMMAND test_magpietts_batch_fused --graphs --no-cfg --rows 1,4,17 --steps 16)
    set_tests_properties(magpietts_batch_fused magpietts_batch_fused_no_cfg magpietts_batch_top_k
                         magpietts_batch_graph_invariance magpietts_batch_graph_invariance_no_cfg
                         PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    add_executable(test_magpietts_batch_longform test_magpietts_batch_longform.cpp)
    target_link_libraries(test_magpietts_batch_longform PRIVATE nemo_speech_tts_magpietts)
    add_test(NAME magpietts_batch_longform COMMAND test_magpietts_batch_longform)
    # Over 512 text tokens in total: only each chunk's window has to fit the text capacity.
    add_test(NAME magpietts_batch_longform_over_capacity
             COMMAND test_magpietts_batch_longform --repeat 2)
    set_tests_properties(magpietts_batch_longform magpietts_batch_longform_over_capacity
                         PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
    add_test(NAME magpietts_batch_engine_stress
             COMMAND test_magpietts_batch_engine --slots 6 --stress 150 --max-steps 120)
    set_tests_properties(magpietts_batch_engine_stress PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1200)
endif()

# The fused attention op over a multi-slot K/V arena (in-flight batching layout): CPU forward vs a
# scalar reference, and CUDA vs CPU when a GPU backend is present.
if(NEMO_SPEECH_GGML_PATCHED)
    add_executable(test_magpietts_slot_attention test_magpietts_slot_attention.cpp)
    target_link_libraries(test_magpietts_slot_attention PRIVATE ggml)
    # Links ggml directly, so runtime_ggml's PUBLIC CUDA::cuda_driver stub doesn't
    # reach it; add it so libggml-cuda's NEEDED libcuda.so.1 resolves without a driver.
    if(GGML_CUDA)
        target_link_libraries(test_magpietts_slot_attention PRIVATE CUDA::cuda_driver)
    endif()
    add_test(NAME magpietts_slot_attention COMMAND test_magpietts_slot_attention)
endif()

if(GGML_CUDA AND NEMO_SPEECH_GGML_PATCHED)
    add_executable(test_magpietts_cached_attention test_magpietts_cached_attention.cpp)
    target_link_libraries(test_magpietts_cached_attention PRIVATE nemo_speech_tts_magpietts)
    add_test(NAME magpietts_cached_attention COMMAND test_magpietts_cached_attention)

    add_executable(test_phonon_window_attention test_phonon_window_attention.cpp)
    target_link_libraries(test_phonon_window_attention PRIVATE nemo_speech_tts)
    add_test(NAME phonon_window_attention COMMAND test_phonon_window_attention)
    set_tests_properties(phonon_window_attention PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test_phonon_batch_invariant test_phonon_batch_invariant.cpp)
    target_link_libraries(test_phonon_batch_invariant PRIVATE nemo_speech_tts)
    add_test(NAME phonon_batch_invariant COMMAND test_phonon_batch_invariant)
    set_tests_properties(phonon_batch_invariant PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test_phonon_slot_attention test_phonon_slot_attention.cpp)
    target_link_libraries(test_phonon_slot_attention PRIVATE nemo_speech_tts)
    add_test(NAME phonon_slot_attention COMMAND test_phonon_slot_attention)
    set_tests_properties(phonon_slot_attention PROPERTIES SKIP_RETURN_CODE 77)
endif()

# Synthesizes with MagpieTTS and transcribes the result, so it needs both
# pipelines. With NEMO_SPEECH_BUILD_ASR=OFF the nemo_speech_asr link name
# resolves to nothing -- CMake takes an unknown target for a raw library and
# says so only at link time -- so recognizer.h never reaches the include path
# and the whole directory fails to compile.
if(TARGET nemo_speech_asr)
    add_executable(test_magpietts_asr test_magpietts_asr.cpp)
    target_link_libraries(test_magpietts_asr PRIVATE
        tests_cpp_wer
        nemo_speech_tts_magpietts
        nemo_speech_tts_tokenizer
        nemo_speech_asr
    )
endif()

# C ABI tests. tts_c_smoke is compiled as C (proves include/nemo_speech/tts.h
# is valid C) and links the unified TTS library; tts_c_dlopen loads it at runtime.
add_executable(tts_c_smoke ${CMAKE_SOURCE_DIR}/tests/c/tts_c_smoke.c)
target_link_libraries(tts_c_smoke PRIVATE nemo_speech_tts_c)
# The C ABI .so links the TTS C++ libraries privately, so the CUDA::cuda_driver
# stub that ggml-cuda needs in driver-less build containers may not reach this
# executable. Add the stub directly, matching the ASR C ABI smoke target.
if(GGML_CUDA)
    target_link_libraries(tts_c_smoke PRIVATE CUDA::cuda_driver)
endif()

add_executable(tts_c_dlopen ${CMAKE_SOURCE_DIR}/tests/c/tts_c_dlopen.c)
target_link_libraries(tts_c_dlopen PRIVATE ${CMAKE_DL_LIBS})

add_executable(test_tokenizer_single_chars test_tokenizer_single_chars.cpp)
target_link_libraries(test_tokenizer_single_chars PRIVATE nemo_speech_tts_tokenizer)
if(NEMO_SPEECH_TTS_WITH_JA)
    target_compile_definitions(test_tokenizer_single_chars PRIVATE NEMO_SPEECH_TTS_WITH_JA=1)
endif()
if(NEMO_SPEECH_TTS_WITH_ZH)
    target_compile_definitions(test_tokenizer_single_chars PRIVATE NEMO_SPEECH_TTS_WITH_ZH=1)
endif()
if(DEFINED ENV{NEMO_SPEECH_TEST_TOKENIZER_DIR_V2602})
    add_test(
        NAME tokenizer_v2602
        COMMAND test_tokenizer_single_chars $ENV{NEMO_SPEECH_TEST_TOKENIZER_DIR_V2602})
endif()
if(DEFINED ENV{NEMO_SPEECH_TEST_TOKENIZER_DIR_V2607})
    add_test(
        NAME tokenizer_v2607
        COMMAND test_tokenizer_single_chars $ENV{NEMO_SPEECH_TEST_TOKENIZER_DIR_V2607})
endif()

if(NEMO_SPEECH_TTS_WITH_ZH)
    add_executable(test_tokenizer_mandarin test_tokenizer_mandarin.cpp)
    target_link_libraries(
        test_tokenizer_mandarin PRIVATE nemo_speech_tts_tokenizer Threads::Threads)
    target_compile_definitions(test_tokenizer_mandarin PRIVATE
        MANDARIN_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
    if(DEFINED ENV{NEMO_SPEECH_TEST_TOKENIZER_DIR_V2602})
        add_test(
            NAME tokenizer_mandarin_v2602
            COMMAND test_tokenizer_mandarin $ENV{NEMO_SPEECH_TEST_TOKENIZER_DIR_V2602})
    endif()
    if(DEFINED ENV{NEMO_SPEECH_TEST_TOKENIZER_DIR_V2607})
        add_test(
            NAME tokenizer_mandarin_v2607
            COMMAND test_tokenizer_mandarin $ENV{NEMO_SPEECH_TEST_TOKENIZER_DIR_V2607})
    endif()
endif()

add_executable(test_tts_terminal_punctuation test_tts_terminal_punctuation.cpp)
target_link_libraries(test_tts_terminal_punctuation PRIVATE nemo_speech_tts_tokenizer)

add_executable(test_text_normalizer test_text_normalizer.cpp)
target_link_libraries(
    test_text_normalizer PRIVATE nemo_speech_tts_preproc nemo_speech_tts_tokenizer)

if(TARGET nemo_speech_grpc_tts)
    add_executable(test_grpc_tts_config test_grpc_tts_config.cpp)
    target_link_libraries(test_grpc_tts_config PRIVATE nemo_speech_grpc_tts)
    target_compile_definitions(test_grpc_tts_config PRIVATE
        NEMO_SPEECH_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
endif()

# Phonon TTS. The KAT data under data/phonon was generated by the Rust reference (xn-ptts) and is
# checked in, so these tests need neither Rust nor a model. test_phonon_rng and
# test_phonon_normalize are stdin/args parity drivers with the same CLI and output as the Rust
# dumpers (built, not registered).
set(PHONON_TEST_DATA ${CMAKE_CURRENT_SOURCE_DIR}/data/phonon)
foreach(driver test_phonon_rng test_phonon_normalize)
    add_executable(${driver} ${driver}.cpp)
    target_link_libraries(${driver} PRIVATE nemo_speech_tts)
endforeach()

add_executable(test_phonon_rng_kat test_phonon_rng_kat.cpp)
target_link_libraries(test_phonon_rng_kat PRIVATE nemo_speech_tts)
add_test(NAME phonon_rng_kat COMMAND test_phonon_rng_kat ${PHONON_TEST_DATA}/rng_kat.txt)

add_executable(test_phonon_normalize_kat test_phonon_normalize_kat.cpp)
target_link_libraries(test_phonon_normalize_kat PRIVATE nemo_speech_tts)
add_test(
    NAME phonon_normalize_kat
    COMMAND test_phonon_normalize_kat ${PHONON_TEST_DATA}/normalize_kat.tsv)

add_executable(test_phonon_text test_phonon_text.cpp)
target_link_libraries(test_phonon_text PRIVATE nemo_speech_tts)
add_test(NAME phonon_text COMMAND test_phonon_text)

# Loads a real checkpoint on the CPU backend; skips (exit 77) unless
# NEMO_SPEECH_TEST_PHONON_GGUF names a Phonon GGUF at test time.
add_executable(test_phonon_runtime test_phonon_runtime.cpp)
target_link_libraries(test_phonon_runtime PRIVATE nemo_speech_tts)
add_test(NAME phonon_runtime COMMAND test_phonon_runtime)
set_tests_properties(phonon_runtime PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

# NeMo TN in front of Phonon: same GGUF variable plus NEMO_SPEECH_TEST_TN_MODEL_DIR (a TN
# grammar dir) in a NEMO_SPEECH_WITH_NORM=ON build; skipped (exit 77) otherwise.
add_executable(test_phonon_tn test_phonon_tn.cpp)
target_link_libraries(test_phonon_tn PRIVATE nemo_speech_tts)
add_test(NAME phonon_tn COMMAND test_phonon_tn)
set_tests_properties(phonon_tn PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# In-flight batching blocks on the GPU (same GGUF variable; skipped without a model or a GPU).
add_executable(test_phonon_batch test_phonon_batch.cpp)
target_link_libraries(test_phonon_batch PRIVATE nemo_speech_tts)
add_test(NAME phonon_batch COMMAND test_phonon_batch)
set_tests_properties(phonon_batch PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
