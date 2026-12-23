# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_library(tests_cpp_wer STATIC
    utils/wer.cpp
)
target_include_directories(tests_cpp_wer PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

add_executable(test_shared_utilities
    ${CMAKE_SOURCE_DIR}/tests/cpp/common/test_shared_utilities.cpp
    ${CMAKE_SOURCE_DIR}/app/cli_util.cpp)
target_include_directories(test_shared_utilities PRIVATE ${CMAKE_SOURCE_DIR}/app)
target_link_libraries(test_shared_utilities PRIVATE
    nemo_speech_common nemo_speech_engine_registry ggml)
add_test(NAME shared_utilities COMMAND test_shared_utilities)

add_executable(test_subtitles
    ${CMAKE_SOURCE_DIR}/tests/cpp/common/test_subtitles.cpp)
target_link_libraries(test_subtitles PRIVATE nemo_speech_common)
add_test(NAME subtitles COMMAND test_subtitles)

add_executable(test_audio_ingest
    ${CMAKE_SOURCE_DIR}/tests/cpp/common/test_audio_ingest.cpp)
target_link_libraries(test_audio_ingest PRIVATE nemo_speech_common)
add_test(NAME audio_ingest COMMAND test_audio_ingest)

if(GGML_CUDA AND NEMO_SPEECH_GGML_PATCHED)
    add_executable(test_cuda_gemm_epilogue common/test_cuda_gemm_epilogue.cpp)
    target_link_libraries(test_cuda_gemm_epilogue PRIVATE ggml nemo_speech_cuda_kernels CUDA::cuda_driver)
    add_test(NAME cuda_gemm_epilogue COMMAND test_cuda_gemm_epilogue)
    set_tests_properties(cuda_gemm_epilogue PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 120
        ENVIRONMENT "GGML_CUDA_DISABLE_FUSION=0"
        ENVIRONMENT_MODIFICATION "GGML_CUDA_CUBLAS_COMPUTE_TYPE=unset:")
endif()

if(TARGET nemo_speech_http_server)
    add_executable(test_http_server_config
        ${CMAKE_SOURCE_DIR}/tests/cpp/common/test_http_server_config.cpp)
    target_link_libraries(test_http_server_config PRIVATE nemo_speech_http_server)
    add_test(NAME http_server_config COMMAND test_http_server_config)
    if(NEMO_SPEECH_BUILD_ASR)
        add_executable(test_chat_api ${CMAKE_SOURCE_DIR}/tests/cpp/common/test_chat_api.cpp)
        target_link_libraries(test_chat_api PRIVATE nemo_speech_http_server)
        add_test(NAME chat_api COMMAND test_chat_api)
    endif()

    add_executable(test_http_errors ${CMAKE_SOURCE_DIR}/tests/cpp/common/test_http_errors.cpp)
    target_link_libraries(test_http_errors PRIVATE nemo_speech_http_server)
    add_test(NAME http_errors COMMAND test_http_errors)

    if(NOT WIN32)  # the raw test client uses POSIX sockets
        find_package(Threads REQUIRED)
        add_executable(test_websocket_frames
            ${CMAKE_SOURCE_DIR}/tests/cpp/common/test_websocket_frames.cpp)
        target_link_libraries(test_websocket_frames PRIVATE httplib::httplib Threads::Threads)
        add_test(NAME websocket_frames COMMAND test_websocket_frames)
    endif()
endif()

# #72: an RFC 6455 frame header is not aligned to the transport, and Stream::read may return a short
# count. A frame split inside its header, mask key or extended length must still be parsed, so this
# drives a real ws::Server from a raw TCP client that splits at each offset. It needs no model, no
# GPU and no nemo_speech library: only the vendored library under test.
if(TARGET httplib::httplib)
    add_executable(test_httplib_ws_frame_split
        ${CMAKE_SOURCE_DIR}/tests/cpp/common/test_httplib_ws_frame_split.cpp)
    target_link_libraries(test_httplib_ws_frame_split PRIVATE httplib::httplib)
    add_test(NAME httplib_ws_frame_split COMMAND test_httplib_ws_frame_split)
    set_tests_properties(httplib_ws_frame_split PROPERTIES TIMEOUT 120)
endif()

# Riva Recognize over a fake complete-audio backend (status mapping, SALM transcript policy).
if(TARGET nemo_speech_grpc_asr)
    add_executable(test_grpc_asr_offline
        ${CMAKE_SOURCE_DIR}/tests/cpp/common/test_grpc_asr_offline.cpp)
    target_link_libraries(test_grpc_asr_offline PRIVATE nemo_speech_grpc_asr)
    add_test(NAME grpc_asr_offline COMMAND test_grpc_asr_offline)
endif()

# Riva speech-to-text translation by a fake speech-LLM backend, without an NMT model.
if(TARGET nemo_speech_grpc_nmt)
    add_executable(test_grpc_nmt_speech_llm
        ${CMAKE_SOURCE_DIR}/tests/cpp/common/test_grpc_nmt_speech_llm.cpp)
    target_link_libraries(test_grpc_nmt_speech_llm PRIVATE nemo_speech_grpc_nmt)
    add_test(NAME grpc_nmt_speech_llm COMMAND test_grpc_nmt_speech_llm)
endif()

# Speech translation over a fake complete-audio backend; an NMT GGUF argument adds an
# end-to-end check.
if(TARGET nemo_speech_speech)
    add_executable(test_offline_speech_translation
        ${CMAKE_SOURCE_DIR}/tests/cpp/speech/test_offline_speech_translation.cpp)
    target_link_libraries(test_offline_speech_translation PRIVATE nemo_speech_speech)
    add_test(NAME offline_speech_translation COMMAND test_offline_speech_translation)
endif()

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND AND
   (NEMO_SPEECH_BUILD_ASR OR NEMO_SPEECH_BUILD_DIAR OR
    NEMO_SPEECH_BUILD_NMT OR NEMO_SPEECH_BUILD_TTS))
    add_test(
        NAME installed_sdk_consumer
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/install/sdk_consumer_test.py
                ${CMAKE_BINARY_DIR} ${CMAKE_SOURCE_DIR} ${CMAKE_COMMAND})
    set_tests_properties(installed_sdk_consumer PROPERTIES TIMEOUT 180)
endif()

if(TARGET nemo_speech_cli)
    if(Python3_Interpreter_FOUND)
        set(cli_contract_args
            ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/cli/cli_contract_test.py
            $<TARGET_FILE:nemo_speech_cli>)
        if(NEMO_SPEECH_BUILD_ASR AND NEMO_SPEECH_BUILD_MIC_CAPTURE)
            list(APPEND cli_contract_args --expect-live)
        endif()
        add_test(
            NAME cli_contract
            COMMAND ${cli_contract_args})
        find_program(NEMO_SPEECH_CURL_EXECUTABLE NAMES curl curl.exe)
        if(NEMO_SPEECH_CURL_EXECUTABLE)
            add_test(
                NAME cli_model_store
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/cli/model_store_test.py
                        $<TARGET_FILE:nemo_speech_cli>)
        else()
            message(WARNING "curl not found; skipping cli_model_store")
        endif()
        if(UNIX AND NOT APPLE)
            add_test(
                NAME cli_install_linux
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/install/install_sh_test.py)
        endif()
        if(WIN32)
            find_program(NEMO_SPEECH_POWERSHELL_EXECUTABLE NAMES pwsh powershell REQUIRED)
            add_test(
                NAME cli_install_windows
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/install/install_ps1_test.py
                        ${NEMO_SPEECH_POWERSHELL_EXECUTABLE}
                        $<TARGET_FILE:nemo_speech_cli>)
            set_tests_properties(cli_install_windows PROPERTIES TIMEOUT 900 SKIP_RETURN_CODE 77)
        endif()
        # Speech-LLM with real weights: concurrent requests keep their own transcripts.
        # Registered when the environment names a decoder GGUF (or model index alias)
        # and a directory of WAV clips with different content at configure time.
        if(NEMO_SPEECH_BUILD_SPEECHLM AND
           DEFINED ENV{NEMO_SPEECH_TEST_SALM_MODEL} AND
           DEFINED ENV{NEMO_SPEECH_TEST_SALM_AUDIO_DIR})
            set(salm_concurrency_args
                --cli $<TARGET_FILE:nemo_speech_cli>
                --model $ENV{NEMO_SPEECH_TEST_SALM_MODEL}
                --audio-dir $ENV{NEMO_SPEECH_TEST_SALM_AUDIO_DIR})
            if(DEFINED ENV{NEMO_SPEECH_TEST_SALM_ENCODER} AND
               NOT "$ENV{NEMO_SPEECH_TEST_SALM_ENCODER}" STREQUAL "")
                list(APPEND salm_concurrency_args
                    --encoder $ENV{NEMO_SPEECH_TEST_SALM_ENCODER})
            endif()
            # Other builds have only the llama.cpp path, and the check fails a run that falls back.
            if(NOT (GGML_CUDA AND NEMO_SPEECH_GGML_PATCHED))
                list(APPEND salm_concurrency_args --variants upstream)
            endif()
            add_test(
                NAME salm_concurrency
                COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_SOURCE_DIR}/tests/ci/salm_concurrency_check.py
                        ${salm_concurrency_args})
            set_tests_properties(salm_concurrency PROPERTIES TIMEOUT 1800)
        endif()
        if(NEMO_SPEECH_BUILD_HTTP AND NEMO_SPEECH_BUILD_ASR AND
           DEFINED ENV{NEMO_SPEECH_TEST_ASR_MODEL} AND
           DEFINED ENV{NEMO_SPEECH_TEST_AUDIO})
            set(http_conformance_args
                --binary $<TARGET_FILE:nemo_speech_cli>
                --asr-model $ENV{NEMO_SPEECH_TEST_ASR_MODEL}
                --audio $ENV{NEMO_SPEECH_TEST_AUDIO})
            set(nemo_speech_http_tts_conformance OFF)
            if(NEMO_SPEECH_BUILD_TTS AND DEFINED ENV{NEMO_SPEECH_TEST_TTS_MODEL} AND
               DEFINED ENV{NEMO_SPEECH_TEST_CODEC_MODEL} AND
               DEFINED ENV{NEMO_SPEECH_TEST_TOKENIZER_DIR} AND
               NOT "$ENV{NEMO_SPEECH_TEST_TTS_MODEL}" STREQUAL "" AND
               NOT "$ENV{NEMO_SPEECH_TEST_CODEC_MODEL}" STREQUAL "" AND
               NOT "$ENV{NEMO_SPEECH_TEST_TOKENIZER_DIR}" STREQUAL "")
                set(nemo_speech_http_tts_conformance ON)
                list(APPEND http_conformance_args
                    --tts-model $ENV{NEMO_SPEECH_TEST_TTS_MODEL}
                    --codec-model $ENV{NEMO_SPEECH_TEST_CODEC_MODEL}
                    --tokenizer-dir $ENV{NEMO_SPEECH_TEST_TOKENIZER_DIR})
            endif()
            find_program(NEMO_SPEECH_NODE_EXECUTABLE NAMES node nodejs)
            if(NEMO_SPEECH_NODE_EXECUTABLE AND
               DEFINED ENV{NEMO_SPEECH_TEST_OPENAI_JS_PACKAGE})
                list(APPEND http_conformance_args
                    --node ${NEMO_SPEECH_NODE_EXECUTABLE}
                    --openai-js-package $ENV{NEMO_SPEECH_TEST_OPENAI_JS_PACKAGE}
                    --openai-js-example
                    ${CMAKE_SOURCE_DIR}/tests/integration/clients/openai_client.mjs)
            endif()
            add_test(
                NAME http_openai_conformance
                COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_SOURCE_DIR}/tests/integration/http_conformance_test.py
                        ${http_conformance_args})
            set_tests_properties(http_openai_conformance PROPERTIES TIMEOUT 600)
            # Realtime sessions share one worker pool with request/response traffic; a long-lived
            # WebSocket must not be able to starve plain HTTP (issue #49). Standard library only.
            add_test(
                NAME realtime_pool
                COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/cli/realtime_pool_test.py
                        --binary $<TARGET_FILE:nemo_speech_cli>
                        --asr-model $ENV{NEMO_SPEECH_TEST_ASR_MODEL}
                        --audio $ENV{NEMO_SPEECH_TEST_AUDIO})
            set_tests_properties(realtime_pool PROPERTIES TIMEOUT 900)
            if(nemo_speech_http_tts_conformance)
                add_test(
                    NAME http_tts_preemption
                    COMMAND ${Python3_EXECUTABLE}
                            ${CMAKE_SOURCE_DIR}/tests/integration/http_conformance_test.py
                            ${http_conformance_args} --tts-preempt)
                set_tests_properties(http_tts_preemption PROPERTIES TIMEOUT 600)
            endif()
        endif()
        # #72: a frame header split by the transport used to end the session silently. Gated on the
        # ASR model only, unlike the conformance tests above, because this sweep sends text events
        # rather than audio and needs no audio fixture. It boots a real serve, so it is skipped when
        # no model is configured. 648 sessions, hence a generous timeout.
        if(NEMO_SPEECH_BUILD_HTTP AND NEMO_SPEECH_BUILD_ASR AND
           DEFINED ENV{NEMO_SPEECH_TEST_ASR_MODEL})
            add_test(
                NAME realtime_ws_alignment
                COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_SOURCE_DIR}/tests/cli/realtime_ws_alignment_test.py
                        --binary $<TARGET_FILE:nemo_speech_cli>
                        --asr-model $ENV{NEMO_SPEECH_TEST_ASR_MODEL})
            set_tests_properties(realtime_ws_alignment PROPERTIES TIMEOUT 1200)
        endif()
    endif()
endif()

add_subdirectory(batching)
if(NEMO_SPEECH_BUILD_ASR OR NEMO_SPEECH_BUILD_DIAR)
    add_subdirectory(asr)
endif()
if(NEMO_SPEECH_BUILD_TTS)
    add_subdirectory(tts)
endif()
if(NEMO_SPEECH_BUILD_NMT)
    add_subdirectory(nmt)
endif()
if(NEMO_SPEECH_BUILD_SPEECHLM)
    add_subdirectory(speechlm)
endif()

if(TARGET nemo_speech_cublas_shim)
    add_executable(test_cublas_shim_numerics test_cublas_shim_numerics.cu)
    target_link_libraries(test_cublas_shim_numerics PRIVATE nemo_speech_cublas_shim CUDA::cudart)
    set_target_properties(test_cublas_shim_numerics PROPERTIES
        CUDA_ARCHITECTURES "${NEMO_SPEECH_CUBLAS_SHIM_ARCHITECTURES}")
endif()
