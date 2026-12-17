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
    nemo_speech_common nemo_speech_model_store nemo_speech_device_names
    nemo_speech_engine_registry ggml)
add_test(NAME shared_utilities COMMAND test_shared_utilities)

add_executable(test_parameter_parser
    ${CMAKE_SOURCE_DIR}/tests/cpp/common/test_parameter_parser.cpp)
target_link_libraries(test_parameter_parser PRIVATE nemo_speech_common)
add_test(NAME parameter_parser COMMAND test_parameter_parser)

# C ABI runtime queries (nemo_speech/runtime.h). Links the first available C ABI
# library and loads every C ABI library at runtime to check each exports them and
# reports the same build and devices.
set(_runtime_c_libs)
foreach(_lib nemo_speech_asr_c nemo_speech_tts nemo_speech_nmt_c)
    if(TARGET ${_lib})
        list(APPEND _runtime_c_libs ${_lib})
    endif()
endforeach()
if(_runtime_c_libs)
    list(GET _runtime_c_libs 0 _runtime_c_link)
    add_executable(test_runtime_c_api
        ${CMAKE_SOURCE_DIR}/tests/cpp/common/test_runtime_c_api.cpp)
    target_link_libraries(test_runtime_c_api PRIVATE ${_runtime_c_link} nemo_speech_common
        ${CMAKE_DL_LIBS})
    target_include_directories(test_runtime_c_api PRIVATE ${CMAKE_SOURCE_DIR}/include)
    if(GGML_CUDA)
        # CUDA runtime: the test checks that enumeration keeps the thread's CUDA device.
        target_link_libraries(test_runtime_c_api PRIVATE CUDA::cuda_driver CUDA::cudart)
        target_compile_definitions(test_runtime_c_api PRIVATE NEMO_SPEECH_TEST_CUDA=1)
    endif()
    set(_runtime_c_files)
    foreach(_lib IN LISTS _runtime_c_libs)
        list(APPEND _runtime_c_files $<TARGET_FILE:${_lib}>)
    endforeach()
    # The test runs in a directory holding a library named like a ggml backend whose
    # constructor fails the test: the C ABI must not load backends from the working directory.
    set(_runtime_c_cwd)
    if(UNIX)
        add_library(planted_ggml_backend MODULE
            ${CMAKE_SOURCE_DIR}/tests/cpp/common/planted_ggml_backend.c)
        set_target_properties(planted_ggml_backend PROPERTIES
            OUTPUT_NAME ggml-cpu-planted PREFIX lib SUFFIX .so
            LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_BINARY_DIR}/planted_backend>")
        add_dependencies(test_runtime_c_api planted_ggml_backend)
        set(_runtime_c_cwd WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/planted_backend)
    endif()
    add_test(NAME runtime_c_api COMMAND test_runtime_c_api ${_runtime_c_files} ${_runtime_c_cwd})
    if(GGML_CUDA)
        # With GGML_CUDA_P2P, ggml's CUDA initialization makes every GPU current in turn; the
        # first enumeration must still keep the caller's device (shows with two or more GPUs).
        add_test(NAME runtime_c_api_cuda_p2p COMMAND test_runtime_c_api ${_runtime_c_cwd})
        set_tests_properties(runtime_c_api_cuda_p2p PROPERTIES ENVIRONMENT GGML_CUDA_P2P=1)
    endif()
    if(GGML_CUDA AND UNIX AND NOT APPLE AND NOT GGML_STATIC)
        # A GPU that cannot be made current is listed with no memory instead of aborting. The
        # shim replaces cudaSetDevice and cudaGetDevice of the shared CUDA runtime (GGML_STATIC
        # links a static one, which cannot be replaced).
        add_library(cuda_busy_shim MODULE ${CMAKE_SOURCE_DIR}/tests/cpp/common/cuda_busy_shim.c)
        target_link_libraries(cuda_busy_shim PRIVATE ${CMAKE_DL_LIBS})
        add_dependencies(test_runtime_c_api cuda_busy_shim)
        add_test(NAME runtime_c_api_cuda_busy COMMAND test_runtime_c_api --cuda-devices-busy)
        set_tests_properties(runtime_c_api_cuda_busy PROPERTIES
            ENVIRONMENT "LD_PRELOAD=$<TARGET_FILE:cuda_busy_shim>")
    endif()
endif()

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
    target_link_libraries(test_cuda_gemm_epilogue PRIVATE ggml CUDA::cuda_driver)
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
            if(nemo_speech_http_tts_conformance)
                add_test(
                    NAME http_tts_preemption
                    COMMAND ${Python3_EXECUTABLE}
                            ${CMAKE_SOURCE_DIR}/tests/integration/http_conformance_test.py
                            ${http_conformance_args} --tts-preempt)
                set_tests_properties(http_tts_preemption PROPERTIES TIMEOUT 600)
            endif()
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

# VoiceChat C ABI (include/nemo_speech/s2s.h), compiled as C. A model directory argument adds a
# conversation on GPU 0.
if(TARGET nemo_speech_s2s_c)
    add_executable(s2s_c_smoke ${CMAKE_SOURCE_DIR}/tests/c/s2s_c_smoke.c)
    target_link_libraries(s2s_c_smoke PRIVATE nemo_speech_s2s_c)
    target_compile_definitions(s2s_c_smoke PRIVATE NEMO_SPEECH_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    if(GGML_CUDA)
        target_link_libraries(s2s_c_smoke PRIVATE CUDA::cuda_driver)
    endif()
    add_test(NAME s2s_c_smoke COMMAND s2s_c_smoke)
endif()

# VoiceChat configuration: step geometry and device checks; NEMO_SPEECH_TEST_VOICECHAT_DIR (if
# set) adds the tuning keys against the model's values.
if(TARGET nemo_speech_s2s)
    add_executable(test_s2s_config ${CMAKE_SOURCE_DIR}/tests/cpp/s2s/test_s2s_config.cpp)
    target_link_libraries(test_s2s_config PRIVATE nemo_speech_s2s)
    add_test(NAME s2s_config COMMAND test_s2s_config $ENV{NEMO_SPEECH_TEST_VOICECHAT_DIR})
endif()
