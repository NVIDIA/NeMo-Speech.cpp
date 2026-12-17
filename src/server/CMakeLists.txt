# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(riva_server riva_server.cc)
target_link_libraries(riva_server PRIVATE
    nemo_speech_engine_registry
    nemo_speech_grpc_asr
)
if(NEMO_SPEECH_BUILD_TTS)
    target_link_libraries(riva_server PRIVATE nemo_speech_grpc_tts)
    target_compile_definitions(riva_server PRIVATE NEMO_SPEECH_BUILD_TTS=1)
endif()
if(TARGET nemo_speech_grpc_nmt)
    target_link_libraries(riva_server PRIVATE nemo_speech_grpc_nmt)
    target_compile_definitions(riva_server PRIVATE NEMO_SPEECH_GRPC_TRANSLATION=1)
endif()
if(NEMO_SPEECH_BUILD_NMT)
    target_compile_definitions(riva_server PRIVATE NEMO_SPEECH_BUILD_NMT=1)
endif()

# NMT defaults to the first GPU only when the build has a GPU backend.
if(GGML_CUDA OR GGML_METAL OR GGML_VULKAN)
    target_compile_definitions(riva_server PRIVATE NEMO_SPEECH_SERVER_GPU_BACKEND=1)
endif()

install(TARGETS riva_server
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
