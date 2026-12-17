# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

file(GLOB_RECURSE S2S_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
)
# c_api.cpp is the C ABI boundary, built into nemo_speech_s2s_c below.
list(REMOVE_ITEM S2S_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/c_api.cpp")

add_library(nemo_speech_s2s SHARED ${S2S_SOURCES})
if(WIN32)
    set_target_properties(nemo_speech_s2s PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

target_include_directories(nemo_speech_s2s
    PUBLIC
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${NEMO_SPEECH_LLAMA_CPP_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/codec
        ${CMAKE_CURRENT_SOURCE_DIR}/eartts
        ${CMAKE_CURRENT_SOURCE_DIR}/llm
        ${CMAKE_CURRENT_SOURCE_DIR}/perception
        ${NEMO_SPEECH_LLAMA_CPP_DIR}/vendor
)

# The perception/RNN-T side reuses the ASR model implementation and its
# dynamic batching infrastructure. llama.cpp supplies the Nemotron-H and
# Gemma-3 recurrent backbones while sharing this project's patched ggml target.
#
# nemo_speech_runtime_ggml must come before llama on the link line. The runtime
# archive compiles llama.cpp's llama-mmap.cpp with hidden visibility. If libllama
# comes first, the runtime's llama_file references bind to libllama and stay
# undefined in this library; an executable that also absorbs the runtime then gets
# "hidden symbol llama_file::read_raw ... is referenced by DSO" from ld.
target_link_libraries(nemo_speech_s2s
    PUBLIC
        nemo_speech_asr
    PRIVATE
        nemo_speech_runtime_ggml
        llama
)

if(GGML_CUDA)
    target_link_libraries(nemo_speech_s2s PUBLIC CUDA::cuda_driver)
endif()

install(TARGETS nemo_speech_s2s
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

# ---------------------------------------------------------------------------
# Stable C ABI shared library (nemo_speech_s2s_*, include/nemo_speech/s2s.h). Hidden
# visibility + a version script so only the C symbols are exported.
# ---------------------------------------------------------------------------
add_library(nemo_speech_s2s_c SHARED c_api.cpp)
target_link_libraries(nemo_speech_s2s_c PRIVATE nemo_speech_s2s nemo_speech_runtime_c_api)
target_include_directories(nemo_speech_s2s_c PUBLIC
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_definitions(nemo_speech_s2s_c PRIVATE NEMO_SPEECH_S2S_BUILD)
set_target_properties(nemo_speech_s2s_c PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    SOVERSION 1)
if(UNIX AND NOT APPLE)
    target_link_options(nemo_speech_s2s_c PRIVATE
        "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/c_api.map")
endif()
if(GGML_CUDA)
    target_link_libraries(nemo_speech_s2s_c PRIVATE CUDA::cuda_driver)
endif()
install(TARGETS nemo_speech_s2s_c
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
