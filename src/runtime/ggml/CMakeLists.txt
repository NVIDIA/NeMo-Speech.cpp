# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Portions derived from parakeet.cpp:
# Copyright (c) 2025 Jason Ni
# Licensed under the MIT License. See THIRD_PARTY_NOTICES.md.
# runtime/ggml/ — the ggml runtime (Module/Session/TensorContainer/
# BackendManager/GGUFLoader + generic NN building blocks). Built as a STATIC
# position-independent lib; absorbed into each pipeline's shared library at
# link time. NOT installed — internal implementation detail.
# llama_mmap_unit.cpp compiles llama.cpp's llama-mmap.cpp (not the full `llama` target).
file(GLOB RUNTIME_GGML_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")

add_library(nemo_speech_runtime_ggml STATIC ${RUNTIME_GGML_SOURCES})

set_target_properties(nemo_speech_runtime_ggml PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

target_include_directories(nemo_speech_runtime_ggml PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_include_directories(nemo_speech_runtime_ggml PRIVATE
    ${CMAKE_SOURCE_DIR}/src/common
)

target_include_directories(nemo_speech_runtime_ggml PRIVATE
    ${NEMO_SPEECH_LLAMA_CPP_DIR}/src
    ${NEMO_SPEECH_LLAMA_CPP_DIR}/include
)

target_link_libraries(nemo_speech_runtime_ggml PUBLIC ${GGML_DEPENDENCIES})

# Consumers use the patched operations only when patches/ was applied; runtime.h
# derives NEMO_SPEECH_CUDA_FAST_PATHS from this and GGML_USE_CUDA.
if(NEMO_SPEECH_GGML_PATCHED)
    target_compile_definitions(nemo_speech_runtime_ggml PUBLIC NEMO_SPEECH_GGML_PATCHED=1)
endif()

# Propagate whether ggml-cpu was built with OpenMP so Session only serializes
# multi-threaded CPU graph compute onto a persistent worker thread when OpenMP
# per-caller thread pools exist.
if(GGML_OPENMP_ENABLED)
    target_compile_definitions(nemo_speech_runtime_ggml PRIVATE NEMO_SPEECH_GGML_OPENMP=1)
endif()

# ggml-cuda links CUDA::cuda_driver PRIVATE, so the stub libcuda.so on the
# link line doesn't propagate to downstream executables. Re-link it PUBLIC
# here so tests/ and riva_server inherit it and ld can resolve libggml-cuda's
# NEEDED libcuda.so.1 at link time. CUDAToolkit was found in the top-level
# CMakeLists.txt under the same GGML_CUDA gate.
if(GGML_CUDA)
    target_link_libraries(nemo_speech_runtime_ggml PUBLIC CUDA::cuda_driver)
endif()
