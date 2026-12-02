# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# First-party CUDA custom ops and graph-fusion passes registered into ggml-cuda
# via its thin custom-op / fusion-pass hook API. Built as a STATIC PIC library
# absorbed into pipeline libraries at link time (NOT installed).

set(NEMO_SPEECH_CUDA_KERNEL_SOURCES
    custom_ops.cpp
)

if(GGML_CUDA AND NEMO_SPEECH_GGML_PATCHED)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        enable_language(CUDA)
        list(APPEND NEMO_SPEECH_CUDA_KERNEL_SOURCES
            conv1d_fused.cu
            fastconformer_fusions.cu
            fused_attention.cu
            nanocodec_ops.cu
            registry.cu
            voicechat_fusions.cu
        )
    endif()
endif()

add_library(nemo_speech_cuda_kernels STATIC ${NEMO_SPEECH_CUDA_KERNEL_SOURCES})

set_target_properties(nemo_speech_cuda_kernels PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

target_include_directories(nemo_speech_cuda_kernels PUBLIC
    ${CMAKE_SOURCE_DIR}/kernels/cuda
    ${CMAKE_SOURCE_DIR}
)

target_link_libraries(nemo_speech_cuda_kernels PUBLIC ggml)

if(NEMO_SPEECH_GGML_PATCHED)
    target_compile_definitions(nemo_speech_cuda_kernels PRIVATE NEMO_SPEECH_GGML_PATCHED=1)
endif()

if(GGML_CUDA AND NEMO_SPEECH_GGML_PATCHED AND CUDAToolkit_FOUND)
    target_compile_definitions(nemo_speech_cuda_kernels PRIVATE NEMO_SPEECH_CUDA_KERNELS_ENABLED=1)
    target_include_directories(nemo_speech_cuda_kernels PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(nemo_speech_cuda_kernels PRIVATE CUDA::cudart CUDA::cuda_driver)
    set_target_properties(nemo_speech_cuda_kernels PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
    if(TARGET ggml-cuda)
        get_target_property(NEMO_KERNELS_CUDA_ARCHS ggml-cuda CUDA_ARCHITECTURES)
    endif()
    if(NOT NEMO_KERNELS_CUDA_ARCHS AND DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
        set(NEMO_KERNELS_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
    endif()
    if(NEMO_KERNELS_CUDA_ARCHS)
        set_target_properties(nemo_speech_cuda_kernels PROPERTIES
            CUDA_ARCHITECTURES "${NEMO_KERNELS_CUDA_ARCHS}")
    endif()
endif()
