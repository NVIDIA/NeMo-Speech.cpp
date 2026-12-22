# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# First-party CUDA custom ops and graph-fusion passes registered into ggml-cuda
# via its thin custom-op / fusion-pass hook API. Built as a STATIC PIC library
# absorbed into pipeline libraries at link time (NOT installed).

set(NEMO_SPEECH_CUDA_KERNEL_SOURCES
    custom_ops.cpp
)

# CPU functions of the custom ops that have one.
if(NEMO_SPEECH_GGML_PATCHED)
    list(APPEND NEMO_SPEECH_CUDA_KERNEL_SOURCES
        ${CMAKE_SOURCE_DIR}/kernels/cpu/fused_attention.cpp
    )
endif()

if(GGML_CUDA AND NEMO_SPEECH_GGML_PATCHED)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        enable_language(CUDA)
        list(APPEND NEMO_SPEECH_CUDA_KERNEL_SOURCES
            batch_invariant_matmul.cu
            conformer_conv.cu
            conv1d_fused.cu
            conv_transpose1d_stream.cu
            fastconformer_fusions.cu
            fused_attention.cu
            gemm_epilogue.cu
            nanocodec_ops.cu
            phonon_attention.cu
            registry.cu
            serving_ops.cu
            ssm_scan_packed.cu
            ssm_ssd_ragged.cu
            stft.cu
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

# Only this directory, never the repository root: on a case-insensitive file system
# (macOS, Windows) the root's VERSION file would be found as the C++ <version> header.
target_include_directories(nemo_speech_cuda_kernels PUBLIC
    ${CMAKE_SOURCE_DIR}/kernels/cuda
)

target_link_libraries(nemo_speech_cuda_kernels PUBLIC ggml)

if(NEMO_SPEECH_GGML_PATCHED)
    target_compile_definitions(nemo_speech_cuda_kernels PRIVATE NEMO_SPEECH_GGML_PATCHED=1)
    # ggml_cpu_register_custom_op
    if(TARGET ggml-cpu)
        target_link_libraries(nemo_speech_cuda_kernels PRIVATE ggml-cpu)
    endif()
endif()

if(GGML_CUDA AND NEMO_SPEECH_GGML_PATCHED AND CUDAToolkit_FOUND)
    target_compile_definitions(nemo_speech_cuda_kernels PRIVATE NEMO_SPEECH_CUDA_KERNELS_ENABLED=1)
    target_include_directories(nemo_speech_cuda_kernels PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    # cuBLAS: the tensor-core attention, the pointwise convolution and the GEMM epilogue multiply
    # with the backend's handle.
    target_link_libraries(nemo_speech_cuda_kernels PRIVATE CUDA::cudart CUDA::cuda_driver CUDA::cublas)
    set_target_properties(nemo_speech_cuda_kernels PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
    # The nvcc options that ggml-cuda compiles its kernels with (CUDA_FLAGS in
    # llama.cpp/ggml/src/ggml-cuda/CMakeLists.txt). These kernels were written
    # and tuned as part of ggml-cuda: without -use_fast_math nvcc generates
    # different code for them, and their results and speed change.
    set(NEMO_KERNELS_CUDA_FLAGS -use_fast_math -extended-lambda)
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "12.8" AND GGML_CUDA_COMPRESSION_MODE)
        list(APPEND NEMO_KERNELS_CUDA_FLAGS -compress-mode=${GGML_CUDA_COMPRESSION_MODE})
    endif()
    target_compile_options(nemo_speech_cuda_kernels PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:${NEMO_KERNELS_CUDA_FLAGS}>")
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
