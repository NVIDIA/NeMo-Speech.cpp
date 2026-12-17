# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_library(nemo_speech_tts_nanocodec_obj OBJECT
    model.cpp
)
set_target_properties(nemo_speech_tts_nanocodec_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(nemo_speech_tts_nanocodec_obj PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../common
)
# The runtime archive provides ggml_runtime::load_dynamic_backends (and brings ggml).
target_link_libraries(nemo_speech_tts_nanocodec_obj PUBLIC nemo_speech_runtime_ggml nemo_speech_cuda_kernels)

set(NANOCODEC_TARGETS
    nemo_speech_tts_nanocodec_obj
)

# The fused causal-conv op (ggml_conv1d_fused*) exists only in the patched ggml
# series; stock ggml builds (CPU/Vulkan presets, stock CUDA) keep the im2col path.
if(NEMO_SPEECH_GGML_PATCHED)
    foreach(target ${NANOCODEC_TARGETS})
        target_compile_definitions(${target} PRIVATE NEMO_SPEECH_GGML_PATCHED=1)
    endforeach()
endif()

if(GGML_CUDA)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND AND CUDAToolkit_INCLUDE_DIRS)
        foreach(target ${NANOCODEC_TARGETS})
            target_include_directories(${target} PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
        endforeach()
    endif()
    if(CUDAToolkit_FOUND)
        target_link_libraries(nemo_speech_tts_nanocodec_obj PUBLIC CUDA::cuda_driver)
    endif()
endif()
