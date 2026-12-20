# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_library(nemo_speech_tts_phonon_obj OBJECT
    flow_lm.cpp
    mimi.cpp
    model.cpp
    normalize.cpp
    rng.cpp
    batch_engine.cpp
    runtime.cpp
    text.cpp
    tokenizer.cpp
)
set_target_properties(nemo_speech_tts_phonon_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
# normalize.cpp holds UTF-8 string literals (the accent-folding table, French/German/Spanish
# words). MSVC reads sources in the system code page unless told otherwise, which garbles them.
target_compile_options(nemo_speech_tts_phonon_obj PRIVATE
    "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>")
target_include_directories(nemo_speech_tts_phonon_obj PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../..
)
target_link_libraries(nemo_speech_tts_phonon_obj PUBLIC ggml nemo_speech_batching)

# CUDA: fused flow-LM step kernels and the batched Mimi decoder (raw CUDA, cuBLAS GEMMs; no ggml
# patches needed).
if(GGML_CUDA)
    find_package(CUDAToolkit REQUIRED)
    enable_language(CUDA)
    target_sources(nemo_speech_tts_phonon_obj PRIVATE flow_step_cuda.cu mimi_cuda.cu)
    target_compile_definitions(nemo_speech_tts_phonon_obj PRIVATE PHONON_CUDA_STEP)
    target_link_libraries(nemo_speech_tts_phonon_obj PUBLIC CUDA::cudart CUDA::cublas)
    set_target_properties(nemo_speech_tts_phonon_obj PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON)
    if(TARGET ggml-cuda)
        get_target_property(_PHONON_CUDA_ARCHS ggml-cuda CUDA_ARCHITECTURES)
        if(_PHONON_CUDA_ARCHS)
            set_target_properties(nemo_speech_tts_phonon_obj PROPERTIES CUDA_ARCHITECTURES "${_PHONON_CUDA_ARCHS}")
        endif()
    endif()
    if(NEMO_SPEECH_GGML_PATCHED)
        target_compile_definitions(nemo_speech_tts_phonon_obj PRIVATE NEMO_SPEECH_GGML_PATCHED=1)
    endif()
endif()
