# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_library(nemo_speech_tts_phonon_obj OBJECT
    flow_lm.cpp
    mimi.cpp
    model.cpp
    normalize.cpp
    rng.cpp
    runtime.cpp
    text.cpp
    tokenizer.cpp
)
set_target_properties(nemo_speech_tts_phonon_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(nemo_speech_tts_phonon_obj PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../..
)
target_link_libraries(nemo_speech_tts_phonon_obj PUBLIC ggml)
