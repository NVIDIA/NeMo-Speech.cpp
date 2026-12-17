# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The model index and cache (model_store.h), shared by the nemo-speech CLI and the Python
# extension. STATIC + PIC so it links into either; not installed.
add_library(nemo_speech_model_store STATIC model_store.cpp)
target_include_directories(nemo_speech_model_store PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(nemo_speech_model_store PRIVATE nemo_speech_common)
set_target_properties(nemo_speech_model_store PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
