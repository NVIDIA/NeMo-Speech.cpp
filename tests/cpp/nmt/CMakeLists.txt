# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(test_nmt test_nmt.cpp)
target_link_libraries(test_nmt PRIVATE nemo_speech_nmt)

add_executable(test_langpairs test_langpairs.cpp)
target_link_libraries(test_langpairs PRIVATE nemo_speech_nmt)

# Language pairs and advanced config (config_file/overrides) without a model;
# a translation when NEMO_SPEECH_TEST_NMT_MODEL is set.
add_executable(test_nmt_c_api test_nmt_c_api.cpp)
target_link_libraries(test_nmt_c_api PRIVATE nemo_speech_nmt_c)
target_compile_definitions(test_nmt_c_api PRIVATE NEMO_SPEECH_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
if(GGML_CUDA)
    target_link_libraries(test_nmt_c_api PRIVATE CUDA::cuda_driver)
endif()
add_test(NAME nmt_c_api COMMAND test_nmt_c_api)
set_tests_properties(nmt_c_api PROPERTIES TIMEOUT 600)
