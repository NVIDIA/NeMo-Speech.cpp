# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(test_nmt test_nmt.cpp)
target_link_libraries(test_nmt PRIVATE nemo_speech_nmt)

add_executable(test_langpairs test_langpairs.cpp)
target_link_libraries(test_langpairs PRIVATE nemo_speech_nmt)

find_package(Threads REQUIRED)
add_executable(test_nmt_contract test_nmt_contract.cpp)
target_link_libraries(test_nmt_contract PRIVATE nemo_speech_nmt nemo_speech_nmt_c Threads::Threads)
add_test(NAME nmt_contract COMMAND test_nmt_contract)
