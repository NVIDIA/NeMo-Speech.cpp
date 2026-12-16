# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The shared batching library without a model: slot pool and buckets, the in-flight scheduler and
# the static runner, each against fakes.
find_package(Threads REQUIRED)

add_executable(test_batching_slot_pool test_slot_pool.cpp)
target_link_libraries(test_batching_slot_pool PRIVATE nemo_speech_batching)
add_test(NAME batching_slot_pool COMMAND test_batching_slot_pool)

add_executable(test_batching_scheduler test_scheduler.cpp)
target_link_libraries(test_batching_scheduler PRIVATE nemo_speech_batching Threads::Threads)
add_test(NAME batching_scheduler COMMAND test_batching_scheduler)
set_tests_properties(batching_scheduler PROPERTIES TIMEOUT 120)

add_executable(test_batching_static_runner test_static_runner.cpp)
target_link_libraries(test_batching_static_runner PRIVATE nemo_speech_batching)
add_test(NAME batching_static_runner COMMAND test_batching_static_runner)

add_executable(test_batching_workers test_workers.cpp)
target_link_libraries(test_batching_workers PRIVATE nemo_speech_batching Threads::Threads)
add_test(NAME batching_workers COMMAND test_batching_workers)
set_tests_properties(batching_workers PROPERTIES TIMEOUT 60)

add_executable(test_batching_stream_stage test_stream_stage.cpp $<TARGET_OBJECTS:nemo_speech_batching_stream>)
target_link_libraries(test_batching_stream_stage PRIVATE nemo_speech_batching Threads::Threads)
add_test(NAME batching_stream_stage COMMAND test_batching_stream_stage)
set_tests_properties(batching_stream_stage PROPERTIES TIMEOUT 60)

# Former MagpieTTS names of the first two (the code moved from src/tts/magpietts/batch).
add_test(NAME magpietts_slot_pool COMMAND test_batching_slot_pool)
add_test(NAME magpietts_batch_scheduler COMMAND test_batching_scheduler)
set_tests_properties(magpietts_batch_scheduler PROPERTIES TIMEOUT 120)
