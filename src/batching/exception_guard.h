// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdio>
#include <exception>
#include <type_traits>

namespace nemo_speech::batching::detail {

template <
    class Call, class Result = std::invoke_result_t<Call&>,
    class Value = std::conditional_t<std::is_void_v<Result>, bool, Result>>
Value
guarded_call(const char* component, const char* operation, Call&& call, Value failure = {}) {
    try {
        if constexpr (std::is_void_v<Result>) {
            call();
            return true;
        } else {
            return call();
        }
    }
    catch (const std::exception& e) {
        std::fprintf(stderr, "%s: %s failed: %s\n", component, operation, e.what());
    }
    catch (...) {
        std::fprintf(stderr, "%s: %s failed: unknown exception\n", component, operation);
    }
    return failure;
}

}  // namespace nemo_speech::batching::detail
