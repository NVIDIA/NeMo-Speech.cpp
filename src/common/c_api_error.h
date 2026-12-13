// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdio>

namespace nemo_speech::common {

// Give each C API family its own thread_local instance. Reporting bad_alloc
// must work even if allocating a std::string would throw again.
class CApiError {
   public:
    void set(const char* text) noexcept { std::snprintf(message_, sizeof(message_), "%s", text); }

    const char* c_str() const noexcept { return message_; }

   private:
    char message_[2048]{};
};

}  // namespace nemo_speech::common
