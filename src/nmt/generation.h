// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>

namespace nemo_speech::nmt {

// Keep the complete prompt resident and stop generation at the first limit.
inline int
generation_limit(int prompt, int context, int requested) {
    if (prompt <= 0 || prompt >= context)
        throw std::invalid_argument(
            "nmt: prompt (" + std::to_string(prompt) + " tokens) leaves no generation room in " +
            std::to_string(context) + " positions; raise nmt.model.n_ctx");
    return std::min(context - prompt, requested);
}

}  // namespace nemo_speech::nmt
