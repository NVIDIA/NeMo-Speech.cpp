// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Shared by the C ABI implementations (src/*/c_api.cpp) of include/nemo_speech/*.h.
#pragma once

#include <cstddef>

// A field of a size-prefixed C ABI struct is present iff the caller's `size` covers it
// (append-only ABI: a caller compiled against an older header sends a smaller size; missing
// tail fields keep their library defaults). This holds only for fields that start at or past
// the struct's sizeof in the release before they were added, never in its tail padding.
#define HAS_FIELD(ptr, type, member) \
    ((ptr) != nullptr && (ptr)->size >= offsetof(type, member) + sizeof(((type*)nullptr)->member))
