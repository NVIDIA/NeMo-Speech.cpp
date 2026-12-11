// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// The runtime's copy of llama.cpp's llama-mmap.cpp (llama_file and llama_mmap for GGUFLoader).
// llama-mmap.cpp calls format() and llama_log_internal(), which llama-impl.cpp defines. This
// copy calls the two local functions below, so a binary that also links a static llama.cpp has
// one definition of each.
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "llama-impl.h"
#include "llama-mmap.h"
#include "runtime.h"

namespace {

void
runtime_llama_log(ggml_log_level level, const char* fmt, ...) {
    char buf[1024];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    ggml_runtime::log_internal(level, __FILE__, __LINE__, "llama_mmap", "%s", buf);
}

auto& runtime_llama_format = ggml_runtime::format;

}  // namespace

// The headers above are included first, so the renames do not apply to them.
#define format runtime_llama_format
#define llama_log_internal runtime_llama_log
#include "llama-mmap.cpp"  // NOLINT(bugprone-suspicious-include)
// Unity builds compile other sources after this one in the same translation unit.
#undef format
#undef llama_log_internal
