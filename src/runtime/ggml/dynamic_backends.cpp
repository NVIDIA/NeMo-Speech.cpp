// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// ggml_runtime::load_dynamic_backends (runtime.h). A translation unit of its own, so the C ABI
// libraries that link only this helper from the runtime archive pull nothing else.
#include "runtime.h"

#if defined(GGML_BACKEND_DL)
#include <filesystem>
#include <string>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#endif

namespace ggml_runtime {

#if defined(GGML_BACKEND_DL)
namespace {

// Directory of the shared library (or executable) this code is linked into, as UTF-8; empty
// when it cannot be determined.
std::string
own_directory() {
    static const char anchor = 0;  // any address inside this module
#if defined(_WIN32)
    HMODULE module = nullptr;
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&anchor), &module))
        return {};
    std::wstring path(MAX_PATH, L'\0');
    for (;;) {
        const DWORD n = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
        if (n == 0)
            return {};
        if (n < path.size()) {
            path.resize(n);
            break;
        }
        path.resize(path.size() * 2);  // truncated
    }
    return std::filesystem::path(path).parent_path().u8string();
#else
    Dl_info info{};
    if (dladdr(&anchor, &info) == 0 || !info.dli_fname)
        return {};
    return std::filesystem::path(info.dli_fname).parent_path().u8string();
#endif
}

}  // namespace
#endif

void
load_dynamic_backends() {
#if defined(GGML_BACKEND_DL)
    static std::once_flag once;  // registration is process-global
    std::call_once(once, [] {
#if defined(GGML_BACKEND_DIR)
        ggml_backend_load_all_from_path(GGML_BACKEND_DIR);
#else
        const std::string dir = own_directory();
        if (!dir.empty())
            ggml_backend_load_all_from_path(dir.c_str());
#endif
    });
#endif
}

}  // namespace ggml_runtime
