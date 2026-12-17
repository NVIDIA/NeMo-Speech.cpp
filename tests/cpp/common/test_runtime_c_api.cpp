// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// C ABI runtime queries (nemo_speech/runtime.h): device enumeration and build
// info, with no model. Links one C ABI library directly; every further argument
// is another C ABI library that is loaded at runtime and must export the same
// functions and report the same build and devices.
//
//   test_runtime_c_api [path/to/libnemo_speech_X.so ...]
//   test_runtime_c_api --cuda-devices-busy   (with LD_PRELOAD=libcuda_busy_shim.so)
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

#include "json.h"
#include "nemo_speech/runtime.h"

#if !defined(_WIN32)
#include <dlfcn.h>
#endif
#if defined(NEMO_SPEECH_TEST_CUDA)
#include <cuda_runtime_api.h>
#endif

namespace {

void
require(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

void
check_devices() {
    const size_t count = nemo_speech_device_count();
    require(count >= 1, "at least one device (the CPU)");

    bool cpu_found = false;
    int32_t next_gpu_index = 0;
    for (size_t i = 0; i < count; ++i) {
        nemo_speech_device_info info;
        std::memset(&info, 0, sizeof(info));
        info.size = sizeof(info);
        require(nemo_speech_device_get_info(i, &info), "get_info succeeds for an in-range index");
        require(info.size == sizeof(info), "get_info keeps the caller's size");
        require(info.name && info.name[0], "device has a name");
        require(info.description != nullptr, "device description is not NULL");
        require(
            info.memory_free <= info.memory_total || info.memory_total == 0,
            "free memory does not exceed total");
        std::printf(
            "device %zu: %-10s type=%d gpu_index=%d free=%llu total=%llu  %s\n", i, info.name,
            static_cast<int>(info.type), info.gpu_index,
            static_cast<unsigned long long>(info.memory_free),
            static_cast<unsigned long long>(info.memory_total), info.description);
        if (info.type == NEMO_SPEECH_DEVICE_GPU || info.type == NEMO_SPEECH_DEVICE_IGPU) {
            // gpu_index is the config value that selects this device: GPU and
            // IGPU devices numbered in enumeration order.
            require(info.gpu_index == next_gpu_index, "GPU devices are numbered in order");
            ++next_gpu_index;
        } else {
            require(info.gpu_index == -1, "non-GPU devices report gpu_index -1");
        }
        cpu_found = cpu_found || info.type == NEMO_SPEECH_DEVICE_CPU;
    }
    require(cpu_found, "a CPU device is present");

    nemo_speech_device_info info;
    std::memset(&info, 0, sizeof(info));
    info.size = sizeof(info);
    require(!nemo_speech_device_get_info(count, &info), "out-of-range index fails");
    require(!nemo_speech_device_get_info(0, nullptr), "NULL out fails");
    info.size = 0;
    require(!nemo_speech_device_get_info(0, &info), "size 0 fails");

    // An older caller's smaller struct: only the covered prefix is written.
    struct {
        nemo_speech_device_info prefix;
        uint64_t guard;
    } small;
    std::memset(&small, 0xAB, sizeof(small));
    small.prefix.size = offsetof(nemo_speech_device_info, type);
    require(nemo_speech_device_get_info(0, &small.prefix), "get_info with a short struct");
    require(small.prefix.size == offsetof(nemo_speech_device_info, type), "short size kept");
    require(small.prefix.name && small.prefix.name[0], "short struct gets the name");
    unsigned char tail[sizeof(small.prefix) - offsetof(nemo_speech_device_info, type)];
    std::memcpy(
        tail,
        reinterpret_cast<unsigned char*>(&small.prefix) + offsetof(nemo_speech_device_info, type),
        sizeof(tail));
    for (unsigned char b : tail) require(b == 0xAB, "fields past the caller's size untouched");
}

// Building ggml's backend registry (with GGML_CUDA_P2P) and querying a CUDA device's memory switch
// the calling thread's CUDA device; enumerating must leave the thread on its own device. Runs
// first, so the first call builds the registry. Shows only with two or more CUDA devices.
void
check_cuda_device_kept() {
#if defined(NEMO_SPEECH_TEST_CUDA)
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        (void)cudaGetLastError();
        std::printf("[SKIP] no CUDA device\n");
        return;
    }
    require(cudaSetDevice(0) == cudaSuccess, "cudaSetDevice(0)");
    const auto require_device_0 = [](const char* what) {
        int device = -1;
        require(cudaGetDevice(&device) == cudaSuccess && device == 0, what);
    };
    const size_t devices = nemo_speech_device_count();
    require_device_0("building the device registry keeps the thread's CUDA device");
    for (size_t i = 0; i < devices; ++i) {
        nemo_speech_device_info info{};
        info.size = sizeof(info);
        require(nemo_speech_device_get_info(i, &info), "get_info");
    }
    require_device_0("device enumeration keeps the thread's CUDA device");
    std::printf("CUDA device kept across enumeration (%d CUDA devices)\n", count);
#endif
}

// A GPU that cannot be made current (another process holds it in exclusive-process mode, or there
// is no memory for a context) is listed with no memory instead of ending the process, and the
// failure leaves no error behind. cuda_busy_shim.c makes every GPU busy while the variable is set.
int
check_cuda_devices_busy() {
#if defined(NEMO_SPEECH_TEST_CUDA) && !defined(_WIN32)
    const size_t count = nemo_speech_device_count();
    const auto cuda_devices = [&](bool busy) {
        size_t n = 0;
        for (size_t i = 0; i < count; ++i) {
            nemo_speech_device_info info{};
            info.size = sizeof(info);
            require(nemo_speech_device_get_info(i, &info), "get_info");
            if (std::strncmp(info.name, "CUDA", 4) != 0)
                continue;
            ++n;
            if (busy)
                require(
                    info.memory_free == 0 && info.memory_total == 0,
                    "a busy GPU is listed with no memory (is cuda_busy_shim preloaded?)");
            else
                require(info.memory_total > 0, "the GPU reports its memory once it is free");
        }
        return n;
    };
    setenv("NEMO_SPEECH_TEST_CUDA_DEVICES_BUSY", "1", 1);
    const size_t busy = cuda_devices(true);
    unsetenv("NEMO_SPEECH_TEST_CUDA_DEVICES_BUSY");
    require(cudaGetLastError() == cudaSuccess, "no CUDA error is left behind");
    require(cuda_devices(false) == busy, "the same GPUs are listed");
    if (busy == 0)
        std::printf("[SKIP] no CUDA device\n");
    else
        std::printf("%zu busy CUDA device(s) listed with no memory\n", busy);
#else
    std::printf("[SKIP] needs a CUDA build on a POSIX system\n");
#endif
    std::printf("[runtime C ABI OK]\n");
    return 0;
}

void
check_build_info() {
    const char* text = nemo_speech_build_info();
    require(text && text[0] == '{', "build info is a JSON object");
    require(text == nemo_speech_build_info(), "build info is static");
    std::printf("build info: %s\n", text);
    const auto info = nemo_speech::json::Value::parse(text);
    require(info.is_object(), "build info parses as an object");
    require(
        info.at("version").is_string() && !info.at("version").string().empty(),
        "version is a non-empty string");
    for (const char* key : {"asr", "diarization", "tts", "nmt", "speechlm", "s2s"})
        require(info.at("components").at(key).is_bool(), std::string("components.") + key);
    for (const char* key : {"cpu", "cuda", "vulkan", "metal", "blas"})
        require(info.at("backends").at(key).is_bool(), std::string("backends.") + key);
    require(info.at("backends").at("cpu").boolean(), "the CPU backend is always compiled");
    for (const char* key : {"ggml_patched", "flashlight", "text_normalization", "tts_ja", "tts_zh"})
        require(info.at(key).is_bool(), key);
}

// Load another C ABI library and require identical answers from its copy.
void
check_library(const char* path) {
#if defined(_WIN32)
    (void)path;
    std::printf("[SKIP] runtime-loaded library checks are POSIX-only\n");
#else
    void* lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!lib)
        require(false, std::string("dlopen ") + path + ": " + dlerror());
    using count_fn = size_t (*)(void);
    using info_fn = bool (*)(size_t, nemo_speech_device_info*);
    using build_fn = const char* (*)(void);
    auto count = reinterpret_cast<count_fn>(dlsym(lib, "nemo_speech_device_count"));
    auto get_info = reinterpret_cast<info_fn>(dlsym(lib, "nemo_speech_device_get_info"));
    auto build = reinterpret_cast<build_fn>(dlsym(lib, "nemo_speech_build_info"));
    require(count && get_info && build, std::string(path) + " exports the runtime functions");
    require(
        std::strcmp(build(), nemo_speech_build_info()) == 0,
        std::string(path) + " reports the same build");
    require(count() == nemo_speech_device_count(), std::string(path) + " sees the same devices");
    for (size_t i = 0; i < count(); ++i) {
        nemo_speech_device_info a{}, b{};
        a.size = b.size = sizeof(nemo_speech_device_info);
        require(get_info(i, &a) && nemo_speech_device_get_info(i, &b), "get_info");
        require(
            std::strcmp(a.name, b.name) == 0 && a.gpu_index == b.gpu_index && a.type == b.type,
            std::string(path) + " describes device " + std::to_string(i) + " identically");
    }
    std::printf("%s: runtime functions OK\n", path);
    dlclose(lib);
#endif
}

}  // namespace

int
main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--cuda-devices-busy") == 0)
        return check_cuda_devices_busy();
    check_cuda_device_kept();
    check_devices();
    check_build_info();
    for (int i = 1; i < argc; ++i) check_library(argv[i]);
    std::printf("[runtime C ABI OK]\n");
    return 0;
}
