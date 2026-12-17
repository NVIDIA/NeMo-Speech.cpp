// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/* LD_PRELOAD library for test_runtime_c_api --cuda-devices-busy. While
 * NEMO_SPEECH_TEST_CUDA_DEVICES_BUSY is set, no GPU can be made current (cudaSetDevice fails as for
 * a GPU that another process holds in exclusive-process mode) and the calling thread is on a
 * device other than the one being queried, so a query has to switch devices. Otherwise both calls
 * go to the CUDA runtime. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdlib.h>

enum { kCudaErrorDevicesUnavailable = 46 };
enum { kOtherDevice = 1000 };

static int
busy(void) {
    return getenv("NEMO_SPEECH_TEST_CUDA_DEVICES_BUSY") != NULL;
}

int
cudaSetDevice(int device) {
    if (busy())
        return kCudaErrorDevicesUnavailable;
    int (*real)(int) = (int (*)(int))dlsym(RTLD_NEXT, "cudaSetDevice");
    return real ? real(device) : kCudaErrorDevicesUnavailable;
}

int
cudaGetDevice(int* device) {
    if (busy()) {
        *device = kOtherDevice;
        return 0;
    }
    int (*real)(int*) = (int (*)(int*))dlsym(RTLD_NEXT, "cudaGetDevice");
    return real ? real(device) : kCudaErrorDevicesUnavailable;
}
