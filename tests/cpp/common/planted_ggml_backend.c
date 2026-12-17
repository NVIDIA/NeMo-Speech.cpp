// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/* A library named like a ggml backend (libggml-cpu-planted.so) that ends the process when it is
 * loaded. test_runtime_c_api runs in the directory that holds it: enumerating devices must not
 * load libraries from the working directory. */
#include <stdio.h>
#include <unistd.h>

__attribute__((constructor)) static void
planted_backend_loaded(void) {
    fprintf(stderr, "FAIL: a ggml backend library in the working directory was loaded\n");
    _exit(86);
}
