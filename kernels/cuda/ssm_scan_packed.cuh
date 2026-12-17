// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cuda_common.cuh"

namespace nemo_speech::kernels {

// Chunked SSD for the long segments of a packed Mamba-2 scan (ssm_ssd_ragged.cu). `dst` is the
// scan node; its source 9 lists the chunks.
bool ssm_ssd_ragged_supported(const ggml_cuda_custom_op_ctx* ctx, const ggml_tensor* dst);

// Writes the y rows and the final states of the chunked segments, which the scan kernel then
// skips. Returns false, with nothing launched, when its workspace cannot be allocated.
bool ssm_ssd_ragged(const ggml_cuda_custom_op_ctx* ctx, ggml_tensor* dst);

}  // namespace nemo_speech::kernels
