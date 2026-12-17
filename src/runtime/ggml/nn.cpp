// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Portions derived from parakeet.cpp:
// Copyright (c) 2025 Jason Ni
// Licensed under the MIT License. See THIRD_PARTY_NOTICES.md.
#include "nn.h"

#include <math.h>

#include <cstdlib>

#include "runtime.h"

namespace ggml_runtime {

static ggml_tensor*
round_bf16_output(ggml_context* ctx, ggml_tensor* tensor) {
    // Portable BF16 rounding; CUDA fuses the preceding bias with these casts.
    return ggml_cast(ctx, ggml_cast(ctx, tensor, GGML_TYPE_BF16), GGML_TYPE_F32);
}

void
Conv1D::define_tensors(Session* session) {
    // The converter squeezes pointwise kernels to 2D so they can be quantized.
    ggml_type stored = session->gguf_loader->get_tensor_type(weight_name);
    int stored_n_dims = session->gguf_loader->get_tensor_n_dims(weight_name);
    is_pointwise_2d = (kernel_size == 1 && !is_dw && stored_n_dims == 2);

    if (kernel_size == 1 && !is_dw) {
        // 2D weight: store at the GGUF's dtype (Q8_0 / F16 / F32 / ...)
        // so ggml_mul_mat sees the original quant blocks.
        this->weight = session->model_tensor_container->create_tensor_2d(
            weight_name, stored, in_channels, out_channels);
    } else if (is_dw) {
        // F16 unless the model stores F32 kernels (F32 parity models keep them).
        this->weight = session->model_tensor_container->create_tensor_3d(
            weight_name, stored == GGML_TYPE_F32 ? GGML_TYPE_F32 : GGML_TYPE_F16, kernel_size, 1,
            in_channels);
    } else {
        this->weight = session->model_tensor_container->create_tensor_3d(
            weight_name, GGML_TYPE_F16, kernel_size, in_channels, out_channels);
    }
    if (use_bias) {
        const int64_t bias_size = is_dw ? in_channels : out_channels;
        this->bias =
            session->model_tensor_container->create_tensor_1d(bias_name, GGML_TYPE_F32, bias_size);
    }
}

TensorBag
Conv1D::build_graph(
    Session* session, TensorBag input_tensors, TensorContainer* session_tensor_container) {
    auto input_tensor = input_tensors.get_tensor(0);
    auto bf_ctx = session_tensor_container->get_ctx_of_buffer_type(input_tensor.buft);

    auto weight_tensor = session->model_tensor_container->get_tensor_by_name(weight_name);
    ggml_tensor* out_tensor = nullptr;
    if (kernel_size == 1 && !is_dw) {
        // Pointwise (k=1) with quantized 2D weight (in, out). Caller's
        // input layout is (T, in, B); mul_mat needs (in, T, B) on the
        // right-hand side. Permute → mul_mat → permute back so the
        // output keeps the same (T, out, B) layout the caller expects
        // from ggml_conv_1d.
        auto x_in =
            ggml_cont(bf_ctx.ctx, ggml_permute(bf_ctx.ctx, input_tensor.tensor, 1, 0, 2, 3));
        // Older CTC GGUFs keep the k=1 conv as [1,in,out]; newer quantized
        // pointwise tensors are [in,out].  Both are byte-identical after
        // dropping the unit kernel dimension.
        auto matmul = ggml_mul_mat(bf_ctx.ctx, weight_tensor.tensor, x_in);
        out_tensor = ggml_cont(bf_ctx.ctx, ggml_permute(bf_ctx.ctx, matmul, 1, 0, 2, 3));
    } else if (is_dw) {
        bool direct_dw = false;
#ifdef NEMO_SPEECH_CUDA_FAST_PATHS
        // The F16 depthwise-conv patch adds the direct kernel only for CUDA; other
        // backends require the portable path below.
        direct_dw = session->params.use_gpu;
#endif
        // The im2col lowering below needs F16 kernels; F32 kernels take the direct op, which every
        // backend computes in F32.
        direct_dw = direct_dw || weight_tensor.tensor->type == GGML_TYPE_F32;
        if (direct_dw) {
            ggml_tensor* x4 = ggml_reshape_4d(
                bf_ctx.ctx, input_tensor.tensor, input_tensor.tensor->ne[0], 1,
                input_tensor.tensor->ne[1], input_tensor.tensor->ne[2]);
            ggml_tensor* w4 = ggml_reshape_4d(
                bf_ctx.ctx, weight_tensor.tensor, weight_tensor.tensor->ne[0], 1, 1,
                weight_tensor.tensor->ne[2]);
            ggml_tensor* y4 =
                ggml_conv_2d_dw_direct(bf_ctx.ctx, w4, x4, stride, 1, padding, 0, dilation, 1);
            // (OL, 1, C, B) -> (OL, C, B), matching ggml_conv_1d_dw's output.
            out_tensor = ggml_reshape_3d(bf_ctx.ctx, y4, y4->ne[0], y4->ne[2], y4->ne[3]);
        } else if (input_tensor.tensor->ne[2] > 1) {
            // ggml's portable 1-D im2col requires ne[3] == 1. For non-CUDA
            // backends, retain the per-item fallback and join along ne2.
            const int64_t T = input_tensor.tensor->ne[0];
            const int64_t C = input_tensor.tensor->ne[1];
            const int64_t B = input_tensor.tensor->ne[2];
            for (int64_t b = 0; b < B; ++b) {
                auto item = ggml_view_3d(
                    bf_ctx.ctx, input_tensor.tensor, T, C, 1, input_tensor.tensor->nb[1],
                    input_tensor.tensor->nb[2],
                    static_cast<size_t>(b) * input_tensor.tensor->nb[2]);
                item = ggml_cont(bf_ctx.ctx, item);
                ggml_tensor* item_out = nullptr;
                item_out = ggml_conv_1d_dw(
                    bf_ctx.ctx, weight_tensor.tensor, item, stride, padding, dilation);
                out_tensor = out_tensor == nullptr
                                 ? item_out
                                 : ggml_concat(bf_ctx.ctx, out_tensor, item_out, 2);
            }
        } else {
            // Portable path: ggml_conv_1d_dw lowers via im2col + mul_mat, which
            // handles F16 kernel weights on every backend (CPU/Metal/Vulkan/CUDA).
            out_tensor = ggml_conv_1d_dw(
                bf_ctx.ctx, weight_tensor.tensor, input_tensor.tensor, stride, padding, dilation);
        }
    } else {
        out_tensor = conv_1d(
            bf_ctx.ctx, weight_tensor.tensor, input_tensor.tensor, stride, padding, dilation);
    }
    if (use_bias) {
        auto bias_tensor = session->model_tensor_container->get_tensor_by_name(bias_name);
        // Reshape (OC) to (1, OC, 1) for broadcast over output length and batch.
        auto bias_reshape =
            ggml_reshape_3d(bf_ctx.ctx, bias_tensor.tensor, 1, bias_tensor.tensor->ne[0], 1);
        out_tensor = ggml_add(bf_ctx.ctx, out_tensor, bias_reshape);
    }
    TensorBag output_tensors;
    output_tensors.add_tensor(ggml_bf_tensor(out_tensor, bf_ctx.buft));
    return output_tensors;
}

void
Conv1D::set_data(Session* session) {
    session->load_weight(weight_name);
    if (use_bias) {
        session->load_weight(bias_name);
    }
}


void
Conv2D::define_tensors(Session* session) {
    ggml_type weight_type = session->gguf_loader->get_tensor_type(weight_name);
    if (weight_type != GGML_TYPE_F16 && weight_type != GGML_TYPE_BF16 &&
        weight_type != GGML_TYPE_F32) {
        throw std::runtime_error("Conv2D requires F16, BF16, or F32 weights: " + weight_name);
    }
    this->weight = session->model_tensor_container->create_tensor_4d(
        weight_name, weight_type, kernel_size, kernel_size, in_channels, out_channels);

    this->bias = session->model_tensor_container->create_tensor_4d(
        bias_name, GGML_TYPE_F32, 1, 1, out_channels, 1);
}

TensorBag
Conv2D::build_graph(
    Session* session, TensorBag input_tensors, TensorContainer* session_tensor_container) {
    auto input_tensor = input_tensors.get_tensor(0);
    ggml_bf_tensor weight_tensor = session->model_tensor_container->get_tensor_by_name(weight_name);
    ggml_bf_tensor bias_tensor = session->model_tensor_container->get_tensor_by_name(bias_name);
    ggml_bf_context bf_ctx = session_tensor_container->get_ctx_of_buffer_type(weight_tensor.buft);
    ggml_tensor* conv2d_ret = nullptr;
    ggml_tensor* a = weight_tensor.tensor;
    if (a->type == GGML_TYPE_F32) {
        // ggml_conv_2d lowers through an F16 im2col; F32 kernels keep F32 activations.
        ggml_context* ctx = bf_ctx.ctx;
        ggml_tensor* im2col = ggml_im2col(
            ctx, a, input_tensor.tensor, stride, stride, padding, padding, dilation, dilation, true,
            GGML_TYPE_F32);  // [N, OH, OW, IC * KH * KW]
        ggml_tensor* result = ggml_mul_mat(
            ctx,
            ggml_reshape_2d(
                ctx, im2col, im2col->ne[0], im2col->ne[3] * im2col->ne[2] * im2col->ne[1]),
            ggml_reshape_2d(ctx, a, a->ne[0] * a->ne[1] * a->ne[2], a->ne[3]));
        result =
            ggml_reshape_4d(ctx, result, im2col->ne[1], im2col->ne[2], im2col->ne[3], a->ne[3]);
        conv2d_ret = ggml_cont(ctx, ggml_permute(ctx, result, 0, 1, 3, 2));  // [N, OC, OH, OW]
    } else {
        conv2d_ret = ggml_conv_2d(
            bf_ctx.ctx, a, input_tensor.tensor, stride, stride, padding, padding, dilation,
            dilation);
    }

    ggml_tensor* output_tensor =
        ggml_add(bf_ctx.ctx, ggml_cont(bf_ctx.ctx, conv2d_ret), bias_tensor.tensor);
    if (weight_tensor.tensor->type == GGML_TYPE_BF16) {
        output_tensor = round_bf16_output(bf_ctx.ctx, output_tensor);
    }
    auto output_tensor_bag = TensorBag();
    output_tensor_bag.add_tensor(ggml_bf_tensor(output_tensor, bf_ctx.buft));
    return output_tensor_bag;
}

void
Conv2D::set_data(Session* session) {
    session->load_weight(weight_name);
    session->load_weight(bias_name);
}


void
ReLU::define_tensors(Session* session) {}

TensorBag
ReLU::build_graph(
    Session* session, TensorBag input_tensors, TensorContainer* session_tensor_container) {
    auto input_tensor = input_tensors.get_tensor(0);
    ggml_bf_context bf_ctx = session_tensor_container->get_ctx_of_buffer_type(input_tensor.buft);
    ggml_tensor* relu_tensor = ggml_relu_inplace(bf_ctx.ctx, input_tensor.tensor);
    auto output_tensor_bag = TensorBag();
    output_tensor_bag.add_tensor(ggml_bf_tensor(relu_tensor, bf_ctx.buft));
    return output_tensor_bag;
}

void
ReLU::set_data(Session* session) {}


void
Conv2DDW::define_tensors(Session* session) {
    ggml_type weight_type = session->gguf_loader->get_tensor_type(weight_name);
    if (weight_type != GGML_TYPE_F16 && weight_type != GGML_TYPE_BF16 &&
        weight_type != GGML_TYPE_F32) {
        throw std::runtime_error("Conv2DDW requires F16, BF16, or F32 weights: " + weight_name);
    }
    this->weight = session->model_tensor_container->create_tensor_4d(
        weight_name, weight_type, kernel_size, kernel_size, 1, out_channels);

    this->bias = session->model_tensor_container->create_tensor_4d(
        bias_name, GGML_TYPE_F32, 1, 1, out_channels, 1);
}

TensorBag
Conv2DDW::build_graph(
    Session* session, TensorBag input_tensors, TensorContainer* session_tensor_container) {
    auto input_tensor = input_tensors.get_tensor(0);
    ggml_bf_tensor weight_tensor = session->model_tensor_container->get_tensor_by_name(weight_name);
    ggml_bf_tensor bias_tensor = session->model_tensor_container->get_tensor_by_name(bias_name);
    ggml_bf_context bf_ctx = session_tensor_container->get_ctx_of_buffer_type(weight_tensor.buft);
    ggml_tensor* conv2d_ret = nullptr;
    bool direct_dw = false;
#ifdef NEMO_SPEECH_CUDA_FAST_PATHS
    // The direct kernel preserves the explicit N dimension (the stock im2col
    // lowering does not support this operator with ne[3] > 1) and reads the
    // F16 weights correctly only on the patched CUDA backend. Same runtime
    // gate as Conv1D's depthwise fast path above: a CPU-only session in a
    // CUDA build must take the portable lowering or it silently misreads the
    // F16 kernel as F32 (garbage subsampling output).
    direct_dw = session->params.use_gpu;
#endif
    // ggml_conv_2d_dw lowers through an F16 im2col, which an F32 kernel cannot multiply on the
    // CPU; the direct op computes F32 kernels on every backend.
    direct_dw = direct_dw || weight_tensor.tensor->type == GGML_TYPE_F32;
    if (direct_dw) {
        conv2d_ret = ggml_conv_2d_dw_direct(
            bf_ctx.ctx, weight_tensor.tensor, input_tensor.tensor, stride, stride, padding, padding,
            dilation, dilation);
    } else if (input_tensor.tensor->ne[3] > 1) {
        // Stock ggml_conv_2d_dw lowers via im2col + mul_mat where the reshaped
        // weight has ne[3] == 1 while im2col has ne[3] == batch. Backends that
        // require a->ne[3] == b->ne[3] in MUL_MAT (e.g. Vulkan) reject that
        // node and fall back to CPU. Repeat the tiny reshaped weight along dim
        // 3 so MUL_MAT stays on-device for batched inputs.
        ggml_tensor* a = weight_tensor.tensor;
        ggml_tensor* b = input_tensor.tensor;
        ggml_tensor* new_a =
            ggml_reshape_4d(bf_ctx.ctx, a, a->ne[0], a->ne[1], 1, a->ne[2] * a->ne[3]);
        ggml_tensor* im2col = ggml_im2col(
            bf_ctx.ctx, new_a,
            ggml_reshape_4d(bf_ctx.ctx, b, b->ne[0], b->ne[1], 1, b->ne[2] * b->ne[3]), stride,
            stride, padding, padding, dilation, dilation, true,
            a->type == GGML_TYPE_BF16 ? GGML_TYPE_F32 : GGML_TYPE_F16);
        ggml_tensor* new_b = ggml_reshape_4d(
            bf_ctx.ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1], b->ne[2], b->ne[3]);
        new_a = ggml_reshape_4d(
            bf_ctx.ctx, new_a, new_a->ne[0] * new_a->ne[1], new_a->ne[2], new_a->ne[3], 1);
        new_a =
            ggml_repeat_4d(bf_ctx.ctx, new_a, new_a->ne[0], new_a->ne[1], new_a->ne[2], b->ne[3]);
        ggml_tensor* result = ggml_mul_mat(bf_ctx.ctx, new_a, new_b);
        conv2d_ret =
            ggml_reshape_4d(bf_ctx.ctx, result, im2col->ne[1], im2col->ne[2], b->ne[2], b->ne[3]);
    } else {
        conv2d_ret = ggml_conv_2d_dw(
            bf_ctx.ctx, weight_tensor.tensor, input_tensor.tensor, stride, stride, padding, padding,
            dilation, dilation);
    }

    ggml_tensor* output_tensor =
        ggml_add(bf_ctx.ctx, ggml_cont(bf_ctx.ctx, conv2d_ret), bias_tensor.tensor);
    if (weight_tensor.tensor->type == GGML_TYPE_BF16) {
        output_tensor = round_bf16_output(bf_ctx.ctx, output_tensor);
    }
    auto output_tensor_bag = TensorBag();
    output_tensor_bag.add_tensor(ggml_bf_tensor(output_tensor, bf_ctx.buft));
    return output_tensor_bag;
}

void
Conv2DDW::set_data(Session* session) {
    session->load_weight(weight_name);
    session->load_weight(bias_name);
}


void
SequenceModule::define_tensors(Session* session) {
    for (auto& module : modules) {
        module->define_tensors(session);
    }
}

TensorBag
SequenceModule::build_graph(
    Session* session, TensorBag input_tensors, TensorContainer* session_tensor_container) {
    TensorBag output_tensors;
    for (auto& module : modules) {
        output_tensors = module->build_graph(session, input_tensors, session_tensor_container);
        input_tensors = output_tensors;
    }
    return output_tensors;
}

void
SequenceModule::set_data(Session* session) {
    for (auto& module : modules) {
        module->set_data(session);
    }
}


void
Linear::define_tensors(Session* session) {
    // Honor the stored quantization type so quantized GGUFs load with
    // matching byte sizes. Bias always stays at the stored type too
    // (typically F32 or F16 — we never quantize biases in the converter).
    ggml_type weight_type = session->gguf_loader->get_tensor_type(weight_name);
    this->weight = session->model_tensor_container->create_tensor_4d(
        weight_name, weight_type, in_features, out_features, 1, 1);
    if (use_bias) {
        ggml_type bias_type = session->gguf_loader->get_tensor_type(bias_name);
        this->bias = session->model_tensor_container->create_tensor_4d(
            bias_name, bias_type, out_features, 1, 1, 1);
    }
}

TensorBag
Linear::build_graph(
    Session* session, TensorBag input_tensors, TensorContainer* session_tensor_container) {
    auto input_tensor = input_tensors.get_tensor(0);
    ggml_bf_tensor weight_tensor = session->model_tensor_container->get_tensor_by_name(weight_name);
    ggml_bf_context bf_ctx = session_tensor_container->get_ctx_of_buffer_type(weight_tensor.buft);

    ggml_tensor* matmul_ret = ggml_mul_mat(bf_ctx.ctx, weight_tensor.tensor, input_tensor.tensor);

    ggml_tensor* output_tensor = nullptr;
    if (use_bias) {
        ggml_bf_tensor bias_tensor = session->model_tensor_container->get_tensor_by_name(bias_name);
        const bool fuse_bf16_bias = session->params.use_gpu &&
                                    weight_tensor.tensor->type == GGML_TYPE_BF16 &&
                                    input_tensor.tensor->ne[2] * input_tensor.tensor->ne[3] > 1;
        output_tensor = fuse_bf16_bias
                            ? ggml_add(bf_ctx.ctx, matmul_ret, bias_tensor.tensor)
                            : ggml_add_inplace(bf_ctx.ctx, matmul_ret, bias_tensor.tensor);
    } else {
        output_tensor = matmul_ret;
    }
    auto output_tensor_bag = TensorBag();
    output_tensor_bag.add_tensor(ggml_bf_tensor(output_tensor, bf_ctx.buft));
    return output_tensor_bag;
}

void
Linear::set_data(Session* session) {
    session->load_weight(weight_name);
    if (use_bias) {
        // Bias must be F32: the graph adds it to an F32 activation.
        ggml_type bias_tensor_type = session->gguf_loader->get_tensor_type(bias_name);
        if (bias_tensor_type != GGML_TYPE_F32) {
            throw std::runtime_error(
                "linear(" + name + ") bias " + bias_name + " is not f32 (got type " +
                std::to_string(int(bias_tensor_type)) + ")");
        }
        session->load_weight(bias_name);
    }
}


void
LayerNorm::define_tensors(Session* session) {
    session->model_tensor_container->create_tensor_4d(
        weight_name, GGML_TYPE_F32, input_shape[0], input_shape[1], input_shape[2], 1);
    session->model_tensor_container->create_tensor_4d(
        bias_name, GGML_TYPE_F32, input_shape[0], 1, 1, 1);
}

TensorBag
LayerNorm::build_graph(
    Session* session, TensorBag input_tensors, TensorContainer* session_tensor_container) {
    auto input_tensor = input_tensors.get_tensor(0);
    auto weight_tensor = session->model_tensor_container->get_tensor_by_name(weight_name);
    auto bias_tensor = session->model_tensor_container->get_tensor_by_name(bias_name);

    ggml_bf_context bf_ctx = session_tensor_container->get_ctx_of_buffer_type(weight_tensor.buft);
    // In-place views prevent CUDA from fusing NORM+MUL+ADD.
    auto norm_tensor = ggml_norm(bf_ctx.ctx, input_tensor.tensor, 1e-5);
    auto scaled_tensor = ggml_mul(bf_ctx.ctx, norm_tensor, weight_tensor.tensor);
    auto output_tensor = ggml_add(bf_ctx.ctx, scaled_tensor, bias_tensor.tensor);
    auto output_tensor_bag = TensorBag();
    output_tensor_bag.add_tensor(ggml_bf_tensor(output_tensor, bf_ctx.buft));
    return output_tensor_bag;
}

void
LayerNorm::set_data(Session* session) {
    // γ and β must be F32: the graph multiplies/adds them against an F32 norm.
    ggml_type weight_tensor_type = session->gguf_loader->get_tensor_type(weight_name);
    ggml_type bias_tensor_type = session->gguf_loader->get_tensor_type(bias_name);
    if (weight_tensor_type != GGML_TYPE_F32 || bias_tensor_type != GGML_TYPE_F32) {
        throw std::runtime_error(
            "layer norm(" + name + ") weight " + weight_name + " or bias " + bias_name +
            " is not f32 (got types " + std::to_string(int(weight_tensor_type)) + "/" +
            std::to_string(int(bias_tensor_type)) + ")");
    }
    session->load_weight(weight_name);
    session->load_weight(bias_name);
}


void
BatchNorm1d::define_tensors(Session* session) {
    if (!affine) {
        throw std::runtime_error("BatchNorm1d without affine is not supported");
    }
    session->model_tensor_container->create_tensor_2d(weight_name, GGML_TYPE_F32, 1, num_features);
    session->model_tensor_container->create_tensor_2d(bias_name, GGML_TYPE_F32, 1, num_features);
    session->model_tensor_container->create_tensor_2d(
        running_mean_name, GGML_TYPE_F32, 1, num_features);
    session->model_tensor_container->create_tensor_2d(
        running_var_name, GGML_TYPE_F32, 1, num_features);
    session->model_tensor_container->create_tensor_1d(eps_name, GGML_TYPE_F32, 1);
}

TensorBag
BatchNorm1d::build_graph(
    Session* session, TensorBag input_tensors, TensorContainer* session_tensor_container) {
    auto input_tensor = input_tensors.get_tensor(0);
    auto bf_ctx = session_tensor_container->get_ctx_of_buffer_type(input_tensor.buft);

    auto running_mean = session->model_tensor_container->get_tensor_by_name(running_mean_name);
    auto running_var = session->model_tensor_container->get_tensor_by_name(running_var_name);
    auto weight = session->model_tensor_container->get_tensor_by_name(weight_name);
    auto bias = session->model_tensor_container->get_tensor_by_name(bias_name);
    auto eps = session->model_tensor_container->get_tensor_by_name(eps_name);

    auto p1 = ggml_sub(bf_ctx.ctx, input_tensor.tensor, running_mean.tensor);
    auto p2 = ggml_sqrt_inplace(bf_ctx.ctx, ggml_add(bf_ctx.ctx, running_var.tensor, eps.tensor));
    auto p3 = ggml_mul_inplace(bf_ctx.ctx, ggml_div(bf_ctx.ctx, p1, p2), weight.tensor);
    auto x = ggml_add_inplace(bf_ctx.ctx, p3, bias.tensor);
    auto output_tensors = TensorBag();
    output_tensors.add_tensor(ggml_bf_tensor(x, bf_ctx.buft));
    return output_tensors;
}

void
BatchNorm1d::set_data(Session* session) {
    for (const auto& tensor_name : {weight_name, bias_name, running_mean_name, running_var_name}) {
        session->load_weight(tensor_name);
    }
    // eps is not a GGUF tensor: upload the standard 1e-5 numerical guard so
    // sqrt(running_var + eps) never reads uninitialized device memory.
    const float eps_value = 1e-5f;
    auto eps = session->model_tensor_container->get_tensor_by_name(eps_name);
    ggml_backend_tensor_set(eps.tensor, &eps_value, 0, sizeof(eps_value));
}

}  // namespace ggml_runtime
