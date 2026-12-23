// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "model.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "ggml-alloc.h"
#if defined(GGML_USE_CUDA)
#include "ggml-cuda.h"
#endif
#include "../../runtime/ggml/runtime.h"  // ggml_runtime::load_dynamic_backends
#include "custom_ops.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"
#include "model_logging.h"
#include "nvtx_utils.h"

#if defined(GGML_USE_CUDA) && defined(NEMO_SPEECH_GGML_PATCHED) && defined(__has_include)
#if __has_include(<cuda.h>)
#include <cuda.h>

#include <mutex>
#define NANOCODEC_CODEC_FENCE 1
#endif
#endif

namespace {

// See codec_fence_enabled() in model.h.
// -1: not set by the runtime, follow NEMO_SPEECH_TTS_CODEC_FENCE; 0 / 1: set_codec_fence().
std::atomic<int> g_codec_fence_setting{-1};

bool
codec_fence_on() {
    const int setting = g_codec_fence_setting.load(std::memory_order_relaxed);
    if (setting >= 0) {
        return setting == 1;
    }
    static const bool from_env = [] {
        const char* v = std::getenv("NEMO_SPEECH_TTS_CODEC_FENCE");
        return v != nullptr && v[0] == '1';
    }();
    return from_env;
}

#if defined(NANOCODEC_CODEC_FENCE)
// One event per codec stream, re-recorded after every enqueued chunk; never destroyed (the
// streams live as long as the synthesizer, and there are only a handful).
struct CodecFence {
    std::mutex mutex;
    std::vector<std::pair<CUstream, CUevent>> events;
};

CodecFence&
codec_fence() {
    static CodecFence fence;
    return fence;
}

void
codec_fence_record_impl(void* stream) {
    CodecFence& f = codec_fence();
    const std::lock_guard<std::mutex> lock(f.mutex);
    const auto s = static_cast<CUstream>(stream);
    for (auto& [st, ev] : f.events) {
        if (st == s) {
            (void)cuEventRecord(ev, s);
            return;
        }
    }
    CUevent ev = nullptr;
    if (cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
        return;
    }
    f.events.emplace_back(s, ev);
    (void)cuEventRecord(ev, s);
}
#endif

}  // namespace

static constexpr int NANO_CODEC_MAX_NODES = 32768;

using nc_hparams = nemo_speech::tts::nanocodec::NanoCodecHParams;

// Bound to [-1, 1] on the host, after the check: an in-graph clamp would hide NaN.
static bool
require_finite_audio(std::vector<float>& audio) {
    if (!nemo_speech::tts::nanocodec::is_finite_audio(audio)) {
        fprintf(stderr, "NanoCodec decoded audio that is not finite (NaN or infinity)\n");
        return false;
    }
    for (float& x : audio) {
        x = std::max(-1.0f, std::min(1.0f, x));
    }
    return true;
}

static bool
is_default_graph_node_name(const ggml_tensor* tensor) {
    if (!tensor) {
        return false;
    }
    const char* name = ggml_get_name(tensor);
    return !name || name[0] == '\0' || std::strncmp(name, "node_", 5) == 0;
}

static void
tag_graph_first_node(ggml_cgraph* gf) {
    const int n_nodes = gf ? ggml_graph_n_nodes(gf) : 0;
    ggml_tensor* first = n_nodes > 0 ? ggml_graph_node(gf, 0) : nullptr;
    if (!first || !is_default_graph_node_name(first)) {
        return;
    }
    const char* label = ggml_get_name(ggml_graph_node(gf, n_nodes - 1));
    if (label && label[0]) {
        ggml_set_name(first, label);
    }
}

struct nc_activation {
    ggml_tensor* alpha = nullptr;
    ggml_tensor* alpha_inv = nullptr;
};

struct nc_conv {
    ggml_tensor* w = nullptr;
    ggml_tensor* b = nullptr;
    // Optional F32 copy of `w` prepared at load time for ops that require F32 weights
    // (transposed convolutions), replacing a per-call in-graph cast.
    ggml_tensor* w_f32 = nullptr;
    // Optional F16 weights repacked as [cout_pad, cin_pad, K] for the fused CUDA conv op.
    ggml_tensor* w_packed = nullptr;
    // Optional F16 weights [K, cin_pad, Cout] with input channels zero-padded to a multiple of 16
    // for the CPU backend, whose tiled GEMM (llamafile) needs the im2col depth K * Cin to be one.
    ggml_tensor* w_cpu = nullptr;
    // Optional F32 transposed-convolution weights [cin_pad, K * Cout] (row k * Cout + co) for the
    // CPU GEMM + overlap-add path (nc_conv_transpose_full).
    ggml_tensor* wt_cpu = nullptr;
    int stride = 1;
    int dilation = 1;
};

struct nc_res_block {
    nc_activation input_act;
    nc_activation skip_act;
    nc_conv input_conv;
    nc_conv skip_conv;
};

// The three kernel-size branches of a residual stage batched into one fused op per conv slot:
// weights of the branches packed back to back, biases / snake parameters concatenated.
struct nc_grouped_conv {
    ggml_tensor* w = nullptr;      // F16 [cin_pad, cout_pad, sum K_g]
    ggml_tensor* b = nullptr;      // F32 [groups * cout]
    ggml_tensor* alpha = nullptr;  // F32 [groups * snake] or nullptr
    ggml_tensor* alpha_inv = nullptr;
    int groups = 0;
    int K[3] = {1, 1, 1};
    int d[3] = {1, 1, 1};
    int cout = 0;
    int snake = 0;
};
struct nc_res_layer {
    std::vector<std::vector<nc_res_block>> by_kernel;
    // grouped fused path (CUDA): one op per residual-block slot across the kernel-size branches
    std::vector<nc_grouped_conv> grouped_in;    // input convs of block d (d = dilation index)
    std::vector<nc_grouped_conv> grouped_skip;  // skip convs of block d
    bool grouped = false;
};

struct nc_model {
    nc_hparams hparams;

    gguf_context* gguf = nullptr;
    ggml_context* ctx = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    // Derived tensors (F32 transposed-conv weights) created after the GGUF load.
    ggml_context* aux_ctx = nullptr;
    ggml_backend_buffer_t aux_buffer = nullptr;
    ggml_context* pack_ctx = nullptr;  // fused-conv packed weights
    ggml_backend_buffer_t pack_buffer = nullptr;
    ggml_context* cpu_pad_ctx = nullptr;  // channel-padded conv weights (CPU backend)
    ggml_backend_buffer_t cpu_pad_buffer = nullptr;
    ggml_context* group_ctx =
        nullptr;  // grouped fused-conv tensors (weights, biases, snake params)
    ggml_backend_buffer_t group_buffer = nullptr;
    bool fused_conv = false;

    nc_conv pre_conv;
    std::vector<nc_activation> activations;
    std::vector<nc_conv> up_convs;
    std::vector<nc_res_layer> res_layers;
    nc_activation post_activation;
    nc_conv post_conv;
};

namespace nemo_speech::tts::nanocodec {

struct NanoCodecModel::Impl {
    nc_model model;
    bool loaded = false;
};

}  // namespace nemo_speech::tts::nanocodec

static int32_t
gguf_i32(const gguf_context* ctx, const char* key, int32_t def) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0) {
        return def;
    }
    const gguf_type t = gguf_get_kv_type(ctx, id);
    if (t == GGUF_TYPE_INT32) {
        return gguf_get_val_i32(ctx, id);
    }
    if (t == GGUF_TYPE_UINT32) {
        return (int32_t)gguf_get_val_u32(ctx, id);
    }
    if (t == GGUF_TYPE_INT64) {
        return (int32_t)gguf_get_val_i64(ctx, id);
    }
    if (t == GGUF_TYPE_UINT64) {
        return (int32_t)gguf_get_val_u64(ctx, id);
    }
    return def;
}

static std::vector<int32_t>
gguf_i32_array(const gguf_context* ctx, const char* key, const std::vector<int32_t>& def) {
    const int64_t id = gguf_find_key(ctx, key);
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) {
        return def;
    }

    const size_t n = gguf_get_arr_n(ctx, id);
    const gguf_type t = gguf_get_arr_type(ctx, id);
    const void* data = gguf_get_arr_data(ctx, id);
    std::vector<int32_t> out(n);

    if (t == GGUF_TYPE_INT32) {
        const int32_t* p = (const int32_t*)data;
        for (size_t i = 0; i < n; ++i) {
            out[i] = p[i];
        }
        return out;
    }
    if (t == GGUF_TYPE_INT64) {
        const int64_t* p = (const int64_t*)data;
        for (size_t i = 0; i < n; ++i) {
            out[i] = (int32_t)p[i];
        }
        return out;
    }
    if (t == GGUF_TYPE_UINT32) {
        const uint32_t* p = (const uint32_t*)data;
        for (size_t i = 0; i < n; ++i) {
            out[i] = (int32_t)p[i];
        }
        return out;
    }
    if (t == GGUF_TYPE_UINT64) {
        const uint64_t* p = (const uint64_t*)data;
        for (size_t i = 0; i < n; ++i) {
            out[i] = (int32_t)p[i];
        }
        return out;
    }
    return def;
}

static ggml_tensor*
require_tensor(const nc_model& model, const std::string& name) {
    ggml_tensor* t = ggml_get_tensor(model.ctx, name.c_str());
    if (!t) {
        fprintf(stderr, "missing tensor: %s\n", name.c_str());
        std::exit(1);
    }
    return t;
}

static nc_activation
load_activation(const nc_model& model, const std::string& prefix) {
    nc_activation act;
    act.alpha = require_tensor(model, prefix + ".alpha");
    act.alpha_inv = require_tensor(model, prefix + ".alpha_inv");
    return act;
}

static nc_conv
load_conv(const nc_model& model, const std::string& prefix, int stride = 1, int dilation = 1) {
    nc_conv conv;
    conv.w = require_tensor(model, prefix + ".w");
    conv.b = require_tensor(model, prefix + ".b");
    conv.stride = stride;
    conv.dilation = dilation;
    return conv;
}

// Batch the kernel-size branches of every residual stage: for each block slot d, the input convs
// of the G branches become one grouped op (and likewise the skip convs), so a stage runs 2*D
// launches instead of 2*D*G, each with G times the tiles. Requires the per-conv packed weights.
static void
nc_pack_grouped_convs(nc_model& model, bool verbose) {
    struct plan_item {
        nc_grouped_conv* out;
        std::vector<const nc_conv*> convs;
        std::vector<const nc_activation*> acts;
    };
    std::vector<plan_item> items;
    for (nc_res_layer& layer : model.res_layers) {
        const size_t G = layer.by_kernel.size();
        if (G < 1 || G > 3)
            continue;
        const size_t D = layer.by_kernel[0].size();
        bool ok = D > 0;
        for (const auto& stack : layer.by_kernel) ok = ok && stack.size() == D;
        if (!ok)
            continue;
        for (const auto& stack : layer.by_kernel)
            for (const nc_res_block& blk : stack)
                ok = ok && blk.input_conv.w_packed && blk.skip_conv.w_packed &&
                     blk.input_act.alpha && blk.skip_act.alpha &&
                     blk.input_conv.w_packed->ne[0] == blk.skip_conv.w_packed->ne[0];
        if (!ok)
            continue;
        layer.grouped_in.assign(D, nc_grouped_conv{});
        layer.grouped_skip.assign(D, nc_grouped_conv{});
        for (size_t d = 0; d < D; ++d) {
            plan_item in{&layer.grouped_in[d], {}, {}}, sk{&layer.grouped_skip[d], {}, {}};
            for (size_t g = 0; g < G; ++g) {
                const nc_res_block& blk = layer.by_kernel[g][d];
                in.convs.push_back(&blk.input_conv);
                in.acts.push_back(&blk.input_act);
                sk.convs.push_back(&blk.skip_conv);
                sk.acts.push_back(&blk.skip_act);
            }
            items.push_back(in);
            items.push_back(sk);
        }
        layer.grouped = true;
    }
    if (items.empty())
        return;
    ggml_init_params params = {ggml_tensor_overhead() * (items.size() * 4 + 1), nullptr, true};
    model.group_ctx = ggml_init(params);
    for (plan_item& it : items) {
        const int G = (int)it.convs.size();
        const int64_t cin_pad = it.convs[0]->w_packed->ne[0];
        const int64_t cout_pad = it.convs[0]->w_packed->ne[1];
        int64_t ksum = 0;
        for (int g = 0; g < G; ++g) {
            it.out->K[g] = (int)it.convs[g]->w_packed->ne[2];
            it.out->d[g] = it.convs[g]->dilation;
            ksum += it.out->K[g];
        }
        it.out->groups = G;
        it.out->cout = (int)it.convs[0]->w->ne[2];
        it.out->snake = (int)it.acts[0]->alpha->ne[1];
        it.out->w = ggml_new_tensor_3d(model.group_ctx, GGML_TYPE_F16, cin_pad, cout_pad, ksum);
        it.out->b = ggml_new_tensor_1d(model.group_ctx, GGML_TYPE_F32, (int64_t)G * it.out->cout);
        it.out->alpha =
            ggml_new_tensor_1d(model.group_ctx, GGML_TYPE_F32, (int64_t)G * it.out->snake);
        it.out->alpha_inv =
            ggml_new_tensor_1d(model.group_ctx, GGML_TYPE_F32, (int64_t)G * it.out->snake);
    }
    model.group_buffer = ggml_backend_alloc_ctx_tensors(model.group_ctx, model.backend);
    if (!model.group_buffer) {
        fprintf(
            stderr,
            "warning: could not allocate grouped NanoCodec conv tensors; using per-branch convs\n");
        ggml_free(model.group_ctx);
        model.group_ctx = nullptr;
        for (nc_res_layer& layer : model.res_layers) layer.grouped = false;
        return;
    }
    std::vector<ggml_fp16_t> wbuf;
    std::vector<float> fbuf;
    for (plan_item& it : items) {
        const int G = (int)it.convs.size();
        size_t off = 0;
        for (int g = 0; g < G; ++g) {
            const ggml_tensor* src = it.convs[g]->w_packed;
            const size_t n = (size_t)ggml_nelements(src);
            wbuf.resize(n);
            ggml_backend_tensor_get(src, wbuf.data(), 0, n * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(
                it.out->w, wbuf.data(), off * sizeof(ggml_fp16_t), n * sizeof(ggml_fp16_t));
            off += n;
        }
        auto concat_f32 = [&](ggml_tensor* dst, auto getter, int64_t per) {
            fbuf.resize((size_t)per);
            for (int g = 0; g < G; ++g) {
                const ggml_tensor* src = getter(g);
                if ((int64_t)ggml_nelements(src) != per) {
                    throw std::runtime_error("nanocodec grouped conv: inconsistent branch shapes");
                }
                ggml_backend_tensor_get(src, fbuf.data(), 0, (size_t)per * sizeof(float));
                ggml_backend_tensor_set(
                    dst, fbuf.data(), (size_t)g * per * sizeof(float), (size_t)per * sizeof(float));
            }
        };
        concat_f32(it.out->b, [&](int g) { return it.convs[g]->b; }, it.out->cout);
        concat_f32(it.out->alpha, [&](int g) { return it.acts[g]->alpha; }, it.out->snake);
        concat_f32(it.out->alpha_inv, [&](int g) { return it.acts[g]->alpha_inv; }, it.out->snake);
    }
    if (verbose) {
        fprintf(
            stderr, "nanocodec: grouped residual-branch convolutions enabled (%zu ops)\n",
            items.size());
    }
}

// Repack the stride-1 convolution weights ([K, Cin, Cout] F16, ne0 = K) into the fused CUDA
// conv layout [cout_pad, cin_pad, K] (ne0 = cout, both channel paddings multiples of 16, zero
// filled) when the backend supports ggml_conv1d_fused.
#if defined(NEMO_SPEECH_GGML_PATCHED)
// The fused kernel has per-shape limits (kernel size, dilated window, channel padding): ask the
// backend about every convolution with its real shape instead of one generic probe.
static bool
nc_fused_conv_supported(ggml_backend_t backend, const nc_conv& c) {
    const int64_t K = c.w->ne[0], cin = c.w->ne[1], cout = c.w->ne[2];
    const int64_t cin_pad = (cin + 15) / 16 * 16, cout_pad = (cout + 15) / 16 * 16;
    const int64_t left_pad = (K - 1) * c.dilation;
    ggml_init_params probe_params = {ggml_tensor_overhead() * 8, nullptr, true};
    ggml_context* probe = ggml_init(probe_params);
    if (!probe) {
        return false;
    }
    ggml_tensor* x = ggml_new_tensor_3d(probe, GGML_TYPE_F32, 64, cin, 1);
    ggml_tensor* cache =
        left_pad > 0 ? ggml_new_tensor_3d(probe, GGML_TYPE_F32, left_pad, cin, 1) : nullptr;
    ggml_tensor* w = ggml_new_tensor_3d(probe, GGML_TYPE_F16, cin_pad, cout_pad, K);
    ggml_tensor* op = nemo_speech::kernels::conv1d_fused(
        probe, x, cache, w, nullptr, nullptr, nullptr, (int)K, c.dilation, (int)cout, 0, 0.01f);
    const bool ok = ggml_backend_supports_op(backend, op);
    ggml_free(probe);
    return ok;
}
#endif

static void
nc_pack_fused_conv_weights(nc_model& model, bool verbose) {
#if !defined(NEMO_SPEECH_GGML_PATCHED)
    // ggml_conv1d_fused is provided by the patched ggml series only.
    (void)model;
    (void)verbose;
#else
    if (!model.backend) {
        return;
    }
    {
        // Probe backend support with a tiny op description.
        ggml_init_params probe_params = {ggml_tensor_overhead() * 8, nullptr, true};
        ggml_context* probe = ggml_init(probe_params);
        ggml_tensor* x = ggml_new_tensor_3d(probe, GGML_TYPE_F32, 64, 16, 1);
        ggml_tensor* w = ggml_new_tensor_3d(probe, GGML_TYPE_F16, 16, 16, 1);
        ggml_tensor* op = nemo_speech::kernels::conv1d_fused(
            probe, x, nullptr, w, nullptr, nullptr, nullptr, 1, 1, 16, 0, 0.01f);
        const bool ok = ggml_backend_supports_op(model.backend, op);
        ggml_free(probe);
        if (!ok) {
            return;
        }
    }
    std::vector<nc_conv*> convs;
    convs.push_back(&model.pre_conv);
    for (nc_res_layer& layer : model.res_layers) {
        for (auto& stack : layer.by_kernel) {
            for (nc_res_block& block : stack) {
                convs.push_back(&block.input_conv);
                convs.push_back(&block.skip_conv);
            }
        }
    }
    convs.push_back(&model.post_conv);
    std::vector<nc_conv*> pending;
    for (nc_conv* c : convs) {
        if (c->w && c->w->type == GGML_TYPE_F16 && c->stride == 1 && ggml_is_contiguous(c->w) &&
            nc_fused_conv_supported(model.backend, *c)) {
            pending.push_back(c);
        }
    }
    if (pending.empty()) {
        return;
    }
    ggml_init_params params = {ggml_tensor_overhead() * (pending.size() + 1), nullptr, true};
    model.pack_ctx = ggml_init(params);
    std::vector<ggml_tensor*> packed;
    for (nc_conv* c : pending) {
        const int64_t K = c->w->ne[0], cin = c->w->ne[1], cout = c->w->ne[2];
        const int64_t cin_pad = (cin + 15) / 16 * 16, cout_pad = (cout + 15) / 16 * 16;
        ggml_tensor* dst = ggml_new_tensor_3d(model.pack_ctx, GGML_TYPE_F16, cin_pad, cout_pad, K);
        const std::string name = std::string(ggml_get_name(c->w)) + ".packed";
        ggml_set_name(dst, name.c_str());
        packed.push_back(dst);
    }
    model.pack_buffer = ggml_backend_alloc_ctx_tensors(model.pack_ctx, model.backend);
    if (!model.pack_buffer) {
        fprintf(
            stderr,
            "warning: could not allocate packed NanoCodec conv weights; using im2col "
            "convolutions\n");
        ggml_free(model.pack_ctx);
        model.pack_ctx = nullptr;
        return;
    }
    std::vector<ggml_fp16_t> src, dstv;
    for (size_t i = 0; i < pending.size(); ++i) {
        nc_conv* c = pending[i];
        const int64_t K = c->w->ne[0], cin = c->w->ne[1], cout = c->w->ne[2];
        const int64_t cin_pad = packed[i]->ne[0], cout_pad = packed[i]->ne[1];
        src.resize((size_t)ggml_nelements(c->w));
        ggml_backend_tensor_get(c->w, src.data(), 0, src.size() * sizeof(ggml_fp16_t));
        dstv.assign((size_t)(cout_pad * cin_pad * K), ggml_fp32_to_fp16(0.0f));
        for (int64_t co = 0; co < cout; ++co) {
            for (int64_t ci = 0; ci < cin; ++ci) {
                for (int64_t k = 0; k < K; ++k) {
                    dstv[(size_t)((k * cout_pad + co) * cin_pad + ci)] =
                        src[(size_t)((co * cin + ci) * K + k)];
                }
            }
        }
        ggml_backend_tensor_set(packed[i], dstv.data(), 0, dstv.size() * sizeof(ggml_fp16_t));
        c->w_packed = packed[i];
    }
    model.fused_conv = true;
    if (verbose) {
        fprintf(
            stderr, "nanocodec: fused tensor-core convolutions enabled for %zu layers\n",
            pending.size());
    }
    nc_pack_grouped_convs(model, verbose);
#endif
}

// Transposed convolutions that nc_conv_transpose_full runs as GEMM + overlap-add on the CPU
// backend.
static bool
nc_cpu_gemm_transposed(const nc_model& model, const nc_conv& c) {
    return model.backend && ggml_backend_is_cpu(model.backend) && c.w &&
           c.w->type == GGML_TYPE_F16 && ggml_is_contiguous(c.w) && c.stride > 0 &&
           c.w->ne[0] % c.stride == 0;
}

// CPU-backend weight layouts, prepared once at load (results are unchanged):
//  - stride-1 convolutions whose input channel count is not a multiple of 16 get a zero-padded copy
//    (w_cpu): the CPU runs ggml_conv_1d as im2col + GEMM, and its tiled GEMM only accepts an im2col
//    depth (K * Cin) that is a multiple of 16; otherwise the matmul falls back to one dot product
//    per output;
//  - transposed convolutions get their weights re-laid out for a GEMM (wt_cpu): ggml's CPU
//    conv_transpose_1d re-permutes the whole weight on a single thread on every call.
static void
nc_prepare_cpu_conv_weights(nc_model& model, bool verbose) {
    if (!model.backend || !ggml_backend_is_cpu(model.backend)) {
        return;
    }
    std::vector<nc_conv*> pending;
    auto consider = [&](nc_conv& c) {
        if (c.w && c.w->type == GGML_TYPE_F16 && c.stride == 1 && ggml_is_contiguous(c.w) &&
            c.w->ne[1] % 16 != 0) {
            pending.push_back(&c);
        }
    };
    consider(model.pre_conv);
    for (nc_res_layer& layer : model.res_layers) {
        for (auto& stack : layer.by_kernel) {
            for (nc_res_block& block : stack) {
                consider(block.input_conv);
                consider(block.skip_conv);
            }
        }
    }
    consider(model.post_conv);
    std::vector<nc_conv*> transposed;
    for (nc_conv& c : model.up_convs) {
        if (nc_cpu_gemm_transposed(model, c)) {
            transposed.push_back(&c);
        }
    }
    if (pending.empty() && transposed.empty()) {
        return;
    }
    ggml_init_params params = {
        ggml_tensor_overhead() * (pending.size() + transposed.size() + 1), nullptr, true};
    model.cpu_pad_ctx = ggml_init(params);
    std::vector<ggml_tensor*> padded;
    for (nc_conv* c : pending) {
        const int64_t K = c->w->ne[0], cin_pad = (c->w->ne[1] + 15) / 16 * 16, cout = c->w->ne[2];
        ggml_tensor* dst = ggml_new_tensor_3d(model.cpu_pad_ctx, GGML_TYPE_F16, K, cin_pad, cout);
        const std::string name = std::string(ggml_get_name(c->w)) + ".cpu";
        ggml_set_name(dst, name.c_str());
        padded.push_back(dst);
    }
    std::vector<ggml_tensor*> relaid;
    for (nc_conv* c : transposed) {
        // src: [K, Cout, Cin] (ne0 = K); dst: [cin_pad, K * Cout]
        const int64_t K = c->w->ne[0], cout = c->w->ne[1], cin_pad = (c->w->ne[2] + 15) / 16 * 16;
        ggml_tensor* dst = ggml_new_tensor_2d(model.cpu_pad_ctx, GGML_TYPE_F32, cin_pad, K * cout);
        const std::string name = std::string(ggml_get_name(c->w)) + ".cpu";
        ggml_set_name(dst, name.c_str());
        relaid.push_back(dst);
    }
    model.cpu_pad_buffer = ggml_backend_alloc_ctx_tensors(model.cpu_pad_ctx, model.backend);
    if (!model.cpu_pad_buffer) {
        fprintf(stderr, "warning: could not allocate padded NanoCodec conv weights\n");
        ggml_free(model.cpu_pad_ctx);
        model.cpu_pad_ctx = nullptr;
        return;
    }
    std::vector<ggml_fp16_t> src, dst;
    for (size_t i = 0; i < pending.size(); ++i) {
        nc_conv* c = pending[i];
        const int64_t K = c->w->ne[0], cin = c->w->ne[1], cout = c->w->ne[2];
        const int64_t cin_pad = padded[i]->ne[1];
        src.resize((size_t)ggml_nelements(c->w));
        ggml_backend_tensor_get(c->w, src.data(), 0, src.size() * sizeof(ggml_fp16_t));
        dst.assign((size_t)(K * cin_pad * cout), ggml_fp32_to_fp16(0.0f));
        for (int64_t co = 0; co < cout; ++co) {
            std::copy_n(
                &src[(size_t)(co * cin * K)], (size_t)(cin * K), &dst[(size_t)(co * cin_pad * K)]);
        }
        ggml_backend_tensor_set(padded[i], dst.data(), 0, dst.size() * sizeof(ggml_fp16_t));
        c->w_cpu = padded[i];
    }
    std::vector<float> dstf;
    for (size_t i = 0; i < transposed.size(); ++i) {
        nc_conv* c = transposed[i];
        const int64_t K = c->w->ne[0], cout = c->w->ne[1], cin = c->w->ne[2];
        const int64_t cin_pad = relaid[i]->ne[0];
        src.resize((size_t)ggml_nelements(c->w));
        ggml_backend_tensor_get(c->w, src.data(), 0, src.size() * sizeof(ggml_fp16_t));
        dstf.assign((size_t)(cin_pad * K * cout), 0.0f);
        for (int64_t ci = 0; ci < cin; ++ci) {
            for (int64_t co = 0; co < cout; ++co) {
                for (int64_t k = 0; k < K; ++k) {
                    dstf[(size_t)((k * cout + co) * cin_pad + ci)] =
                        ggml_fp16_to_fp32(src[(size_t)((ci * cout + co) * K + k)]);
                }
            }
        }
        ggml_backend_tensor_set(relaid[i], dstf.data(), 0, dstf.size() * sizeof(float));
        c->wt_cpu = relaid[i];
    }
    if (verbose) {
        fprintf(
            stderr,
            "nanocodec: CPU layouts for %zu channel-padded and %zu transposed convolutions\n",
            pending.size(), transposed.size());
    }
}

static bool
nc_model_load(
    const std::string& fname, nc_model& model, bool force_cpu = false, bool verbose = false) {
    const ggml_nvtx::range nvtx_range("nanocodec_model_load");
    nemo_speech::common::ensure_ggml_logging(verbose);

    gguf_init_params params = {
        /*.no_alloc =*/true,
        /*.ctx      =*/&model.ctx,
    };
    model.gguf = gguf_init_from_file(fname.c_str(), params);
    if (!model.gguf || !model.ctx) {
        fprintf(stderr, "failed to load GGUF: %s\n", fname.c_str());
        return false;
    }

    nc_hparams& h = model.hparams;
    h.sample_rate = gguf_i32(model.gguf, "nano_codec.sample_rate", h.sample_rate);
    h.samples_per_frame = gguf_i32(model.gguf, "nano_codec.samples_per_frame", h.samples_per_frame);
    h.num_codebooks = gguf_i32(model.gguf, "nano_codec.num_codebooks", h.num_codebooks);
    h.codebook_size = gguf_i32(model.gguf, "nano_codec.codebook_size", h.codebook_size);
    h.latent_dim = gguf_i32(model.gguf, "nano_codec.latent_dim", h.latent_dim);
    h.group_dim = gguf_i32(model.gguf, "nano_codec.codebook_dim_per_group", h.group_dim);
    h.levels = gguf_i32_array(model.gguf, "nano_codec.quantizer.num_levels_per_group", h.levels);
    h.base = gguf_i32_array(model.gguf, "nano_codec.quantizer.dim_base_index", h.base);
    h.scale = gguf_i32_array(model.gguf, "nano_codec.quantizer.scale", h.scale);
    h.offset = gguf_i32_array(model.gguf, "nano_codec.quantizer.offset", h.offset);
    h.up_rates = gguf_i32_array(model.gguf, "nano_codec.decoder.up_sample_rates", h.up_rates);
    h.res_kernels =
        gguf_i32_array(model.gguf, "nano_codec.decoder.resblock_kernel_sizes", h.res_kernels);
    h.res_dilations =
        gguf_i32_array(model.gguf, "nano_codec.decoder.resblock_dilation_sizes", h.res_dilations);

    if (h.num_codebooks <= 0 || h.group_dim <= 0 || h.latent_dim != h.num_codebooks * h.group_dim) {
        fprintf(stderr, "invalid FSQ dimensions in GGUF metadata\n");
        return false;
    }

    ggml_runtime::load_dynamic_backends();
    nemo_speech::kernels::register_cuda_ops();
    if (!force_cpu) {
        model.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (!model.backend) {
            model.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
        }
    }
    if (!model.backend || force_cpu) {
        model.backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    }
#if defined(GGML_USE_CUDA) && defined(NEMO_SPEECH_GGML_PATCHED)
    if (model.backend && ggml_backend_is_cuda(model.backend)) {
        // Above default-priority side streams (longform chunk prefetch) and below the
        // latency-critical Magpie decoder stream, so codec blocks are scheduled ahead of
        // background work and the codec cannot fall behind the producer.
        ggml_backend_cuda_set_stream_priority(model.backend, -2);
    }
#endif
    if (!model.backend) {
        fprintf(stderr, "failed to initialize ggml backend\n");
        return false;
    }

    ggml_backend_dev_t dev = ggml_backend_get_device(model.backend);
    if (verbose) {
        fprintf(
            stderr, "NanoCodec backend: %s%s%s%s\n", ggml_backend_name(model.backend),
            dev ? " - " : "", dev ? ggml_backend_dev_description(dev) : "",
            force_cpu ? " (forced CPU)" : "");
    }

    model.buffer = ggml_backend_alloc_ctx_tensors(model.ctx, model.backend);
    if (!model.buffer) {
        fprintf(
            stderr, "failed to allocate NanoCodec tensors on backend %s\n",
            ggml_backend_name(model.backend));
        return false;
    }

    FILE* f = fopen(fname.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "failed to open %s for tensor loading\n", fname.c_str());
        return false;
    }
    std::vector<uint8_t> read_buf(16 * 1024 * 1024);
    const int n_tensors = gguf_get_n_tensors(model.gguf);
    for (int i = 0; i < n_tensors; ++i) {
        const char* name = gguf_get_tensor_name(model.gguf, i);
        ggml_tensor* tensor = ggml_get_tensor(model.ctx, name);
        if (!tensor) {
            continue;
        }

        const size_t tensor_offset =
            gguf_get_data_offset(model.gguf) + gguf_get_tensor_offset(model.gguf, i);
        if (fseek(f, (long)tensor_offset, SEEK_SET) != 0) {
            fprintf(stderr, "failed to seek tensor %s\n", name);
            fclose(f);
            return false;
        }

        const size_t nbytes = ggml_nbytes(tensor);
        for (size_t pos = 0; pos < nbytes; pos += read_buf.size()) {
            const size_t ncopy = std::min(read_buf.size(), nbytes - pos);
            if (fread(read_buf.data(), 1, ncopy, f) != ncopy) {
                fprintf(stderr, "failed to read tensor %s\n", name);
                fclose(f);
                return false;
            }
            ggml_backend_tensor_set(tensor, read_buf.data(), pos, ncopy);
        }
    }
    fclose(f);

    model.pre_conv = load_conv(model, "dec.pre");

    model.activations.resize(h.up_rates.size());
    model.up_convs.resize(h.up_rates.size());
    model.res_layers.resize(h.up_rates.size());
    for (size_t i = 0; i < h.up_rates.size(); ++i) {
        model.activations[i] = load_activation(model, "dec.act." + std::to_string(i));
        model.up_convs[i] = load_conv(model, "dec.up." + std::to_string(i), h.up_rates[i], 1);
    }
    // Transposed convolutions consume F32 weights; convert once here instead of casting
    // ~15 MB of F16 weights inside every decode graph evaluation.
    {
        std::vector<size_t> pending;
        for (size_t i = 0; i < model.up_convs.size(); ++i) {
            if (model.up_convs[i].w && model.up_convs[i].w->type == GGML_TYPE_F16 &&
                !nc_cpu_gemm_transposed(model, model.up_convs[i])) {
                pending.push_back(i);
            }
        }
        if (!pending.empty()) {
            ggml_init_params aux_params = {
                /*.mem_size   =*/ggml_tensor_overhead() * (pending.size() + 1),
                /*.mem_buffer =*/nullptr,
                /*.no_alloc   =*/true,
            };
            model.aux_ctx = ggml_init(aux_params);
            std::vector<ggml_tensor*> copies;
            for (size_t i : pending) {
                ggml_tensor* src = model.up_convs[i].w;
                ggml_tensor* dst =
                    ggml_new_tensor(model.aux_ctx, GGML_TYPE_F32, ggml_n_dims(src), src->ne);
                const std::string name = std::string(ggml_get_name(src)) + ".f32";
                ggml_set_name(dst, name.c_str());
                copies.push_back(dst);
            }
            model.aux_buffer = ggml_backend_alloc_ctx_tensors(model.aux_ctx, model.backend);
            if (model.aux_buffer) {
                std::vector<ggml_fp16_t> packed;
                std::vector<float> values;
                for (size_t k = 0; k < pending.size(); ++k) {
                    ggml_tensor* src = model.up_convs[pending[k]].w;
                    const int64_t n = ggml_nelements(src);
                    packed.resize((size_t)n);
                    values.resize((size_t)n);
                    ggml_backend_tensor_get(
                        src, packed.data(), 0, packed.size() * sizeof(ggml_fp16_t));
                    ggml_fp16_to_fp32_row(packed.data(), values.data(), n);
                    ggml_backend_tensor_set(
                        copies[k], values.data(), 0, values.size() * sizeof(float));
                    model.up_convs[pending[k]].w_f32 = copies[k];
                }
            } else {
                fprintf(
                    stderr,
                    "warning: could not allocate F32 NanoCodec up-conv weights; using in-graph "
                    "casts\n");
                ggml_free(model.aux_ctx);
                model.aux_ctx = nullptr;
            }
        }
    }
    for (size_t i = 0; i < h.up_rates.size(); ++i) {
        nc_res_layer& layer = model.res_layers[i];
        layer.by_kernel.resize(h.res_kernels.size());
        for (size_t ik = 0; ik < h.res_kernels.size(); ++ik) {
            layer.by_kernel[ik].resize(h.res_dilations.size());
            for (size_t id = 0; id < h.res_dilations.size(); ++id) {
                const std::string p = "dec.res." + std::to_string(i) + "." + std::to_string(ik) +
                                      "." + std::to_string(id);
                nc_res_block& block = layer.by_kernel[ik][id];
                block.input_act = load_activation(model, p + ".ia");
                block.skip_act = load_activation(model, p + ".sa");
                block.input_conv = load_conv(model, p + ".ic", 1, h.res_dilations[id]);
                block.skip_conv = load_conv(model, p + ".sc", 1, 1);
            }
        }
    }

    model.post_activation = load_activation(model, "dec.post_act");
    model.post_conv = load_conv(model, "dec.post");
    nc_pack_fused_conv_weights(model, verbose);
    nc_prepare_cpu_conv_weights(model, verbose);

    if (verbose) {
        fprintf(
            stderr,
            "loaded NanoCodec GGUF: sample_rate=%d codebooks=%d codebook_size=%d frame=%d "
            "samples\n",
            h.sample_rate, h.num_codebooks, h.codebook_size, h.samples_per_frame);
    }
    return true;
}

static void
nc_model_free(nc_model& model) {
    if (model.cpu_pad_buffer) {
        ggml_backend_buffer_free(model.cpu_pad_buffer);
        model.cpu_pad_buffer = nullptr;
    }
    if (model.cpu_pad_ctx) {
        ggml_free(model.cpu_pad_ctx);
        model.cpu_pad_ctx = nullptr;
    }
    if (model.group_buffer) {
        ggml_backend_buffer_free(model.group_buffer);
        model.group_buffer = nullptr;
    }
    if (model.group_ctx) {
        ggml_free(model.group_ctx);
        model.group_ctx = nullptr;
    }
    if (model.pack_buffer) {
        ggml_backend_buffer_free(model.pack_buffer);
        model.pack_buffer = nullptr;
    }
    if (model.pack_ctx) {
        ggml_free(model.pack_ctx);
        model.pack_ctx = nullptr;
    }
    if (model.aux_buffer) {
        ggml_backend_buffer_free(model.aux_buffer);
        model.aux_buffer = nullptr;
    }
    if (model.aux_ctx) {
        ggml_free(model.aux_ctx);
        model.aux_ctx = nullptr;
    }
    if (model.buffer) {
        ggml_backend_buffer_free(model.buffer);
        model.buffer = nullptr;
    }
    if (model.backend) {
        ggml_backend_free(model.backend);
        model.backend = nullptr;
    }
    if (model.gguf) {
        gguf_free(model.gguf);
        model.gguf = nullptr;
    }
    if (model.ctx) {
        ggml_free(model.ctx);
        model.ctx = nullptr;
    }
}

static ggml_context*
new_graph_context() {
    const size_t buf_size = ggml_tensor_overhead() * NANO_CODEC_MAX_NODES +
                            ggml_graph_overhead_custom(NANO_CODEC_MAX_NODES, false);
    ggml_init_params params = {
        /*.mem_size   =*/buf_size,
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    return ggml_init(params);
}

// Zero input channels needed by a channel-padded CPU weight (nc_conv::w_cpu).
static int
nc_cpu_channel_pad(const nc_conv& conv, const ggml_tensor* x) {
    return conv.w_cpu ? (int)(conv.w_cpu->ne[1] - x->ne[1]) : 0;
}

static ggml_tensor*
causal_conv1d(ggml_context* ctx, ggml_tensor* x, const nc_conv& conv) {
    const int kernel = (int)conv.w->ne[0];
    const int left_pad = (kernel - 1) * conv.dilation;
    ggml_tensor* padded =
        ggml_pad_ext(ctx, x, left_pad, 0, 0, nc_cpu_channel_pad(conv, x), 0, 0, 0, 0);
    ggml_tensor* y =
        ggml_conv_1d(ctx, conv.w_cpu ? conv.w_cpu : conv.w, padded, conv.stride, 0, conv.dilation);
    y = ggml_add(ctx, y, conv.b);
    return y;
}

// Full transposed convolution [(T - 1) * stride + K, Cout] of x [T, Cin]. With CPU weights
// (wt_cpu) it is one GEMM giving every tap's contribution per input step, Z[t][k * Cout + co], and
// an overlap-add: tap k = q * stride + m of step t lands on output (t + q) * stride + m.
static ggml_tensor*
nc_conv_transpose_full(ggml_context* ctx, const nc_conv& conv, ggml_tensor* x) {
    if (!conv.wt_cpu) {
        ggml_tensor* weight =
            conv.w_f32 ? conv.w_f32 : ggml_cont(ctx, ggml_cast(ctx, conv.w, GGML_TYPE_F32));
        if (x->ne[2] == 1) {
            return ggml_conv_transpose_1d(ctx, weight, x, conv.stride, 0, 1);
        }
        // A batch of streams (batched decoding, CUDA): ggml_conv_transpose_1d takes one stream.
#if defined(NEMO_SPEECH_GGML_PATCHED)
        // The upsampling layers are grouped, two input channels per output channel: the kernel
        // the CUDA fusion runs for one stream, over the whole batch.
        if (weight->ne[0] == 2 * conv.stride && weight->ne[2] == 2 * weight->ne[1]) {
            return nemo_speech::kernels::conv_transpose_1d_grouped2(
                ctx, weight, ggml_is_contiguous(x) ? x : ggml_cont(ctx, x), conv.stride);
        }
#endif
        ggml_tensor* out = nullptr;
        for (int64_t b = 0; b < x->ne[2]; ++b) {
            ggml_tensor* xb = ggml_view_2d(ctx, x, x->ne[0], x->ne[1], x->nb[1], b * x->nb[2]);
            ggml_tensor* yb = ggml_conv_transpose_1d(ctx, weight, ggml_cont(ctx, xb), conv.stride, 0, 1);
            out = out ? ggml_concat(ctx, out, yb, 2) : yb;
        }
        return out;
    }
    const int64_t T = x->ne[0], cin = x->ne[1], cin_pad = conv.wt_cpu->ne[0];
    const int64_t K = conv.w->ne[0], cout = conv.w->ne[1], s = conv.stride, r = K / s;
    ggml_tensor* xt = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, x, T, cin)));
    if (cin_pad > cin) {
        xt = ggml_pad(ctx, xt, (int)(cin_pad - cin), 0, 0, 0);
    }
    ggml_tensor* z = ggml_mul_mat(ctx, conv.wt_cpu, xt);  // [K * Cout, T]
    ggml_tensor* sum = nullptr;
    for (int64_t q = 0; q < r; ++q) {
        ggml_tensor* zq = ggml_view_2d(
            ctx, z, s * cout, T, z->nb[1], (size_t)(q * s * cout) * ggml_element_size(z));
        zq = ggml_pad_ext(ctx, zq, 0, 0, (int)q, (int)(r - 1 - q), 0, 0, 0, 0);
        sum = sum ? ggml_add(ctx, sum, zq) : zq;
    }
    // [Cout, stride * (T + r - 1)] -> [(T - 1) * stride + K, Cout, 1]
    ggml_tensor* full = ggml_reshape_2d(ctx, sum, cout, s * (T + r - 1));
    full = ggml_cont(ctx, ggml_transpose(ctx, full));
    return ggml_reshape_3d(ctx, full, full->ne[0], cout, 1);
}

static ggml_tensor*
causal_conv_transpose1d(ggml_context* ctx, ggml_tensor* x, const nc_conv& conv) {
    const int64_t out_len = x->ne[0] * conv.stride;
    ggml_tensor* full = nc_conv_transpose_full(ctx, conv, x);
    ggml_tensor* cropped =
        ggml_view_3d(ctx, full, out_len, full->ne[1], full->ne[2], full->nb[1], full->nb[2], 0);
    return ggml_add(ctx, cropped, conv.b);
}

static ggml_tensor*
half_snake(ggml_context* ctx, ggml_tensor* x, const nc_activation& act) {
    const int64_t len = x->ne[0];
    const int64_t channels = x->ne[1];
    const int64_t snake_channels = act.alpha->ne[1];
    if (snake_channels <= 0 || snake_channels > channels) {
        fprintf(
            stderr, "invalid half_snake channels: alpha=%lld x=%lld\n", (long long)snake_channels,
            (long long)channels);
        std::exit(1);
    }

    ggml_tensor* x_snake =
        ggml_view_3d(ctx, x, len, snake_channels, x->ne[2], x->nb[1], x->nb[2], 0);
    ggml_tensor* x_lrelu = ggml_view_3d(
        ctx, x, len, channels - snake_channels, x->ne[2], x->nb[1], x->nb[2],
        snake_channels * x->nb[1]);

    ggml_tensor* ax = ggml_mul(ctx, x_snake, act.alpha);
    ggml_tensor* periodic = ggml_sqr(ctx, ggml_sin(ctx, ax));
    periodic = ggml_mul(ctx, periodic, act.alpha_inv);
    ggml_tensor* snake_out = ggml_add(ctx, x_snake, periodic);
    ggml_tensor* lrelu_out = ggml_leaky_relu(ctx, x_lrelu, 0.01f, false);
    return ggml_concat(ctx, snake_out, lrelu_out, 1);
}

static ggml_tensor*
residual_block(ggml_context* ctx, ggml_tensor* x, const nc_res_block& block) {
    ggml_tensor* y = half_snake(ctx, x, block.input_act);
    y = causal_conv1d(ctx, y, block.input_conv);
    y = half_snake(ctx, y, block.skip_act);
    y = causal_conv1d(ctx, y, block.skip_conv);
    return ggml_add(ctx, x, y);
}

static ggml_tensor*
hifigan_resblock_stack(ggml_context* ctx, ggml_tensor* x, const std::vector<nc_res_block>& blocks) {
    ggml_tensor* y = x;
    for (const nc_res_block& block : blocks) {
        y = residual_block(ctx, y, block);
    }
    return y;
}

static ggml_tensor*
hifigan_reslayer(ggml_context* ctx, ggml_tensor* x, const nc_res_layer& layer) {
    ggml_tensor* sum = nullptr;
    for (const auto& stack : layer.by_kernel) {
        ggml_tensor* y = hifigan_resblock_stack(ctx, x, stack);
        sum = sum ? ggml_add(ctx, sum, y) : y;
    }
    return ggml_scale(ctx, sum, 1.0f / (float)layer.by_kernel.size());
}

static int
nc_conv_kernel(const nc_conv& conv) {
    return conv.w ? std::max<int64_t>(1, conv.w->ne[0]) : 1;
}

static int64_t
nc_decoder_left_context_samples(const nc_model& model) {
    const nc_hparams& h = model.hparams;
    int64_t samples_per_step = std::max<int32_t>(1, h.samples_per_frame);
    int64_t context = (int64_t)(nc_conv_kernel(model.pre_conv) - 1) *
                      std::max(1, model.pre_conv.dilation) * samples_per_step;

    for (size_t i = 0; i < h.up_rates.size(); ++i) {
        const int rate = std::max(1, i < h.up_rates.size() ? h.up_rates[i] : 1);
        samples_per_step = std::max<int64_t>(1, samples_per_step / rate);

        if (i < model.up_convs.size()) {
            const int up_kernel = nc_conv_kernel(model.up_convs[i]);
            context += (int64_t)std::max(0, up_kernel - rate) * samples_per_step;
        }

        int64_t layer_context = 0;
        if (i < model.res_layers.size()) {
            const nc_res_layer& layer = model.res_layers[i];
            for (const std::vector<nc_res_block>& stack : layer.by_kernel) {
                int64_t stack_context = 0;
                for (const nc_res_block& block : stack) {
                    stack_context += (int64_t)(nc_conv_kernel(block.input_conv) - 1) *
                                     std::max(1, block.input_conv.dilation) * samples_per_step;
                    stack_context += (int64_t)(nc_conv_kernel(block.skip_conv) - 1) *
                                     std::max(1, block.skip_conv.dilation) * samples_per_step;
                }
                layer_context = std::max(layer_context, stack_context);
            }
        }
        context += layer_context;
    }

    context +=
        (int64_t)(nc_conv_kernel(model.post_conv) - 1) * std::max(1, model.post_conv.dilation);
    return std::max<int64_t>(0, context);
}

static int
nc_decoder_left_context_frames(const nc_model& model) {
    const int frame = std::max<int32_t>(1, model.hparams.samples_per_frame);
    const int64_t samples = nc_decoder_left_context_samples(model);
    return (int)((samples + frame - 1) / frame);
}

enum nc_stream_cache_kind {
    NC_STREAM_CACHE_CONV = 0,
    NC_STREAM_CACHE_DECONV = 1,
};

// Streaming state (causal conv histories and transposed-conv overlap tails) lives in a
// device buffer owned by the state. Stream graphs read the state tensors directly and
// write the next-chunk values back with in-graph copies, so a decode call needs no
// host round trips for state (only the latent H2D and the audio D2H).
struct nc_stream_graph_io {
    std::vector<ggml_tensor*> writebacks;
    // Batched graphs (state.slots > 0): a stream's caches are rows of per-cache slot arenas
    // [len * channels, slots]. The graph gathers its streams' rows (slot_rows, I32 [batch]) into
    // `gathered` tensors and writes them back by index (slot_rows64, I64 [batch]).
    ggml_tensor* slot_rows = nullptr;
    ggml_tensor* slot_rows64 = nullptr;
    // I32 [batch, 2]: the rows read, then the rows written. Each slot owns two rows of every arena
    // (slot and slot + slots) and alternates between them, so a call never overwrites a history it
    // may still read: the fused convs read and write the arenas themselves (conv1d_fused
    // cache_rows), the other caches gather by slot_rows and write back by slot_rows64.
    ggml_tensor* slot_rw = nullptr;
    int64_t batch = 1;
    std::vector<std::pair<ggml_tensor*, ggml_tensor*>> gathered;  // (graph view, arena)
    // Write-back row indices per channel count C: I64 [C * batch], row slot * C + c of the arena
    // seen as [len, C * slots] (the same memory as [len * C, slots]).
    std::map<int64_t, ggml_tensor*> scatter_rows;
};

static constexpr size_t NC_STREAM_MAX_STATE_TENSORS = 256;

struct nc_stream_state;

struct nc_stream_decode_graph {
    ggml_context* ctx = nullptr;
    ggml_cgraph* gf = nullptr;
    ggml_gallocr_t allocr = nullptr;
    ggml_tensor* latent = nullptr;
    ggml_tensor* audio = nullptr;
    nc_stream_graph_io io;
    int chunk_frames = 0;
    size_t output_samples = 0;
    const nc_stream_state* state = nullptr;  // state instance the graph's cache tensors belong to
    uint64_t state_generation = 0;
    size_t samples_per_frame = 0;
    std::vector<float> latent_data;
    std::vector<float> audio_data;
};

struct nc_stream_state {
    // > 0: the state of `slots` streams, one row per stream in each cache (batched graphs)
    int slots = 0;
    ggml_backend_t backend = nullptr;
    ggml_context* ctx = nullptr;             // no_alloc context owning the state tensors
    ggml_backend_buffer_t buffer = nullptr;  // device buffer backing all state tensors
    std::vector<ggml_tensor*> conv_caches;   // F32 [left_pad, channels, 1]
    std::vector<ggml_tensor*> deconv_tails;  // F32 [tail_len, channels, 1]
    size_t conv_pos = 0;
    size_t deconv_pos = 0;
    // Changes whenever the device buffer is (re)allocated or released: stream graphs bind the
    // state tensors at build time and use this to notice a different or reallocated state.
    uint64_t generation = 0;

    nc_stream_state() = default;
    nc_stream_state(const nc_stream_state&) = delete;
    nc_stream_state& operator=(const nc_stream_state&) = delete;
    ~nc_stream_state() { release(); }

    void begin_graph() {
        conv_pos = 0;
        deconv_pos = 0;
    }

    bool allocated() const { return buffer != nullptr; }

    // Zero the streaming history (start of a new utterance). Keeps the device buffer.
    void clear() {
        if (buffer) {
            ggml_backend_buffer_clear(buffer, 0);
        }
        begin_graph();
    }

    void release() {
        if (buffer) {
            ggml_backend_buffer_free(buffer);
            buffer = nullptr;
        }
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
        }
        conv_caches.clear();
        deconv_tails.clear();
        backend = nullptr;
        generation = 0;
        begin_graph();
    }

    ggml_context* tensor_ctx() {
        if (!ctx) {
            ggml_init_params params = {
                /*.mem_size   =*/ggml_tensor_overhead() * NC_STREAM_MAX_STATE_TENSORS,
                /*.mem_buffer =*/nullptr,
                /*.no_alloc   =*/true,
            };
            ctx = ggml_init(params);
        }
        return ctx;
    }

    // Allocate the device buffer for all state tensors created so far and zero it.
    bool allocate(ggml_backend_t be) {
        if (buffer) {
            return true;
        }
        if (!ctx) {
            return true;  // no state tensors (nothing to allocate)
        }
        backend = be;
        buffer = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (!buffer) {
            fprintf(stderr, "failed to allocate NanoCodec stream state buffer\n");
            return false;
        }
        ggml_backend_buffer_clear(buffer, 0);
        static std::atomic<uint64_t> next_generation{1};
        generation = next_generation.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
};

namespace nemo_speech::tts::nanocodec {

struct NanoCodecStreamState::Impl {
    nc_stream_state state;
};

struct NanoCodecStreamGraph::Impl {
    nc_stream_decode_graph graph;
};

}  // namespace nemo_speech::tts::nanocodec

static void
nc_stream_decode_graph_free(nc_stream_decode_graph& graph) {
    if (graph.allocr) {
        ggml_gallocr_free(graph.allocr);
        graph.allocr = nullptr;
    }
    if (graph.ctx) {
        ggml_free(graph.ctx);
        graph.ctx = nullptr;
    }
    graph.gf = nullptr;
    graph.latent = nullptr;
    graph.audio = nullptr;
    graph.io = {};
    graph.chunk_frames = 0;
    graph.output_samples = 0;
    graph.samples_per_frame = 0;
    graph.latent_data.clear();
    graph.audio_data.clear();
}

// Return the persistent device tensor for cache `index` of `kind`, creating it in the
// state's tensor context on first use. Shapes are independent of the chunk size, so any
// stream graph built for this state (one per chunk size) shares the same tensors.
static ggml_tensor*
nc_stream_cache_tensor_impl(
    ggml_context* graph_ctx, nc_stream_state& state, nc_stream_graph_io& io,
    nc_stream_cache_kind kind, size_t index, int64_t len, int64_t channels,
    ggml_tensor** arena_out, bool gather) {
    std::vector<ggml_tensor*>& caches =
        kind == NC_STREAM_CACHE_CONV ? state.conv_caches : state.deconv_tails;
    if (state.slots > 0) {
        // batched: gather this graph's streams' rows of the slot arena
        ggml_tensor* arena = nullptr;
        if (index < caches.size() && caches[index]) {
            arena = caches[index];
            if (arena->ne[0] != len * channels) {
                throw std::runtime_error("NanoCodec stream state shape mismatch between graphs");
            }
        } else {
            if (state.allocated()) {
                throw std::runtime_error("NanoCodec stream state cannot grow after allocation");
            }
            if (index >= caches.size()) {
                caches.resize(index + 1, nullptr);
            }
            // two rows per slot: see nc_stream_graph_io::slot_rw
            arena = ggml_new_tensor_2d(
                state.tensor_ctx(), GGML_TYPE_F32, len * channels, 2 * (int64_t)state.slots);
            const std::string name =
                std::string(
                    kind == NC_STREAM_CACHE_CONV ? "nanocodec_batch_conv_cache_"
                                                 : "nanocodec_batch_deconv_tail_") +
                std::to_string(index);
            ggml_set_name(arena, name.c_str());
            caches[index] = arena;
        }
        if (!gather) {
            *arena_out = arena;
            return nullptr;
        }
        ggml_tensor* rows = ggml_get_rows(graph_ctx, arena, io.slot_rows);  // [len * C, batch]
        ggml_tensor* view = ggml_reshape_3d(graph_ctx, rows, len, channels, io.batch);
        io.gathered.emplace_back(view, arena);
        return view;
    }
    if (index < caches.size() && caches[index]) {
        ggml_tensor* existing = caches[index];
        if (existing->ne[0] != len || existing->ne[1] != channels) {
            throw std::runtime_error("NanoCodec stream state shape mismatch between graphs");
        }
        return existing;
    }
    if (state.allocated()) {
        throw std::runtime_error("NanoCodec stream state cannot grow after allocation");
    }
    if (index >= caches.size()) {
        caches.resize(index + 1, nullptr);
    }
    ggml_tensor* tensor = ggml_new_tensor_3d(state.tensor_ctx(), GGML_TYPE_F32, len, channels, 1);
    const std::string name = std::string(
                                 kind == NC_STREAM_CACHE_CONV ? "nanocodec_stream_conv_cache_"
                                                              : "nanocodec_stream_deconv_tail_") +
                             std::to_string(index);
    ggml_set_name(tensor, name.c_str());
    caches[index] = tensor;
    return tensor;
}

static ggml_tensor*
nc_stream_cache_tensor(
    ggml_context* graph_ctx, nc_stream_state& state, nc_stream_graph_io& io,
    nc_stream_cache_kind kind, size_t index, int64_t len, int64_t channels) {
    return nc_stream_cache_tensor_impl(graph_ctx, state, io, kind, index, len, channels, nullptr, true);
}

// Batched graphs: the slot arena [len * channels, 2 * slots] of conv cache `index` itself (no
// gather), for an op that reads and writes it by io.slot_rw.
[[maybe_unused]] static ggml_tensor*
nc_stream_cache_arena(
    ggml_context* graph_ctx, nc_stream_state& state, nc_stream_graph_io& io, size_t index,
    int64_t len, int64_t channels) {
    ggml_tensor* arena = nullptr;
    nc_stream_cache_tensor_impl(
        graph_ctx, state, io, NC_STREAM_CACHE_CONV, index, len, channels, &arena, false);
    return arena;
}

// Schedule an in-graph copy of `next` (a possibly strided view of this chunk's data)
// into the persistent state tensor `cache` for the next chunk.
static void
nc_stream_add_cache_writeback(
    ggml_context* ctx, nc_stream_graph_io& io, ggml_tensor* next, ggml_tensor* cache) {
    for (const auto& [view, arena] : io.gathered) {
        if (view == cache) {
            // batched: scatter the streams' next rows back to their slots
            const int64_t len = next->ne[0], C = next->ne[1], B = next->ne[2];
            if (next->nb[0] == sizeof(float) && next->nb[2] == C * next->nb[1]) {
                // one channel row of len floats per (stream, channel), read in place: the arena's
                // rows for slot s are s * C .. s * C + C - 1 of [len, C * slots]
                ggml_tensor*& idx = io.scatter_rows[C];
                if (!idx) {
                    idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, C * B);
                    ggml_set_name(idx, ("nanocodec_batch_scatter_" + std::to_string(C)).c_str());
                    ggml_set_input(idx);
                }
                ggml_tensor* src = ggml_view_2d(ctx, next, len, C * B, next->nb[1], 0);
                ggml_tensor* dst = ggml_reshape_2d(ctx, arena, len, C * arena->ne[1]);
                io.writebacks.push_back(ggml_set_rows(ctx, dst, src, idx));
                return;
            }
            ggml_tensor* rows = ggml_reshape_2d(ctx, ggml_cont(ctx, next), len * C, B);
            io.writebacks.push_back(ggml_set_rows(ctx, arena, rows, io.slot_rows64));
            return;
        }
    }
    ggml_tensor* writeback = ggml_cpy(ctx, next, cache);
    io.writebacks.push_back(writeback);
}

static ggml_tensor*
nc_stream_causal_conv1d(
    ggml_context* ctx, ggml_tensor* x, const nc_conv& conv, nc_stream_state& state,
    nc_stream_graph_io& io) {
    const int kernel = (int)conv.w->ne[0];
    const int left_pad = (kernel - 1) * conv.dilation;
    ggml_tensor* conv_in = x;

    if (left_pad > 0) {
        const size_t cache_index = state.conv_pos++;
        ggml_tensor* cache = nc_stream_cache_tensor(
            ctx, state, io, NC_STREAM_CACHE_CONV, cache_index, left_pad, x->ne[1]);
        conv_in = ggml_concat(ctx, cache, x, 0);

        const int64_t tail_start = conv_in->ne[0] - left_pad;
        ggml_tensor* tail = ggml_view_3d(
            ctx, conv_in, left_pad, x->ne[1], conv_in->ne[2], conv_in->nb[1], conv_in->nb[2],
            (size_t)tail_start * conv_in->nb[0]);
        nc_stream_add_cache_writeback(ctx, io, tail, cache);
    }

    if (const int channel_pad = nc_cpu_channel_pad(conv, conv_in)) {
        conv_in = ggml_pad(ctx, conv_in, 0, channel_pad, 0, 0);
    }
    ggml_tensor* y =
        ggml_conv_1d(ctx, conv.w_cpu ? conv.w_cpu : conv.w, conv_in, conv.stride, 0, conv.dilation);
    y = ggml_add(ctx, y, conv.b);
    return y;
}

// Fused path: optional half-snake activation + causal conv + bias in one CUDA op reading the
// streaming cache prefix directly. The cache holds *pre-activation* values (the kernel activates
// whatever it loads), so the writeback copies the raw tail of x (or, when the chunk is shorter
// than the receptive field, the shifted [cache | x] window).
static ggml_tensor*
nc_stream_conv1d_act(
    ggml_context* ctx, ggml_tensor* x, const nc_activation* act, const nc_conv& conv,
    nc_stream_state& state, nc_stream_graph_io& io) {
    if (!conv.w_packed) {
        ggml_tensor* y = act ? half_snake(ctx, x, *act) : x;
        return nc_stream_causal_conv1d(ctx, y, conv, state, io);
    }
#if !defined(NEMO_SPEECH_GGML_PATCHED)
    GGML_ABORT("nanocodec: packed conv weights require the patched ggml series");
#else
    const int kernel = (int)conv.w->ne[0];
    const int left_pad = (kernel - 1) * conv.dilation;
    const int64_t T = x->ne[0];
    const int64_t C = x->ne[1];
    const int cout = (int)conv.w->ne[2];
    const int snake_channels = act ? (int)act->alpha->ne[1] : 0;
    if (left_pad > 0 && state.slots > 0) {
        // batched: the op reads and writes the streams' rows of the slot arena itself
        ggml_tensor* arena = nc_stream_cache_arena(ctx, state, io, state.conv_pos++, left_pad, C);
        return nemo_speech::kernels::conv1d_fused(
            ctx, x, arena, conv.w_packed, conv.b, act ? act->alpha : nullptr,
            act ? act->alpha_inv : nullptr, kernel, conv.dilation, cout, snake_channels, 0.01f,
            io.slot_rw);
    }
    ggml_tensor* cache = nullptr;
    if (left_pad > 0) {
        const size_t cache_index = state.conv_pos++;
        cache =
            nc_stream_cache_tensor(ctx, state, io, NC_STREAM_CACHE_CONV, cache_index, left_pad, C);
    }
    ggml_tensor* y = nemo_speech::kernels::conv1d_fused(
        ctx, x, cache, conv.w_packed, conv.b, act ? act->alpha : nullptr,
        act ? act->alpha_inv : nullptr, kernel, conv.dilation, cout, snake_channels, 0.01f);
    if (cache) {
        ggml_tensor* next = nullptr;
        if (T >= left_pad) {
            next = ggml_view_3d(
                ctx, x, left_pad, C, x->ne[2], x->nb[1], x->nb[2],
                (size_t)(T - left_pad) * x->nb[0]);
        } else {
            ggml_tensor* kept = ggml_view_3d(
                ctx, cache, left_pad - T, C, cache->ne[2], cache->nb[1], cache->nb[2],
                (size_t)T * cache->nb[0]);
            next = ggml_concat(ctx, kept, x, 0);
        }
        nc_stream_add_cache_writeback(ctx, io, next, cache);
    }
    return y;
#endif
}

static ggml_tensor*
nc_stream_causal_conv_transpose1d(
    ggml_context* ctx, ggml_tensor* x, const nc_conv& conv, nc_stream_state& state,
    nc_stream_graph_io& io) {
    const int64_t out_len = x->ne[0] * conv.stride;
    ggml_tensor* full = nc_conv_transpose_full(ctx, conv, x);
    const int64_t tail_len = std::max<int64_t>(0, full->ne[0] - out_len);

    ggml_tensor* current = nullptr;
    if (tail_len > 0) {
        const size_t tail_index = state.deconv_pos++;
        ggml_tensor* prev_tail = nc_stream_cache_tensor(
            ctx, state, io, NC_STREAM_CACHE_DECONV, tail_index, tail_len, full->ne[1]);

        const int64_t add_len = std::min<int64_t>(tail_len, out_len);
        ggml_tensor* prefix =
            ggml_view_3d(ctx, full, add_len, full->ne[1], full->ne[2], full->nb[1], full->nb[2], 0);
        ggml_tensor* prev_prefix = prev_tail;
        if (add_len != tail_len) {
            prev_prefix = ggml_view_3d(
                ctx, prev_tail, add_len, prev_tail->ne[1], prev_tail->ne[2], prev_tail->nb[1],
                prev_tail->nb[2], 0);
        }
        prefix = ggml_add(ctx, prefix, prev_prefix);

        if (out_len > add_len) {
            ggml_tensor* suffix = ggml_view_3d(
                ctx, full, out_len - add_len, full->ne[1], full->ne[2], full->nb[1], full->nb[2],
                (size_t)add_len * full->nb[0]);
            current = ggml_concat(ctx, prefix, suffix, 0);
        } else {
            current = prefix;
        }

        ggml_tensor* next_tail = ggml_view_3d(
            ctx, full, tail_len, full->ne[1], full->ne[2], full->nb[1], full->nb[2],
            (size_t)out_len * full->nb[0]);
        nc_stream_add_cache_writeback(ctx, io, next_tail, prev_tail);
    } else {
        current = ggml_view_3d(
            ctx, full, out_len, conv.w->ne[1], full->ne[2], full->nb[1], full->nb[2], 0);
    }

    return ggml_add(ctx, current, conv.b);
}

// Grouped fused conv over the branches of a residual stage (see nc_grouped_conv). One streaming
// cache of the largest receptive field serves every branch; the kernel reads each branch's suffix.
static ggml_tensor*
nc_stream_grouped_conv(
    ggml_context* ctx, ggml_tensor* x, bool shared_input, const nc_grouped_conv& gc,
    ggml_tensor* residual, bool residual_shared, nc_stream_state& state, nc_stream_graph_io& io) {
#if !defined(NEMO_SPEECH_GGML_PATCHED)
    (void)ctx, (void)x, (void)shared_input, (void)gc, (void)residual, (void)residual_shared;
    (void)state, (void)io;
    GGML_ABORT("nanocodec: grouped convs require the patched ggml series");
#else
    int max_pad = 0;
    for (int g = 0; g < gc.groups; ++g) max_pad = std::max(max_pad, (gc.K[g] - 1) * gc.d[g]);
    const int64_t T = x->ne[0];
    const int64_t C = x->ne[1];
    if (max_pad > 0 && state.slots > 0) {
        // batched: the op reads and writes the streams' rows of the slot arena itself
        ggml_tensor* arena = nc_stream_cache_arena(ctx, state, io, state.conv_pos++, max_pad, C);
        return nemo_speech::kernels::conv1d_fused_grouped(
            ctx, x, arena, gc.w, gc.b, gc.alpha, gc.alpha_inv, residual, gc.groups, gc.K, gc.d,
            gc.cout, gc.snake, 0.01f, shared_input, residual_shared, io.slot_rw);
    }
    ggml_tensor* cache = nullptr;
    if (max_pad > 0) {
        const size_t cache_index = state.conv_pos++;
        cache =
            nc_stream_cache_tensor(ctx, state, io, NC_STREAM_CACHE_CONV, cache_index, max_pad, C);
    }
    ggml_tensor* y = nemo_speech::kernels::conv1d_fused_grouped(
        ctx, x, cache, gc.w, gc.b, gc.alpha, gc.alpha_inv, residual, gc.groups, gc.K, gc.d, gc.cout,
        gc.snake, 0.01f, shared_input, residual_shared);
    if (cache) {
        ggml_tensor* next = nullptr;
        if (T >= max_pad) {
            next = ggml_view_3d(
                ctx, x, max_pad, C, x->ne[2], x->nb[1], x->nb[2], (size_t)(T - max_pad) * x->nb[0]);
        } else {
            ggml_tensor* kept = ggml_view_3d(
                ctx, cache, max_pad - T, C, cache->ne[2], cache->nb[1], cache->nb[2],
                (size_t)T * cache->nb[0]);
            next = ggml_concat(ctx, kept, x, 0);
        }
        nc_stream_add_cache_writeback(ctx, io, next, cache);
    }
    return y;
#endif
}

static ggml_tensor*
nc_stream_residual_block(
    ggml_context* ctx, ggml_tensor* x, const nc_res_block& block, nc_stream_state& state,
    nc_stream_graph_io& io) {
    ggml_tensor* y = nc_stream_conv1d_act(ctx, x, &block.input_act, block.input_conv, state, io);
    y = nc_stream_conv1d_act(ctx, y, &block.skip_act, block.skip_conv, state, io);
    return ggml_add(ctx, x, y);
}

static ggml_tensor*
nc_stream_hifigan_resblock_stack(
    ggml_context* ctx, ggml_tensor* x, const std::vector<nc_res_block>& blocks,
    nc_stream_state& state, nc_stream_graph_io& io) {
    ggml_tensor* y = x;
    for (const nc_res_block& block : blocks) {
        y = nc_stream_residual_block(ctx, y, block, state, io);
    }
    return y;
}

static ggml_tensor*
nc_stream_hifigan_reslayer(
    ggml_context* ctx, ggml_tensor* x, const nc_res_layer& layer, nc_stream_state& state,
    nc_stream_graph_io& io) {
    if (layer.grouped) {
        // y_g <- x; for each block d: y_g <- y_g + skip_g(act(input_g(act(y_g)))); out = mean_g y_g
        const int64_t T = x->ne[0];
        const int64_t C = x->ne[1];
        ggml_tensor* y3 = nullptr;
        for (size_t d = 0; d < layer.grouped_in.size(); ++d) {
            ggml_tensor* a = nc_stream_grouped_conv(
                ctx, d == 0 ? x : y3, /*shared_input=*/d == 0, layer.grouped_in[d], nullptr, false,
                state, io);
            y3 = nc_stream_grouped_conv(
                ctx, a, false, layer.grouped_skip[d], d == 0 ? x : y3, /*residual_shared=*/d == 0,
                state, io);
        }
        const int G = layer.grouped_in[0].groups;
        ggml_tensor* sum = nullptr;
        for (int g = 0; g < G; ++g) {
            ggml_tensor* part = ggml_view_3d(
                ctx, y3, T, C, y3->ne[2], y3->nb[1], y3->nb[2], (size_t)g * C * y3->nb[1]);
            sum = sum ? ggml_add(ctx, sum, part) : part;
        }
        return ggml_scale(ctx, sum, 1.0f / (float)G);
    }
    ggml_tensor* sum = nullptr;
    for (const auto& stack : layer.by_kernel) {
        ggml_tensor* y = nc_stream_hifigan_resblock_stack(ctx, x, stack, state, io);
        sum = sum ? ggml_add(ctx, sum, y) : y;
    }
    return ggml_scale(ctx, sum, 1.0f / (float)layer.by_kernel.size());
}

static void
dequantize_tokens_into(
    const nc_hparams& h, const std::vector<std::array<int32_t, 8>>& frames, int latent_frames,
    std::vector<float>& latent) {
    const int n_frames = (int)frames.size();
    if (latent_frames < n_frames) {
        throw std::runtime_error("latent frame buffer is smaller than codec frame count");
    }
    latent.assign((size_t)latent_frames * h.latent_dim, 0.0f);

    for (int t = 0; t < n_frames; ++t) {
        for (int g = 0; g < h.num_codebooks; ++g) {
            const int32_t token = frames[t][g];
            if (token < 0 || token >= h.codebook_size) {
                throw std::runtime_error("codec token out of range");
            }
            for (int d = 0; d < h.group_dim; ++d) {
                const int32_t nonnegative = (token / h.base[d]) % h.levels[d];
                const float value = ((float)nonnegative - (float)h.offset[d]) / (float)h.scale[d];
                const int channel = g * h.group_dim + d;
                latent[(size_t)channel * latent_frames + t] = value;
            }
        }
    }
}

static void
dequantize_tokens(
    const nc_hparams& h, const std::vector<std::array<int32_t, 8>>& frames,
    std::vector<float>& latent) {
    const ggml_nvtx::range nvtx_range("nanocodec_dequantize_tokens");
    dequantize_tokens_into(h, frames, (int)frames.size(), latent);
}

static void
dequantize_tokens_padded(
    const nc_hparams& h, const std::vector<std::array<int32_t, 8>>& frames, int latent_frames,
    std::vector<float>& latent) {
    const ggml_nvtx::range nvtx_range("nanocodec_dequantize_tokens_padded");
    dequantize_tokens_into(h, frames, latent_frames, latent);
}

static bool
decode_eval(
    const nc_model& model, const std::vector<std::array<int32_t, 8>>& frames, int threads,
    std::vector<float>& audio, ggml_backend_t compute_backend) {
    const ggml_nvtx::range nvtx_range("nanocodec_decode_eval");
    ggml_backend_t backend = compute_backend ? compute_backend : model.backend;
    const nc_hparams& h = model.hparams;
    std::vector<float> latent;
    try {
        dequantize_tokens(h, frames, latent);
    }
    catch (const std::exception& e) {
        fprintf(stderr, "failed to dequantize tokens: %s\n", e.what());
        return false;
    }

    ggml_context* ctx = nullptr;
    {
        const ggml_nvtx::range nvtx_build("nanocodec_new_graph_context");
        ctx = new_graph_context();
    }
    if (!ctx) {
        fprintf(stderr, "failed to allocate graph context\n");
        return false;
    }

    const int n_frames = (int)frames.size();
    ggml_tensor* inp = nullptr;
    ggml_tensor* x = nullptr;
    ggml_cgraph* gf = nullptr;
    {
        const ggml_nvtx::range nvtx_build("nanocodec_build_decoder_graph");
        inp = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_frames, h.latent_dim, 1);
        ggml_set_name(inp, "nanocodec_latent");

        x = causal_conv1d(ctx, inp, model.pre_conv);
        for (size_t i = 0; i < h.up_rates.size(); ++i) {
            x = half_snake(ctx, x, model.activations[i]);
            x = causal_conv_transpose1d(ctx, x, model.up_convs[i]);
            x = hifigan_reslayer(ctx, x, model.res_layers[i]);
        }

        x = half_snake(ctx, x, model.post_activation);
        x = causal_conv1d(ctx, x, model.post_conv);
        ggml_set_name(x, "nanocodec_audio");

        gf = ggml_new_graph_custom(ctx, NANO_CODEC_MAX_NODES, false);
        ggml_build_forward_expand(gf, x);
        tag_graph_first_node(gf);
    }

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!allocr) {
        fprintf(stderr, "failed to create graph allocator\n");
        ggml_free(ctx);
        return false;
    }
    {
        const ggml_nvtx::range nvtx_alloc("nanocodec_graph_alloc");
        if (!ggml_gallocr_alloc_graph(allocr, gf)) {
            fprintf(stderr, "failed to allocate nanocodec graph\n");
            ggml_gallocr_free(allocr);
            ggml_free(ctx);
            return false;
        }
    }
    {
        const ggml_nvtx::range nvtx_inputs("nanocodec_graph_set_inputs");
        ggml_backend_tensor_set(inp, latent.data(), 0, latent.size() * sizeof(float));
    }

    if (ggml_backend_is_cpu(backend)) {
        ggml_backend_cpu_set_n_threads(backend, threads);
    }

    ggml_status status = GGML_STATUS_FAILED;
    {
        const ggml_nvtx::range nvtx_compute("nanocodec_graph_compute");
        status = ggml_backend_graph_compute(backend, gf);
    }
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "ggml graph compute failed: %s\n", ggml_status_to_string(status));
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        return false;
    }

    {
        const ggml_nvtx::range nvtx_output("nanocodec_graph_get_audio");
        audio.resize((size_t)ggml_nelements(x));
        ggml_backend_tensor_get(x, audio.data(), 0, audio.size() * sizeof(float));
    }

    ggml_gallocr_free(allocr);
    ggml_free(ctx);
    return require_finite_audio(audio);
}

static bool
nc_stream_decode_graph_init(
    const nc_model& model, nc_stream_state& state, int chunk_frames,
    nc_stream_decode_graph& graph) {
    const ggml_nvtx::range nvtx_range("nanocodec_stream_init_persistent_graph");
    nc_stream_decode_graph_free(graph);

    if (chunk_frames <= 0) {
        fprintf(stderr, "chunk_frames must be positive\n");
        return false;
    }

    const nc_hparams& h = model.hparams;
    graph.chunk_frames = chunk_frames;
    graph.ctx = new_graph_context();
    if (!graph.ctx) {
        fprintf(stderr, "failed to allocate persistent stream graph context\n");
        return false;
    }

    state.begin_graph();

    {
        const ggml_nvtx::range nvtx_build("nanocodec_stream_build_persistent_decoder_graph");
        graph.latent = ggml_new_tensor_3d(graph.ctx, GGML_TYPE_F32, chunk_frames, h.latent_dim, 1);
        ggml_set_name(graph.latent, "nanocodec_stream_latent");
        ggml_set_input(graph.latent);

        ggml_tensor* x =
            nc_stream_conv1d_act(graph.ctx, graph.latent, nullptr, model.pre_conv, state, graph.io);
        for (size_t i = 0; i < h.up_rates.size(); ++i) {
            x = half_snake(graph.ctx, x, model.activations[i]);
            x = nc_stream_causal_conv_transpose1d(graph.ctx, x, model.up_convs[i], state, graph.io);
            x = nc_stream_hifigan_reslayer(graph.ctx, x, model.res_layers[i], state, graph.io);
        }

        x = nc_stream_conv1d_act(
            graph.ctx, x, &model.post_activation, model.post_conv, state, graph.io);
        ggml_set_name(x, "nanocodec_stream_audio");
        ggml_set_output(x);
        graph.audio = x;

        graph.gf = ggml_new_graph_custom(graph.ctx, NANO_CODEC_MAX_NODES, false);
        // Expand the audio path first so every reader of a state tensor is ordered before
        // the write-back that overwrites it for the next chunk.
        ggml_build_forward_expand(graph.gf, graph.audio);
        for (ggml_tensor* writeback : graph.io.writebacks) {
            ggml_build_forward_expand(graph.gf, writeback);
        }
        tag_graph_first_node(graph.gf);
    }

    // The state tensors must be resident before the graph allocator runs so that it
    // treats them as externally allocated (like weights) rather than graph temporaries.
    if (!state.allocate(model.backend)) {
        nc_stream_decode_graph_free(graph);
        return false;
    }

    graph.allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(model.backend));
    if (!graph.allocr) {
        fprintf(stderr, "failed to create persistent stream graph allocator\n");
        nc_stream_decode_graph_free(graph);
        return false;
    }

    {
        const ggml_nvtx::range nvtx_alloc("nanocodec_stream_persistent_graph_alloc");
        if (!ggml_gallocr_alloc_graph(graph.allocr, graph.gf)) {
            fprintf(stderr, "failed to allocate persistent stream graph tensors\n");
            nc_stream_decode_graph_free(graph);
            return false;
        }
    }

    graph.output_samples = (size_t)ggml_nelements(graph.audio);
    if (graph.output_samples == 0 || graph.output_samples % (size_t)chunk_frames != 0) {
        fprintf(
            stderr, "unexpected persistent stream audio length: %zu samples for %d frames\n",
            graph.output_samples, chunk_frames);
        nc_stream_decode_graph_free(graph);
        return false;
    }

    graph.samples_per_frame = graph.output_samples / (size_t)chunk_frames;
    graph.latent_data.assign((size_t)chunk_frames * h.latent_dim, 0.0f);
    graph.audio_data.resize(graph.output_samples);
    graph.state = &state;
    graph.state_generation = state.generation;
    return true;
}

// Batched stream graph: `batch` streams of `chunk_frames` frames each, their caches gathered from
// and written back to the rows of state's slot arenas (state.slots > 0) selected by the graph's
// slot_rows inputs. Ops run on [T, C, batch] tensors; each stream's arithmetic is the one-stream
// graph's. Allocated on `backend`'s buffer type.
static bool
nc_stream_batch_graph_init(
    const nc_model& model, nc_stream_state& state, int batch, int chunk_frames,
    ggml_backend_t backend, nc_stream_decode_graph& graph) {
    const ggml_nvtx::range nvtx_range("nanocodec_batch_init_graph");
    nc_stream_decode_graph_free(graph);
    if (chunk_frames <= 0 || batch <= 0 || state.slots < batch) {
        fprintf(stderr, "invalid NanoCodec batch graph shape\n");
        return false;
    }
    const nc_hparams& h = model.hparams;
    graph.chunk_frames = chunk_frames;
    graph.ctx = new_graph_context();
    if (!graph.ctx) {
        return false;
    }
    state.begin_graph();
    graph.io.batch = batch;
    graph.io.slot_rows = ggml_new_tensor_1d(graph.ctx, GGML_TYPE_I32, batch);
    ggml_set_name(graph.io.slot_rows, "nanocodec_batch_slot_rows");
    ggml_set_input(graph.io.slot_rows);
    graph.io.slot_rows64 = ggml_new_tensor_1d(graph.ctx, GGML_TYPE_I64, batch);
    ggml_set_name(graph.io.slot_rows64, "nanocodec_batch_slot_rows64");
    ggml_set_input(graph.io.slot_rows64);
    graph.io.slot_rw = ggml_new_tensor_2d(graph.ctx, GGML_TYPE_I32, batch, 2);
    ggml_set_name(graph.io.slot_rw, "nanocodec_batch_slot_rw");
    ggml_set_input(graph.io.slot_rw);
    try {
        graph.latent =
            ggml_new_tensor_3d(graph.ctx, GGML_TYPE_F32, chunk_frames, h.latent_dim, batch);
        ggml_set_name(graph.latent, "nanocodec_batch_latent");
        ggml_set_input(graph.latent);
        ggml_tensor* x =
            nc_stream_conv1d_act(graph.ctx, graph.latent, nullptr, model.pre_conv, state, graph.io);
        for (size_t i = 0; i < h.up_rates.size(); ++i) {
            x = half_snake(graph.ctx, x, model.activations[i]);
            x = nc_stream_causal_conv_transpose1d(graph.ctx, x, model.up_convs[i], state, graph.io);
            x = nc_stream_hifigan_reslayer(graph.ctx, x, model.res_layers[i], state, graph.io);
        }
        x = nc_stream_conv1d_act(
            graph.ctx, x, &model.post_activation, model.post_conv, state, graph.io);
        ggml_set_name(x, "nanocodec_batch_audio");
        ggml_set_output(x);
        graph.audio = x;
    }
    catch (const std::exception& e) {
        fprintf(stderr, "NanoCodec batch graph: %s\n", e.what());
        nc_stream_decode_graph_free(graph);
        return false;
    }
    graph.gf = ggml_new_graph_custom(graph.ctx, NANO_CODEC_MAX_NODES, false);
    // the audio path (every gather of a cache) before the write-backs that overwrite the arenas
    ggml_build_forward_expand(graph.gf, graph.audio);
    for (ggml_tensor* writeback : graph.io.writebacks) {
        ggml_build_forward_expand(graph.gf, writeback);
    }
    tag_graph_first_node(graph.gf);
    if (!state.allocate(backend)) {
        nc_stream_decode_graph_free(graph);
        return false;
    }
    graph.allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!graph.allocr || !ggml_gallocr_alloc_graph(graph.allocr, graph.gf)) {
        fprintf(stderr, "failed to allocate a NanoCodec batch graph\n");
        nc_stream_decode_graph_free(graph);
        return false;
    }
    const size_t total = (size_t)ggml_nelements(graph.audio);
    if (total == 0 || total % ((size_t)batch * chunk_frames) != 0) {
        nc_stream_decode_graph_free(graph);
        return false;
    }
    graph.output_samples = total / (size_t)batch;
    graph.samples_per_frame = graph.output_samples / (size_t)chunk_frames;
    graph.latent_data.assign((size_t)batch * chunk_frames * h.latent_dim, 0.0f);
    graph.audio_data.resize(total);
    graph.state = &state;
    graph.state_generation = state.generation;
    return true;
}

static bool
decode_eval_stream(
    const nc_model& model, nc_stream_state& state, nc_stream_decode_graph& graph,
    const std::vector<std::array<int32_t, 8>>& frames, int threads, std::vector<float>& audio,
    ggml_backend_t compute_backend = nullptr) {
    ggml_backend_t backend = compute_backend ? compute_backend : model.backend;
    const ggml_nvtx::range nvtx_range("nanocodec_decode_eval_stream");
    if (frames.empty()) {
        audio.clear();
        return true;
    }

    if (!graph.ctx || !graph.gf || !graph.allocr || !graph.latent || !graph.audio ||
        graph.chunk_frames <= 0) {
        fprintf(stderr, "persistent stream graph is not initialized\n");
        return false;
    }
    if ((int)frames.size() > graph.chunk_frames) {
        fprintf(
            stderr, "stream chunk has %zu frames, larger than fixed graph chunk_frames=%d\n",
            frames.size(), graph.chunk_frames);
        return false;
    }

    try {
        dequantize_tokens_padded(model.hparams, frames, graph.chunk_frames, graph.latent_data);
    }
    catch (const std::exception& e) {
        fprintf(stderr, "failed to dequantize tokens: %s\n", e.what());
        return false;
    }

    {
        const ggml_nvtx::range nvtx_inputs("nanocodec_stream_graph_set_inputs");
        ggml_backend_tensor_set(
            graph.latent, graph.latent_data.data(), 0, graph.latent_data.size() * sizeof(float));
    }
    // Streaming history is device-resident and updated inside the graph.

    if (ggml_backend_is_cpu(backend)) {
        ggml_backend_cpu_set_n_threads(backend, threads);
    }

    ggml_status status = GGML_STATUS_FAILED;
    {
        const ggml_nvtx::range nvtx_compute("nanocodec_stream_graph_compute");
        ::nemo_speech::tts::nanocodec::codec_hold_wait();
#if defined(NANOCODEC_CODEC_FENCE)
        if (codec_fence_on() && ggml_backend_is_cuda(backend)) {
            // Enqueue, publish the chunk to the decoder's fence, then wait as the synchronous
            // compute would.
            status = ggml_backend_graph_compute_async(backend, graph.gf);
            if (status == GGML_STATUS_SUCCESS) {
                codec_fence_record_impl(ggml_backend_cuda_get_stream(backend));
                ggml_backend_synchronize(backend);
            }
        } else
#endif
        {
            status = ggml_backend_graph_compute(backend, graph.gf);
        }
    }
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "ggml stream graph compute failed: %s\n", ggml_status_to_string(status));
        return false;
    }

    {
        const ggml_nvtx::range nvtx_outputs("nanocodec_stream_graph_get_outputs");
        ggml_backend_tensor_get(
            graph.audio, graph.audio_data.data(), 0, graph.audio_data.size() * sizeof(float));
    }

    // Check the padded tail too: it also feeds the stream state.
    if (!require_finite_audio(graph.audio_data)) {
        state.clear();  // the graph already wrote this chunk into the stream history
        return false;
    }

    const size_t keep_samples =
        std::min(graph.audio_data.size(), frames.size() * graph.samples_per_frame);
    audio.assign(graph.audio_data.begin(), graph.audio_data.begin() + (ptrdiff_t)keep_samples);
    return true;
}

static bool
decode_eval_stream_all(
    const nc_model& model, const std::vector<std::array<int32_t, 8>>& frames, int chunk_frames,
    int threads, std::vector<float>& audio) {
    const ggml_nvtx::range nvtx_range("nanocodec_decode_eval_stream_all");
    if (chunk_frames <= 0) {
        fprintf(stderr, "chunk_frames must be positive\n");
        return false;
    }

    nc_stream_state state;
    state.clear();
    nc_stream_decode_graph graph;
    audio.clear();

    if (frames.empty()) {
        return true;
    }

    if (!nc_stream_decode_graph_init(model, state, chunk_frames, graph)) {
        return false;
    }

    for (size_t start = 0, chunk_index = 0; start < frames.size();
         start += (size_t)chunk_frames, ++chunk_index) {
        const size_t end = std::min(frames.size(), start + (size_t)chunk_frames);
        std::vector<std::array<int32_t, 8>> chunk(
            frames.begin() + (ptrdiff_t)start, frames.begin() + (ptrdiff_t)end);

        std::vector<float> chunk_audio;
        const int64_t t_start = ggml_time_us();
        if (!decode_eval_stream(model, state, graph, chunk, threads, chunk_audio)) {
            nc_stream_decode_graph_free(graph);
            return false;
        }
        const double elapsed_ms = (ggml_time_us() - t_start) / 1000.0;
        audio.insert(audio.end(), chunk_audio.begin(), chunk_audio.end());

        fprintf(
            stderr, "streamed codec chunk %zu: %zu frames -> %zu decoded samples in %.2f ms%s\n",
            chunk_index, chunk.size(), chunk_audio.size(), elapsed_ms,
            end == frames.size() ? " (final)" : "");
    }

    nc_stream_decode_graph_free(graph);
    return true;
}

namespace nemo_speech::tts::nanocodec {

namespace {

const NanoCodecHParams&
empty_hparams() {
    static const NanoCodecHParams hparams;
    return hparams;
}

bool
require_loaded(const NanoCodecModel* model) {
    if (!model || !model->loaded()) {
        fprintf(stderr, "NanoCodec model is not loaded\n");
        return false;
    }
    return true;
}

}  // namespace

void
set_codec_fence(bool on) {
    g_codec_fence_setting.store(on ? 1 : 0, std::memory_order_relaxed);
}

bool
codec_fence_enabled() {
#if defined(NANOCODEC_CODEC_FENCE)
    return codec_fence_on();
#else
    return false;
#endif
}

namespace {
std::mutex g_hold_mutex;
std::condition_variable g_hold_cv;
int g_hold_count = 0;
bool
codec_hold_on() {
    static const bool on = [] {
        // off by default: measured on GB10 it shortened prefill but moved the held codec work
        // onto the next decode steps (no net gain); NEMO_SPEECH_TTS_PREFILL_HOLD_CODEC=1 enables
        const char* v = std::getenv("NEMO_SPEECH_TTS_PREFILL_HOLD_CODEC");
        return v && std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0;
    }();
    return on;
}
}  // namespace

void
codec_hold_begin() {
    if (!codec_hold_on())
        return;
    std::lock_guard<std::mutex> lock(g_hold_mutex);
    ++g_hold_count;
}

void
codec_hold_end() {
    if (!codec_hold_on())
        return;
    {
        std::lock_guard<std::mutex> lock(g_hold_mutex);
        g_hold_count = std::max(0, g_hold_count - 1);
    }
    g_hold_cv.notify_all();
}

void
codec_hold_wait() {
    if (!codec_hold_on())
        return;
    std::unique_lock<std::mutex> lock(g_hold_mutex);
    // bounded: a hold never delays a chunk by more than 50 ms
    g_hold_cv.wait_for(lock, std::chrono::milliseconds(50), [] { return g_hold_count == 0; });
}

void
codec_fence_record(void* cuda_stream) {
#if defined(NANOCODEC_CODEC_FENCE)
    if (codec_fence_on() && cuda_stream != nullptr) {
        codec_fence_record_impl(cuda_stream);
    }
#else
    (void)cuda_stream;
#endif
}

void
codec_fence_wait(void* cuda_stream) {
#if defined(NANOCODEC_CODEC_FENCE)
    if (!codec_fence_on() || cuda_stream == nullptr) {
        return;
    }
    CodecFence& f = codec_fence();
    const std::lock_guard<std::mutex> lock(f.mutex);
    for (auto& [st, ev] : f.events) {
        (void)st;
        (void)cuStreamWaitEvent(static_cast<CUstream>(cuda_stream), ev, 0);
    }
#else
    (void)cuda_stream;
#endif
}

bool
is_finite_audio(const std::vector<float>& audio) {
    for (float x : audio) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

NanoCodecModel::NanoCodecModel() : impl_(std::make_unique<Impl>()) {}

NanoCodecModel::~NanoCodecModel() {
    reset();
}

NanoCodecModel::NanoCodecModel(NanoCodecModel&& other) noexcept = default;

NanoCodecModel&
NanoCodecModel::operator=(NanoCodecModel&& other) noexcept {
    if (this != &other) {
        reset();
        impl_ = std::move(other.impl_);
    }
    return *this;
}

bool
NanoCodecModel::load(const std::string& path, bool force_cpu, bool verbose) {
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }
    reset();
    impl_->loaded = nc_model_load(path, impl_->model, force_cpu, verbose);
    if (!impl_->loaded) {
        reset();
    }
    return impl_->loaded;
}

void
NanoCodecModel::reset() {
    if (!impl_) {
        return;
    }
    nc_model_free(impl_->model);
    impl_->model = nc_model{};
    impl_->loaded = false;
}

bool
NanoCodecModel::loaded() const {
    return impl_ && impl_->loaded && impl_->model.ctx && impl_->model.backend;
}

bool
NanoCodecModel::onAccelerator() const {
    return loaded() && !ggml_backend_is_cpu(impl_->model.backend);
}

ggml_backend_t
NanoCodecModel::createComputeBackend() const {
    if (!onAccelerator()) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(impl_->model.backend);
    ggml_backend_t backend = dev ? ggml_backend_dev_init(dev, nullptr) : nullptr;
#if defined(GGML_USE_CUDA) && defined(NEMO_SPEECH_GGML_PATCHED)
    if (backend && ggml_backend_is_cuda(backend)) {
        ggml_backend_cuda_set_stream_priority(backend, -2);  // as the default codec backend
    }
#endif
    return backend;
}

const NanoCodecHParams&
NanoCodecModel::hparams() const {
    return impl_ ? impl_->model.hparams : empty_hparams();
}

int
NanoCodecModel::sampleRate() const {
    return hparams().sample_rate;
}

int
NanoCodecModel::samplesPerFrame() const {
    return hparams().samples_per_frame;
}

int
NanoCodecModel::numCodebooks() const {
    return hparams().num_codebooks;
}

int
NanoCodecModel::codebookSize() const {
    return hparams().codebook_size;
}

int
NanoCodecModel::decoderLeftContextFrames() const {
    return require_loaded(this) ? nc_decoder_left_context_frames(impl_->model) : 0;
}

int64_t
NanoCodecModel::decoderLeftContextSamples() const {
    return require_loaded(this) ? nc_decoder_left_context_samples(impl_->model) : 0;
}

NanoCodecStreamState::NanoCodecStreamState() : impl_(std::make_unique<Impl>()) {
    clear();
}

NanoCodecStreamState::~NanoCodecStreamState() = default;

NanoCodecStreamState::NanoCodecStreamState(NanoCodecStreamState&& other) noexcept = default;

NanoCodecStreamState&
NanoCodecStreamState::operator=(NanoCodecStreamState&& other) noexcept {
    if (this != &other) {
        impl_ = std::move(other.impl_);
    }
    return *this;
}

void
NanoCodecStreamState::clear() {
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }
    impl_->state.clear();
}

NanoCodecStreamGraph::NanoCodecStreamGraph() : impl_(std::make_unique<Impl>()) {}

NanoCodecStreamGraph::~NanoCodecStreamGraph() {
    reset();
}

NanoCodecStreamGraph::NanoCodecStreamGraph(NanoCodecStreamGraph&& other) noexcept = default;

NanoCodecStreamGraph&
NanoCodecStreamGraph::operator=(NanoCodecStreamGraph&& other) noexcept {
    if (this != &other) {
        reset();
        impl_ = std::move(other.impl_);
    }
    return *this;
}

void
NanoCodecStreamGraph::reset() {
    if (impl_) {
        nc_stream_decode_graph_free(impl_->graph);
    }
}

bool
NanoCodecStreamGraph::initialized() const {
    return impl_ && impl_->graph.ctx && impl_->graph.gf && impl_->graph.allocr &&
           impl_->graph.latent && impl_->graph.audio && impl_->graph.chunk_frames > 0;
}

int
NanoCodecStreamGraph::chunkFrames() const {
    return impl_ ? impl_->graph.chunk_frames : 0;
}

NanoCodecDecoder::NanoCodecDecoder(const NanoCodecModel& model) : model_(&model) {}

bool
NanoCodecDecoder::decode(
    const NanoCodecFrames& frames, int threads, std::vector<float>& audio,
    ggml_backend_t backend) const {
    if (!require_loaded(model_)) {
        return false;
    }
    return decode_eval(model_->impl_->model, frames, threads, audio, backend);
}

bool
NanoCodecDecoder::initStreamGraph(
    NanoCodecStreamState& state, int chunk_frames, NanoCodecStreamGraph& graph) const {
    if (!require_loaded(model_)) {
        return false;
    }
    if (!state.impl_) {
        state.impl_ = std::make_unique<NanoCodecStreamState::Impl>();
    }
    if (!graph.impl_) {
        graph.impl_ = std::make_unique<NanoCodecStreamGraph::Impl>();
    }
    return nc_stream_decode_graph_init(
        model_->impl_->model, state.impl_->state, chunk_frames, graph.impl_->graph);
}

bool
NanoCodecDecoder::decodeStream(
    NanoCodecStreamState& state, NanoCodecStreamGraph& graph, const NanoCodecFrames& frames,
    int threads, std::vector<float>& audio, ggml_backend_t backend) const {
    if (!require_loaded(model_) || !state.impl_ || !graph.impl_) {
        return false;
    }
    nc_stream_decode_graph& g = graph.impl_->graph;
    const nc_stream_state& s = state.impl_->state;
    if (g.state != &s || g.state_generation != s.generation) {
        // The graph was built for another (or since reallocated) state: rebind it.
        if (g.chunk_frames <= 0 ||
            !nc_stream_decode_graph_init(
                model_->impl_->model, state.impl_->state, g.chunk_frames, g)) {
            return false;
        }
    }
    return decode_eval_stream(
        model_->impl_->model, state.impl_->state, graph.impl_->graph, frames, threads, audio,
        backend);
}

bool
NanoCodecDecoder::decodeStreamAll(
    const NanoCodecFrames& frames, int chunk_frames, int threads, std::vector<float>& audio) const {
    if (!require_loaded(model_)) {
        return false;
    }
    return decode_eval_stream_all(model_->impl_->model, frames, chunk_frames, threads, audio);
}


// ---------------------------------------------------------------------------------------------
// NanoCodecBatchDecoder
// ---------------------------------------------------------------------------------------------
struct NanoCodecBatchDecoder::Impl {
    struct Job {
        int slot = -1;
        const NanoCodecFrames* frames = nullptr;
        std::vector<float>* audio = nullptr;
        bool done = false;
        bool ok = false;
    };
    // A worker: its own CUDA stream and graphs, and one allocator its graphs share (they run one
    // at a time on that worker). Workers decode different streams' chunks concurrently.
    struct Worker {
        int index = 0;
        ggml_backend_t backend = nullptr;
        ggml_gallocr_t allocr = nullptr;
        std::map<std::pair<int, int>, std::unique_ptr<nc_stream_decode_graph>>
            graphs;  // (batch, frames)
        std::thread thread;
    };

    const nc_model& model;
    int streams = 0;
    int max_batch = 0;
    nc_stream_state state;  // slots: streams, then max_batch spare (padding) slots per worker
    std::vector<std::unique_ptr<Worker>> workers;
    std::mutex mutex;        // pending, in_use, needs_reset, job flags
    std::mutex build_mutex;  // graph construction (it walks the shared state's layout)
    std::condition_variable work_cv;
    std::condition_variable done_cv;
    std::vector<Job*> pending;
    std::vector<char> in_use;
    std::vector<char> needs_reset;
    // Which of a slot's two arena rows holds its history (nc_stream_graph_io::slot_rw); a call
    // reads that row, writes the other and flips the parity. Only the worker running the slot's
    // call touches it (a slot is in at most one call at a time).
    std::vector<char> parity;
    bool stopping = false;

    Impl(const nc_model& m, std::vector<ggml_backend_t> backends, int n_streams, int n_batch)
        : model(m), streams(n_streams), max_batch(n_batch) {
        state.slots = streams + max_batch * (int)backends.size();
        in_use.assign((size_t)streams, 0);
        needs_reset.assign((size_t)state.slots, 0);
        parity.assign((size_t)state.slots, 0);
        for (size_t i = 0; i < backends.size(); ++i) {
            auto w = std::make_unique<Worker>();
            w->index = (int)i;
            w->backend = backends[i];
            w->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(w->backend));
            workers.push_back(std::move(w));
        }
        for (auto& w : workers) {
            Worker* raw = w.get();
            w->thread = std::thread([this, raw] { loop(*raw); });
        }
    }
    ~Impl() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        work_cv.notify_all();
        for (auto& w : workers)
            if (w->thread.joinable())
                w->thread.join();
        for (auto& w : workers) {
            for (auto& [key, g] : w->graphs) nc_stream_decode_graph_free(*g);
            w->graphs.clear();
        }
        state.release();
        for (auto& w : workers) {
            if (w->allocr)
                ggml_gallocr_free(w->allocr);
            if (w->backend)
                ggml_backend_free(w->backend);
        }
    }

    nc_stream_decode_graph* graphFor(Worker& w, int batch, int frames) {
        auto& g = w.graphs[{batch, frames}];
        if (!g) {
            g = std::make_unique<nc_stream_decode_graph>();
            std::lock_guard<std::mutex> lock(build_mutex);
            if (!nc_stream_batch_graph_init(model, state, batch, frames, w.backend, *g)) {
                w.graphs.erase({batch, frames});
                return nullptr;
            }
            static const bool trace = std::getenv("NEMO_SPEECH_BATCH_TRACE") != nullptr;
            if (trace)
                fprintf(
                    stderr, "BTRACE cgraph w=%d batch=%d frames=%d bytes=%zu\n", w.index, batch,
                    frames, ggml_gallocr_get_buffer_size(g->allocr, 0));
        }
        return g.get();
    }

    // Zero a slot's rows of every cache arena (no batch reads the slot: it was just acquired).
    void resetSlot(Worker& w, int slot) {
        parity[(size_t)slot] = 0;
        if (!state.allocated())
            return;  // allocation zeroes everything
        for (auto* caches : {&state.conv_caches, &state.deconv_tails}) {
            for (ggml_tensor* t : *caches) {
                if (!t)
                    continue;
                // both of the slot's rows (slot and slot + slots)
                ggml_backend_tensor_memset(t, 0, (size_t)slot * t->nb[1], t->nb[1]);
                ggml_backend_tensor_memset(
                    t, 0, (size_t)(slot + state.slots) * t->nb[1], t->nb[1]);
            }
        }
        (void)w;
    }

    static int bucketFor(int n) {
        // powers of two up to 4, then multiples of 4: little padding, few graphs
        if (n <= 4) {
            int b = 1;
            while (b < n) b *= 2;
            return b;
        }
        return (n + 3) / 4 * 4;
    }

    // Decode jobs [first, first + n) of one frame count as one batched call on worker w.
    void run(Worker& w, std::vector<Job*>& jobs, size_t first, int n, int frames) {
        static const bool trace = std::getenv("NEMO_SPEECH_BATCH_TRACE") != nullptr;
        const int64_t t_begin = trace ? ggml_time_us() : 0;
        int64_t t_launch = 0, t_gpu = 0;
        const int bucket = bucketFor(n);
        nc_stream_decode_graph* g = graphFor(w, bucket, frames);
        if (!g) {
            return;  // every job stays not ok
        }
        {
            std::vector<int> resets;
            {
                std::lock_guard<std::mutex> lock(mutex);
                for (int b = 0; b < n; ++b) {
                    const int slot = jobs[first + (size_t)b]->slot;
                    if (needs_reset[(size_t)slot]) {
                        needs_reset[(size_t)slot] = 0;
                        resets.push_back(slot);
                    }
                }
            }
            for (int slot : resets) resetSlot(w, slot);
        }
        const nc_hparams& h = model.hparams;
        const size_t per_stream = (size_t)frames * h.latent_dim;
        std::vector<int32_t> rows((size_t)bucket);    // read rows
        std::vector<int64_t> rows64((size_t)bucket);  // write rows
        std::vector<int32_t> rw((size_t)bucket * 2);  // read rows, then write rows
        std::vector<int> slots((size_t)bucket);
        std::vector<float> one;
        std::fill(g->latent_data.begin(), g->latent_data.end(), 0.0f);
        for (int b = 0; b < bucket; ++b) {
            // padding rows use this worker's own spare slots
            const int slot =
                b < n ? jobs[first + (size_t)b]->slot : streams + w.index * max_batch + b;
            const int cur = parity[(size_t)slot] ? slot + state.slots : slot;
            const int next = parity[(size_t)slot] ? slot : slot + state.slots;
            slots[(size_t)b] = slot;
            rows[(size_t)b] = cur;
            rows64[(size_t)b] = next;
            rw[(size_t)b] = cur;
            rw[(size_t)(bucket + b)] = next;
            if (b < n) {
                try {
                    dequantize_tokens_padded(h, *jobs[first + (size_t)b]->frames, frames, one);
                }
                catch (const std::exception& e) {
                    fprintf(stderr, "failed to dequantize tokens: %s\n", e.what());
                    return;
                }
                std::copy(
                    one.begin(), one.begin() + (ptrdiff_t)per_stream,
                    g->latent_data.begin() + (ptrdiff_t)(b * per_stream));
            }
        }
        // an index input the graph no longer reads (every write-back scattered by channel rows)
        // has no buffer
        if (g->io.slot_rows->buffer)
            ggml_backend_tensor_set(g->io.slot_rows, rows.data(), 0, rows.size() * sizeof(int32_t));
        if (g->io.slot_rows64->buffer)
            ggml_backend_tensor_set(
                g->io.slot_rows64, rows64.data(), 0, rows64.size() * sizeof(int64_t));
        if (g->io.slot_rw->buffer)
            ggml_backend_tensor_set(g->io.slot_rw, rw.data(), 0, rw.size() * sizeof(int32_t));
        for (const auto& [C, idx] : g->io.scatter_rows) {
            std::vector<int64_t> v((size_t)(C * bucket));
            for (int b = 0; b < bucket; ++b)
                for (int64_t c = 0; c < C; ++c)
                    v[(size_t)(b * C + c)] = rows64[(size_t)b] * C + c;
            ggml_backend_tensor_set(idx, v.data(), 0, v.size() * sizeof(int64_t));
        }
        ggml_backend_tensor_set(
            g->latent, g->latent_data.data(), 0, g->latent_data.size() * sizeof(float));
        ggml_status status = GGML_STATUS_FAILED;
        {
            const ggml_nvtx::range nvtx_compute("nanocodec_batch_graph_compute");
            ::nemo_speech::tts::nanocodec::codec_hold_wait();
            t_launch = trace ? ggml_time_us() : 0;
            status = ggml_backend_graph_compute_async(w.backend, g->gf);
            if (status == GGML_STATUS_SUCCESS) {
#if defined(NANOCODEC_CODEC_FENCE)
                if (codec_fence_on() && ggml_backend_is_cuda(w.backend))
                    codec_fence_record_impl(ggml_backend_cuda_get_stream(w.backend));
#endif
                ggml_backend_synchronize(w.backend);
            }
            t_gpu = trace ? ggml_time_us() : 0;
        }
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(
                stderr, "NanoCodec batch graph compute failed: %s\n",
                ggml_status_to_string(status));
            return;
        }
        for (int slot : slots) parity[(size_t)slot] ^= 1;  // the next histories are current
        ggml_backend_tensor_get(
            g->audio, g->audio_data.data(), 0, g->audio_data.size() * sizeof(float));
        for (int b = 0; b < n; ++b) {
            Job& job = *jobs[first + (size_t)b];
            std::vector<float> stream(
                g->audio_data.begin() + (ptrdiff_t)(b * g->output_samples),
                g->audio_data.begin() + (ptrdiff_t)((b + 1) * g->output_samples));
            if (!require_finite_audio(stream)) {
                std::lock_guard<std::mutex> lock(mutex);
                needs_reset[(size_t)job.slot] = 1;  // the graph already wrote this chunk's history
                continue;
            }
            const size_t keep = std::min(stream.size(), job.frames->size() * g->samples_per_frame);
            job.audio->assign(stream.begin(), stream.begin() + (ptrdiff_t)keep);
            job.ok = true;
        }
        if (trace) {
            fprintf(
                stderr,
                "BTRACE cbatch t=%lld n=%d bucket=%d frames=%d prep=%lld gpu=%lld post=%lld w=%d\n",
                (long long)t_begin, n, bucket, frames, (long long)(t_launch - t_begin),
                (long long)(t_gpu - t_launch), (long long)(ggml_time_us() - t_gpu), w.index);
        }
    }

    void finish(std::vector<Job*>& jobs, size_t i, size_t j) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (size_t k = i; k < j; ++k) jobs[k]->done = true;
        }
        done_cv.notify_all();
    }

    void loop(Worker& w) {
        for (;;) {
            std::vector<Job*> jobs;
            {
                // one call's worth: up to max_batch jobs of the oldest job's frame count, so the
                // other workers take the rest concurrently
                std::unique_lock<std::mutex> lock(mutex);
                work_cv.wait(lock, [&] { return stopping || !pending.empty(); });
                if (stopping && pending.empty())
                    return;
                const size_t frames = pending.front()->frames->size();
                std::vector<Job*> rest;
                for (Job* job : pending) {
                    if (job->frames->size() == frames && (int)jobs.size() < max_batch)
                        jobs.push_back(job);
                    else
                        rest.push_back(job);
                }
                pending.swap(rest);
                if (!pending.empty())
                    work_cv.notify_one();
            }
            // group by frame count (first chunks are shorter), keeping arrival order in a group
            std::stable_sort(jobs.begin(), jobs.end(), [](const Job* a, const Job* b) {
                return a->frames->size() < b->frames->size();
            });
            for (size_t i = 0; i < jobs.size();) {
                const int frames = (int)jobs[i]->frames->size();
                size_t j = i;
                while (j < jobs.size() && (int)jobs[j]->frames->size() == frames &&
                       (int)(j - i) < max_batch)
                    ++j;
                if (frames > 0) {
                    run(w, jobs, i, (int)(j - i), frames);
                } else {
                    for (size_t k = i; k < j; ++k) {
                        jobs[k]->audio->clear();
                        jobs[k]->ok = true;
                    }
                }
                finish(jobs, i, j);  // released as soon as its own group is done
                i = j;
            }
        }
    }
};

NanoCodecBatchDecoder::NanoCodecBatchDecoder(
    const NanoCodecModel& model, int streams, int max_batch) {
    if (!model.loaded() || streams <= 0 || max_batch <= 0) {
        return;
    }
    // NEMO_SPEECH_TTS_CODEC_BATCH_WORKERS: concurrent batched calls (own CUDA streams). Default 1:
    // with calls capped at 16 streams one worker keeps up; on GB10 2-4 workers measured slightly
    // slower (the GPU, not the worker, is then the limit).
    int n_workers = 1;
    if (const char* v = std::getenv("NEMO_SPEECH_TTS_CODEC_BATCH_WORKERS"))
        n_workers = std::max(1, std::min(8, std::atoi(v)));
    std::vector<ggml_backend_t> backends;
#if defined(GGML_USE_CUDA) && defined(NEMO_SPEECH_GGML_PATCHED)
    for (int i = 0; i < n_workers; ++i) {
        ggml_backend_t backend = model.createComputeBackend();
        if (!backend || !ggml_backend_is_cuda(backend)) {
            if (backend)
                ggml_backend_free(backend);
            for (ggml_backend_t b : backends) ggml_backend_free(b);
            return;  // batched graphs run on CUDA only
        }
        backends.push_back(backend);
    }
#else
    return;  // batched graphs need CUDA and the patched ggml ops; callers decode per stream
#endif
    // Jobs per batched call (NEMO_SPEECH_TTS_CODEC_BATCH_MAX, default 8). Measured on GB10 (Q8_0,
    // 16-64 concurrent streams) 8 beat 4 and 16: smaller calls return chunks sooner, larger ones
    // only add memory (every (calls, frames) graph keeps its own activation buffer, ~30 MB per
    // stream for 4 frames).
    int call_max = 8;
    if (const char* v = std::getenv("NEMO_SPEECH_TTS_CODEC_BATCH_MAX"))
        call_max = std::max(1, std::atoi(v));
    call_max = std::min(call_max, max_batch);
    // padded batches (bucketFor) stay within each worker's spare slots
    impl_ = std::make_unique<Impl>(
        model.impl_->model, backends, streams, std::max(4, (call_max + 3) / 4 * 4));
}

NanoCodecBatchDecoder::~NanoCodecBatchDecoder() = default;

bool
NanoCodecBatchDecoder::ok() const {
    return impl_ != nullptr;
}

int
NanoCodecBatchDecoder::acquire() {
    if (!impl_)
        return -1;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    for (int i = 0; i < impl_->streams; ++i) {
        if (!impl_->in_use[(size_t)i]) {
            impl_->in_use[(size_t)i] = 1;
            impl_->needs_reset[(size_t)i] = 1;
            return i;
        }
    }
    return -1;
}

void
NanoCodecBatchDecoder::release(int slot) {
    if (!impl_ || slot < 0 || slot >= impl_->streams)
        return;
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->in_use[(size_t)slot] = 0;
}

bool
NanoCodecBatchDecoder::decode(int slot, const NanoCodecFrames& frames, std::vector<float>& audio) {
    if (!impl_ || slot < 0 || slot >= impl_->streams)
        return false;
    Impl::Job job;
    job.slot = slot;
    job.frames = &frames;
    job.audio = &audio;
    std::unique_lock<std::mutex> lock(impl_->mutex);
    impl_->pending.push_back(&job);
    impl_->work_cv.notify_one();
    impl_->done_cv.wait(lock, [&] { return job.done; });
    return job.ok;
}

}  // namespace nemo_speech::tts::nanocodec
