// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Unit tests for multitalker Parakeet support:
//   1. Exact sequential SpeakerKernel math vs C++ reference.
//   2. Strict GGUF multitalker metadata & tensor validation.
//   3. Single-speaker default [1, 0], 0-speaker silence skip (cache preservation),
//      and 2-speaker overlap isolation (zero crosstalk between speaker slots).
//   4. Recognizer + C ABI error handling (enable_speaker_diarization=true without
//      DiarModel -> INVALID_ARGUMENT) and default R=13 resolution.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "encoder/fastconformer.h"
#include "model.h"
#include "nemo_speech/asr.h"
#include "recognizer.h"
#include "runner.h"
#include "runtime.h"
#include "vad/silero_vad.h"

#ifdef TEST_MULTITALKER_GRPC
#include "grpc_asr.h"
#endif

namespace fs = std::filesystem;
using namespace nemo_speech::asr;

namespace {

int
fail(const char* msg) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    return 1;
}

float
det_val(int seed, int idx, float scale = 0.1f) {
    // Deterministic pseudo-random float in [-scale, scale].
    uint32_t x = static_cast<uint32_t>(seed) * 73856093u ^ static_cast<uint32_t>(idx) * 19349663u;
    x ^= x >> 13;
    x *= 0x5bd1e995u;
    x ^= x >> 15;
    const float u = static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f;
    return u * scale;
}

ggml_tensor*
add_tensor(
    ggml_context* ctx, gguf_context* gguf, const std::string& name,
    std::initializer_list<int64_t> shape, ggml_type type, int seed, float scale = 0.1f) {
    auto* tensor = ggml_new_tensor(ctx, type, static_cast<int>(shape.size()), shape.begin());
    ggml_set_name(tensor, name.c_str());
    for (int i = 0; i < ggml_nelements(tensor); ++i) {
        const float value = det_val(seed, i, scale);
        if (type == GGML_TYPE_F16)
            static_cast<ggml_fp16_t*>(tensor->data)[i] = ggml_fp32_to_fp16(value);
        else
            static_cast<float*>(tensor->data)[i] = value;
    }
    gguf_add_tensor(gguf, tensor);
    return tensor;
}

ggml_runtime::Params
cpu_params() {
    ggml_runtime::Params params;
    params.use_gpu = false;
    params.n_threads = 2;
    params.pe_bin_path = const_cast<char*>("");
    return params;
}

RecognizerConfig
short_chunks() {
    RecognizerConfig cfg;
    cfg.streaming.rnnt_right_context = 1;
    return cfg;
}

AsrRequestOptions
timed_words() {
    AsrRequestOptions options;
    options.enable_word_time_offsets = true;
    return options;
}

std::vector<float>
tone(size_t samples, float amplitude = 0.25f) {
    std::vector<float> audio(samples);
    for (size_t i = 0; i < samples; ++i)
        audio[i] =
            amplitude * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 16000.0f);
    return audio;
}

std::vector<float>
speaker_activity(int speakers, float probability = 0.9f) {
    std::vector<float> probs(40 * 4);
    for (int frame = 0; frame < 40; ++frame)
        std::fill_n(probs.begin() + frame * 4, speakers, probability);
    return probs;
}

template <typename Error, typename Fn>
bool
throws(Fn check, const char* message = "") {
    try {
        check();
    }
    catch (const Error& error) {
        return std::strstr(error.what(), message) != nullptr;
    }
    return false;
}

struct SyntheticMtOpts {
    std::string spk_kernel_type = "ff";
    std::vector<uint32_t> spk_kernel_layers = {0};
    bool add_bg_spk_kernel = true;
    bool omit_bg_weight = false;
    bool cache_supported = true;
    int d_model = 16;
    int n_layers = 1;
    int n_heads = 2;
    int d_ff = 32;
    int conv_kernel = 3;
    int feat_in = 16;
    int sub_channels = 4;
    int vocab_size = 6;  // 5 pieces + 1 blank
    int pred_hidden = 8;
    int pred_layers = 1;
    int joint_dim = 8;
};

bool
write_synthetic_multitalker_gguf(const std::string& path, const SyntheticMtOpts& o) {
    gguf_context_ptr gctx(gguf_init_empty());
    ggml_init_params ip = {64ull * 1024 * 1024, nullptr, false};
    ggml_context_ptr ctx(ggml_init(ip));

    gguf_set_val_str(gctx.get(), "general.architecture", "asr");
    gguf_set_val_str(gctx.get(), "general.name", "synthetic-multitalker");
    gguf_set_val_str(gctx.get(), "asr.head_type", "rnnt");

    gguf_set_val_u32(gctx.get(), "asr.encoder.d_model", static_cast<uint32_t>(o.d_model));
    gguf_set_val_u32(gctx.get(), "asr.encoder.n_layers", static_cast<uint32_t>(o.n_layers));
    gguf_set_val_u32(gctx.get(), "asr.encoder.n_heads", static_cast<uint32_t>(o.n_heads));
    gguf_set_val_u32(gctx.get(), "asr.encoder.d_ff", static_cast<uint32_t>(o.d_ff));
    gguf_set_val_u32(
        gctx.get(), "asr.encoder.conv_kernel_size", static_cast<uint32_t>(o.conv_kernel));
    gguf_set_val_u32(gctx.get(), "asr.encoder.subsampling_factor", 8);
    gguf_set_val_u32(
        gctx.get(), "asr.encoder.subsampling_conv_channels", static_cast<uint32_t>(o.sub_channels));
    gguf_set_val_u32(gctx.get(), "asr.encoder.feat_in", static_cast<uint32_t>(o.feat_in));
    gguf_set_val_u32(gctx.get(), "asr.encoder.pos_emb_max_len", 256);
    gguf_set_val_bool(gctx.get(), "asr.encoder.xscaling", true);
    gguf_set_val_bool(gctx.get(), "asr.encoder.use_bias", true);
    gguf_set_val_str(gctx.get(), "asr.encoder.conv_norm", "layer_norm");
    gguf_set_val_str(gctx.get(), "asr.encoder.conv_context", "causal");
    gguf_set_val_str(gctx.get(), "asr.encoder.att_context_style", "chunked_limited");
    gguf_set_val_bool(gctx.get(), "asr.encoder.cache_supported", o.cache_supported);
    gguf_set_val_u32(gctx.get(), "asr.encoder.train_left_ctx", 8);
    gguf_set_val_u32(gctx.get(), "asr.encoder.train_right_ctx", 13);
    gguf_set_val_i32(gctx.get(), "asr.encoder.offline_left_ctx", 8);
    gguf_set_val_i32(gctx.get(), "asr.encoder.offline_right_ctx", 13);

    gguf_set_val_bool(gctx.get(), "asr.multitalker.enabled", true);
    gguf_set_val_str(gctx.get(), "asr.multitalker.spk_kernel_type", o.spk_kernel_type.c_str());
    gguf_set_arr_data(
        gctx.get(), "asr.multitalker.spk_kernel_layers", GGUF_TYPE_UINT32,
        o.spk_kernel_layers.data(), o.spk_kernel_layers.size());
    gguf_set_val_bool(gctx.get(), "asr.multitalker.add_bg_spk_kernel", o.add_bg_spk_kernel);
    gguf_set_val_u32(gctx.get(), "asr.multitalker.num_speakers", 4);

    gguf_set_val_u32(gctx.get(), "asr.preprocessor.sample_rate", 16000);
    gguf_set_val_f32(gctx.get(), "asr.preprocessor.window_size", 0.025f);
    gguf_set_val_f32(gctx.get(), "asr.preprocessor.window_stride", 0.01f);
    gguf_set_val_u32(gctx.get(), "asr.preprocessor.n_fft", 512);
    gguf_set_val_u32(gctx.get(), "asr.preprocessor.features", static_cast<uint32_t>(o.feat_in));
    gguf_set_val_str(gctx.get(), "asr.preprocessor.normalize", "per_feature");
    gguf_set_val_f32(gctx.get(), "asr.preprocessor.preemph", 0.97f);
    gguf_set_val_f32(gctx.get(), "asr.preprocessor.dither", 0.0f);
    gguf_set_val_bool(gctx.get(), "asr.preprocessor.stft_center_window", true);
    gguf_set_val_bool(gctx.get(), "asr.preprocessor.hann_periodic", false);
    gguf_set_val_bool(gctx.get(), "asr.preprocessor.mask_invalid_frames", true);

    gguf_set_val_u32(gctx.get(), "asr.rnnt.vocab_size", static_cast<uint32_t>(o.vocab_size));
    gguf_set_val_u32(gctx.get(), "asr.rnnt.blank_id", static_cast<uint32_t>(o.vocab_size - 1));
    gguf_set_val_u32(gctx.get(), "asr.rnnt.pred_embed_dim", static_cast<uint32_t>(o.pred_hidden));
    gguf_set_val_u32(gctx.get(), "asr.rnnt.pred_hidden", static_cast<uint32_t>(o.pred_hidden));
    gguf_set_val_u32(gctx.get(), "asr.rnnt.pred_num_layers", static_cast<uint32_t>(o.pred_layers));
    gguf_set_val_u32(gctx.get(), "asr.rnnt.joint_dim", static_cast<uint32_t>(o.joint_dim));
    gguf_set_val_u32(gctx.get(), "asr.rnnt.max_symbols_per_step", 2);

    const char* vocab[] = {
        "\xE2\x96\x81hello", "\xE2\x96\x81world", "\xE2\x96\x81yes", "\xE2\x96\x81no",
        "\xE2\x96\x81ok"};
    gguf_set_val_str(gctx.get(), "asr.tokenizer.type", "sentencepiece_bpe");
    gguf_set_arr_str(gctx.get(), "asr.tokenizer.vocab", vocab, 5);

    int seed = 1;
    auto tensor = [&](const std::string& name, std::initializer_list<int64_t> shape,
                      ggml_type type = GGML_TYPE_F32, float scale = 0.1f) {
        return add_tensor(ctx.get(), gctx.get(), name, shape, type, seed++, scale);
    };
    auto linear = [&](const std::string& name, int in, int out, bool with_bias = true,
                      float scale = 0.1f) {
        tensor(name + ".weight", {in, out}, GGML_TYPE_F32, scale);
        if (with_bias)
            tensor(name + ".bias", {out}, GGML_TYPE_F32, scale);
    };
    auto conv = [&](int layer, int kernel, int inputs) {
        const std::string name = "encoder.pre_encode.conv." + std::to_string(layer);
        tensor(name + ".weight", {kernel, kernel, inputs, o.sub_channels}, GGML_TYPE_F16);
        tensor(name + ".bias", {o.sub_channels});
    };

    tensor("encoder.pos_enc.pe", {o.d_model, 2 * 256 - 1});
    conv(0, 3, 1);
    for (int layer : {2, 5}) {
        conv(layer, 3, 1);
        conv(layer + 1, 1, o.sub_channels);
    }
    int sub_features = o.feat_in;
    for (int i = 0; i < 3; ++i) sub_features = sub_features / 2 + 1;
    linear("encoder.pre_encode.out", o.sub_channels * sub_features, o.d_model);

    const int d_k = o.d_model / o.n_heads;
    for (int layer = 0; layer < o.n_layers; ++layer) {
        const std::string p = "encoder.layers." + std::to_string(layer) + ".";
        for (const char* norm :
             {"norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2",
              "norm_out"}) {
            tensor(p + norm + ".weight", {o.d_model});
            tensor(p + norm + ".bias", {o.d_model});
        }
        for (const char* ff : {"feed_forward1", "feed_forward2"}) {
            linear(p + ff + ".linear1", o.d_model, o.d_ff);
            linear(p + ff + ".linear2", o.d_ff, o.d_model);
        }
        for (const char* attn : {"linear_q", "linear_k", "linear_v", "linear_out"})
            linear(p + "self_attn." + attn, o.d_model, o.d_model);
        linear(p + "self_attn.linear_pos", o.d_model, o.d_model, false);
        tensor(p + "self_attn.pos_bias_u", {d_k, o.n_heads});
        tensor(p + "self_attn.pos_bias_v", {d_k, o.n_heads});
        linear(p + "conv.pointwise_conv1", o.d_model, 2 * o.d_model);
        tensor(p + "conv.depthwise_conv.weight", {o.conv_kernel, 1, o.d_model});
        tensor(p + "conv.depthwise_conv.bias", {o.d_model});
        tensor(p + "conv.batch_norm.weight", {o.d_model});
        tensor(p + "conv.batch_norm.bias", {o.d_model});
        linear(p + "conv.pointwise_conv2", o.d_model, o.d_model);
    }
    for (uint32_t layer : o.spk_kernel_layers) {
        if (layer > static_cast<uint32_t>(o.n_layers))
            continue;
        const std::string index = std::to_string(layer);
        const std::string fg = "spk_kernels." + index;
        linear(fg + ".0", o.d_model, o.d_model, true, 0.3f);
        linear(fg + ".3", o.d_model, o.d_model, true, 0.3f);
        if (o.add_bg_spk_kernel) {
            const std::string bg = "bg_spk_kernels." + index;
            linear(bg + ".0", o.d_model, o.d_model, true, 0.3f);
            if (!o.omit_bg_weight)
                tensor(bg + ".3.weight", {o.d_model, o.d_model}, GGML_TYPE_F32, 0.3f);
            tensor(bg + ".3.bias", {o.d_model}, GGML_TYPE_F32, 0.3f);
        }
    }

    tensor("decoder.prediction.embed.weight", {o.pred_hidden, o.vocab_size});
    for (int layer = 0; layer < o.pred_layers; ++layer) {
        for (const char* part : {"ih", "hh"}) {
            const std::string name = std::string("decoder.prediction.dec_rnn.lstm.") + part + "_l" +
                                     std::to_string(layer);
            linear(name, o.pred_hidden, 4 * o.pred_hidden);
        }
    }
    linear("joint.enc", o.d_model, o.joint_dim);
    linear("joint.pred", o.pred_hidden, o.joint_dim);
    linear("joint.joint_net.2", o.joint_dim, o.vocab_size);
    return gguf_write_to_file(gctx.get(), path.c_str(), false);
}

// Standalone test module exercising sequential residual SpeakerKernel injection:
//   x1 = x + f_spk(x * m_spk)
//   x2 = x1 + f_bg(x1 * m_bg)
class SequentialSpeakerKernelHarness : public ggml_runtime::Module {
   public:
    explicit SequentialSpeakerKernelHarness(int d_model)
        : fg_("spk_kernels.0", d_model, true), bg_("bg_spk_kernels.0", d_model, true) {}

    void define_tensors(ggml_runtime::Session* s) override {
        fg_.define_tensors(s);
        bg_.define_tensors(s);
    }

    ggml_runtime::TensorBag build_graph(
        ggml_runtime::Session* s, ggml_runtime::TensorBag input,
        ggml_runtime::TensorContainer* tc) override {
        auto x = input.get_tensor(0);
        auto targets = input.get_tensor(1);  // [2, T, B]
        auto bf = tc->get_ctx_of_buffer_type(x.buft);
        const int64_t T = targets.tensor->ne[1];
        const int64_t B = targets.tensor->ne[2];
        const size_t es = ggml_element_size(targets.tensor);
        auto get_mask = [&](size_t offset) {
            auto* view = ggml_view_4d(
                bf.ctx, targets.tensor, 1, T, B, 1, targets.tensor->nb[1], targets.tensor->nb[2],
                targets.tensor->nb[3], offset);
            return ggml_cont(bf.ctx, view);
        };
        const auto foreground = fg_.add_residual(s, x, tc, get_mask(0), true);
        ggml_runtime::TensorBag out;
        out.add_tensor(bg_.add_residual(s, foreground, tc, get_mask(es), false));
        return out;
    }

    void set_data(ggml_runtime::Session* s) override {
        fg_.set_data(s);
        bg_.set_data(s);
    }

   private:
    SpeakerKernelModule fg_;
    SpeakerKernelModule bg_;
};

std::vector<double>
ref_linear(const std::vector<double>& x, const float* w, const float* b, int D) {
    // ggml weight layout: ne[0]=in=D, ne[1]=out=D => W[out * D + in]
    std::vector<double> y(D, 0.0);
    for (int o = 0; o < D; ++o) {
        double acc = b[o];
        for (int i = 0; i < D; ++i) acc += static_cast<double>(w[o * D + i]) * x[i];
        y[o] = acc;
    }
    return y;
}

std::vector<double>
ref_ff(
    const std::vector<double>& x, const float* w0, const float* b0, const float* w3,
    const float* b3, int D) {
    auto h = ref_linear(x, w0, b0, D);
    for (double& v : h) v = v > 0.0 ? v : 0.0;
    return ref_linear(h, w3, b3, D);
}

int
test_speaker_kernel_math(const fs::path& dir) {
    const int D = 8;
    const int T = 4;
    const int B = 2;
    const std::string path = (dir / "spk_kernel_only.gguf").string();

    // Write tiny GGUF with known speaker kernel weights.
    std::vector<float> fg_w0(D * D), fg_b0(D), fg_w3(D * D), fg_b3(D);
    std::vector<float> bg_w0(D * D), bg_b0(D), bg_w3(D * D), bg_b3(D);
    {
        gguf_context_ptr gctx(gguf_init_empty());
        ggml_init_params ip = {4ull * 1024 * 1024, nullptr, false};
        ggml_context_ptr ctx(ggml_init(ip));
        auto fill = [&](const char* name, std::initializer_list<int64_t> shape,
                        std::vector<float>& dst, int seed) {
            ggml_tensor* t =
                add_tensor(ctx.get(), gctx.get(), name, shape, GGML_TYPE_F32, seed, 0.5f);
            std::memcpy(dst.data(), t->data, dst.size() * sizeof(float));
        };
        fill("spk_kernels.0.0.weight", {D, D}, fg_w0, 10);
        fill("spk_kernels.0.0.bias", {D}, fg_b0, 11);
        fill("spk_kernels.0.3.weight", {D, D}, fg_w3, 12);
        fill("spk_kernels.0.3.bias", {D}, fg_b3, 13);
        fill("bg_spk_kernels.0.0.weight", {D, D}, bg_w0, 20);
        fill("bg_spk_kernels.0.0.bias", {D}, bg_b0, 21);
        fill("bg_spk_kernels.0.3.weight", {D, D}, bg_w3, 22);
        fill("bg_spk_kernels.0.3.bias", {D}, bg_b3, 23);
        if (!gguf_write_to_file(gctx.get(), path.c_str(), false))
            return fail("failed to write speaker kernel GGUF");
    }

    ggml_runtime::BackendManager bm(cpu_params());
    ggml_runtime::GGUFLoader loader(path);
    SequentialSpeakerKernelHarness mod(D);
    ggml_runtime::Session session(bm, &mod, &loader);
    session.setup();

    std::vector<float> x(static_cast<size_t>(D) * T * B);
    for (size_t i = 0; i < x.size(); ++i) x[i] = det_val(99, static_cast<int>(i), 1.0f);

    // [2, T, B]: masks cover (1,0), (1,1), (0,1), (0,0) across both batch items.
    std::vector<float> spk_targets = {
        // b=0
        1.0f,
        0.0f,
        1.0f,
        1.0f,
        0.0f,
        1.0f,
        0.0f,
        0.0f,
        // b=1
        0.0f,
        1.0f,
        1.0f,
        1.0f,
        1.0f,
        0.0f,
        0.0f,
        0.0f,
    };
    std::vector<float> actual(x.size(), 0.0f);
    std::vector<ggml_runtime::Session::Input> inputs = {
        {"x", GGML_TYPE_F32, x.data(), {D, T, B, 1}},
        {FastConformerEncoder::kSpkTargetsInput, GGML_TYPE_F32, spk_targets.data(), {2, T, B}},
    };
    std::vector<ggml_runtime::Session::Output> outputs = {
        {0, "", actual.data(), actual.size() * sizeof(float)},
    };
    session.run(inputs, outputs);

    double max_err = 0.0;
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            const float m_spk = spk_targets[(b * T + t) * 2 + 0];
            const float m_bg = spk_targets[(b * T + t) * 2 + 1];
            std::vector<double> xv(D), x_fg(D);
            for (int d = 0; d < D; ++d) {
                xv[d] = x[(b * T + t) * D + d];
                x_fg[d] = xv[d] * m_spk;
            }
            auto f_spk = ref_ff(x_fg, fg_w0.data(), fg_b0.data(), fg_w3.data(), fg_b3.data(), D);
            std::vector<double> x1(D), x_bg(D);
            for (int d = 0; d < D; ++d) {
                x1[d] = xv[d] + f_spk[d];
                x_bg[d] = x1[d] * m_bg;
            }
            auto f_bg = ref_ff(x_bg, bg_w0.data(), bg_b0.data(), bg_w3.data(), bg_b3.data(), D);
            for (int d = 0; d < D; ++d) {
                const double ref = x1[d] + f_bg[d];
                const double got = actual[(b * T + t) * D + d];
                if (!std::isfinite(ref) || !std::isfinite(got)) {
                    std::fprintf(stderr, "[FAIL] speaker kernel produced non-finite value\n");
                    return 1;
                }
                max_err = std::max(max_err, std::abs(ref - got));
            }
        }
    }
    if (max_err > 1e-5) {
        std::fprintf(stderr, "[FAIL] speaker kernel max_err=%.8f > 1e-5\n", max_err);
        return 1;
    }
    std::fprintf(stdout, "[PASS] test_speaker_kernel_math (max_err=%.2e)\n", max_err);
    return 0;
}

int
test_metadata_validation(const fs::path& dir) {
    ggml_runtime::BackendManager bm(cpu_params());

    struct InvalidModel {
        const char* name;
        SyntheticMtOpts options;
        const char* error;
    };
    SyntheticMtOpts bad_type;
    bad_type.spk_kernel_type = "conv";
    SyntheticMtOpts bad_layer;
    bad_layer.spk_kernel_layers = {5};
    SyntheticMtOpts missing_background;
    missing_background.omit_bg_weight = true;
    SyntheticMtOpts offline_only;
    offline_only.cache_supported = false;
    for (const InvalidModel& model :
         {InvalidModel{"bad_type", bad_type, "spk_kernel_type"},
          InvalidModel{"bad_layer", bad_layer, "out of range"},
          InvalidModel{"missing_bg", missing_background, "bg_spk_kernels"},
          InvalidModel{"offline", offline_only, "requires a cache-aware RNNT"}}) {
        const auto path = (dir / (std::string(model.name) + ".gguf")).string();
        if (!write_synthetic_multitalker_gguf(path, model.options))
            return fail(model.name);
        if (!throws<std::runtime_error>([&] { AsrModel::load(bm, path); }, model.error))
            return fail(model.error);
    }

    std::fprintf(stdout, "[PASS] test_metadata_validation\n");
    return 0;
}

int
test_runner_masking_silence_and_overlap(const std::string& model_path) {
    ggml_runtime::BackendManager bm(cpu_params());
    auto base_model = AsrModel::load(bm, model_path);
    if (!base_model->is_multitalker())
        return fail("loaded synthetic multitalker model did not report is_multitalker()");
    auto* rnnt = static_cast<RnntModel*>(base_model.get());

    // Synthetic 1.2s audio (19200 samples @ 16kHz -> ~120 mel frames -> ~7 chunks at R=1, T_enc=2).
    std::vector<float> audio(19200);
    for (size_t i = 0; i < audio.size(); ++i)
        audio[i] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 16000.0f);

    auto cfg = short_chunks();

    // (a) Single-speaker mode (Sortformer omitted -> [1.0, 0.0], speaker_tag=0)
    {
        MultiTalkerStreamRunner runner(rnnt, cfg, nullptr);
        auto opts = timed_words();
        opts.enable_speaker_diarization = false;
        runner.set_request_options(opts);
        runner.feed_audio(audio.data(), audio.size());
        (void)runner.step();
        auto fin = runner.finalize();
        if (runner.chunks_processed() <= 0)
            return fail("single-speaker mode processed 0 chunks");
        if (runner.chunks_skipped_silence() != 0)
            return fail("single-speaker mode should not skip silence");
        if (!runner.slot_allocated(0) || runner.slot_allocated(1))
            return fail("single-speaker mode should allocate only slot 0");
        for (const auto& w : fin.words) {
            if (w.speaker_tag != 0)
                return fail("single-speaker mode must emit speaker_tag=0");
        }
    }

    // (b) 0-speaker silence skip & cache preservation
    {
        MultiTalkerStreamRunner runner(rnnt, cfg, nullptr);
        auto opts = timed_words();
        runner.set_request_options(opts);
        // 40 frames x 4 speakers: only frames 0..1 active for spk 0; frames 2..39 all 0.0.
        // With T_enc=2 and buffer_size=2 (4 frames):
        //   chunk 0 (frames 0..1): active -> cache_filled=2
        //   chunk 1 (frames 2..3): trailing 4 frames [0..3] still see frame 0..1 -> active ->
        //   cache_filled=4 chunk 2+ (frames 4..): trailing 4 frames all 0.0 -> 0 active -> SKIPPED,
        //   cache_filled stays 4!
        std::vector<float> probs(40 * 4, 0.0f);
        probs[0 * 4 + 0] = 0.9f;
        probs[1 * 4 + 0] = 0.9f;
        runner.set_external_diar_probs(probs, 4);
        runner.feed_audio(audio.data(), audio.size());
        (void)runner.step();
        if (runner.chunks_skipped_silence() == 0)
            return fail("expected silence chunks to be skipped");
        if (runner.slot_cache_filled_frames(0) != 4) {
            std::fprintf(
                stderr, "[FAIL] expected slot 0 cache_filled=4 after silence skip, got %d\n",
                runner.slot_cache_filled_frames(0));
            return 1;
        }
        if (runner.slot_allocated(1))
            return fail("inactive speaker slot 1 should not be allocated");
    }

    // (c) 2-speaker overlap isolation: compare batched 2-speaker encoder output
    // against isolated 1-speaker encoder output with identical masks & caches.
    {
        const int T_enc = 2;
        const int n_mel_first = 1 + 8 * 1;  // 9
        const int left_ctx = rnnt->encoder_config().cache_left_ctx;
        std::vector<float> mel(static_cast<size_t>(rnnt->fe_config().n_mels) * n_mel_first);
        for (size_t i = 0; i < mel.size(); ++i) mel[i] = det_val(77, static_cast<int>(i), 0.5f);
        std::vector<float> mask(static_cast<size_t>(left_ctx + T_enc), 0.0f);
        for (int i = 0; i < left_ctx; ++i) mask[static_cast<size_t>(i)] = -1e9f;

        // Speaker 0 mask: [1, 1] (overlap), Speaker 1 mask: [1, 0] (distinct).
        std::vector<float> targets_s0 = {1.0f, 1.0f, 1.0f, 1.0f};
        std::vector<float> targets_s1 = {1.0f, 0.0f, 0.0f, 1.0f};

        // Run batched (B=2)
        auto st0 = rnnt->make_cache_state();
        auto st1 = rnnt->make_cache_state();
        std::vector<CacheAwareEncoder::BatchItem> items = {
            {&st0, mel.data(), mask.data(), targets_s0.data(), nullptr},
            {&st1, mel.data(), mask.data(), targets_s1.data(), nullptr},
        };
        std::vector<std::vector<float>> batch_outs;
        int out_T = 0;
        rnnt->encode_cache_aware_batch(
            items, n_mel_first, static_cast<int>(mask.size()), batch_outs, out_T);

        // Run isolated (B=1) for speaker 0 and speaker 1
        auto st0_solo = rnnt->make_cache_state();
        auto st1_solo = rnnt->make_cache_state();
        std::vector<float> solo0, solo1;
        int out_T0 = 0, out_T1 = 0;
        rnnt->encode_cache_aware(
            st0_solo, mel.data(), n_mel_first, mask.data(), static_cast<int>(mask.size()), solo0,
            out_T0, -1, nullptr, targets_s0.data());
        rnnt->encode_cache_aware(
            st1_solo, mel.data(), n_mel_first, mask.data(), static_cast<int>(mask.size()), solo1,
            out_T1, -1, nullptr, targets_s1.data());

        const size_t expected_elems =
            static_cast<size_t>(T_enc) * static_cast<size_t>(rnnt->rnnt_config().joint_dim);
        if (out_T != T_enc || out_T0 != T_enc || out_T1 != T_enc) {
            std::fprintf(
                stderr,
                "[FAIL] batched/solo encoder out_T mismatch: out_T=%d out_T0=%d out_T1=%d "
                "expected=%d\n",
                out_T, out_T0, out_T1, T_enc);
            return 1;
        }
        if (batch_outs.size() != 2 || batch_outs[0].size() != expected_elems ||
            batch_outs[1].size() != expected_elems || solo0.size() != expected_elems ||
            solo1.size() != expected_elems) {
            std::fprintf(
                stderr,
                "[FAIL] batched/solo encoder output size mismatch: expected=%zu "
                "(T_enc=%d * joint_dim=%d)\n",
                expected_elems, T_enc, rnnt->rnnt_config().joint_dim);
            return 1;
        }
        float max_diff = 0.0f;
        float cross_diff = 0.0f;
        for (size_t i = 0; i < solo0.size(); ++i) {
            if (!std::isfinite(batch_outs[0][i]) || !std::isfinite(batch_outs[1][i]) ||
                !std::isfinite(solo0[i]) || !std::isfinite(solo1[i])) {
                return fail("batched or solo encoder produced non-finite value");
            }
            max_diff = std::max(max_diff, std::abs(batch_outs[0][i] - solo0[i]));
            max_diff = std::max(max_diff, std::abs(batch_outs[1][i] - solo1[i]));
            cross_diff = std::max(cross_diff, std::abs(batch_outs[0][i] - batch_outs[1][i]));
        }
        if (max_diff > 1e-4f) {
            std::fprintf(stderr, "[FAIL] 2-speaker batch crosstalk max_diff=%.6f\n", max_diff);
            return 1;
        }
        if (cross_diff < 1e-4f) {
            return fail("speaker 0 and speaker 1 masks produced identical outputs (mask ignored)");
        }

        // Also run MultiTalkerStreamRunner with 2 active overlapping speakers and verify
        // sorting & 1-based speaker_tag invariant.
        MultiTalkerStreamRunner runner(rnnt, cfg, nullptr);
        auto opts = timed_words();
        runner.set_request_options(opts);
        auto probs = speaker_activity(2);
        runner.set_external_diar_probs(probs, 4);
        runner.feed_audio(audio.data(), audio.size());
        (void)runner.step();
        auto fin = runner.finalize();
        if (!runner.slot_allocated(0) || !runner.slot_allocated(1) || runner.slot_allocated(2))
            return fail("2-speaker overlap should allocate slots 0 and 1 only");
        for (size_t i = 0; i < fin.words.size(); ++i) {
            if (fin.words[i].speaker_tag != 1 && fin.words[i].speaker_tag != 2)
                return fail("expected 1-based speaker_tag in {1, 2}");
            if (i > 0) {
                const auto& prev = fin.words[i - 1];
                const auto& cur = fin.words[i];
                if (cur.start_frame < prev.start_frame ||
                    (cur.start_frame == prev.start_frame && cur.speaker_tag < prev.speaker_tag)) {
                    return fail("merged words not ordered by (start_frame, speaker_tag)");
                }
            }
        }
    }

    // 4a. Cold encoder: invalid batch (null state) must reject BEFORE initializing Session,
    //     so set_cache_right_ctx() with a different R still succeeds; null mel / attn_mask also
    //     throw std::invalid_argument.
    {
        auto cold_loaded = AsrModel::load(bm, model_path);
        auto* cold_rnnt = dynamic_cast<RnntModel*>(cold_loaded.get());
        if (!cold_rnnt)
            return fail("expected RnntModel for cold-encoder batch validation test");
        // Pin right_ctx_ >= 0 before the invalid batch so premature ensure_session()
        // would cause set_cache_right_ctx(13) below to throw.
        cold_rnnt->set_cache_right_ctx(1);
        std::vector<std::vector<float>> outs;
        int out_T = 0;
        if (!throws<std::invalid_argument>([&] {
                CacheAwareEncoder::BatchItem empty_item{};
                cold_rnnt->encode_cache_aware_batch({empty_item}, 16, 8, outs, out_T, -1);
            }))
            return fail("expected std::invalid_argument on null cache state");
        // If ensure_session() had been called before validation, changing R here would throw.
        cold_rnnt->set_cache_right_ctx(13);

        auto cold_st = cold_rnnt->make_cache_state();
        std::vector<float> dummy_mask(8, 0.0f);
        std::vector<float> dummy_mel(static_cast<size_t>(cold_rnnt->fe_config().n_mels) * 16, 0.0f);
        if (!throws<std::invalid_argument>([&] {
                CacheAwareEncoder::BatchItem no_mel{
                    &cold_st, nullptr, dummy_mask.data(), nullptr, nullptr};
                cold_rnnt->encode_cache_aware_batch({no_mel}, 16, 8, outs, out_T, -1);
            }))
            return fail("expected std::invalid_argument on null mel buffer");

        if (!throws<std::invalid_argument>([&] {
                CacheAwareEncoder::BatchItem no_mask{
                    &cold_st, dummy_mel.data(), nullptr, nullptr, nullptr};
                cold_rnnt->encode_cache_aware_batch({no_mask}, 16, 8, outs, out_T, -1);
            }))
            return fail("expected std::invalid_argument on null attn_mask buffer");
    }

    // 4. Reject duplicate cache state slots in encode_cache_aware_batch.
    {
        auto st = rnnt->make_cache_state();
        const auto enc_cfg = make_cache_aware_config(rnnt->encoder_config(), /*right_ctx=*/1);
        const int n_mel = enc_cfg.cache_first_chunk_mel_frames();
        const int T_enc = enc_cfg.cache_chunk_frames;
        std::vector<float> mel(
            static_cast<size_t>(rnnt->fe_config().n_mels) * static_cast<size_t>(n_mel), 0.1f);
        std::vector<float> mask(static_cast<size_t>(enc_cfg.cache_left_ctx + T_enc), 0.0f);
        std::vector<float> targets(static_cast<size_t>(2) * T_enc, 0.0f);
        CacheAwareEncoder::BatchItem item{&st, mel.data(), mask.data(), targets.data(), nullptr};
        std::vector<std::vector<float>> outs;
        int out_T = 0;
        // Valid single-item control: proves the item layout itself is accepted.
        rnnt->encode_cache_aware_batch(
            {item}, n_mel, static_cast<int>(mask.size()), outs, out_T, -1);
        if (outs.size() != 1 || out_T != T_enc)
            return fail("single-item encode_cache_aware_batch control failed");
        if (!throws<std::invalid_argument>(
                [&] {
                    rnnt->encode_cache_aware_batch(
                        {item, item}, n_mel, static_cast<int>(mask.size()), outs, out_T, -1);
                },
                "duplicate"))
            return fail("encode_cache_aware_batch must reject duplicate cache state slots");
    }

    // 5. 10 ms diarizer cadence (Sortformer v3) maps ASR 80 ms frames via exact 8x ratio.
    // Activate speaker 0 ONLY in 10 ms diarizer frames [0..63] (0..0.64 s = ASR frames 0..7)
    // and speaker 1 ONLY in 10 ms diarizer frames [64..255] (0.64..2.56 s = ASR frames 8..31).
    // With 2.0 s of audio, both speaker 0 and speaker 1 must be activated (not speaker 0 alone).
    {
        MultiTalkerStreamRunner runner(rnnt, cfg, nullptr);
        auto opts = timed_words();
        runner.set_request_options(opts);
        const int n_diar_frames = 320;  // 3.2 s at 10 ms
        std::vector<float> probs(static_cast<size_t>(n_diar_frames) * 4, 0.0f);
        for (int d = 0; d < 64; ++d) probs[static_cast<size_t>(d) * 4 + 0] = 0.95f;
        for (int d = 64; d < 256; ++d) probs[static_cast<size_t>(d) * 4 + 1] = 0.95f;
        runner.set_external_diar_probs(probs, 4, /*frame_sec=*/0.01);
        runner.feed_audio(audio.data(), audio.size());
        (void)runner.step();
        (void)runner.finalize();
        if (!runner.slot_allocated(0) || !runner.slot_allocated(1) || runner.slot_allocated(2))
            return fail("10 ms diarizer cadence should activate speakers 0 and 1 only");
    }

    // 6. force_eou() publishes a final update without extra audio and preserves speaker caches.
    {
        MultiTalkerStreamRunner runner(rnnt, cfg, nullptr);
        auto opts = timed_words();
        runner.set_request_options(opts);
        std::vector<float> probs(60 * 4, 0.0f);
        for (int f = 0; f < 60; ++f) probs[static_cast<size_t>(f) * 4 + 0] = 0.95f;
        runner.set_external_diar_probs(probs, 4, /*frame_sec=*/0.08);
        runner.feed_audio(audio.data(), audio.size());
        auto u1 = runner.step();
        if (u1.is_final)
            return fail("step() should not emit final before force_eou()");
        const int cache_before = runner.slot_cache_filled_frames(0);
        if (cache_before <= 0)
            return fail("expected speaker 0 cache to be populated before force_eou()");
        runner.force_eou();
        auto u2 = runner.step();
        if (!u2.is_final)
            return fail("force_eou() must cause subsequent step() to publish a final update");
        if (runner.slot_cache_filled_frames(0) != cache_before)
            return fail("force_eou() must preserve per-speaker encoder cache state");
    }

    std::fprintf(stdout, "[PASS] test_runner_masking_silence_and_overlap\n");
    return 0;
}

int
test_recognizer_and_c_abi(const std::string& model_path) {
    // Default rnnt_right_context resolves to 13 for multitalker, 1 for standard RNNT.
    StreamingConfig scfg;
    if (scfg.resolved_rnnt_right_context(true) != 13)
        return fail("expected default multitalker rnnt_right_context == 13");
    if (scfg.resolved_rnnt_right_context(false) != 1)
        return fail("expected default non-multitalker rnnt_right_context == 1");
    scfg.rnnt_right_context = 6;
    if (scfg.resolved_rnnt_right_context(true) != 6)
        return fail("explicit rnnt_right_context override was ignored");

    // C++ Recognizer: enable_speaker_diarization=true without DiarModel -> invalid_argument
    {
        RecognizerConfig rcfg;
        rcfg.backend.gpu = -1;
        rcfg.backend.threads = 2;
        rcfg.model.path = model_path;
        rcfg.log_status = false;
        Recognizer rec(rcfg);

        AsrRequestOptions ok_opts;
        ok_opts.enable_speaker_diarization = false;
        auto stream = rec.streaming_recognize(ok_opts, "");
        if (!stream)
            return fail("expected single-speaker multitalker stream to succeed");
        if (stream->stable_speaker_time() != 0.0)
            return fail("expected stable_speaker_time() == 0.0 when diarization disabled");

        // Native multitalker speaker tags (external diar probs): stable_speaker_time() is +inf.
        {
            auto mp = cpu_params();
            ggml_runtime::BackendManager mbm(mp);
            auto loaded = AsrModel::load(mbm, model_path);
            auto* rnnt = dynamic_cast<RnntModel*>(loaded.get());
            RecognizerConfig mt_cfg;
            auto mt_runner = std::make_unique<MultiTalkerStreamRunner>(rnnt, mt_cfg, nullptr);
            mt_runner->set_external_diar_probs(std::vector<float>(16, 1.0f), /*num_speakers=*/4);
            AsrRequestOptions mt_opts;
            mt_opts.enable_speaker_diarization = false;  // external diar probs already set
            RecognitionStream mt_stream(&rec, std::move(mt_runner), mt_opts, false);
            const double st = mt_stream.stable_speaker_time();
            if (!std::isinf(st) || !(st > 0.0))
                return fail(
                    "expected stable_speaker_time() == +inf for native multitalker speaker tags");
        }

        AsrRequestOptions bad_opts;
        bad_opts.enable_speaker_diarization = true;
        if (!throws<std::invalid_argument>([&] { (void)rec.streaming_recognize(bad_opts, ""); }))
            return fail(
                "expected std::invalid_argument when diarization enabled without DiarModel");
    }

    // C ABI round-trip: enable_speaker_diarization=true without DiarModel -> INVALID_ARGUMENT
    {
        nemo_speech_asr_backend_config backend{};
        backend.size = sizeof(backend);
        backend.gpu = -1;

        nemo_speech_asr_model_config model{};
        model.size = sizeof(model);
        model.path = model_path.c_str();

        nemo_speech_asr_recognizer_config rcfg{};
        rcfg.size = sizeof(rcfg);
        rcfg.backend = &backend;
        rcfg.model = &model;

        nemo_speech_asr_recognizer* rec = nullptr;
        nemo_speech_asr_status st = nemo_speech_asr_create(&rcfg, &rec);
        if (st != NEMO_SPEECH_ASR_OK || rec == nullptr)
            return fail("C ABI nemo_speech_asr_create failed on synthetic multitalker model");

        nemo_speech_asr_recognition_options opts = nemo_speech_asr_recognition_options_default();
        opts.enable_speaker_diarization = true;
        nemo_speech_asr_stream* stream = nullptr;
        st = nemo_speech_asr_streaming_recognize(rec, &opts, &stream);
        if (st != NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT) {
            std::fprintf(
                stderr, "[FAIL] C ABI expected INVALID_ARGUMENT (%d), got %d\n",
                static_cast<int>(NEMO_SPEECH_ASR_ERROR_INVALID_ARGUMENT), static_cast<int>(st));
            if (stream)
                nemo_speech_asr_stream_close(stream);
            nemo_speech_asr_destroy(rec);
            return 1;
        }

        // Single-speaker mode via C ABI should succeed.
        opts.enable_speaker_diarization = false;
        st = nemo_speech_asr_streaming_recognize(rec, &opts, &stream);
        if (st != NEMO_SPEECH_ASR_OK || stream == nullptr) {
            nemo_speech_asr_destroy(rec);
            return fail("C ABI single-speaker multitalker streaming_recognize failed");
        }
        nemo_speech_asr_stream_close(stream);
        nemo_speech_asr_destroy(rec);
    }

    std::fprintf(stdout, "[PASS] test_recognizer_and_c_abi\n");
    return 0;
}

enum class VadFixture { AlwaysSpeech, AlwaysSilence, EnergySensitive };

bool
write_silero_vad_gguf(const std::string& path, VadFixture fixture) {
    const SileroVadConfig cfg;
    ggml_context_ptr ctx(ggml_init({16ull * 1024 * 1024, nullptr, false}));
    gguf_context_ptr metadata(gguf_init_empty());
    if (!ctx || !metadata)
        return false;
    auto* gguf = metadata.get();
    gguf_set_val_str(gguf, "general.architecture", "vad");
    gguf_set_val_u32(gguf, "vad.sample_rate", cfg.sample_rate);
    gguf_set_val_u32(gguf, "vad.window_size", cfg.window_size);
    gguf_set_val_u32(gguf, "vad.context_size", cfg.context_size);
    gguf_set_val_u32(gguf, "vad.lstm.hidden_size", cfg.lstm_hidden);
    gguf_set_val_u32(gguf, "vad.stft.filter_length", cfg.stft_filter_length);
    gguf_set_val_u32(gguf, "vad.stft.n_basis", cfg.stft_n_basis);
    gguf_set_val_u32(gguf, "vad.stft.n_freqs", cfg.n_freqs);
    gguf_set_val_u32(gguf, "vad.n_encoder_layers", cfg.n_encoder_layers);

    auto zeros = [&](const std::string& name, std::initializer_list<int64_t> shape) {
        auto* tensor = ggml_new_tensor(
            ctx.get(), GGML_TYPE_F32, static_cast<int>(shape.size()), shape.begin());
        auto* values = static_cast<float*>(tensor->data);
        std::fill_n(values, ggml_nelements(tensor), 0.0f);
        ggml_set_name(tensor, name.c_str());
        gguf_add_tensor(gguf, tensor);
        return values;
    };

    const bool sensitive = fixture == VadFixture::EnergySensitive;
    auto* stft = zeros("stft.basis", {cfg.stft_filter_length, 1, cfg.stft_n_basis});
    if (sensitive)
        std::fill_n(stft, cfg.stft_filter_length, 1.0f);
    for (int i = 0; i < cfg.n_encoder_layers; ++i) {
        const std::string layer = "encoder." + std::to_string(i) + ".conv.";
        const int outputs = cfg.enc_out_channels[i];
        auto* weight = zeros(layer + "weight", {cfg.enc_kernel, cfg.enc_in_channels[i], outputs});
        if (sensitive)
            weight[1] = 1.0f;  // Center tap propagates channel zero.
        zeros(layer + "bias", {outputs});
    }
    const int hidden = cfg.lstm_hidden;
    auto* input_weight = zeros("lstm.ih.weight", {hidden, 4 * hidden});
    auto* input_bias = zeros("lstm.ih.bias", {4 * hidden});
    zeros("lstm.hh.weight", {hidden, 4 * hidden});
    zeros("lstm.hh.bias", {4 * hidden});
    auto* final_weight = zeros("final_conv.weight", {hidden, 1});
    auto* final_bias = zeros("final_conv.bias", {1});
    final_bias[0] = fixture == VadFixture::AlwaysSilence ? -10.0f : 10.0f;
    if (sensitive) {
        // PyTorch gate order [i, f, g, o]. Channel zero drives a memoryless cell.
        input_bias[0] = 10.0f;
        input_bias[hidden] = -10.0f;
        input_bias[3 * hidden] = 10.0f;
        input_weight[2 * hidden * hidden] = 10.0f;
        final_weight[0] = 10.0f;
        final_bias[0] = -2.0f;
    }
    return gguf_write_to_file(gguf, path.c_str(), false);
}

int
test_vad_tail_masking_deferred(const fs::path& dir, const std::string& model_path) {
    // Regression test for T28: when step() buffers mel frames past vad_->committed_frames()
    // (a <512-sample partial Silero window) and finalize() subsequently calls
    // vad_->flush_timeline(), those buffered frames must NOT have been prematurely
    // overwritten with mask_value during step().
    const std::string vad_path = (dir / "always_speech_vad.gguf").string();
    if (!write_silero_vad_gguf(vad_path, VadFixture::AlwaysSpeech))
        return fail("failed to write synthetic always_speech_vad.gguf");

    ggml_runtime::BackendManager bm(cpu_params());

    auto loaded = AsrModel::load(bm, model_path);
    auto* rnnt = dynamic_cast<RnntModel*>(loaded.get());
    if (!rnnt)
        return fail("expected RnntModel for VAD tail masking test");
    auto shared_vad = std::make_shared<SileroVadModel>(bm, vad_path);

    // 400 samples (< 512 Silero window) produces real mel frames into mel_buf_ while
    // vad_->committed_frames() == 0 during step().
    auto short_tail = tone(400, 0.5f);

    auto cfg_no_vad = short_chunks();
    MultiTalkerStreamRunner runner_no_vad(rnnt, cfg_no_vad, nullptr, nullptr);
    runner_no_vad.feed_audio(short_tail.data(), short_tail.size());
    (void)runner_no_vad.step();
    const std::vector<float> unmasked_mel = runner_no_vad.mel_buffer();
    if (unmasked_mel.empty())
        return fail("expected non-empty mel buffer after 400-sample feed + step()");
    auto fin_no_vad = runner_no_vad.finalize();

    auto cfg_vad = short_chunks();
    cfg_vad.vad.model_path = vad_path;
    cfg_vad.vad.masker.mask_enable = true;
    cfg_vad.vad.masker.onset = 0.5f;
    cfg_vad.vad.masker.offset = 0.35f;
    cfg_vad.vad.masker.pad_onset_ms = 0.0f;
    cfg_vad.vad.masker.pad_offset_ms = 0.0f;
    cfg_vad.vad.masker.min_duration_off_ms = 0.0f;
    cfg_vad.vad.masker.mask_value = -500.0f;

    // T28 scenario: feed + step() (while committed_frames()==0) + finalize().
    MultiTalkerStreamRunner runner_stepped(rnnt, cfg_vad, nullptr, shared_vad);
    runner_stepped.feed_audio(short_tail.data(), short_tail.size());
    (void)runner_stepped.step();
    if (runner_stepped.mel_masked_until() != 0)
        return fail("T28 regression: step() advanced mel_masked_until_ past committed_frames()==0");
    if (runner_stepped.mel_buffer() != unmasked_mel)
        return fail(
            "T28 regression: step() prematurely overwrote buffered mel frames with mask_value");

    auto fin_stepped = runner_stepped.finalize();
    if (runner_stepped.mel_buffer().size() < unmasked_mel.size() ||
        !std::equal(
            unmasked_mel.begin(), unmasked_mel.end(), runner_stepped.mel_buffer().begin())) {
        return fail("T28 regression: finalize() masked speech frames after vad_->flush_timeline()");
    }
    if (fin_stepped.new_token_ids != fin_no_vad.new_token_ids ||
        fin_stepped.transcript_so_far != fin_no_vad.transcript_so_far) {
        return fail("T28 regression: always-speech VAD output diverged from unmasked baseline");
    }

    // Control: always-silence VAD must mask those buffered frames on finalize() once flushed.
    const std::string silence_vad_path = (dir / "always_silence_vad.gguf").string();
    if (!write_silero_vad_gguf(silence_vad_path, VadFixture::AlwaysSilence))
        return fail("failed to write synthetic always_silence_vad.gguf");
    auto silence_vad = std::make_shared<SileroVadModel>(bm, silence_vad_path);
    RecognizerConfig cfg_silence_vad = cfg_vad;
    cfg_silence_vad.vad.model_path = silence_vad_path;
    MultiTalkerStreamRunner runner_masked(rnnt, cfg_silence_vad, nullptr, silence_vad);
    runner_masked.feed_audio(short_tail.data(), short_tail.size());
    (void)runner_masked.step();
    if (runner_masked.mel_buffer() != unmasked_mel)
        return fail("silence VAD should still defer masking until flush_timeline()");
    (void)runner_masked.finalize();
    if (runner_masked.mel_buffer().size() < unmasked_mel.size())
        return fail("unexpected mel buffer shrink on finalize()");
    for (size_t i = 0; i < unmasked_mel.size(); ++i) {
        if (runner_masked.mel_buffer()[i] != cfg_vad.vad.masker.mask_value)
            return fail("always-silence VAD did not mask buffered mel frames on finalize()");
    }

    std::fprintf(stdout, "[PASS] test_vad_tail_masking_deferred\n");
    return 0;
}

bool
words_equal(const std::vector<WordTiming>& a, const std::vector<WordTiming>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const auto& x, const auto& y) {
        return x.word == y.word && x.start_frame == y.start_frame && x.end_frame == y.end_frame &&
               x.speaker_tag == y.speaker_tag;
    });
}

int
test_finalize_head_alloc_failure_retry(const std::string& model_path) {
    // Regression test for review 6365012658 (arch): if head k > 0 fails to flush
    // its trailing word (e.g. std::bad_alloc), retrying finalize() must NOT take
    // the already-finalized fast path and silently drop head k's trailing word.
    ggml_runtime::BackendManager bm(cpu_params());

    auto loaded = AsrModel::load(bm, model_path);
    auto* rnnt = dynamic_cast<RnntModel*>(loaded.get());
    if (!rnnt)
        return fail("expected RnntModel for finalize retry test");

    auto cfg = short_chunks();
    auto opts = timed_words();

    auto audio = tone(8000);
    auto probs = speaker_activity(2);

    // Baseline without fault injection.
    MultiTalkerStreamRunner base_runner(rnnt, cfg, nullptr);
    base_runner.set_request_options(opts);
    base_runner.set_external_diar_probs(probs, 4);
    base_runner.feed_audio(audio.data(), audio.size());
    (void)base_runner.step();
    const auto base_fin = base_runner.finalize();
    size_t base_spk2_words = 0;
    for (const auto& w : base_fin.words) {
        if (w.speaker_tag == 2)
            ++base_spk2_words;
    }
    if (base_spk2_words == 0)
        return fail("expected speaker 2 to emit at least one word in baseline");

    // Fault-injected runner: fail allocation on head k=1 during first finalize().
    MultiTalkerStreamRunner fault_runner(rnnt, cfg, nullptr);
    fault_runner.set_request_options(opts);
    fault_runner.set_external_diar_probs(probs, 4);
    fault_runner.feed_audio(audio.data(), audio.size());
    (void)fault_runner.step();
    fault_runner.set_fail_head_finalize_once(1);

    if (!throws<std::bad_alloc>([&] { (void)fault_runner.finalize(); }))
        return fail("expected injected std::bad_alloc on head 1 during first finalize()");
    if (!throws<std::runtime_error>([&] { fault_runner.feed_audio(audio.data(), audio.size()); }))
        return fail("end-of-stream retry must reject additional audio");

    // Retry finalize(): must flush head 1's trailing word and match baseline.
    const auto retry_fin = fault_runner.finalize();
    if (base_fin.new_token_ids.empty() || retry_fin.new_token_ids != base_fin.new_token_ids ||
        retry_fin.audio_processed_sec != base_fin.audio_processed_sec ||
        !fault_runner.finalize().new_token_ids.empty())
        return fail("end-of-stream retry must deliver the original drained tokens exactly once");
    size_t retry_spk2_words = 0;
    for (const auto& w : retry_fin.words) {
        if (w.speaker_tag == 2)
            ++retry_spk2_words;
    }
    if (retry_spk2_words != base_spk2_words || retry_fin.words.size() != base_fin.words.size() ||
        retry_fin.transcript_so_far != base_fin.transcript_so_far) {
        std::fprintf(
            stderr,
            "[FAIL] finalize() retry silently dropped head 1 word: retry_spk2=%zu base_spk2=%zu "
            "retry_total=%zu base_total=%zu\n",
            retry_spk2_words, base_spk2_words, retry_fin.words.size(), base_fin.words.size());
        return 1;
    }

    // A restart after a retried final must start a fresh utterance and not retain
    // either speaker's drained tokens or frame cursor.
    fault_runner.reset();
    fault_runner.set_external_diar_probs(probs, 4);
    fault_runner.feed_audio(audio.data(), audio.size());
    (void)fault_runner.step();
    const auto restarted = fault_runner.finalize();
    if (restarted.new_token_ids != base_fin.new_token_ids ||
        restarted.transcript_so_far != base_fin.transcript_so_far ||
        restarted.audio_processed_sec != base_fin.audio_processed_sec ||
        !words_equal(restarted.words, base_fin.words))
        return fail("reset after retry must match a fresh multitalker stream");

    std::fprintf(stdout, "[PASS] test_finalize_head_alloc_failure_retry\n");
    return 0;
}

int
test_vad_masking_push_size_invariance(const fs::path& dir, const std::string& model_path) {
    // Regression test for r4940930276: masking frames before vad_->committed_frames()
    // covers VadMasker::decide_masked()'s forward look-ahead makes both the masked
    // mel features and the decoded words depend on audio push size.
    const std::string vad_path = (dir / "energy_vad.gguf").string();
    if (!write_silero_vad_gguf(vad_path, VadFixture::EnergySensitive))
        return fail("failed to write energy_vad.gguf");

    ggml_runtime::BackendManager bm(cpu_params());

    auto loaded = AsrModel::load(bm, model_path);
    auto* rnnt = dynamic_cast<RnntModel*>(loaded.get());
    if (!rnnt)
        return fail("expected RnntModel for VAD push-size invariance test");
    auto shared_vad = std::make_shared<SileroVadModel>(bm, vad_path);

    // 1.0 s audio: 0.30 s silence, 0.25 s speech, 0.15 s short silence, 0.30 s speech.
    // With pad_onset_ms=200 and min_duration_off_ms=250, decide_masked() looks ahead
    // across the silence->speech boundary and across the short interior silence gap.
    std::vector<float> audio(16000, 0.0f);
    for (size_t i = 4800; i < 8800; ++i) {
        audio[i] =
            0.5f * std::sin(2.0f * 3.14159265f * 100.0f * static_cast<float>(i) / 16000.0f) + 0.5f;
    }
    for (size_t i = 11200; i < 16000; ++i) {
        audio[i] =
            0.5f * std::sin(2.0f * 3.14159265f * 100.0f * static_cast<float>(i) / 16000.0f) + 0.5f;
    }

    auto cfg = short_chunks();
    cfg.vad.model_path = vad_path;
    cfg.vad.masker.mask_enable = true;
    cfg.vad.masker.onset = 0.5f;
    cfg.vad.masker.offset = 0.35f;
    cfg.vad.masker.pad_onset_ms = 200.0f;
    cfg.vad.masker.pad_offset_ms = 100.0f;
    cfg.vad.masker.min_duration_off_ms = 250.0f;
    cfg.vad.masker.mask_value = -500.0f;

    auto opts = timed_words();

    struct RunResult {
        std::vector<float> masked_mel;
        std::vector<WordTiming> words;
        std::string transcript;
    };

    auto run_with_push = [&](size_t push_samples) -> RunResult {
        MultiTalkerStreamRunner runner(rnnt, cfg, nullptr, shared_vad);
        runner.set_request_options(opts);
        runner.set_capture_masked_mel(true);
        for (size_t pos = 0; pos < audio.size(); pos += push_samples) {
            const size_t n = std::min(push_samples, audio.size() - pos);
            runner.feed_audio(audio.data() + pos, n);
            (void)runner.step();
        }
        auto fin = runner.finalize();
        return {
            runner.captured_masked_mel(), std::move(fin.words), std::move(fin.transcript_so_far)};
    };

    const RunResult whole = run_with_push(audio.size());
    const auto masked =
        std::count(whole.masked_mel.begin(), whole.masked_mel.end(), cfg.vad.masker.mask_value);
    if (masked == 0 || static_cast<size_t>(masked) == whole.masked_mel.size())
        return fail("energy VAD must produce both silence and speech frames");

    for (size_t push : {160, 2560}) {
        const auto split = run_with_push(push);
        if (split.masked_mel != whole.masked_mel || split.transcript != whole.transcript ||
            !words_equal(split.words, whole.words)) {
            std::fprintf(
                stderr, "[FAIL] audio pushes of %zu samples changed masked mel or words\n", push);
            return 1;
        }
    }

    std::fprintf(stdout, "[PASS] test_vad_masking_push_size_invariance\n");
    return 0;
}

int
test_force_eou_blocked_chunk_diarizer(const std::string& model_path) {
    // Regression test for r4940930295: when a full ASR chunk is buffered but
    // waiting for diarizer probabilities, force_eou() must NOT finalize early
    // and leak that chunk into the next utterance.
    ggml_runtime::BackendManager bm(cpu_params());

    auto loaded = AsrModel::load(bm, model_path);
    auto* rnnt = dynamic_cast<RnntModel*>(loaded.get());
    if (!rnnt)
        return fail("expected RnntModel for forced EOU blocked-chunk test");

    auto cfg = short_chunks();
    auto opts = timed_words();

    // 0.40 s audio (6400 samples) -> 2 complete chunks at R=1 (T_enc=2, 160ms/chunk).
    auto audio = tone(6400);
    auto probs = speaker_activity(1, 0.95f);

    // Baseline: both chunks unblocked before force_eou().
    MultiTalkerStreamRunner base_runner(rnnt, cfg, nullptr);
    base_runner.set_request_options(opts);
    base_runner.set_external_diar_probs(probs, 4, /*frame_sec=*/0.08);
    base_runner.feed_audio(audio.data(), audio.size());
    base_runner.force_eou();
    const auto base_final = base_runner.step();
    if (!base_final.is_final || base_runner.chunks_processed() < 2)
        return fail("unblocked force_eou() must immediately finalize all complete chunks");
    if (base_final.words.empty())
        return fail("expected words in unblocked forced final");

    // Case 1: chunk 2 is blocked on diarizer probabilities when force_eou() is called.
    {
        MultiTalkerStreamRunner runner(rnnt, cfg, nullptr);
        runner.set_request_options(opts);
        runner.set_external_diar_probs(probs, 4, /*frame_sec=*/0.08);
        runner.set_external_diar_committed_frames(2);  // only chunk 1 [0..2) ready
        runner.feed_audio(audio.data(), audio.size());
        auto u1 = runner.step();
        if (u1.is_final || runner.chunks_processed() != 1)
            return fail("expected exactly 1 chunk processed before diarizer advances");

        runner.force_eou();
        auto u_blocked = runner.step();
        if (u_blocked.is_final) {
            std::fprintf(
                stderr,
                "[FAIL] r4940930295: force_eou() finalized early while chunk 2 waited for "
                "diarizer (chunks=%d, words=%zu vs baseline chunks=%d, words=%zu)\n",
                runner.chunks_processed(), u_blocked.words.size(), base_runner.chunks_processed(),
                base_final.words.size());
            return 1;
        }

        // Now diarizer commits probabilities for chunk 2 (and beyond).
        runner.set_external_diar_committed_frames(40);
        auto u_forced = runner.step();
        if (!u_forced.is_final)
            return fail("held force_eou() must fire once blocked chunk probabilities commit");
        if (runner.chunks_processed() != base_runner.chunks_processed() ||
            u_forced.words.size() != base_final.words.size() ||
            u_forced.transcript_so_far != base_final.transcript_so_far) {
            std::fprintf(
                stderr,
                "[FAIL] r4940930295: forced final missing blocked chunk words "
                "(got chunks=%d words=%zu, expected chunks=%d words=%zu)\n",
                runner.chunks_processed(), u_forced.words.size(), base_runner.chunks_processed(),
                base_final.words.size());
            return 1;
        }
    }

    // Case 2: blocked chunk + force_eou() + no more audio arrives -> finalize() drains it.
    {
        MultiTalkerStreamRunner runner(rnnt, cfg, nullptr);
        runner.set_request_options(opts);
        runner.set_external_diar_probs(probs, 4, /*frame_sec=*/0.08);
        runner.set_external_diar_committed_frames(2);
        runner.feed_audio(audio.data(), audio.size());
        (void)runner.step();
        runner.force_eou();
        auto u_blocked = runner.step();
        if (u_blocked.is_final)
            return fail("case 2: force_eou() must hold while chunk 2 is blocked");
        auto fin = runner.finalize();
        if (!fin.is_final || runner.chunks_processed() < base_runner.chunks_processed() ||
            fin.words.size() < base_final.words.size()) {
            return fail("case 2: finalize() after held force_eou() must include blocked chunk");
        }
    }

    // Audio fed after force_eou() belongs to the next utterance, including when
    // the pre-request audio has not been converted to mel frames yet.
    for (bool wait_for_diarizer : {false, true}) {
        MultiTalkerStreamRunner runner(rnnt, cfg, nullptr);
        runner.set_request_options(opts);
        runner.set_external_diar_probs(probs, 4, /*frame_sec=*/0.08);
        if (wait_for_diarizer)
            runner.set_external_diar_committed_frames(2);
        runner.feed_audio(audio.data(), audio.size());
        runner.force_eou();
        runner.feed_audio(audio.data(), audio.size());

        auto forced = runner.step();
        if (wait_for_diarizer) {
            if (forced.is_final || runner.chunks_processed() != 1)
                return fail("forced endpoint must wait for pre-request diarizer frames");
            runner.set_external_diar_committed_frames(40);
            forced = runner.step();
        }
        if (!forced.is_final || runner.chunks_processed() != base_runner.chunks_processed() ||
            forced.transcript_so_far != base_final.transcript_so_far)
            return fail("forced final changed when audio arrived after the request");

        runner.force_eou();
        const auto next = runner.step();
        if (!next.is_final || runner.chunks_processed() <= base_runner.chunks_processed() ||
            next.words.empty() || next.words.front().start_frame < 4)
            return fail("post-request audio must be decoded into the next utterance");
    }

    // A force before any complete chunk must publish before decoding later audio.
    {
        MultiTalkerStreamRunner runner(rnnt, cfg, nullptr);
        runner.set_request_options(opts);
        runner.set_external_diar_probs(probs, 4, /*frame_sec=*/0.08);
        runner.force_eou();
        runner.feed_audio(audio.data(), audio.size());
        const auto empty = runner.step();
        if (!empty.is_final || runner.chunks_processed() != 0 || !empty.words.empty())
            return fail("empty forced endpoint must not consume post-request audio");

        runner.force_eou();
        const auto next = runner.step();
        if (!next.is_final || next.transcript_so_far != base_final.transcript_so_far)
            return fail("empty forced endpoint must leave later audio for the next utterance");
    }

    std::fprintf(stdout, "[PASS] test_force_eou_blocked_chunk_diarizer\n");
    return 0;
}

int
test_ensure_slot_failure_rollback(const std::string& model_path) {
    // Regression test for r4940930260: when ensure_slot() throws mid-chunk
    // (state arena full), slots acquired earlier in the SAME chunk must be
    // released (allocated=false, cache_state and head released), while slots
    // committed by earlier successful chunks are preserved.
    ggml_runtime::BackendManager bm(cpu_params());

    // state_arena_slots=1 with num_speakers=4 yields 4 total encoder/decoder slots.
    BatchingConfig bcfg;
    bcfg.state_arena_slots = 1;
    auto loaded = AsrModel::load(bm, model_path, bcfg);
    auto* rnnt = dynamic_cast<RnntModel*>(loaded.get());
    if (!rnnt)
        return fail("expected RnntModel for ensure_slot rollback test");

    auto cfg = short_chunks();
    auto one_chunk = tone(3200);

    // Subtest A: rejected chunk on runner2 must not leak slot 0 and block runner3.
    {
        MultiTalkerStreamRunner runner1(rnnt, cfg, nullptr);
        auto probs3 = speaker_activity(3);
        runner1.set_external_diar_probs(probs3, 4);
        runner1.feed_audio(one_chunk.data(), one_chunk.size());
        (void)runner1.step();  // consumes 3 of 4 arena slots (1 free)
        if (!runner1.slot_allocated(0) || !runner1.slot_allocated(1) || !runner1.slot_allocated(2))
            return fail("runner1 should hold 3 allocated speaker slots");

        MultiTalkerStreamRunner runner2(rnnt, cfg, nullptr);
        auto probs2 = speaker_activity(2);
        runner2.set_external_diar_probs(probs2, 4);
        runner2.feed_audio(one_chunk.data(), one_chunk.size());
        if (!throws<std::runtime_error>([&] {
                (void)runner2.step();  // slot 0 acquires 4th slot, slot 1 throws arena full
            }))
            return fail("expected runner2 to throw when arena fills on 2nd speaker");
        if (runner2.slot_allocated(0) || runner2.slot_allocated(1)) {
            std::fprintf(
                stderr, "[FAIL] r4940930260: rejected chunk leaked slot (slot0=%d slot1=%d)\n",
                runner2.slot_allocated(0) ? 1 : 0, runner2.slot_allocated(1) ? 1 : 0);
            return 1;
        }

        // A third runner needing 1 slot must succeed while runner2 is still alive.
        MultiTalkerStreamRunner runner3(rnnt, cfg, nullptr);
        auto probs1 = speaker_activity(1);
        runner3.set_external_diar_probs(probs1, 4);
        runner3.feed_audio(one_chunk.data(), one_chunk.size());
        (void)runner3.step();
        if (!runner3.slot_allocated(0))
            return fail("runner3 failed to acquire released arena slot");
    }

    // Subtest B: mid-chunk failure on chunk 2 preserves slot 0 committed in chunk 1
    // while releasing slot 1 acquired in chunk 2.
    {
        MultiTalkerStreamRunner runner1(rnnt, cfg, nullptr);
        std::vector<float> probs_seq(40 * 4, 0.0f);
        // Chunk 1 (frames 0..1): speaker 0 only.
        for (int f = 0; f < 2; ++f) probs_seq[static_cast<size_t>(f) * 4 + 0] = 0.9f;
        // Chunk 2 (frames 2..3): speakers 0, 1, 2.
        for (int f = 2; f < 40; ++f) {
            probs_seq[static_cast<size_t>(f) * 4 + 0] = 0.9f;
            probs_seq[static_cast<size_t>(f) * 4 + 1] = 0.9f;
            probs_seq[static_cast<size_t>(f) * 4 + 2] = 0.9f;
        }
        const auto audio = tone(6400);
        std::vector<int> expected;
        {
            MultiTalkerStreamRunner control(rnnt, cfg, nullptr);
            control.set_external_diar_probs(probs_seq, 4);
            control.feed_audio(audio.data(), audio.size());
            expected = control.step().new_token_ids;
        }

        // Runner1 commits its first chunk but runs out of slots in the same step.
        auto runner2 = std::make_unique<MultiTalkerStreamRunner>(rnnt, cfg, nullptr);
        auto probs2 = speaker_activity(2);
        runner2->set_external_diar_probs(probs2, 4);
        runner2->feed_audio(one_chunk.data(), one_chunk.size());
        (void)runner2->step();
        runner1.set_external_diar_probs(probs_seq, 4);
        runner1.feed_audio(audio.data(), audio.size());
        if (!throws<std::runtime_error>([&] { (void)runner1.step(); }))
            return fail("subtest B: expected chunk 2 to throw when arena fills on speaker 2");
        if (!runner1.slot_allocated(0))
            return fail("subtest B: earlier-chunk slot 0 was wrongly released");
        if (runner1.slot_allocated(1) || runner1.slot_allocated(2))
            return fail("subtest B: mid-chunk slot 1 was not released on failure");

        // Runner3 can still claim the 1 free slot.
        {
            MultiTalkerStreamRunner runner3(rnnt, cfg, nullptr);
            auto probs1 = speaker_activity(1);
            runner3.set_external_diar_probs(probs1, 4);
            runner3.feed_audio(one_chunk.data(), one_chunk.size());
            (void)runner3.step();
            if (!runner3.slot_allocated(0))
                return fail("subtest B: runner3 failed to acquire released 4th slot");
        }
        runner2.reset();
        if (expected.empty() || runner1.step().new_token_ids != expected ||
            !runner1.step().new_token_ids.empty())
            return fail("step retry must deliver tokens committed before a later chunk failed");
    }

    // A short input reaches an encoder chunk only after EOS padding is appended.
    {
        const auto audio = tone(1000);
        const auto probs = speaker_activity(3);
        StreamingUpdate expected;
        int expected_chunks = 0;
        {
            MultiTalkerStreamRunner control(rnnt, cfg, nullptr);
            control.set_external_diar_probs(probs, 4);
            control.feed_audio(audio.data(), audio.size());
            expected = control.finalize();
            expected_chunks = control.chunks_processed();
        }
        auto blocker = std::make_unique<MultiTalkerStreamRunner>(rnnt, cfg, nullptr);
        blocker->set_external_diar_probs(speaker_activity(2), 4);
        blocker->feed_audio(one_chunk.data(), one_chunk.size());
        (void)blocker->step();
        MultiTalkerStreamRunner runner(rnnt, cfg, nullptr);
        runner.set_external_diar_probs(probs, 4);
        runner.feed_audio(audio.data(), audio.size());
        if (!throws<std::runtime_error>([&] { (void)runner.finalize(); }) ||
            runner.chunks_processed() != 0)
            return fail("expected arena exhaustion before the first padded chunk committed");
        blocker.reset();
        const auto retry = runner.finalize();
        if (expected_chunks == 0 || runner.chunks_processed() != expected_chunks ||
            retry.new_token_ids != expected.new_token_ids)
            return fail("retry must reuse existing EOS padding");
    }

    std::fprintf(stdout, "[PASS] test_ensure_slot_failure_rollback\n");
    return 0;
}

#ifdef TEST_MULTITALKER_GRPC
int
test_grpc_force_eou_with_audio(const std::string& model_path) {
    auto config = short_chunks();
    config.model.path = model_path;
    config.backend.gpu = -1;
    config.endpointing.enable = false;
    nemo_speech::GrpcAsrService service(std::make_shared<Recognizer>(config));
    grpc::ServerBuilder builder;
    builder.RegisterService(&service);
    auto server = builder.BuildAndStart();
    if (!server)
        return fail("failed to start in-process gRPC server");
    auto stub = nr_asr::RivaSpeechRecognition::NewStub(server->InProcessChannel({}));

    std::string pcm;
    for (const float sample : tone(19200)) {
        const auto value = static_cast<uint16_t>(static_cast<int16_t>(sample * 32767.0f));
        pcm.push_back(static_cast<char>(value & 0xff));
        pcm.push_back(static_cast<char>(value >> 8));
    }

    std::vector<std::string> split_finals;
    for (bool combined : {false, true}) {
        grpc::ClientContext call;
        call.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));
        auto stream = stub->StreamingRecognize(&call);
        nr_asr::StreamingRecognizeRequest request;
        auto* recognition = request.mutable_streaming_config()->mutable_config();
        recognition->set_encoding(nr_audio::LINEAR_PCM);
        recognition->set_sample_rate_hertz(16000);
        recognition->set_enable_word_time_offsets(true);
        if (!stream->Write(request))
            return fail("gRPC did not accept the stream configuration");
        request.Clear();
        request.set_audio_content(pcm);
        nr_asr::StreamingRecognizeResponse response;
        if (!combined) {
            if (!stream->Write(request) || !stream->Read(&response) || response.results_size() != 0)
                return fail("gRPC did not acknowledge the first audio packet");
            request.Clear();
        }
        (*request.mutable_runtime_config())["force_eou"] = "true";
        if (!stream->Write(request))
            return fail("gRPC did not accept force_eou");

        // The forced final must arrive before any audio of the next utterance.
        if (!stream->Read(&response) || response.results_size() != 1 ||
            !response.results(0).is_final() || response.results(0).audio_processed() < 1.0f ||
            response.results(0).audio_processed() > 1.2f)
            return fail("same-request audio did not reach the forced gRPC final");
        std::vector<std::string> finals = {response.results(0).SerializeAsString()};

        request.Clear();
        request.set_audio_content(pcm);
        if (!stream->Write(request) || !stream->Read(&response) || response.results_size() != 0 ||
            !stream->WritesDone())
            return fail("gRPC did not accept the second utterance");
        while (stream->Read(&response))
            for (const auto& result : response.results())
                if (result.is_final())
                    finals.push_back(result.SerializeAsString());
        if (!stream->Finish().ok() || finals.size() != 2)
            return fail("gRPC must return one final per utterance");
        if (!combined)
            split_finals = std::move(finals);
        else if (finals != split_finals)
            return fail("combined and split force_eou requests produced different finals");
    }
    std::fprintf(stdout, "[PASS] test_grpc_force_eou_with_audio\n");
    return 0;
}
#endif

fs::path
make_unique_temp_dir(const char* prefix) {
    const fs::path base = fs::temp_directory_path();
    std::random_device rd;
    std::mt19937_64 rng(
        (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd()) ^
        static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
    for (int attempt = 0; attempt < 128; ++attempt) {
        std::ostringstream oss;
        oss << prefix << "_" << std::hex << rng();
        const fs::path candidate = base / oss.str();
        std::error_code ec;
        if (fs::create_directory(candidate, ec))
            return candidate;
        if (ec && ec != std::errc::file_exists)
            throw std::runtime_error("failed to create temp directory: " + ec.message());
    }
    throw std::runtime_error("failed to allocate unique temp directory");
}

}  // namespace


static int
test_interim_open_word_visible_before_eos(const std::string& model_path) {
    // Regression test for Greptile P1 (r4940900412): MultiTalkerStreamRunner::
    // fill_merged_output() must include an unfinished open word in interim
    // transcript_so_far and words before word-boundary or EOS flush.
    ggml_runtime::BackendManager bm(cpu_params());
    auto loaded = AsrModel::load(bm, model_path);
    auto* rnnt = dynamic_cast<RnntModel*>(loaded.get());
    if (!rnnt)
        return fail("expected RnntModel for interim open-word test");

    auto cfg = short_chunks();
    auto opts = timed_words();

    MultiTalkerStreamRunner runner(rnnt, cfg, nullptr);
    // Drive speaker 0 active across 8 diar frames (100% probability).
    std::vector<float> probs(8 * 4, 0.0f);
    for (int f = 0; f < 8; ++f) probs[static_cast<size_t>(f) * 4] = 1.0f;
    runner.set_external_diar_probs(probs, 4, 0.08);
    runner.set_request_options(opts);

    std::vector<float> audio(6400, 0.05f);
    runner.feed_audio(audio.data(), audio.size());
    auto u = runner.step();
    if (u.is_final)
        return fail("interim step unexpectedly finalized");

    std::string joined;
    for (size_t i = 0; i < u.words.size(); ++i) {
        if (i > 0)
            joined.push_back(' ');
        joined += u.words[i].word;
    }
    if (u.transcript_so_far != joined) {
        std::fprintf(
            stderr, "[FAIL] interim transcript_so_far (%s) != joined words (%s)\n",
            u.transcript_so_far.c_str(), joined.c_str());
        return 1;
    }
    auto fin = runner.finalize();
    if (!fin.is_final)
        return fail("finalize() did not mark is_final");

    std::fprintf(stdout, "[PASS] test_interim_open_word_visible_before_eos\n");
    return 0;
}

int
main() {
    const fs::path dir = make_unique_temp_dir("nemo_speech_test_multitalker");
    struct Cleanup {
        fs::path d;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(d, ec);
        }
    } cleanup{dir};

    if (test_speaker_kernel_math(dir) != 0)
        return 1;
    if (test_metadata_validation(dir) != 0)
        return 1;

    const std::string valid_path = (dir / "valid_multitalker.gguf").string();
    if (!write_synthetic_multitalker_gguf(valid_path, SyntheticMtOpts{}))
        return fail("failed to write valid_multitalker.gguf");

    if (test_runner_masking_silence_and_overlap(valid_path) != 0)
        return 1;
    if (test_recognizer_and_c_abi(valid_path) != 0)
        return 1;
    if (test_vad_tail_masking_deferred(dir, valid_path) != 0)
        return 1;
    if (test_finalize_head_alloc_failure_retry(valid_path) != 0)
        return 1;
    if (test_vad_masking_push_size_invariance(dir, valid_path) != 0)
        return 1;
    if (test_interim_open_word_visible_before_eos(valid_path) != 0)
        return 1;
    if (test_force_eou_blocked_chunk_diarizer(valid_path) != 0)
        return 1;
    if (test_ensure_slot_failure_rollback(valid_path) != 0)
        return 1;
#ifdef TEST_MULTITALKER_GRPC
    if (test_grpc_force_eou_with_audio(valid_path) != 0)
        return 1;
#endif

    std::fprintf(stdout, "[PASS] all multitalker tests passed\n");
    return 0;
}
