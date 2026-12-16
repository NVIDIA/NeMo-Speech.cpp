// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Host vs. device joint-tail parity tests for RNNT and TDT (model-free, synthetic GGUF).
// Verifies the shared build_joint_outputs() helper and confirms host and device
// joint execution produce exact token/duration matches and matching softmax probabilities.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "rnnt_greedy_decoder.h"
#include "rnnt_modules.h"
#include "runtime.h"

using namespace nemo_speech::asr;

namespace {

int g_fail = 0;

void
check(bool ok, const char* what) {
    std::fprintf(stdout, "[%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok)
        ++g_fail;
}

bool
write_synthetic_joint_gguf(
    const std::string& path, const RnntConfig& cfg, std::vector<float>& out_w,
    std::vector<float>& out_b) {
    gguf_context_ptr gctx(gguf_init_empty());
    const size_t bytes =
        (static_cast<size_t>(cfg.pred_hidden) * cfg.joint_dim + cfg.joint_dim +
         static_cast<size_t>(cfg.joint_dim) * cfg.joint_output_size() + cfg.joint_output_size()) *
            sizeof(float) +
        (1 << 20);
    ggml_init_params ip = {bytes, nullptr, false};
    ggml_context_ptr ctx(ggml_init(ip));

    auto add_tensor = [&](const char* name, ggml_tensor* t, float scale,
                          std::vector<float>* capture = nullptr) {
        ggml_set_name(t, name);
        auto* p = static_cast<float*>(t->data);
        const int64_t n = ggml_nelements(t);
        if (capture)
            capture->resize(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            const float v = scale * std::sin(static_cast<float>(i + 1) * 0.173f);
            p[i] = v;
            if (capture)
                (*capture)[static_cast<size_t>(i)] = v;
        }
        gguf_add_tensor(gctx.get(), t);
    };

    add_tensor(
        "joint.pred.weight",
        ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, cfg.pred_hidden, cfg.joint_dim), 0.1f);
    add_tensor(
        "joint.pred.bias", ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, cfg.joint_dim), 0.05f);
    add_tensor(
        "joint.joint_net.2.weight",
        ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, cfg.joint_dim, cfg.joint_output_size()), 0.2f,
        &out_w);
    add_tensor(
        "joint.joint_net.2.bias",
        ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, cfg.joint_output_size()), 0.05f, &out_b);
    return gguf_write_to_file(gctx.get(), path.c_str(), false);
}

class JointTailTestModule : public ggml_runtime::Module {
   public:
    JointTailTestModule(const RnntConfig& cfg, std::vector<float> pred_proj)
        : cfg_(cfg), joint_("joint", cfg), pred_proj_(std::move(pred_proj)) {}

    void define_tensors(ggml_runtime::Session* s) override {
        joint_.define_decoder_tensors(s);
        s->model_tensor_container->create_tensor_2d(
            "test.pred_proj", GGML_TYPE_F32, cfg_.joint_dim, 1);
    }

    ggml_runtime::TensorBag build_graph(
        ggml_runtime::Session* s, ggml_runtime::TensorBag input,
        ggml_runtime::TensorContainer* tc) override {
        auto enc = input.get_tensor(0);
        auto pred = s->model_tensor_container->get_tensor_by_name("test.pred_proj");
        auto bf = tc->get_ctx_of_buffer_type(pred.buft);
        auto pred_3d = ggml_runtime::ggml_bf_tensor(
            ggml_reshape_3d(bf.ctx, pred.tensor, pred.tensor->ne[0], 1, 1), pred.buft);
        return joint_.build_joint_tail(s, enc, pred_3d, tc, /*argmax_only=*/true);
    }

    void set_data(ggml_runtime::Session* s) override {
        joint_.set_decoder_data(s);
        auto t = s->model_tensor_container->get_tensor_by_name("test.pred_proj");
        ggml_backend_tensor_set(t.tensor, pred_proj_.data(), 0, pred_proj_.size() * sizeof(float));
    }

   private:
    RnntConfig cfg_;
    RnntJointModule joint_;
    std::vector<float> pred_proj_;
};

void
test_build_joint_outputs_layout() {
    std::vector<int32_t> tokens;
    std::vector<int32_t> durations;
    std::vector<float> probs;

    auto rnnt_out = build_joint_outputs(7, /*include_durations=*/false, tokens, nullptr, probs);
    check(
        rnnt_out.size() == 2 && tokens.size() == 7 && probs.size() == 7 && rnnt_out[0].index == 0 &&
            rnnt_out[0].host_buffer == tokens.data() && rnnt_out[0].nbytes == 7 * sizeof(int32_t) &&
            rnnt_out[1].index == 1 && rnnt_out[1].host_buffer == probs.data() &&
            rnnt_out[1].nbytes == 7 * sizeof(float),
        "build_joint_outputs: RNNT binds [0]=tokens, [1]=probs");

    auto tdt_out = build_joint_outputs(5, /*include_durations=*/true, tokens, &durations, probs);
    check(
        tdt_out.size() == 3 && tokens.size() == 5 && durations.size() == 5 && probs.size() == 5 &&
            tdt_out[0].index == 0 && tdt_out[0].host_buffer == tokens.data() &&
            tdt_out[0].nbytes == 5 * sizeof(int32_t) && tdt_out[1].index == 1 &&
            tdt_out[1].host_buffer == durations.data() &&
            tdt_out[1].nbytes == 5 * sizeof(int32_t) && tdt_out[2].index == 2 &&
            tdt_out[2].host_buffer == probs.data() && tdt_out[2].nbytes == 5 * sizeof(float),
        "build_joint_outputs: TDT binds [0]=tokens, [1]=durations, [2]=probs");
}

void
test_host_vs_device_joint_parity(
    ggml_runtime::BackendManager& bm, const char* label, const RnntConfig& cfg) {
    const std::string gguf_path = (std::filesystem::temp_directory_path() /
                                   (std::string("nemo_speech_joint_parity_") + label + ".gguf"))
                                      .string();

    std::vector<float> out_w, out_b;
    check(
        write_synthetic_joint_gguf(gguf_path, cfg, out_w, out_b),
        (std::string(label) + ": write synthetic GGUF").c_str());

    std::vector<float> pred_proj(static_cast<size_t>(cfg.joint_dim));
    for (int i = 0; i < cfg.joint_dim; ++i) {
        pred_proj[static_cast<size_t>(i)] =
            0.15f + 0.25f * std::sin(static_cast<float>(i + 1) * 0.21f);
    }

    {
        ggml_runtime::GGUFLoader loader(gguf_path);
        JointTailTestModule mod(cfg, pred_proj);
        ggml_runtime::Session sess(bm, &mod, &loader);
        check(sess.setup() == 0, (std::string(label) + ": session setup").c_str());

        constexpr int kTotalFrames = 8;
        constexpr int kFrameOffset = 2;
        constexpr int kT = 6;
        const int J = cfg.joint_dim;

        std::vector<float> full_enc(static_cast<size_t>(J) * kTotalFrames);
        for (size_t i = 0; i < full_enc.size(); ++i) {
            full_enc[i] = 0.4f * std::cos(static_cast<float>(i + 1) * 0.089f);
        }

        // Host slice starting at kFrameOffset
        const float* host_slice = full_enc.data() + static_cast<size_t>(kFrameOffset) * J;

        std::vector<int32_t> host_tokens, host_durations;
        std::vector<float> host_probs;
        auto host_outputs = build_joint_outputs(
            static_cast<size_t>(kT), cfg.is_tdt(), host_tokens, &host_durations, host_probs);
        sess.run({{"rnnt.joint.enc", GGML_TYPE_F32, host_slice, {J, kT}}}, host_outputs);

        // Device tensor holding all kTotalFrames, sliced via byte_offset = kFrameOffset * J *
        // sizeof(float)
        auto bufts = bm.get_buft_list();
        auto* buft = bufts.back().second;
        ggml_backend_buffer_t dev_buf =
            ggml_backend_buft_alloc_buffer(buft, full_enc.size() * sizeof(float));
        ggml_init_params ip = {ggml_tensor_overhead() * 4, nullptr, true};
        ggml_context* ctx = ggml_init(ip);
        ggml_tensor* dev_tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, J, kTotalFrames);
        dev_tensor->buffer = dev_buf;
        dev_tensor->data = ggml_backend_buffer_get_base(dev_buf);
        ggml_backend_tensor_set(dev_tensor, full_enc.data(), 0, full_enc.size() * sizeof(float));

        ggml_runtime::DeviceTensor dt;
        dt.tensor = dev_tensor;
        dt.buft = buft;
        dt.byte_offset = static_cast<size_t>(kFrameOffset) * J * sizeof(float);

        ggml_runtime::Session::Input dev_in{"rnnt.joint.enc", GGML_TYPE_F32, nullptr, {J, kT}};
        dev_in.upload = false;
        dev_in.device_tensor = &dt;

        std::vector<int32_t> dev_tokens, dev_durations;
        std::vector<float> dev_probs;
        auto dev_outputs = build_joint_outputs(
            static_cast<size_t>(kT), cfg.is_tdt(), dev_tokens, &dev_durations, dev_probs);
        sess.run({dev_in}, dev_outputs);

        // Exact token match
        check(
            host_tokens == dev_tokens,
            (std::string(label) + ": host vs device tokens match exactly").c_str());

        // Exact duration match (TDT)
        if (cfg.is_tdt()) {
            check(
                host_durations == dev_durations,
                (std::string(label) + ": host vs device durations match exactly").c_str());
        } else {
            check(
                host_durations.empty() && dev_durations.empty(),
                (std::string(label) + ": RNNT leaves durations empty").c_str());
        }

        // Probs match within tolerance and match CPU reference softmax over vocab_size
        bool probs_match = true;
        bool ref_match = true;
        const int O = cfg.joint_output_size();
        for (int t = 0; t < kT; ++t) {
            if (std::fabs(host_probs[static_cast<size_t>(t)] - dev_probs[static_cast<size_t>(t)]) >
                1e-5f) {
                probs_match = false;
            }
            // CPU reference: relu(enc + pred) * out_w + out_b
            std::vector<float> act(static_cast<size_t>(J));
            for (int j = 0; j < J; ++j) {
                float v =
                    host_slice[static_cast<size_t>(t) * J + j] + pred_proj[static_cast<size_t>(j)];
                act[static_cast<size_t>(j)] = v > 0.0f ? v : 0.0f;
            }
            std::vector<float> logits(static_cast<size_t>(O));
            for (int o = 0; o < O; ++o) {
                double acc = out_b[static_cast<size_t>(o)];
                for (int j = 0; j < J; ++j) {
                    acc += static_cast<double>(act[static_cast<size_t>(j)]) *
                           static_cast<double>(out_w[static_cast<size_t>(o) * J + j]);
                }
                logits[static_cast<size_t>(o)] = static_cast<float>(acc);
            }
            const int V = cfg.vocab_size;
            int best_tok = 0;
            for (int v = 1; v < V; ++v) {
                if (logits[static_cast<size_t>(v)] > logits[static_cast<size_t>(best_tok)])
                    best_tok = v;
            }
            const float max_l = logits[static_cast<size_t>(best_tok)];
            double sum_exp = 0.0;
            for (int v = 0; v < V; ++v) {
                sum_exp += std::exp(static_cast<double>(logits[static_cast<size_t>(v)] - max_l));
            }
            const float ref_prob = static_cast<float>(1.0 / sum_exp);
            if (host_tokens[static_cast<size_t>(t)] != best_tok ||
                !(host_probs[static_cast<size_t>(t)] > 0.0f &&
                  host_probs[static_cast<size_t>(t)] <= 1.0f) ||
                std::fabs(host_probs[static_cast<size_t>(t)] - ref_prob) > 1e-4f) {
                ref_match = false;
            }
        }
        check(
            probs_match, (std::string(label) + ": host vs device probs match within 1e-5").c_str());
        check(
            ref_match,
            (std::string(label) + ": outputs match CPU reference argmax and unboosted token softmax")
                .c_str());

        ggml_free(ctx);
        ggml_backend_buffer_free(dev_buf);
    }
    // Destroy Session and GGUFLoader before unlinking so Windows does not fail on an open mapping.
    std::filesystem::remove(gguf_path);
}

}  // namespace

int
main() {
    test_build_joint_outputs_layout();

    ggml_runtime::Params params;
    params.use_gpu = false;
    params.n_threads = 2;
    ggml_runtime::BackendManager bm(params);
    bm.init_backends();

    RnntConfig rnnt_cfg;
    rnnt_cfg.d_model = 16;
    rnnt_cfg.pred_hidden = 16;
    rnnt_cfg.joint_dim = 16;
    rnnt_cfg.vocab_size = 12;
    rnnt_cfg.blank_id = 11;
    rnnt_cfg.durations = {};

    RnntConfig tdt_cfg = rnnt_cfg;
    tdt_cfg.durations = {0, 1, 2, 3, 4};

    test_host_vs_device_joint_parity(bm, "rnnt", rnnt_cfg);
    test_host_vs_device_joint_parity(bm, "tdt", tdt_cfg);

    std::fprintf(stdout, g_fail ? "FAILED (%d)\n" : "ALL PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
