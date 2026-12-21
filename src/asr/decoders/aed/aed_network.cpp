// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "aed_network.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <unordered_set>

#include "custom_ops.h"
#include "nvtx_utils.h"

namespace nemo_speech::asr {

namespace {

constexpr const char* kEncFeatures = "aed.enc.features";
constexpr const char* kEncRows = "aed.enc.rows";
constexpr const char* kBatchFeatures = "aed.encb.features";
constexpr const char* kEncOnlyFeatures = "aed.enco.features";
constexpr const char* kSlotsFeatures = "aed.encs.features";
constexpr const char* kStepTokens = "aed.step.tokens";
constexpr const char* kStepTokensLogits = "aed.step.tokens.logits";
constexpr float kMaskedOut = -1.0e30f;

// NEMO_SPEECH_TIMING: accumulated encoder / decoder-step wall time, printed at exit.
struct AedTiming {
    std::atomic<int64_t> encode_us{0}, encodes{0}, step_us{0}, steps{0}, rows{0};
    const bool enabled = std::getenv("NEMO_SPEECH_TIMING") != nullptr;
    ~AedTiming() {
        if (enabled && (encodes || steps)) {
            std::fprintf(
                stderr,
                "[timing] canary encode %lld x %.2f ms, decoder steps %lld x %.3f ms (%.2f "
                "rows/step)\n",
                static_cast<long long>(encodes.load()),
                encodes ? encode_us / 1000.0 / encodes : 0.0, static_cast<long long>(steps.load()),
                steps ? step_us / 1000.0 / steps : 0.0,
                steps ? static_cast<double>(rows) / steps : 0.0);
        }
    }
};
AedTiming g_timing;

int64_t
now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

std::string
dec(const std::string& suffix) {
    return "transf_decoder." + suffix;
}

std::string
layer(int l, const std::string& suffix) {
    return "transf_decoder.layers." + std::to_string(l) + "." + suffix;
}

}  // namespace

AedConfig
load_aed_config(const ggml_runtime::GGUFLoader& loader) {
    AedConfig c;
    c.prompt_format = loader.get_str("asr.aed.prompt_format", "canary");
    c.vocab_size = static_cast<int>(loader.get_u32("asr.aed.vocab_size", 0));
    c.bos_id = static_cast<int>(loader.get_u32("asr.aed.bos_id", 0));
    c.eos_id = static_cast<int>(loader.get_u32("asr.aed.eos_id", 0));
    c.pad_id = static_cast<int>(loader.get_u32("asr.aed.pad_id", 0));
    c.nospeech_id = static_cast<int>(loader.get_u32("asr.aed.nospeech_id", 0));
    c.max_generation_delta = loader.get_i32("asr.aed.max_generation_delta", 50);
    c.proj_linear = loader.get_str("asr.aed.proj", "identity") == "linear";
    c.languages = loader.get_str_array("asr.aed.languages");
    c.n_layers = static_cast<int>(loader.get_u32("asr.decoder.n_layers", 0));
    c.hidden = static_cast<int>(loader.get_u32("asr.decoder.hidden", 0));
    c.inner = static_cast<int>(loader.get_u32("asr.decoder.inner", 0));
    c.n_heads = static_cast<int>(loader.get_u32("asr.decoder.n_heads", 0));
    c.max_seq = static_cast<int>(loader.get_u32("asr.decoder.max_seq", 0));
    if (!loader.get_bool("asr.decoder.pre_ln", true) ||
        loader.get_str("asr.decoder.activation", "relu") != "relu") {
        throw std::runtime_error(
            "Canary decoder: only pre-LN ReLU Transformer decoders are supported");
    }
    c.tok_langs = loader.get_str_array("asr.tokenizer.langs");
    c.tok_offsets = loader.get_i32_array("asr.tokenizer.lang_offsets");
    if (c.n_layers <= 0 || c.hidden <= 0 || c.n_heads <= 0 || c.hidden % c.n_heads != 0 ||
        c.max_seq <= 0 || c.vocab_size <= 0) {
        throw std::runtime_error("Canary decoder: missing or invalid asr.decoder.* metadata");
    }
    return c;
}

// A Session root. The encoder part holds the encoder, the projection and the decoder layers'
// cross K/V projections (imports the cross arena); the decoder part the other decoder weights and
// both arenas. Builds the graph its first input names.
class AedNetwork::Root final : public ggml_runtime::Module {
   public:
    Root(AedNetwork& net, Part part) : net_(net), part_(part) {
        const AedConfig& c = net_.cfg_;
        const bool enc = part_ == Part::Encoder;
        if (enc) {
            if (c.proj_linear) {
                add_linear("encoder_decoder_proj");
            }
            for (int l = 0; l < c.n_layers; ++l) {
                add_linear(layer(l, "second_sub_layer.key_net"));
                add_linear(layer(l, "second_sub_layer.value_net"));
            }
            return;
        }
        add(dec("embedding.token_embedding.weight"));
        add(dec("embedding.position_embedding.pos_enc"));
        add_ln(dec("embedding.layer_norm"));
        for (int l = 0; l < c.n_layers; ++l) {
            for (const char* ln : {"layer_norm_1", "layer_norm_2", "layer_norm_3"})
                add_ln(layer(l, ln));
            for (const char* p : {"query_net", "key_net", "value_net", "out_projection"}) {
                add_linear(layer(l, std::string("first_sub_layer.") + p));
            }
            add_linear(layer(l, "second_sub_layer.query_net"));
            add_linear(layer(l, "second_sub_layer.out_projection"));
            add_linear(layer(l, "third_sub_layer.dense_in"));
            add_linear(layer(l, "third_sub_layer.dense_out"));
        }
        add_ln(dec("final_layer_norm"));
        add_linear("log_softmax.mlp.layer0");
    }

    void define_tensors(ggml_runtime::Session* s) override {
        auto* tc = s->model_tensor_container.get();
        if (part_ == Part::Encoder) {
            net_.encoder_->define_tensors(s);
            for (int l = 0; l < net_.cfg_.n_layers; ++l) {
                s->import_model_tensor(
                    "aed.cross.imported." + std::to_string(l), net_.cross_->arena(l));
            }
        }
        for (const std::string& name : weights_) {
            const std::vector<int64_t> ne = s->gguf_loader->get_tensor_ne(name);
            const ggml_type type = s->gguf_loader->get_tensor_type(name);
            switch (ne.size()) {
                case 1:
                    tc->create_tensor_1d(name, type, ne[0]);
                    break;
                case 2:
                    tc->create_tensor_2d(name, type, ne[0], ne[1]);
                    break;
                case 3:
                    tc->create_tensor_3d(name, type, ne[0], ne[1], ne[2]);
                    break;
                default:
                    throw std::runtime_error("Canary decoder: unexpected rank of " + name);
            }
        }
        if (part_ == Part::Decoder) {
            net_.self_->defineTensors(tc);
            net_.cross_->defineTensors(tc);
        }
    }

    void set_data(ggml_runtime::Session* s) override {
        if (part_ == Part::Encoder) {
            net_.encoder_->set_data(s);
        }
        for (const std::string& name : weights_) s->load_weight(name);
        if (part_ == Part::Decoder) {
            net_.self_->clear(s->model_tensor_container.get());
            net_.cross_->clear(s->model_tensor_container.get());
        }
    }

    ggml_runtime::TensorBag build_graph(
        ggml_runtime::Session* s, ggml_runtime::TensorBag inputs,
        ggml_runtime::TensorContainer* tc) override {
        const std::string first = inputs.get_tensor(0).tensor->name;
        ggml_runtime::TensorBag out = first == kEncFeatures       ? encode(s, inputs, tc)
                                      : first == kEncOnlyFeatures ? encode_only(s, inputs, tc)
                                      : first == kBatchFeatures   ? encode_batch(s, inputs, tc)
                                      : first == kSlotsFeatures
                                          ? encode_batch(s, inputs, tc, true)
                                          : step(s, inputs, tc, first == kStepTokensLogits);
        if (net_.options_.fp32_math) {
            std::unordered_set<ggml_tensor*> seen;
            for (size_t i = 0; i < out.tensor_count(); ++i)
                mark_fp32(out.get_tensor(i).tensor, seen);
        }
        return out;
    }

   private:
    // Every matmul with an F32 weight in the graph feeding `t` runs with FP32 math.
    static void mark_fp32(ggml_tensor* t, std::unordered_set<ggml_tensor*>& seen) {
        std::vector<ggml_tensor*> stack = {t};
        while (!stack.empty()) {
            ggml_tensor* n = stack.back();
            stack.pop_back();
            if (!n || !seen.insert(n).second)
                continue;
            if (n->op == GGML_OP_MUL_MAT && n->src[0] && n->src[0]->type == GGML_TYPE_F32)
                ggml_prec_set_acc(n, GGML_PREC_F32);
            for (ggml_tensor* src : n->src) stack.push_back(src);
        }
    }

    void add(const std::string& name) { weights_.push_back(name); }
    void add_ln(const std::string& name) {
        add(name + ".weight");
        add(name + ".bias");
    }
    void add_linear(const std::string& name) {
        add(name + ".weight");
        add(name + ".bias");
    }

    ggml_tensor* w(ggml_runtime::Session* s, const std::string& name) const {
        return s->model_tensor_container->get_tensor_by_name(name).tensor;
    }
    ggml_tensor* linear(
        ggml_runtime::Session* s, ggml_context* ctx, const std::string& name,
        ggml_tensor* x) const {
        return ggml_add(ctx, ggml_mul_mat(ctx, w(s, name + ".weight"), x), w(s, name + ".bias"));
    }
    ggml_tensor* layer_norm(
        ggml_runtime::Session* s, ggml_context* ctx, const std::string& name,
        ggml_tensor* x) const {
        return ggml_add(
            ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), w(s, name + ".weight")),
            w(s, name + ".bias"));
    }
    ggml_tensor* project(ggml_runtime::Session* s, ggml_context* ctx, ggml_tensor* x) const {
        return net_.cfg_.proj_linear ? linear(s, ctx, "encoder_decoder_proj", x) : x;
    }

    // features [F, T, 1, 1] + rows I64 [2] (the slot's K and V rows of every layer's cross arena)
    ggml_runtime::TensorBag encode(
        ggml_runtime::Session* s, ggml_runtime::TensorBag inputs,
        ggml_runtime::TensorContainer* tc) {
        ggml_runtime::TensorBag enc_in;
        enc_in.add_tensor(inputs.get_tensor(0));
        auto enc = net_.encoder_->build_graph(s, enc_in, tc).get_tensor(0);
        auto bf = tc->get_ctx_of_buffer_type(enc.buft);
        ggml_context* ctx = bf.ctx;
        ggml_tensor* x =
            project(s, ctx, ggml_reshape_2d(ctx, enc.tensor, enc.tensor->ne[0], enc.tensor->ne[1]));
        ggml_tensor* rows = inputs.get_tensor(1).tensor;
        ggml_runtime::TensorBag out;
        out.add_tensor(ggml_runtime::ggml_bf_tensor(x, bf.buft));
        writeCross(s, ctx, x, rows, out, bf.buft);
        return out;
    }

    // Each layer's cross K/V of x [D, T, B] into the first D*T elements of the arena rows `rows`
    // (I64 [2B]: the K rows, then the V rows). Rows past a slot's cross_len are masked.
    void writeCross(
        ggml_runtime::Session* s, ggml_context* ctx, ggml_tensor* x, ggml_tensor* rows,
        ggml_runtime::TensorBag& out, ggml_backend_buffer_type_t buft) const {
        const int64_t D = net_.cfg_.hidden;
        const int64_t T = x->ne[1];
        const int64_t B = ggml_nrows(x) / T;
        GGML_ASSERT(T <= net_.cross_capacity_);
        ggml_tensor* k_rows = ggml_view_1d(ctx, rows, B, 0);
        ggml_tensor* v_rows = ggml_view_1d(ctx, rows, B, B * rows->nb[0]);
        for (int l = 0; l < net_.cfg_.n_layers; ++l) {
            ggml_tensor* arena = net_.cross_->arena(l);
            ggml_tensor* dst =
                ggml_view_2d(ctx, arena, D * T, arena->ne[1] * arena->ne[2], arena->nb[1], 0);
            for (const char* net_name : {"key_net", "value_net"}) {
                ggml_tensor* t =
                    linear(s, ctx, layer(l, std::string("second_sub_layer.") + net_name), x);
                t = ggml_reshape_2d(ctx, t, D * T, B);
                ggml_tensor* r = net_name[0] == 'k' ? k_rows : v_rows;
                out.add_tensor(ggml_runtime::ggml_bf_tensor(ggml_set_rows(ctx, dst, t, r), buft));
            }
        }
    }

    // features [F, T, 1, 1] -> encoder output only (diagnostics; no memory size limit)
    ggml_runtime::TensorBag encode_only(
        ggml_runtime::Session* s, ggml_runtime::TensorBag inputs,
        ggml_runtime::TensorContainer* tc) {
        auto enc = net_.encoder_->build_graph(s, inputs, tc).get_tensor(0);
        auto bf = tc->get_ctx_of_buffer_type(enc.buft);
        ggml_tensor* x = ggml_reshape_2d(bf.ctx, enc.tensor, enc.tensor->ne[0], enc.tensor->ne[1]);
        ggml_runtime::TensorBag out;
        out.add_tensor(ggml_runtime::ggml_bf_tensor(project(s, bf.ctx, x), bf.buft));
        return out;
    }

    // features [F, T, 1, B], stage masks m1 [1, T1, 1, B], m2 [1, T2, 1, B], attention mask
    // [T3, 1, 1, B] (0 / -1e9), valid mask [1, T3, B] (1 / 0)
    // With into_slots, input 5 is rows I64 [2B] (K rows of the B slots, then their V rows) and
    // every row's cross K/V is written into its slot, as encode() does for one segment.
    ggml_runtime::TensorBag encode_batch(
        ggml_runtime::Session* s, ggml_runtime::TensorBag inputs, ggml_runtime::TensorContainer* tc,
        bool into_slots = false) {
        ggml_runtime::TensorBag mel;
        mel.add_tensor(inputs.get_tensor(0));
        auto pre = net_.encoder_->build_pre_encode_masked(
            s, mel, {inputs.get_tensor(1), inputs.get_tensor(2)}, tc);
        ggml_runtime::TensorBag enc_in;
        enc_in.add_tensor(pre.get_tensor(0));
        enc_in.add_tensor(inputs.get_tensor(3));
        enc_in.add_tensor(inputs.get_tensor(4));
        auto enc = net_.encoder_->build_graph_from_embeddings(s, enc_in, tc).get_tensor(0);
        auto bf = tc->get_ctx_of_buffer_type(enc.buft);
        ggml_context* ctx = bf.ctx;
        ggml_tensor* x = project(s, ctx, enc.tensor);  // [D, T, B]
        ggml_runtime::TensorBag out;
        out.add_tensor(ggml_runtime::ggml_bf_tensor(x, bf.buft));
        if (!into_slots) {
            return out;
        }
        writeCross(s, ctx, x, inputs.get_tensor(5).tensor, out, bf.buft);
        return out;
    }

    // tokens [W], positions [W], seat lanes [W], self cache meta [W, 2], cross meta [W, 2],
    // cross mask [cap + 1, 1], slot lanes [W]
    ggml_runtime::TensorBag step(
        ggml_runtime::Session* s, ggml_runtime::TensorBag inputs, ggml_runtime::TensorContainer* tc,
        bool with_logits) {
        const AedConfig& c = net_.cfg_;
        auto tokens = inputs.get_tensor(0);
        auto bf = tc->get_ctx_of_buffer_type(tokens.buft);
        ggml_context* ctx = bf.ctx;
        ggml_tensor* positions = inputs.get_tensor(1).tensor;
        ggml_tensor* lane_slots = inputs.get_tensor(2).tensor;
        ggml_tensor* self_meta = inputs.get_tensor(3).tensor;
        ggml_tensor* cross_meta = inputs.get_tensor(4).tensor;
        ggml_tensor* cross_mask = inputs.get_tensor(5).tensor;
        ggml_tensor* cross_lanes = inputs.get_tensor(6).tensor;
        const int64_t W = tokens.tensor->ne[0];
        const int64_t D = c.hidden;
        const int64_t H = c.n_heads;
        const int64_t dh = D / H;
        const float scale = 1.0f / std::sqrt(static_cast<float>(dh));

        ggml_tensor* x = ggml_add(
            ctx, ggml_get_rows(ctx, w(s, dec("embedding.token_embedding.weight")), tokens.tensor),
            ggml_get_rows(ctx, w(s, dec("embedding.position_embedding.pos_enc")), positions));
        x = layer_norm(s, ctx, dec("embedding.layer_norm"), x);  // [D, W]

        auto heads_of = [&](ggml_tensor* t) { return ggml_reshape_4d(ctx, t, dh, 1, H, W); };
        auto merge = [&](ggml_tensor* heads) {
            return ggml_reshape_2d(ctx, ggml_permute(ctx, heads, 0, 2, 1, 3), D, W);
        };
        for (int l = 0; l < c.n_layers; ++l) {
#if defined(NEMO_SPEECH_GGML_PATCHED)
            // self-attention over the slot's ring cache (the new row is appended in place)
            ggml_tensor* h = layer_norm(s, ctx, layer(l, "layer_norm_1"), x);
            ggml_tensor* q = heads_of(linear(s, ctx, layer(l, "first_sub_layer.query_net"), h));
            ggml_tensor* k = heads_of(linear(s, ctx, layer(l, "first_sub_layer.key_net"), h));
            ggml_tensor* v = heads_of(linear(s, ctx, layer(l, "first_sub_layer.value_net"), h));
            ggml_tensor* att = nemo_speech::kernels::fused_attn_cached(
                ctx, q, k, v, nullptr, net_.self_->arena(l), lane_slots, self_meta,
                net_.self_->config().cache_len, scale, true);
            x = ggml_add(
                ctx, x, linear(s, ctx, layer(l, "first_sub_layer.out_projection"), merge(att)));

            // cross-attention over the slot's encoder memory. The op also appends its chunk row,
            // here at ring_head = the memory length (outside the attended rows); the mask removes
            // that row from the softmax.
            h = layer_norm(s, ctx, layer(l, "layer_norm_2"), x);
            q = heads_of(linear(s, ctx, layer(l, "second_sub_layer.query_net"), h));
            att = nemo_speech::kernels::fused_attn_cached(
                ctx, q, q, q, cross_mask, net_.cross_->arena(l), cross_lanes, cross_meta,
                net_.cross_capacity_, scale, true);
            x = ggml_add(
                ctx, x, linear(s, ctx, layer(l, "second_sub_layer.out_projection"), merge(att)));
#else
            (void)heads_of;
            (void)merge;
            (void)lane_slots;
            (void)self_meta;
            (void)cross_meta;
            (void)cross_mask;
            (void)cross_lanes;
            (void)scale;
            throw std::runtime_error(
                "the Canary decoder requires the patched ggml (NEMO_SPEECH_GGML_PATCHED)");
#endif
            ggml_tensor* f = layer_norm(s, ctx, layer(l, "layer_norm_3"), x);
            f = ggml_relu(ctx, linear(s, ctx, layer(l, "third_sub_layer.dense_in"), f));
            x = ggml_add(ctx, x, linear(s, ctx, layer(l, "third_sub_layer.dense_out"), f));
        }
        x = layer_norm(s, ctx, dec("final_layer_norm"), x);
        ggml_tensor* logits = linear(s, ctx, "log_softmax.mlp.layer0", x);  // [V, W]
        ggml_runtime::TensorBag out;
        out.add_tensor(ggml_runtime::ggml_bf_tensor(ggml_argmax(ctx, logits), bf.buft));
        if (with_logits) {
            out.add_tensor(ggml_runtime::ggml_bf_tensor(logits, bf.buft));
        }
        return out;
    }

    AedNetwork& net_;
    Part part_;
    std::vector<std::string> weights_;
};

AedNetwork::AedNetwork(
    ggml_runtime::BackendManager& bm, ggml_runtime::GGUFLoader* loader, const EncoderConfig& enc,
    const AedConfig& cfg, const Options& options)
    : bm_(bm), enc_cfg_(enc), cfg_(cfg), options_(options) {
    options_.slots = std::max(1, options_.slots);
    options_.step_lanes = std::max(1, options_.step_lanes);
    if (options_.max_enc_frames <= 0) {
        throw std::runtime_error("Canary decoder: max_enc_frames must be positive");
    }
    if (enc_cfg_.d_model != cfg_.hidden && !cfg_.proj_linear) {
        throw std::runtime_error(
            "Canary decoder: encoder and decoder widths differ without a projection");
    }
    // One more row than the longest memory: the cross op's chunk row lands there.
    cross_capacity_ = options_.max_enc_frames + 1;

    if (options_.decode_seats <= 0 || options_.decode_seats > options_.slots) {
        options_.decode_seats = options_.slots;
    }
    seat_of_.assign(static_cast<size_t>(options_.slots), -1);
    seats_ = batching::SlotPool(options_.decode_seats);

    batching::LaneLayout layout;
    layout.arena_slots = options_.decode_seats + 1;  // + dummy slot
    layout.lanes_per_slot = 1;
    batching::SlotRingCacheConfig self_cfg;
    self_cfg.prefix = "aed.self";
    self_cfg.n_layers = cfg_.n_layers;
    self_cfg.row_dim = cfg_.hidden;
    self_cfg.cache_len = cfg_.max_seq;
    self_cfg.layout = layout;
    self_ = std::make_unique<batching::SlotRingCache>(self_cfg);
    batching::SlotRingCacheConfig cross_cfg = self_cfg;
    cross_cfg.prefix = "aed.cross";
    cross_cfg.cache_len = cross_capacity_;
    cross_cfg.layout.arena_slots = options_.slots + 1;
    cross_ = std::make_unique<batching::SlotRingCache>(cross_cfg);

    EncoderConfig ec = enc_cfg_;
    ec.cache_mode = CacheMode::Disabled;
    ec.f32_attention = options_.fp32_math;
    ec.mask_conv_after_glu = true;
    ec.fused_attention_cpu = true;
    ec.tensor_core_attention = !options_.fp32_math;
    ec.f16_activations = !options_.fp32_math;
    ec.fused_conv_module = !options_.fp32_math;
    ec.fused_subsampling = !options_.fp32_math;
    encoder_ = std::make_unique<FastConformerEncoder>("encoder", ec);
    // the decoder Session first: it allocates the cross arena the encoder Session imports
    dec_root_ = std::make_unique<Root>(*this, Part::Decoder);
    session_ = std::make_unique<ggml_runtime::Session>(bm_, dec_root_.get(), loader);
    session_->set_weight_load_hook(planar_q8_weight_load_hook());
    session_->setup();
    self_->bind(session_->model_tensor_container.get());
    cross_->bind(session_->model_tensor_container.get());  // dummy slots: one valid (zero) row

    ggml_runtime::BackendManager* enc_bm = &bm_;
    if (options_.encoder_stream && bm_.gpu_backend_handle() != nullptr) {
        enc_bm_ = std::make_unique<ggml_runtime::BackendManager>(bm_.get_params());
        enc_bm_->init_backends();
        enc_bm = enc_bm_.get();
    }
    enc_root_ = std::make_unique<Root>(*this, Part::Encoder);
    enc_session_ = std::make_unique<ggml_runtime::Session>(*enc_bm, enc_root_.get(), loader);
    enc_session_->set_weight_load_hook(planar_q8_weight_load_hook());
    // encode graphs are cached per mel length; keep recent lengths
    enc_session_->set_run_cache_capacity(64);
    enc_session_->setup();
    cross_mask_.assign(static_cast<size_t>(cross_capacity_) + 1, 0.0f);
    cross_mask_.back() = kMaskedOut;
}

AedNetwork::~AedNetwork() = default;

std::vector<ggml_runtime::Session*>
AedNetwork::sessions() const {
    return {enc_session_.get(), session_.get()};
}

void
AedNetwork::syncEncoder() {
    if (enc_bm_) {
        ggml_backend_synchronize(enc_bm_->gpu_backend_handle());
    }
}

void
AedNetwork::commitEncoded(int slot, int frames) {
    cross_->setFilled(slot, frames);  // the encoder graph wrote rows [0, frames)
    releaseSeat(slot);                // the segment starts a new decoder history
}

void
AedNetwork::encodeSlots(
    const std::vector<int>& slots, const std::vector<const float*>& mels,
    const std::vector<int>& n_frames, std::vector<int>& n_enc) try {
    n_enc.assign(slots.size(), 0);
    const size_t n = slots.size();
    const size_t pass = batchesEncoder() && options_.max_encode_batch > 0
                            ? static_cast<size_t>(options_.max_encode_batch)
                            : n;
    for (size_t first = 0; first < n; first += std::max<size_t>(1, pass)) {
        const size_t end = std::min(n, first + std::max<size_t>(1, pass));
        if (end - first > 1 && batchesEncoder()) {
            const std::vector<int> s(slots.begin() + first, slots.begin() + end);
            const std::vector<const float*> m(mels.begin() + first, mels.begin() + end);
            const std::vector<int> f(n_frames.begin() + first, n_frames.begin() + end);
            std::vector<int> e;
            if (runEncodeBatchIntoSlots(s, m, f, e)) {
                std::copy(e.begin(), e.end(), n_enc.begin() + first);
                continue;
            }
        }
        for (size_t i = first; i < end; ++i) {  // one segment, or a pass with a segment too long
            n_enc[i] = runEncodeIntoSlot(slots[i], mels[i], n_frames[i], nullptr);
        }
    }
    syncEncoder();
}
catch (...) {
    // Earlier passes may still be writing to slots that the scheduler will release.
    syncEncoder();
    throw;
}

int
AedNetwork::slotPosition(int slot) const {
    const int seat = seat_of_.at(static_cast<size_t>(slot));
    return seat >= 0 ? self_->state(seat).n_tokens : 0;
}

int
AedNetwork::seatFor(int slot) {
    int& seat = seat_of_.at(static_cast<size_t>(slot));
    if (seat < 0) {
        seat = seats_.acquire();
        if (seat >= 0) {
            self_->release(seat);
        }
    }
    return seat;
}

void
AedNetwork::releaseSeat(int slot) {
    int& seat = seat_of_.at(static_cast<size_t>(slot));
    if (seat >= 0) {
        self_->release(seat);
        seats_.release(seat);
        seat = -1;
    }
}

int
AedNetwork::slotEncoderFrames(int slot) const {
    return cross_->state(slot).valid;
}

void
AedNetwork::releaseSlot(int slot) {
    releaseSeat(slot);
    cross_->release(slot);
}

int
AedNetwork::encodeIntoSlot(int slot, const float* mel, int n_frames, std::vector<float>* enc_out) {
    const int T = runEncodeIntoSlot(slot, mel, n_frames, enc_out);
    syncEncoder();
    if (T > 0) {
        commitEncoded(slot, T);
    }
    return T;
}

int
AedNetwork::runEncodeIntoSlot(
    int slot, const float* mel, int n_frames, std::vector<float>* enc_out) {
    const ggml_nvtx::range nvtx_range("canary_encode_segment");
    if (slot < 0 || slot >= options_.slots || n_frames <= 0) {
        return 0;
    }
    const int T = enc_cfg_.subsample_time_length(n_frames);
    if (T <= 0 || T > options_.max_enc_frames) {
        fprintf(
            stderr, "Canary: a %d-frame segment exceeds the encoder memory (%d frames)\n", T,
            options_.max_enc_frames);
        return 0;
    }
    const int lanes = cross_->layout().arenaLanes();
    const int64_t rows[2] = {slot, static_cast<int64_t>(lanes) + slot};
    using Input = ggml_runtime::Session::Input;
    std::vector<Input> inputs = {
        {kEncFeatures, GGML_TYPE_F32, mel, {enc_cfg_.feat_in, n_frames, 1, 1}},
        {kEncRows, GGML_TYPE_I64, rows, {2}},
    };
    std::vector<ggml_runtime::Session::Output> outputs;
    if (enc_out) {
        enc_out->assign(static_cast<size_t>(T) * cfg_.hidden, 0.0f);
        outputs.push_back({0, "", enc_out->data(), enc_out->size() * sizeof(float)});
    }
    const int64_t t0 = now_us();
    enc_session_->run(inputs, outputs);
    if (g_timing.enabled) {
        g_timing.encode_us += now_us() - t0;
        ++g_timing.encodes;
    }
    return T;
}

int
AedNetwork::encode(const float* mel, int n_frames, std::vector<float>& enc_out) {
    const int T = enc_cfg_.subsample_time_length(n_frames);
    enc_out.assign(static_cast<size_t>(T) * cfg_.hidden, 0.0f);
    std::vector<ggml_runtime::Session::Input> inputs = {
        {kEncOnlyFeatures, GGML_TYPE_F32, mel, {enc_cfg_.feat_in, n_frames, 1, 1}}};
    std::vector<ggml_runtime::Session::Output> outputs = {
        {0, "", enc_out.data(), enc_out.size() * sizeof(float)}};
    enc_session_->run(inputs, outputs);
    return T;
}

bool
AedNetwork::encodeBatchIntoSlots(
    const std::vector<int>& slots, const std::vector<const float*>& mels,
    const std::vector<int>& n_frames, std::vector<int>& n_enc) {
    if (!runEncodeBatchIntoSlots(slots, mels, n_frames, n_enc)) {
        return false;
    }
    syncEncoder();
    for (size_t b = 0; b < slots.size(); ++b) commitEncoded(slots[b], n_enc[b]);
    return true;
}

bool
AedNetwork::runEncodeBatchIntoSlots(
    const std::vector<int>& slots, const std::vector<const float*>& mels,
    const std::vector<int>& n_frames, std::vector<int>& n_enc) {
    const ggml_nvtx::range nvtx_range("canary_encode_batch");
    const int B = static_cast<int>(mels.size());
    n_enc.assign(static_cast<size_t>(B), 0);
    if (B == 0)
        return true;
    for (int b = 0; b < B; ++b) {
        const int T = enc_cfg_.subsample_time_length(n_frames[static_cast<size_t>(b)]);
        if (slots[static_cast<size_t>(b)] < 0 || slots[static_cast<size_t>(b)] >= options_.slots ||
            T <= 0 || T > options_.max_enc_frames) {
            return false;
        }
        n_enc[static_cast<size_t>(b)] = T;
    }
    const int lanes = cross_->layout().arenaLanes();
    std::vector<int64_t> rows(static_cast<size_t>(2 * B));
    for (int b = 0; b < B; ++b) {
        rows[static_cast<size_t>(b)] = slots[static_cast<size_t>(b)];
        rows[static_cast<size_t>(B + b)] = lanes + slots[static_cast<size_t>(b)];
    }
    BatchInputs bi = batchInputs(mels, n_frames);
    std::vector<ggml_runtime::Session::Input> inputs = bi.inputs(kSlotsFeatures, enc_cfg_.feat_in);
    inputs.push_back({"aed.encs.rows", GGML_TYPE_I64, rows.data(), {2 * B}});
    std::vector<ggml_runtime::Session::Output> outputs;
    const int64_t t0 = now_us();
    enc_session_->run(inputs, outputs);
    if (g_timing.enabled) {
        g_timing.encode_us += now_us() - t0;
        g_timing.encodes += B;
    }
    return true;
}

AedNetwork::BatchInputs
AedNetwork::batchInputs(
    const std::vector<const float*>& mels, const std::vector<int>& n_frames) const {
    BatchInputs bi;
    const int B = static_cast<int>(mels.size());
    const int F = enc_cfg_.feat_in;
    auto half = [](int n) { return (n + 1) / 2; };
    bi.B = B;
    bi.Tm = *std::max_element(n_frames.begin(), n_frames.end());
    bi.T1 = half(bi.Tm);
    bi.T2 = half(bi.T1);
    bi.T3 = enc_cfg_.subsample_time_length(bi.Tm);
    bi.feats.assign(static_cast<size_t>(F) * bi.Tm * B, 0.0f);
    bi.m1.assign(static_cast<size_t>(bi.T1) * B, 0.0f);
    bi.m2.assign(static_cast<size_t>(bi.T2) * B, 0.0f);
    bi.attn.assign(static_cast<size_t>(bi.T3) * B, -1e9f);
    bi.valid.assign(static_cast<size_t>(bi.T3) * B, 0.0f);
    bi.t_out.resize(static_cast<size_t>(B));
    for (int b = 0; b < B; ++b) {
        const int n = n_frames[static_cast<size_t>(b)];
        std::copy(
            mels[static_cast<size_t>(b)], mels[static_cast<size_t>(b)] + static_cast<size_t>(F) * n,
            bi.feats.begin() + static_cast<size_t>(b) * F * bi.Tm);
        std::fill_n(bi.m1.begin() + static_cast<size_t>(b) * bi.T1, half(n), 1.0f);
        std::fill_n(bi.m2.begin() + static_cast<size_t>(b) * bi.T2, half(half(n)), 1.0f);
        const int t = enc_cfg_.subsample_time_length(n);
        bi.t_out[static_cast<size_t>(b)] = t;
        std::fill_n(bi.attn.begin() + static_cast<size_t>(b) * bi.T3, t, 0.0f);
        std::fill_n(bi.valid.begin() + static_cast<size_t>(b) * bi.T3, t, 1.0f);
    }
    return bi;
}

std::vector<ggml_runtime::Session::Input>
AedNetwork::BatchInputs::inputs(const char* features_name, int feat_in) const {
    return {
        {features_name, GGML_TYPE_F32, feats.data(), {feat_in, Tm, 1, B}},
        {"aed.encb.m1", GGML_TYPE_F32, m1.data(), {1, T1, 1, B}},
        {"aed.encb.m2", GGML_TYPE_F32, m2.data(), {1, T2, 1, B}},
        {"aed.encb.attn", GGML_TYPE_F32, attn.data(), {T3, 1, 1, B}},
        {"aed.encb.valid", GGML_TYPE_F32, valid.data(), {1, T3, B}},
    };
}

void
AedNetwork::encodeBatch(
    const std::vector<const float*>& mels, const std::vector<int>& n_frames,
    std::vector<std::vector<float>>& enc_out) {
    const int B = static_cast<int>(mels.size());
    if (B == 0) {
        enc_out.clear();
        return;
    }
    BatchInputs bi = batchInputs(mels, n_frames);
    std::vector<ggml_runtime::Session::Input> inputs = bi.inputs(kBatchFeatures, enc_cfg_.feat_in);
    std::vector<float> out(static_cast<size_t>(cfg_.hidden) * bi.T3 * B);
    std::vector<ggml_runtime::Session::Output> outputs = {
        {0, "", out.data(), out.size() * sizeof(float)}};
    enc_session_->run(inputs, outputs);
    enc_out.assign(static_cast<size_t>(B), {});
    for (int b = 0; b < B; ++b) {
        const size_t base = static_cast<size_t>(b) * cfg_.hidden * bi.T3;
        enc_out[static_cast<size_t>(b)].assign(
            out.begin() + base,
            out.begin() + base +
                static_cast<size_t>(cfg_.hidden) * bi.t_out[static_cast<size_t>(b)]);
    }
}

bool
AedNetwork::step(
    const std::vector<StepRow>& rows, std::vector<int32_t>& ids,
    std::vector<std::vector<float>>* logits) {
    ids.assign(rows.size(), -1);
    if (logits) {
        logits->assign(rows.size(), {});
    }
    const int W = options_.step_lanes;
    for (size_t first = 0; first < rows.size(); first += static_cast<size_t>(W)) {
        const int n = static_cast<int>(std::min(rows.size() - first, static_cast<size_t>(W)));
        if (!stepChunk(rows.data() + first, n, ids.data() + first, logits, first)) {
            return false;
        }
    }
    return true;
}

bool
AedNetwork::stepChunk(
    const StepRow* rows, int n, int32_t* ids, std::vector<std::vector<float>>* logits,
    size_t logit_base) {
    const ggml_nvtx::range nvtx_range("canary_decoder_step");
    const int W = options_.step_lanes;
    bool want_logits = false;
    std::vector<int> seats(static_cast<size_t>(W), self_->dummySlot());
    std::vector<int> slots(static_cast<size_t>(W), cross_->dummySlot());
    tokens_.assign(static_cast<size_t>(W), 0);
    positions_.assign(static_cast<size_t>(W), 0);
    for (int i = 0; i < n; ++i) {
        const StepRow& r = rows[i];
        const bool slot_ok = r.slot >= 0 && r.slot < options_.slots;
        const int seat = slot_ok ? seatFor(r.slot) : -1;
        if (seat < 0 || r.token < 0 || r.token >= cfg_.vocab_size ||
            self_->state(seat).n_tokens >= cfg_.max_seq || cross_->state(r.slot).valid <= 0) {
            fprintf(
                stderr, "Canary: step row %d (slot %d, token %d) is not ready\n", i, r.slot,
                r.token);
            return false;
        }
        seats[static_cast<size_t>(i)] = seat;
        slots[static_cast<size_t>(i)] = r.slot;
        tokens_[static_cast<size_t>(i)] = r.token;
        positions_[static_cast<size_t>(i)] = self_->state(seat).n_tokens;
        want_logits = want_logits || r.logits;
    }
    self_->stepInputs(seats, W, lane_slots_, self_meta_);
    cross_->stepInputs(slots, W, cross_lanes_, cross_meta_);
    using Input = ggml_runtime::Session::Input;
    std::vector<Input> inputs = {
        {want_logits ? kStepTokensLogits : kStepTokens, GGML_TYPE_I32, tokens_.data(), {W}},
        {"aed.step.positions", GGML_TYPE_I32, positions_.data(), {W}},
        {"aed.step.lanes", GGML_TYPE_I32, lane_slots_.data(), {W}},
        {"aed.step.self_meta", GGML_TYPE_I32, self_meta_.data(), {W, 2}},
        {"aed.step.cross_meta", GGML_TYPE_I32, cross_meta_.data(), {W, 2}},
        {"aed.step.cross_mask", GGML_TYPE_F32, cross_mask_.data(), {cross_capacity_ + 1, 1}},
        {"aed.step.cross_lanes", GGML_TYPE_I32, cross_lanes_.data(), {W}},
    };
    std::vector<int32_t> out_ids(static_cast<size_t>(W));
    std::vector<ggml_runtime::Session::Output> outputs = {
        {0, "", out_ids.data(), out_ids.size() * sizeof(int32_t)}};
    if (want_logits) {
        logits_.assign(static_cast<size_t>(cfg_.vocab_size) * W, 0.0f);
        outputs.push_back({1, "", logits_.data(), logits_.size() * sizeof(float)});
    }
    const int64_t t0 = now_us();
    try {
        session_->run(inputs, outputs);
    }
    catch (const std::exception& e) {
        fprintf(stderr, "Canary decoder step failed: %s\n", e.what());
        return false;
    }
    if (g_timing.enabled) {
        g_timing.step_us += now_us() - t0;
        ++g_timing.steps;
        g_timing.rows += n;
    }
    for (int i = 0; i < n; ++i) {
        ids[i] = out_ids[static_cast<size_t>(i)];
        self_->advance(seats[static_cast<size_t>(i)]);
        if (logits && rows[i].logits) {
            const float* src = logits_.data() + static_cast<size_t>(i) * cfg_.vocab_size;
            (*logits)[logit_base + static_cast<size_t>(i)].assign(src, src + cfg_.vocab_size);
        }
    }
    return true;
}

}  // namespace nemo_speech::asr
