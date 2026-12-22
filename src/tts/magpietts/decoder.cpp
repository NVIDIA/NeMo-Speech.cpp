// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "decoder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <future>
#include <memory>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <utility>

#include "../../runtime/ggml/runtime.h"
#include "custom_ops.h"
#include "graph.h"
#include "nvtx_utils.h"
#if defined(MAGPIETTS_CUDA_SAMPLING)
#include <cuda_runtime.h>

#include <cstdlib>

#include "ggml-cuda.h"
#include "magpietts_decoder_fused.h"
#endif

namespace nemo_speech::tts {

static bool decoder_eval_impl(
    const magpietts_model& model, const std::vector<float>& text_cond, int text_len,
    const std::vector<std::vector<int32_t>>& audio_codes, int speaker, bool conditional,
    int threads, decoder_result& result, magpietts_cuda_sample_request* cuda_sample,
    const magpietts_backend_tensor* text_cond_device, magpietts_backend_tensor* hidden_out,
    MagpiePinnedHostScratch& output_staging, const magpietts_decoder_attention* attention);
static bool decoder_eval_pair_impl(
    const magpietts_model& model, const std::vector<float>& text_cond, int text_len,
    const std::vector<std::vector<int32_t>>& audio_codes, int speaker, int threads,
    decoder_result& cond_result, decoder_result& uncond_result,
    magpietts_cuda_sample_request* cuda_sample, const magpietts_backend_tensor* text_cond_device,
    magpietts_backend_tensor* cond_hidden_out, magpietts_backend_tensor* uncond_hidden_out,
    MagpiePinnedHostScratch& output_staging, const magpietts_decoder_attention* attention);
static bool decoder_eval_cached_impl(
    const magpietts_model& model, const std::vector<float>& text_cond, int text_len,
    const std::vector<std::vector<int32_t>>& audio_codes, int speaker, bool conditional,
    int threads, DecoderKvCache& kv_state, decoder_result& result,
    magpietts_cuda_sample_request* cuda_sample, const magpietts_backend_tensor* text_cond_device,
    magpietts_backend_tensor* hidden_out, DecoderCrossKvCache* cross_kv,
    MagpiePinnedHostScratch& output_staging, const magpietts_decoder_attention* attention);
static bool decoder_eval_cached_pair_impl(
    const magpietts_model& model, const std::vector<float>& text_cond, int text_len,
    const std::vector<std::vector<int32_t>>& audio_codes, int speaker, int threads,
    DecoderKvCache& cond_kv, DecoderKvCache& uncond_kv, decoder_result& cond_result,
    decoder_result& uncond_result, magpietts_cuda_sample_request* cuda_sample,
    const magpietts_backend_tensor* text_cond_device, magpietts_backend_tensor* cond_hidden_out,
    magpietts_backend_tensor* uncond_hidden_out, DecoderCrossKvCache* cond_cross_kv,
    MagpiePinnedHostScratch& output_staging, const magpietts_decoder_attention* attention,
    ggml_backend_t backend = nullptr, ggml_gallocr_t* keep_allocr = nullptr,
    magpietts_uncond_prefill_cache* uncond_cache = nullptr, ggml_gallocr_t* cross_allocr = nullptr);

DecoderKvCache::~DecoderKvCache() {
    reset();
}

magpietts_uncond_prefill_cache::~magpietts_uncond_prefill_cache() {
    reset();
}

void
magpietts_uncond_prefill_cache::reset() {
    ready.store(false, std::memory_order_release);
    if (buffer) {
        ggml_backend_buffer_free(buffer);
        buffer = nullptr;
    }
    if (ctx) {
        ggml_free(ctx);
        ctx = nullptr;
    }
    k = v = hidden = nullptr;
    n_tokens = n_layers = n_embd = 0;
    codes.clear();
}

DecoderKvCache::DecoderKvCache(DecoderKvCache&& other) noexcept {
    *this = std::move(other);
}

DecoderKvCache&
DecoderKvCache::operator=(DecoderKvCache&& other) noexcept {
    if (this != &other) {
        reset();
        ctx = other.ctx;
        buffer = other.buffer;
        memory_k = other.memory_k;
        memory_v = other.memory_v;
        n_ctx = other.n_ctx;
        n_layers = other.n_layers;
        n_embd = other.n_embd;
        n_tokens = other.n_tokens;
        other.ctx = nullptr;
        other.buffer = nullptr;
        other.memory_k = nullptr;
        other.memory_v = nullptr;
        other.n_ctx = 0;
        other.n_layers = 0;
        other.n_embd = 0;
        other.n_tokens = 0;
    }
    return *this;
}

void
DecoderKvCache::reset() {
    if (buffer) {
        ggml_backend_buffer_free(buffer);
        buffer = nullptr;
    }
    if (ctx) {
        ggml_free(ctx);
        ctx = nullptr;
    }
    memory_k = nullptr;
    memory_v = nullptr;
    n_ctx = 0;
    n_layers = 0;
    n_embd = 0;
    n_tokens = 0;
}

void
DecoderKvCache::clear() {
    n_tokens = 0;
}

bool
DecoderKvCache::init(const magpietts_model& model) {
    const magpietts_hparams& h = model.hparams;
    return init(model.backend, h.n_dec_layer, h.n_ctx, h.n_embd, "decoder");
}

bool
DecoderKvCache::init(
    ggml_backend_t backend, int layer_count, int context_length, int embedding_dim,
    const char* label) {
    if (ctx) {
        if (n_ctx != context_length || n_layers != layer_count || n_embd != embedding_dim) {
            reset();
        } else {
            return true;
        }
    }

    ggml_init_params params = {
        /*.mem_size   =*/ggml_tensor_overhead() * 2,
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ctx = ggml_init(params);
    if (!ctx) {
        fprintf(stderr, "failed to allocate %s KV context\n", label);
        return false;
    }

    const int64_t n_elements = (int64_t)layer_count * context_length * embedding_dim;
    memory_k = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_elements);
    memory_v = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_elements);
    buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        fprintf(
            stderr, "failed to allocate %s KV buffer on backend %s\n", label,
            ggml_backend_name(backend));
        reset();
        return false;
    }

    n_ctx = context_length;
    n_layers = layer_count;
    n_embd = embedding_dim;
    n_tokens = 0;
    return true;
}

DecoderCrossKvCache::~DecoderCrossKvCache() {
    reset();
}

DecoderCrossKvCache::DecoderCrossKvCache(DecoderCrossKvCache&& other) noexcept {
    *this = std::move(other);
}

DecoderCrossKvCache&
DecoderCrossKvCache::operator=(DecoderCrossKvCache&& other) noexcept {
    if (this != &other) {
        reset();
        ctx = other.ctx;
        buffer = other.buffer;
        memory_k = other.memory_k;
        memory_v = other.memory_v;
        text_len = other.text_len;
        capacity = other.capacity;
        n_layers = other.n_layers;
        n_cross_dim = other.n_cross_dim;
        valid = other.valid;
        other.ctx = nullptr;
        other.buffer = nullptr;
        other.memory_k = nullptr;
        other.memory_v = nullptr;
        other.text_len = 0;
        other.n_layers = 0;
        other.n_cross_dim = 0;
        other.valid = false;
    }
    return *this;
}

void
DecoderCrossKvCache::reset() {
    if (buffer) {
        ggml_backend_buffer_free(buffer);
        buffer = nullptr;
    }
    if (ctx) {
        ggml_free(ctx);
        ctx = nullptr;
    }
    memory_k = nullptr;
    memory_v = nullptr;
    capacity = 0;
    text_len = 0;
    n_layers = 0;
    n_cross_dim = 0;
    valid = false;
}

void
DecoderCrossKvCache::clear() {
    valid = false;
}

bool
DecoderCrossKvCache::validFor(const magpietts_model& model, int requested_text_len) const {
    const magpietts_hparams& h = model.hparams;
    const int cross_dim = h.n_cross_head * h.n_cross_dhead;
    return valid && ctx && memory_k && memory_v && text_len == requested_text_len &&
           n_layers == h.n_dec_layer && n_cross_dim == cross_dim;
}

bool
DecoderCrossKvCache::init(const magpietts_model& model, int requested_text_len) {
    if (requested_text_len <= 0) {
        fprintf(stderr, "decoder cross KV cache requires positive text length\n");
        return false;
    }

    const magpietts_hparams& h = model.hparams;
    const int cross_dim = h.n_cross_head * h.n_cross_dhead;
    if (cross_dim <= 0 || h.n_dec_layer <= 0) {
        fprintf(
            stderr, "decoder cross KV cache has invalid dimensions: layers=%d cross_dim=%d\n",
            h.n_dec_layer, cross_dim);
        return false;
    }

    // Rows are allocated in granules so consecutive text chunks of similar length reuse the
    // buffer (and the persistent decoder graph built on it); padded rows stay zero and are
    // masked out of the attention by the persistent graph.
    constexpr int kTextCapacityGranule = 128;
    int wanted_capacity = (requested_text_len + kTextCapacityGranule - 1) / kTextCapacityGranule *
                          kTextCapacityGranule;
#if defined(MAGPIETTS_CUDA_SAMPLING)
    // The persistent decoder runtime is built on this buffer; allocate the fused step's full
    // text window once so a longer sentence never forces a rebuild.
    if (model.backend && ggml_backend_is_cuda(model.backend))
        wanted_capacity = std::max(wanted_capacity, MAGPIETTS_DECODER_FUSED_MAX_TEXT);
#endif
    if (ctx) {
        if (capacity < requested_text_len || n_layers != h.n_dec_layer ||
            n_cross_dim != cross_dim) {
            reset();
        } else {
            if (text_len != requested_text_len) {
                ggml_backend_tensor_memset(memory_k, 0, 0, ggml_nbytes(memory_k));
                ggml_backend_tensor_memset(memory_v, 0, 0, ggml_nbytes(memory_v));
            }
            text_len = requested_text_len;
            valid = false;
            return true;
        }
    }

    ggml_init_params params = {
        /*.mem_size   =*/ggml_tensor_overhead() * 2,
        /*.mem_buffer =*/nullptr,
        /*.no_alloc   =*/true,
    };
    ctx = ggml_init(params);
    if (!ctx) {
        fprintf(stderr, "failed to allocate decoder cross KV context\n");
        return false;
    }

    const int64_t n_elements = (int64_t)h.n_dec_layer * wanted_capacity * cross_dim;
    memory_k = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_elements);
    memory_v = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_elements);
    buffer = ggml_backend_alloc_ctx_tensors(ctx, model.backend);
    if (!buffer) {
        fprintf(
            stderr, "failed to allocate decoder cross KV buffer on backend %s\n",
            ggml_backend_name(model.backend));
        reset();
        return false;
    }

    ggml_backend_tensor_memset(memory_k, 0, 0, ggml_nbytes(memory_k));
    ggml_backend_tensor_memset(memory_v, 0, 0, ggml_nbytes(memory_v));
    text_len = requested_text_len;
    capacity = wanted_capacity;
    n_layers = h.n_dec_layer;
    n_cross_dim = cross_dim;
    valid = false;
    return true;
}

static bool
ensure_decoder_cross_kv_cache(
    const magpietts_model& model, const std::vector<float>& text_cond, int text_len, int threads,
    DecoderCrossKvCache* cross_kv, const magpietts_backend_tensor* text_cond_device,
    ggml_backend_t backend = nullptr, ggml_gallocr_t* keep_allocr = nullptr) {
    if (!cross_kv || !model.decoder.has_cross) {
        return true;
    }
    if (cross_kv->validFor(model, text_len)) {
        return true;
    }
    if (!cross_kv->init(model, text_len)) {
        return false;
    }

    const ggml_nvtx::range nvtx_range("magpietts_decoder_cross_kv_cache_build");
    const magpietts_transformer& tr = model.decoder;
    const int64_t cross_dim = (int64_t)tr.n_cross_head * tr.n_cross_dhead;

    ggml_context* ctx = new_graph_context();
    ggml_cgraph* gf = ggml_new_graph_custom(ctx, MAGPIETTS_MAX_NODES, false);
    std::vector<std::pair<std::string, std::vector<float>>> f32_inputs;
    const bool use_device_text = text_cond_device && text_cond_device->tensor;

    ggml_tensor* memory = nullptr;
    if (use_device_text) {
        memory = text_cond_device->tensor;
    } else {
        memory = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, model.hparams.n_embd, text_len);
        ggml_set_name(memory, "magpietts_decoder_cross_text_cond");
        ggml_set_input(memory);
        f32_inputs.push_back({"magpietts_decoder_cross_text_cond", text_cond});
    }

    for (int il = 0; il < (int)tr.layers.size(); ++il) {
        const magpietts_layer& layer = tr.layers[il];
        if (!layer.has_cross) {
            continue;
        }
        ggml_tensor* mem_norm = layer_norm(ctx, memory, layer.norm_xattn_memory);
        ggml_tensor* kv = linear(ctx, layer.cross_kv, mem_norm);
        ggml_tensor* kcur = ggml_view_2d(ctx, kv, cross_dim, text_len, kv->nb[1], 0);
        ggml_tensor* vcur = ggml_view_2d(
            ctx, kv, cross_dim, text_len, kv->nb[1], (size_t)ggml_element_size(kv) * cross_dim);

        const size_t layer_offset =
            (size_t)il * cross_kv->capacity * cross_dim * ggml_element_size(cross_kv->memory_k);
        ggml_tensor* k_dst =
            ggml_view_1d(ctx, cross_kv->memory_k, text_len * cross_dim, layer_offset);
        ggml_tensor* v_dst =
            ggml_view_1d(ctx, cross_kv->memory_v, text_len * cross_dim, layer_offset);

        ggml_tensor* k_copy = ggml_cpy(ctx, kcur, k_dst);
        const std::string k_name = "magpietts_decoder_cross_kv_copy_k_" + std::to_string(il);
        ggml_set_name(k_copy, k_name.c_str());
        ggml_build_forward_expand(gf, k_copy);

        ggml_tensor* v_copy = ggml_cpy(ctx, vcur, v_dst);
        const std::string v_name = "magpietts_decoder_cross_kv_copy_v_" + std::to_string(il);
        ggml_set_name(v_copy, v_name.c_str());
        ggml_build_forward_expand(gf, v_copy);
    }

    const bool ok =
        compute_graph(model, ctx, gf, {}, f32_inputs, threads, keep_allocr, backend, true);
    ggml_free(ctx);
    if (!ok) {
        cross_kv->clear();
        return false;
    }
    cross_kv->valid = true;
    return true;
}

static bool
prepare_attention_prior_input(
    ggml_context* ctx, int text_len, const magpietts_decoder_attention* attention,
    std::vector<std::pair<std::string, std::vector<float>>>& f32_inputs, ggml_tensor*& prior) {
    prior = nullptr;
    if (!attention || !attention->prior) {
        return true;
    }
    if ((int)attention->prior->size() != text_len) {
        fprintf(
            stderr, "attention prior length %zu does not match text length %d\n",
            attention->prior->size(), text_len);
        return false;
    }
    prior = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, text_len);
    ggml_set_name(prior, "magpietts_decoder_attention_prior");
    ggml_set_input(prior);
    f32_inputs.push_back({"magpietts_decoder_attention_prior", *attention->prior});
    return true;
}

static bool
read_alignment_outputs(
    const magpietts_model& model, MagpiePinnedHostScratch& output_staging,
    const std::vector<ggml_tensor*>& outputs, int text_len,
    const magpietts_decoder_attention* attention) {
    if (!attention || !attention->alignment_scores) {
        return true;
    }
    attention->alignment_scores->clear();
    if (outputs.empty()) {
        return true;
    }

    std::vector<float> sum((size_t)text_len, 0.0f);
    int count = 0;
    for (ggml_tensor* t : outputs) {
        if (!t || t->ne[0] != text_len || t->ne[1] <= 0) {
            fprintf(stderr, "unexpected cross-attention output shape while reading alignment\n");
            return false;
        }
        const int heads = (int)t->ne[1];
        std::vector<float> tmp((size_t)text_len * heads);
        magpietts_backend_tensor_get_staged(
            model, output_staging, t, tmp.data(), 0, tmp.size() * sizeof(float));
        for (int h = 0; h < heads; ++h) {
            const size_t off = (size_t)h * text_len;
            for (int i = 0; i < text_len; ++i) {
                sum[(size_t)i] += tmp[off + i];
            }
        }
        count += heads;
    }
    if (count <= 0) {
        return true;
    }
    attention->alignment_scores->resize((size_t)text_len);
    for (int i = 0; i < text_len; ++i) {
        (*attention->alignment_scores)[(size_t)i] = sum[(size_t)i] / (float)count;
    }
    return true;
}

namespace {

constexpr int kMagpieCfgLanes = 2;

bool
runtime_layer_selected(const std::vector<int32_t>& layers, int layer) {
    return layers.empty() ||
           std::find(layers.begin(), layers.end(), static_cast<int32_t>(layer)) != layers.end();
}

std::string
runtime_kv_name(int layer) {
    return "magpietts.decoder.runtime.kv." + std::to_string(layer);
}

// Single-token decoder graph with external cross-K/V and persistent self-K/V storage.
class PersistentDecoderModule final : public ggml_runtime::Module {
   public:
    PersistentDecoderModule(
        const magpietts_model& model, const DecoderCrossKvCache& cross_kv, int text_capacity,
        int cache_len)
        : model_(model), cross_kv_(cross_kv), text_len_(text_capacity), cache_len_(cache_len) {
        for (int layer = 0; layer < static_cast<int>(model_.decoder.layers.size()); ++layer) {
            if (model_.decoder.layers[layer].has_cross &&
                runtime_layer_selected(model_.decoder.estimate_alignment_from_layers, layer)) {
                ++alignment_count_;
            }
        }
    }

    void define_tensors(ggml_runtime::Session* session) override {
        std::unordered_set<const ggml_tensor*> seen;
        int imported = 0;
        auto import = [&](ggml_tensor* tensor) {
            if (!tensor || !seen.insert(tensor).second) {
                return;
            }
            session->import_model_tensor(
                "magpietts.decoder.external." + std::to_string(imported++), tensor);
        };

        for (ggml_tensor* embedding : model_.audio_embeddings) import(embedding);
        import(model_.decoder.pos_emb);
        import(model_.decoder.norm_out);
        for (const magpietts_layer& layer : model_.decoder.layers) {
            import(layer.norm_self);
            import(layer.self_qkv);
            import(layer.self_o);
            import(layer.norm_xattn_query);
            import(layer.cross_q);
            import(layer.cross_o);
            import(layer.norm_ff);
            for (ggml_tensor* tensor : layer.ff_proj) import(tensor);
            for (ggml_tensor* tensor : layer.ff_out) import(tensor);
        }
        import(cross_kv_.memory_k);
        import(cross_kv_.memory_v);

        session->model_tensor_container->create_tensor_1d(
            "magpietts.decoder.runtime.slot_ids", GGML_TYPE_I32, kMagpieCfgLanes);
        for (int layer = 0; layer < model_.hparams.n_dec_layer; ++layer) {
            session->model_tensor_container->create_tensor_3d(
                runtime_kv_name(layer), GGML_TYPE_F32,
                static_cast<int64_t>(model_.hparams.n_embd) * cache_len_, kMagpieCfgLanes, 2);
        }
    }

    ggml_runtime::TensorBag build_graph(
        ggml_runtime::Session* session, ggml_runtime::TensorBag inputs,
        ggml_runtime::TensorContainer* tc) override {
        if (inputs.tensor_count() != 5) {
            throw std::runtime_error("Magpie persistent decoder expects five inputs");
        }
        const auto tokens = inputs.get_tensor(0);
        const auto position = inputs.get_tensor(1);
        const auto cache_meta = inputs.get_tensor(2);
        const auto prior = inputs.get_tensor(3);  // log prior + padding mask [text capacity]
        const auto mask = inputs.get_tensor(4);   // padding mask only [text capacity]
        const auto bf_ctx = tc->get_ctx_of_buffer_type(tokens.buft);
        ggml_context* ctx = bf_ctx.ctx;
        const magpietts_hparams& h = model_.hparams;
        const magpietts_transformer& tr = model_.decoder;

        ggml_tensor* audio = nullptr;
        for (int codebook = 0; codebook < h.stacked_audio_codebooks(); ++codebook) {
            ggml_tensor* token = ggml_view_1d(
                ctx, tokens.tensor, 1, static_cast<size_t>(codebook) * sizeof(int32_t));
            ggml_tensor* embedding = ggml_get_rows(ctx, model_.audio_embeddings[codebook], token);
            audio = audio ? ggml_add(ctx, audio, embedding) : embedding;
        }
        audio = ggml_scale(ctx, audio, 1.0f / static_cast<float>(h.stacked_audio_codebooks()));
        audio = ggml_add(ctx, audio, ggml_get_rows(ctx, tr.pos_emb, position.tensor));
        // Store CFG lanes as projection columns for two-column MMVF.
        ggml_tensor* x = ggml_concat(ctx, audio, audio, 1);  // [E,CFG=2]

        const int64_t d_head = tr.n_embd / tr.n_head;
        auto slots = session->model_tensor_container->get_tensor_by_name(
            "magpietts.decoder.runtime.slot_ids");
        std::vector<ggml_tensor*> alignment_outputs;

        for (int layer_index = 0; layer_index < static_cast<int>(tr.layers.size()); ++layer_index) {
            const magpietts_layer& layer = tr.layers[layer_index];
            ggml_tensor* residual = x;
            ggml_tensor* cur = layer_norm(ctx, x, layer.norm_self);
            ggml_tensor* qkv = linear(ctx, layer.self_qkv, cur);
            const size_t element = ggml_element_size(qkv);
            auto split_heads = [&](size_t offset) {
                // Expose Q/K/V as [d_head,1,n_head,B] views without staging copies.
                return ggml_view_4d(
                    ctx, qkv, d_head, 1, tr.n_head, kMagpieCfgLanes, qkv->nb[1],
                    static_cast<size_t>(d_head) * element, qkv->nb[1], offset);
            };
            ggml_tensor* q = split_heads(0);
            ggml_tensor* k = split_heads(static_cast<size_t>(tr.n_embd) * element);
            ggml_tensor* v = split_heads(static_cast<size_t>(2 * tr.n_embd) * element);
            auto kv =
                session->model_tensor_container->get_tensor_by_name(runtime_kv_name(layer_index));
#if defined(NEMO_SPEECH_GGML_PATCHED)
            ggml_tensor* heads = nemo_speech::kernels::fused_attn_cached(
                ctx, q, k, v, nullptr, kv.tensor, slots.tensor, cache_meta.tensor, cache_len_,
                1.0f / std::sqrt(static_cast<float>(d_head)), true);
#else
            (void)q;
            (void)k;
            (void)v;
            (void)kv;
            ggml_tensor* heads = nullptr;
            throw std::runtime_error("Magpie persistent decoder requires patched ggml");
#endif
            ggml_tensor* merged = ggml_reshape_2d(
                ctx, ggml_permute(ctx, heads, 0, 2, 1, 3), tr.n_embd, kMagpieCfgLanes);
            x = ggml_add(ctx, residual, linear(ctx, layer.self_o, merged));

            // Text cross-attention applies only to the conditional lane.
            if (tr.has_cross && layer.has_cross) {
                ggml_tensor* cond = ggml_view_2d(ctx, x, tr.n_embd, 1, x->nb[1], 0);
                ggml_tensor* uncond = ggml_view_2d(ctx, x, tr.n_embd, 1, x->nb[1], x->nb[1]);
                ggml_tensor* cross_in = layer_norm(ctx, cond, layer.norm_xattn_query);
                ggml_tensor* last_attn = nullptr;
                const bool apply_prior =
                    tr.apply_attention_prior &&
                    runtime_layer_selected(tr.apply_prior_to_layers, layer_index);
                const bool collect =
                    runtime_layer_selected(tr.estimate_alignment_from_layers, layer_index);
                ggml_tensor* cross = cross_attention_cached(
                    ctx, tr, layer, cross_kv_, layer_index, cross_in, nullptr,
                    collect ? &last_attn : nullptr, true, apply_prior ? prior.tensor : mask.tensor,
                    text_len_);
                cond = ggml_add(ctx, cond, cross);
                x = ggml_concat(ctx, cond, uncond, 1);
                if (last_attn) {
                    alignment_outputs.push_back(last_attn);
                }
            }

            residual = x;
            cur = layer_norm(ctx, x, layer.norm_ff);
            cur = causal_conv1d(ctx, cur, layer.ff_proj);
            cur = ggml_gelu(ctx, cur);
            cur = causal_conv1d(ctx, cur, layer.ff_out);
            x = ggml_add(ctx, residual, cur);
        }
        if (tr.norm_out)
            x = layer_norm(ctx, x, tr.norm_out);

        ggml_tensor* cond =
            ggml_cont_2d(ctx, ggml_view_2d(ctx, x, tr.n_embd, 1, x->nb[1], 0), tr.n_embd, 1);
        ggml_tensor* uncond =
            ggml_cont_2d(ctx, ggml_view_2d(ctx, x, tr.n_embd, 1, x->nb[1], x->nb[1]), tr.n_embd, 1);
        ggml_set_name(cond, "magpietts_decoder_runtime_hidden_cond");
        ggml_set_name(uncond, "magpietts_decoder_runtime_hidden_uncond");
        ggml_runtime::TensorBag outputs;
        outputs.add_tensor({cond, bf_ctx.buft});
        outputs.add_tensor({uncond, bf_ctx.buft});
        if (alignment_outputs.size() != alignment_count_) {
            throw std::runtime_error("Magpie persistent decoder alignment topology changed");
        }
        if (!alignment_outputs.empty()) {
            ggml_tensor* sum = nullptr;
            for (ggml_tensor* alignment : alignment_outputs) {
                ggml_tensor* per_layer = alignment;
                if (tr.n_cross_head > 1) {
                    per_layer = ggml_reshape_1d(
                        ctx, ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, alignment))),
                        text_len_);
                } else {
                    per_layer = ggml_reshape_1d(ctx, alignment, text_len_);
                }
                sum = sum ? ggml_add(ctx, sum, per_layer) : per_layer;
            }
            ggml_tensor* mean = ggml_scale(
                ctx, sum, 1.0f / static_cast<float>(alignment_outputs.size() * tr.n_cross_head));
            ggml_set_name(mean, "magpietts_decoder_runtime_alignment_mean");
            outputs.add_tensor({mean, bf_ctx.buft});
        }
        return outputs;
    }

    void set_data(ggml_runtime::Session* session) override {
        const int32_t slots[kMagpieCfgLanes] = {0, 1};
        auto slot_ids = session->model_tensor_container->get_tensor_by_name(
            "magpietts.decoder.runtime.slot_ids");
        ggml_backend_tensor_set(slot_ids.tensor, slots, 0, sizeof(slots));
        for (int layer = 0; layer < model_.hparams.n_dec_layer; ++layer) {
            auto kv = session->model_tensor_container->get_tensor_by_name(runtime_kv_name(layer));
            ggml_backend_tensor_memset(kv.tensor, 0, 0, ggml_nbytes(kv.tensor));
        }
    }

    size_t alignment_count() const { return alignment_count_; }

   private:
    const magpietts_model& model_;
    const DecoderCrossKvCache& cross_kv_;
    int text_len_ = 0;
    int cache_len_ = 0;
    size_t alignment_count_ = 0;
};

}  // namespace

static int
checked_persistent_cache_len(const magpietts_model& model, int stacked_position_budget) {
    const int64_t cache_len =
        static_cast<int64_t>(model.hparams.baked_context_length) + stacked_position_budget - 1;
    if (cache_len <= 0 || cache_len >= model.hparams.n_ctx) {
        throw std::runtime_error("invalid persistent Magpie decoder cache length");
    }
    return static_cast<int>(cache_len);
}

// Position budget for a persistent runtime: at least the model default, so requests share it.
static int
persistent_budget(const magpietts_model& model, int stacked_position_budget) {
    const magpietts_hparams& h = model.hparams;
    const int stacking = std::max(1, (int)h.frame_stacking_factor);
    const int model_budget = (h.max_decoder_steps + stacking - 1) / stacking;
    if (model_budget <= stacked_position_budget ||
        (int64_t)h.baked_context_length + model_budget - 1 >= h.n_ctx)
        return stacked_position_budget;
    return model_budget;
}

class MagpieDecoder::PersistentDecoderRuntime {
   public:
    PersistentDecoderRuntime(
        const magpietts_model& model, const DecoderCrossKvCache& cross_kv, int text_len,
        int stacked_position_budget)
        : model_(model), cross_kv_(&cross_kv), cross_k_(cross_kv.memory_k), text_len_(text_len),
          text_capacity_(cross_kv.capacity > 0 ? cross_kv.capacity : text_len),
          stacked_position_budget_(stacked_position_budget),
          cache_len_(checked_persistent_cache_len(model, stacked_position_budget)),
          backend_manager_(ggml_runtime::Params{true, 0, nullptr}, model.backend),
          module_(model, cross_kv, text_capacity_, cache_len_),
          session_(backend_manager_, &module_, nullptr) {
        session_.set_run_cache_capacity(1);
        session_.setup();
        init_fused();
    }

    ~PersistentDecoderRuntime() {
#if defined(MAGPIETTS_CUDA_SAMPLING)
        if (fused_)
            magpietts_decoder_fused_free(fused_);
        if (fused_dev_)
            cudaFree(fused_dev_);
        if (fused_host_)
            cudaFreeHost(fused_host_);
#endif
    }

    // The graph depends on the cross cache buffer and its row capacity, not on the exact text
    // length: chunks up to the capacity reuse the runtime (set_text_len updates the mask), as
    // does any request budget up to the built one (the ring cache attends its valid suffix).
    bool matches(
        const DecoderCrossKvCache* cross_kv, int text_len, int stacked_position_budget) const {
        return cross_kv == cross_kv_ && cross_kv->memory_k == cross_k_ &&
               cross_kv->capacity == text_capacity_ && text_len > 0 && text_len <= text_capacity_ &&
               stacked_position_budget <= stacked_position_budget_;
    }

    void set_text_len(int text_len) { text_len_ = text_len; }

    bool sequence_matches(int n_tokens) const { return n_tokens == n_tokens_; }

    void seed(const DecoderKvCache& cond, const DecoderKvCache& uncond) {
        if (cond.n_tokens <= 0 || cond.n_tokens != uncond.n_tokens || cond.n_tokens > cache_len_) {
            throw std::runtime_error("cannot seed persistent decoder from incompatible KV caches");
        }
        ggml_context* ctx = new_graph_context();
        const size_t element = sizeof(float);
        const size_t source_layer_bytes = static_cast<size_t>(cond.n_ctx) * cond.n_embd * element;
        const size_t copy_elements = static_cast<size_t>(cond.n_tokens) * cond.n_embd;
        const size_t destination_token = static_cast<size_t>(cache_len_ - cond.n_tokens);
        for (int layer = 0; layer < cond.n_layers; ++layer) {
            auto arena =
                session_.model_tensor_container->get_tensor_by_name(runtime_kv_name(layer));
            for (int plane = 0; plane < 2; ++plane) {
                ggml_tensor* dst_base = arena.tensor;
                ggml_tensor* cond_src_base = plane == 0 ? cond.memory_k : cond.memory_v;
                ggml_tensor* uncond_src_base = plane == 0 ? uncond.memory_k : uncond.memory_v;
                const ggml_tensor* sources[kMagpieCfgLanes] = {cond_src_base, uncond_src_base};
                for (int lane = 0; lane < kMagpieCfgLanes; ++lane) {
                    ggml_tensor* src = ggml_view_1d(
                        ctx, const_cast<ggml_tensor*>(sources[lane]), copy_elements,
                        static_cast<size_t>(layer) * source_layer_bytes);
                    const size_t dst_offset = static_cast<size_t>(plane) * dst_base->nb[2] +
                                              static_cast<size_t>(lane) * dst_base->nb[1] +
                                              destination_token * cond.n_embd * element;
                    ggml_tensor* dst = ggml_view_1d(ctx, dst_base, copy_elements, dst_offset);
                    ggml_backend_tensor_copy_async(model_.backend, model_.backend, src, dst);
                }
            }
        }
        ggml_backend_synchronize(model_.backend);
        ggml_free(ctx);
        n_tokens_ = cond.n_tokens;
        valid_tokens_ = cond.n_tokens;
        ring_head_ = 0;
    }

    bool eval(
        const std::vector<std::vector<int32_t>>& audio_codes, DecoderKvCache& cond_kv,
        DecoderKvCache& uncond_kv, decoder_result& cond_result, decoder_result& uncond_result,
        magpietts_backend_tensor* cond_hidden_out, magpietts_backend_tensor* uncond_hidden_out,
        const magpietts_decoder_attention* attention) {
        const ggml_nvtx::range nvtx_range("magpietts_persistent_decoder_eval");
        const magpietts_hparams& h = model_.hparams;
        if (!cond_hidden_out || !uncond_hidden_out || !cond_hidden_out->tensor ||
            !uncond_hidden_out->tensor ||
            static_cast<int>(audio_codes.size()) != h.audio_codebooks || audio_codes.empty()) {
            return false;
        }
        const size_t raw_len = audio_codes[0].size();
        if (raw_len == 0 || raw_len % h.frame_stacking_factor != 0)
            return false;
        for (const auto& codes : audio_codes) {
            if (codes.size() != raw_len)
                return false;
        }
        const int total_len =
            h.baked_context_length + static_cast<int>(raw_len / h.frame_stacking_factor);
        if (total_len != n_tokens_ + 1 || n_tokens_ >= cache_len_)
            return false;

        std::vector<int32_t> tokens(static_cast<size_t>(h.stacked_audio_codebooks()));
        const size_t frame_start = raw_len - static_cast<size_t>(h.frame_stacking_factor);
        for (int lane = 0; lane < h.frame_stacking_factor; ++lane) {
            for (int codebook = 0; codebook < h.audio_codebooks; ++codebook) {
                tokens[static_cast<size_t>(codebook + lane * h.audio_codebooks)] =
                    audio_codes[static_cast<size_t>(codebook)][frame_start + lane];
            }
        }
        const int32_t position = n_tokens_;
        // Column-major [CFG lane, {ring head, valid length}]. The fused attention kernel reads
        // only the active suffix while the graph and arena shapes remain constant.
        const int32_t cache_meta[kMagpieCfgLanes * 2] = {
            ring_head_, ring_head_, valid_tokens_, valid_tokens_};
        // Padded text rows (>= text_len_) get a large negative bias in every cross layer; layers
        // with an attention prior additionally receive the log prior on the real rows.
        constexpr float kPadMask = -1.0e30f;
        std::vector<float> log_prior(static_cast<size_t>(text_capacity_), 0.0f);
        std::vector<float> pad_mask(static_cast<size_t>(text_capacity_), 0.0f);
        for (int i = text_len_; i < text_capacity_; ++i) {
            log_prior[static_cast<size_t>(i)] = kPadMask;
            pad_mask[static_cast<size_t>(i)] = kPadMask;
        }
        if (attention && attention->prior) {
            if (static_cast<int>(attention->prior->size()) != text_len_)
                return false;
            for (int i = 0; i < text_len_; ++i) {
                log_prior[static_cast<size_t>(i)] =
                    std::log(std::max((*attention->prior)[static_cast<size_t>(i)], 1.0e-20f));
            }
        }

        std::vector<ggml_runtime::Session::Input> inputs = {
            {"magpietts.decoder.runtime.tokens",
             GGML_TYPE_I32,
             tokens.data(),
             {h.stacked_audio_codebooks()}},
            {"magpietts.decoder.runtime.position", GGML_TYPE_I32, &position, {1}},
            {"magpietts.decoder.runtime.cache_meta",
             GGML_TYPE_I32,
             cache_meta,
             {kMagpieCfgLanes, 2}},
            {"magpietts.decoder.runtime.prior", GGML_TYPE_F32, log_prior.data(), {text_capacity_}},
            {"magpietts.decoder.runtime.mask", GGML_TYPE_F32, pad_mask.data(), {text_capacity_}}};

        const bool has_alignment = module_.alignment_count() > 0;
#if defined(MAGPIETTS_CUDA_SAMPLING)
        if (fused_) {
            std::vector<float> fused_alignment;
            const bool want_alignment = has_alignment && attention && attention->alignment_scores;
            const bool defer = want_alignment && attention->defer_alignment;
            if (!run_fused(
                    tokens, position, log_prior, pad_mask, (float*)cond_hidden_out->tensor->data,
                    (float*)uncond_hidden_out->tensor->data,
                    want_alignment ? &fused_alignment : nullptr, defer))
                return false;
            if (want_alignment && !defer)
                *attention->alignment_scores = std::move(fused_alignment);
            ++n_tokens_;
            valid_tokens_ = std::min(cache_len_, valid_tokens_ + 1);
            ring_head_ = (ring_head_ + 1) % cache_len_;
            cond_kv.n_tokens = n_tokens_;
            uncond_kv.n_tokens = n_tokens_;
            cond_result.hidden_last.clear();
            uncond_result.hidden_last.clear();
            return true;
        }
#endif
        ggml_runtime::DeviceTensor cond_device;
        ggml_runtime::DeviceTensor uncond_device;
        std::vector<float> alignment(static_cast<size_t>(text_capacity_));
        std::vector<ggml_runtime::Session::Output> outputs(has_alignment ? 3 : 2);
        outputs[0].index = 0;
        outputs[0].device_tensor = &cond_device;
        outputs[1].index = 1;
        outputs[1].device_tensor = &uncond_device;
        if (has_alignment) {
            outputs[2].index = 2;
            outputs[2].host_buffer = alignment.data();
            outputs[2].nbytes = alignment.size() * sizeof(float);
        }
        session_.run(inputs, outputs);
        ggml_backend_tensor_copy_async(
            model_.backend, model_.backend, cond_device.tensor, cond_hidden_out->tensor);
        ggml_backend_tensor_copy_async(
            model_.backend, model_.backend, uncond_device.tensor, uncond_hidden_out->tensor);

        if (attention && attention->alignment_scores) {
            attention->alignment_scores->assign(alignment.begin(), alignment.begin() + text_len_);
        }

        ++n_tokens_;
        valid_tokens_ = std::min(cache_len_, valid_tokens_ + 1);
        ring_head_ = (ring_head_ + 1) % cache_len_;
        cond_kv.n_tokens = n_tokens_;
        uncond_kv.n_tokens = n_tokens_;
        cond_result.hidden_last.clear();
        uncond_result.hidden_last.clear();
        return true;
    }

   private:
    // Single-launch CUDA decoder step (magpietts_decoder_fused.cu) replacing the ggml graph
    // whenever the projections are Q8_0, the shapes fit and the GPU supports it.
    void init_fused() {
#if defined(MAGPIETTS_CUDA_SAMPLING)
        if (!model_.backend || !ggml_backend_is_cuda(model_.backend))
            return;
        const magpietts_hparams& h = model_.hparams;
        const magpietts_transformer& tr = model_.decoder;
        if (!tr.has_cross || tr.n_cross_head != 1)
            return;
        std::vector<magpietts_decoder_fused_layer_weights> layers(tr.layers.size());
        for (size_t i = 0; i < tr.layers.size(); ++i) {
            const magpietts_layer& L = tr.layers[i];
            magpietts_decoder_fused_layer_weights& d = layers[i];
            if (!L.self_qkv || !L.self_o || !L.norm_self || !L.norm_ff || L.ff_proj.size() != 1 ||
                L.ff_out.size() != 1 || !L.has_cross || !L.cross_q || !L.cross_o ||
                !L.norm_xattn_query)
                return;
            d.qkv = L.self_qkv->data;
            d.qkv_type = (int)L.self_qkv->type;
            d.o = L.self_o->data;
            d.o_type = (int)L.self_o->type;
            d.cross_q = L.cross_q->data;
            d.cross_q_type = (int)L.cross_q->type;
            d.cross_o = L.cross_o->data;
            d.cross_o_type = (int)L.cross_o->type;
            d.ff1 = L.ff_proj[0]->data;
            d.ff1_type = (int)L.ff_proj[0]->type;
            d.ff2 = L.ff_out[0]->data;
            d.ff2_type = (int)L.ff_out[0]->type;
            d.norm_self = (const float*)L.norm_self->data;
            d.norm_xq = (const float*)L.norm_xattn_query->data;
            d.norm_ff = (const float*)L.norm_ff->data;
            d.has_cross = true;
            d.collect_alignment = runtime_layer_selected(tr.estimate_alignment_from_layers, (int)i);
            d.apply_prior = tr.apply_attention_prior &&
                            runtime_layer_selected(tr.apply_prior_to_layers, (int)i);
        }
        std::vector<const void*> emb(h.stacked_audio_codebooks());
        for (int c = 0; c < h.stacked_audio_codebooks(); ++c) {
            if (c >= (int)model_.audio_embeddings.size() || !model_.audio_embeddings[c])
                return;
            if (model_.audio_embeddings[c]->type != model_.audio_embeddings[0]->type)
                return;
            emb[c] = model_.audio_embeddings[c]->data;
        }
        if (!tr.pos_emb)
            return;
        magpietts_decoder_fused_weights w{};
        w.n_embd = tr.n_embd;
        w.n_head = tr.n_head;
        w.n_ff = h.n_ffn;
        w.cross_dim = tr.n_cross_head * tr.n_cross_dhead;
        w.n_layers = (int)tr.layers.size();
        w.n_codebooks = h.stacked_audio_codebooks();
        w.ln_eps = MAGPIETTS_LN_EPS;
        w.audio_emb = emb.data();
        w.emb_type = (int)model_.audio_embeddings[0]->type;
        w.pos_emb = tr.pos_emb->data;
        w.pos_type = (int)tr.pos_emb->type;
        w.norm_out = tr.norm_out ? (const float*)tr.norm_out->data : nullptr;
        w.layers = layers.data();
        std::vector<float*> arena(tr.layers.size());
        for (size_t i = 0; i < tr.layers.size(); ++i) {
            auto kv = session_.model_tensor_container->get_tensor_by_name(runtime_kv_name((int)i));
            arena[i] = (float*)kv.tensor->data;
        }
        magpietts_decoder_fused_cache cache{};
        cache.cache_len = cache_len_;
        cache.kv_arena = arena.data();
        cache.text_capacity = text_capacity_;
        cache.cross_k = (const float*)cross_kv_->memory_k->data;
        cache.cross_v = (const float*)cross_kv_->memory_v->data;
        char error[256] = {};
        fused_ = magpietts_decoder_fused_create(w, cache, error, sizeof(error));
        if (!fused_) {
            fprintf(stderr, "MagpieTTS decoder: using the ggml graph (%s)\n", error);
            return;
        }
        // device + pinned host staging: tokens, prior, mask, alignment
        const size_t n_tok = (size_t)h.stacked_audio_codebooks();
        const size_t floats = 3 * (size_t)text_capacity_;
        const size_t dev_bytes = n_tok * sizeof(int32_t) + floats * sizeof(float) + 256;
        if (cudaMalloc(&fused_dev_, dev_bytes) != cudaSuccess ||
            cudaMallocHost(&fused_host_, dev_bytes) != cudaSuccess) {
            fprintf(stderr, "MagpieTTS decoder: fused step buffers failed; using the graph\n");
            magpietts_decoder_fused_free(fused_);
            fused_ = nullptr;
            return;
        }
        fprintf(
            stderr,
            "MagpieTTS decoder: fused single-launch CUDA step enabled (%d layers, %d blocks)\n",
            w.n_layers, magpietts_decoder_fused_grid(fused_));
#endif
    }

#if defined(MAGPIETTS_CUDA_SAMPLING)
    // Runs the fused step. hidden_*: device outputs; alignment (host, text_len_) filled when
    // requested.
   public:
    // Drop a deferred alignment readback that was never completed (the step that enqueued it
    // was aborted); called at the start of every decoder step.
    void discardPendingAlignment() { alignment_pending_ = false; }
    bool fusedStepExclusive() const { return magpietts_decoder_fused_exclusive(fused_); }

    // Deferred alignment: the readback into pinned memory is enqueued by run_fused and read by
    // completeAlignment once the stream has been synchronized by the caller (or here).
    bool completeAlignment(std::vector<float>* out) {
        if (!alignment_pending_)
            return true;
        alignment_pending_ = false;
        cudaStream_t stream = (cudaStream_t)ggml_backend_cuda_get_stream(model_.backend);
        if (cudaStreamSynchronize(stream) != cudaSuccess)
            return false;
        const float* h_align = (const float*)((char*)fused_host_ + 64) + 2 * (size_t)text_capacity_;
        if (out)
            out->assign(h_align, h_align + alignment_pending_len_);
        return true;
    }

   private:
    bool run_fused(
        const std::vector<int32_t>& tokens, int position, const std::vector<float>& log_prior,
        const std::vector<float>& pad_mask, float* hidden_cond, float* hidden_uncond,
        std::vector<float>* alignment_out, bool defer_alignment = false) {
        const size_t n_tok = tokens.size();
        char* hbase = (char*)fused_host_;
        char* dbase = (char*)fused_dev_;
        int32_t* h_tok = (int32_t*)hbase;
        float* h_prior = (float*)(hbase + 64);
        float* h_mask = h_prior + text_capacity_;
        float* h_align = h_mask + text_capacity_;
        int32_t* d_tok = (int32_t*)dbase;
        float* d_prior = (float*)(dbase + 64);
        float* d_mask = d_prior + text_capacity_;
        float* d_align = d_mask + text_capacity_;
        memcpy(h_tok, tokens.data(), n_tok * sizeof(int32_t));
        memcpy(h_prior, log_prior.data(), (size_t)text_capacity_ * sizeof(float));
        memcpy(h_mask, pad_mask.data(), (size_t)text_capacity_ * sizeof(float));
        cudaStream_t stream = (cudaStream_t)ggml_backend_cuda_get_stream(model_.backend);
        const size_t up = 64 + 2 * (size_t)text_capacity_ * sizeof(float);
        if (cudaMemcpyAsync(dbase, hbase, up, cudaMemcpyHostToDevice, stream) != cudaSuccess)
            return false;
        magpietts_decoder_fused_step_args st{};
        st.tokens = d_tok;
        st.position = position;
        st.ring_head = ring_head_;
        st.valid_len = valid_tokens_;
        st.text_len = text_len_;
        st.prior = d_prior;
        st.mask = d_mask;
        st.hidden_cond = hidden_cond;
        st.hidden_uncond = hidden_uncond;
        st.alignment = alignment_out ? d_align : nullptr;
        char error[256] = {};
        if (!magpietts_decoder_fused_step(fused_, stream, st, error, sizeof(error))) {
            fprintf(stderr, "MagpieTTS fused decoder step failed: %s\n", error);
            return false;
        }
        if (alignment_out) {
            if (cudaMemcpyAsync(
                    h_align, d_align, (size_t)text_capacity_ * sizeof(float),
                    cudaMemcpyDeviceToHost, stream) != cudaSuccess)
                return false;
            if (defer_alignment) {
                alignment_pending_ = true;
                alignment_pending_len_ = text_len_;
                return true;
            }
            if (cudaStreamSynchronize(stream) != cudaSuccess)
                return false;
            alignment_out->assign(h_align, h_align + text_len_);
        }
        return true;
    }
    bool alignment_pending_ = false;
    int alignment_pending_len_ = 0;
    magpietts_decoder_fused* fused_ = nullptr;
    void* fused_dev_ = nullptr;
    void* fused_host_ = nullptr;
#endif
    const magpietts_model& model_;
    const DecoderCrossKvCache* cross_kv_ = nullptr;
    const ggml_tensor* cross_k_ = nullptr;  // the allocation the graph was built on
    int text_len_ = 0;
    int text_capacity_ = 0;
    int stacked_position_budget_ = 0;
    int cache_len_ = 0;
    int n_tokens_ = 0;
    int valid_tokens_ = 0;
    int ring_head_ = 0;
    ggml_runtime::BackendManager backend_manager_;
    PersistentDecoderModule module_;
    ggml_runtime::Session session_;
};

MagpieDecoder::MagpieDecoder(const magpietts_model& model) : model_(model) {}

MagpieDecoder::~MagpieDecoder() = default;

bool
MagpieDecoder::eval(
    const std::vector<float>& text_cond, int text_len,
    const std::vector<std::vector<int32_t>>& audio_codes, int speaker, bool conditional,
    int threads, decoder_result& result, magpietts_cuda_sample_request* cuda_sample,
    const magpietts_backend_tensor* text_cond_device, magpietts_backend_tensor* hidden_out,
    const magpietts_decoder_attention* attention) const {
    return decoder_eval_impl(
        model_, text_cond, text_len, audio_codes, speaker, conditional, threads, result,
        cuda_sample, text_cond_device, hidden_out, output_staging_, attention);
}

bool
MagpieDecoder::evalPair(
    const std::vector<float>& text_cond, int text_len,
    const std::vector<std::vector<int32_t>>& audio_codes, int speaker, int threads,
    decoder_result& cond_result, decoder_result& uncond_result,
    magpietts_cuda_sample_request* cuda_sample, const magpietts_backend_tensor* text_cond_device,
    magpietts_backend_tensor* cond_hidden_out, magpietts_backend_tensor* uncond_hidden_out,
    const magpietts_decoder_attention* attention) const {
    return decoder_eval_pair_impl(
        model_, text_cond, text_len, audio_codes, speaker, threads, cond_result, uncond_result,
        cuda_sample, text_cond_device, cond_hidden_out, uncond_hidden_out, output_staging_,
        attention);
}

bool
MagpieDecoder::evalCached(
    const std::vector<float>& text_cond, int text_len,
    const std::vector<std::vector<int32_t>>& audio_codes, int speaker, bool conditional,
    int threads, DecoderKvCache& kv_state, decoder_result& result,
    magpietts_cuda_sample_request* cuda_sample, const magpietts_backend_tensor* text_cond_device,
    magpietts_backend_tensor* hidden_out, DecoderCrossKvCache* cross_kv,
    const magpietts_decoder_attention* attention) const {
    return decoder_eval_cached_impl(
        model_, text_cond, text_len, audio_codes, speaker, conditional, threads, kv_state, result,
        cuda_sample, text_cond_device, hidden_out, cross_kv, output_staging_, attention);
}

bool
MagpieDecoder::evalCachedPair(
    const std::vector<float>& text_cond, int text_len,
    const std::vector<std::vector<int32_t>>& audio_codes, int speaker, int threads,
    DecoderKvCache& cond_kv, DecoderKvCache& uncond_kv, decoder_result& cond_result,
    decoder_result& uncond_result, int stacked_position_budget,
    magpietts_cuda_sample_request* cuda_sample, const magpietts_backend_tensor* text_cond_device,
    magpietts_backend_tensor* cond_hidden_out, magpietts_backend_tensor* uncond_hidden_out,
    DecoderCrossKvCache* cond_cross_kv, const magpietts_decoder_attention* attention) const {
#if defined(MAGPIETTS_CUDA_SAMPLING)
    if (persistent_runtime_) {
        persistent_runtime_->discardPendingAlignment();
    }
#endif
    // A runtime built for another text chunk (different text length or cross cache) is stale.
    // Drop it before choosing the path: the chunk loop has already cleared the KV caches, so
    // this costs nothing here, whereas noticing it after the new chunk's eager prefill (inside
    // the persistent branch below) clears the freshly filled caches and forces a second prefill.
    if (persistent_runtime_ && cond_cross_kv != nullptr &&
        !persistent_runtime_->matches(cond_cross_kv, text_len, stacked_position_budget)) {
        persistent_runtime_.reset();
        if (persistent_owns_kv_) {
            cond_kv.clear();
            uncond_kv.clear();
        }
    }
    const bool persistent_candidate =
        cuda_sample == nullptr && cond_hidden_out != nullptr && uncond_hidden_out != nullptr &&
        cond_cross_kv != nullptr && cond_cross_kv->validFor(model_, text_len) &&
        model_.hparams.dec_kernel == 1 &&
        magpietts_fused_cached_attention_available(model_.backend) && cond_kv.n_tokens > 0 &&
        cond_kv.n_tokens == uncond_kv.n_tokens;
    if (persistent_candidate) {
        try {
            if (persistent_runtime_) {
                persistent_runtime_->set_text_len(text_len);
            }
            if (persistent_runtime_ &&
                !persistent_runtime_->matches(cond_cross_kv, text_len, stacked_position_budget)) {
                // Cross-cache address, shape, or request budget changes require a new graph.
                persistent_runtime_.reset();
                cond_kv.clear();
                uncond_kv.clear();
            }
            if (cond_kv.n_tokens > 0 && !persistent_runtime_) {
                persistent_runtime_ = std::make_unique<PersistentDecoderRuntime>(
                    model_, *cond_cross_kv, text_len,
                    persistent_budget(model_, stacked_position_budget));
                persistent_runtime_->seed(cond_kv, uncond_kv);
                fprintf(
                    stderr,
                    "MagpieTTS decoder runtime: fixed-shape CUDA graph, CFG batch=2, "
                    "device K/V arena enabled\n");
            }
            if (persistent_runtime_ && !persistent_runtime_->sequence_matches(cond_kv.n_tokens)) {
                // Reuse the graph and reseed the cache suffix.
                persistent_runtime_->seed(cond_kv, uncond_kv);
            }
            if (persistent_runtime_ &&
                persistent_runtime_->eval(
                    audio_codes, cond_kv, uncond_kv, cond_result, uncond_result, cond_hidden_out,
                    uncond_hidden_out, attention)) {
                persistent_owns_kv_ = true;  // KV contents now live in the runtime arena
                return true;
            }
            persistent_runtime_.reset();
            cond_kv.clear();
            uncond_kv.clear();
        }
        catch (const std::exception& e) {
            fprintf(stderr, "MagpieTTS persistent decoder failed: %s\n", e.what());
            persistent_runtime_.reset();
            cond_kv.clear();
            uncond_kv.clear();
        }
    }
    if (persistent_owns_kv_) {
        // The live caches are stale (the runtime arena holds the K/V): let the eager path refill.
        cond_kv.clear();
        uncond_kv.clear();
    }
    persistent_owns_kv_ = false;  // the eager path (re)fills cond_kv/uncond_kv memory itself
    return decoder_eval_cached_pair_impl(
        model_, text_cond, text_len, audio_codes, speaker, threads, cond_kv, uncond_kv, cond_result,
        uncond_result, cuda_sample, text_cond_device, cond_hidden_out, uncond_hidden_out,
        cond_cross_kv, output_staging_, attention, nullptr, nullptr, &uncond_prefill_cache_);
}

bool
MagpieCodebookSampler::runCuda(
    ggml_backend_t backend, const magpietts_hparams& h, magpietts_cuda_sample_request* request,
    const ggml_tensor* logits_cond, const ggml_tensor* logits_uncond, size_t logits_off_floats,
    int codebooks, int codebook_offset) {
    if (!request) {
        return false;
    }
#if defined(MAGPIETTS_CUDA_SAMPLING)
    if (!request->sampler || !logits_cond || !logits_cond->data) {
        fprintf(stderr, "CUDA sampling requested with invalid sampler or logits\n");
        return false;
    }
    request->codes.assign(codebooks, 0);
    request->argmax_codes.assign(codebooks, 0);
    ggml_backend_synchronize(backend);
    const float* cond = (const float*)logits_cond->data + logits_off_floats;
    const float* uncond = logits_uncond && logits_uncond->data
                              ? (const float*)logits_uncond->data + logits_off_floats
                              : nullptr;
    char error[256] = {};
    const bool ok = magpietts_cuda_sample_codebooks(
        request->sampler, cond, uncond, codebooks, h.audio_vocab_size, h.audio_codebook_size,
        h.audio_eos_id, request->use_cfg, request->cfg_scale, request->temperature, request->top_k,
        request->forbid_audio_eos, request->seed, request->frame_index, codebook_offset,
        request->codes.data(), request->argmax_codes.data(), error, sizeof(error));
    if (!ok) {
        fprintf(stderr, "CUDA sampling failed: %s\n", error[0] ? error : "unknown error");
        return false;
    }
    return true;
#else
    (void)backend;
    (void)h;
    (void)logits_cond;
    (void)logits_uncond;
    (void)logits_off_floats;
    (void)codebooks;
    (void)codebook_offset;
    fprintf(stderr, "CUDA sampling was not compiled into this MagpieTTS build\n");
    return false;
#endif
}

static ggml_tensor*
build_audio_embedding(
    ggml_context* ctx, const magpietts_model& model,
    const std::vector<ggml_tensor*>& audio_tok_inputs) {
    ggml_tensor* sum = nullptr;
    for (int c = 0; c < model.hparams.stacked_audio_codebooks(); ++c) {
        ggml_tensor* emb = ggml_get_rows(ctx, model.audio_embeddings[c], audio_tok_inputs[c]);
        sum = sum ? ggml_add(ctx, sum, emb) : emb;
    }
    return ggml_scale(ctx, sum, 1.0f / (float)model.hparams.stacked_audio_codebooks());
}

static bool
stack_audio_codes(
    const std::vector<std::vector<int32_t>>& audio_codes, const magpietts_hparams& h,
    std::vector<std::vector<int32_t>>& stacked) {
    if ((int)audio_codes.size() != h.audio_codebooks || audio_codes.empty() ||
        audio_codes[0].empty() || (int)audio_codes[0].size() % h.frame_stacking_factor != 0) {
        return false;
    }
    const int raw_len = (int)audio_codes[0].size();
    for (const auto& codes : audio_codes) {
        if ((int)codes.size() != raw_len) {
            return false;
        }
    }
    const int stacked_len = raw_len / h.frame_stacking_factor;
    stacked.assign((size_t)h.stacked_audio_codebooks(), std::vector<int32_t>(stacked_len));
    for (int lane = 0; lane < h.frame_stacking_factor; ++lane) {
        for (int codebook = 0; codebook < h.audio_codebooks; ++codebook) {
            auto& dst = stacked[(size_t)(codebook + lane * h.audio_codebooks)];
            const auto& src = audio_codes[(size_t)codebook];
            for (int pos = 0; pos < stacked_len; ++pos) {
                dst[(size_t)pos] = src[(size_t)(pos * h.frame_stacking_factor + lane)];
            }
        }
    }
    return true;
}

static bool
decoder_eval_impl(
    const magpietts_model& model, const std::vector<float>& text_cond, int text_len,
    const std::vector<std::vector<int32_t>>& audio_codes, int speaker, bool conditional,
    int threads, decoder_result& result, magpietts_cuda_sample_request* cuda_sample,
    const magpietts_backend_tensor* text_cond_device, magpietts_backend_tensor* hidden_out,
    MagpiePinnedHostScratch& output_staging, const magpietts_decoder_attention* attention) {
    const ggml_nvtx::range nvtx_range(
        conditional ? "magpietts_decoder_eval_cond" : "magpietts_decoder_eval_uncond");
    const auto& h = model.hparams;
    std::vector<std::vector<int32_t>> stacked_audio;
    if (!stack_audio_codes(audio_codes, h, stacked_audio)) {
        fprintf(stderr, "decoder_eval requires at least one audio token\n");
        return false;
    }
    const int audio_len = (int)stacked_audio[0].size();
    const int total_len = h.baked_context_length + audio_len;

    ggml_context* ctx = new_graph_context();
    ggml_cgraph* gf = ggml_new_graph_custom(ctx, MAGPIETTS_MAX_NODES, false);

    std::vector<ggml_tensor*> audio_tok_inputs(h.stacked_audio_codebooks());
    std::vector<std::pair<std::string, std::vector<int32_t>>> i32_inputs;
    std::vector<std::pair<std::string, std::vector<float>>> f32_inputs;

    ggml_tensor* speaker_in = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_set_name(speaker_in, "magpietts_decoder_speaker");
    ggml_set_input(speaker_in);
    i32_inputs.push_back({"magpietts_decoder_speaker", {speaker}});

    for (int c = 0; c < h.stacked_audio_codebooks(); ++c) {
        const std::string name = "magpietts_decoder_audio_tokens_" + std::to_string(c);
        audio_tok_inputs[c] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, audio_len);
        ggml_set_name(audio_tok_inputs[c], name.c_str());
        ggml_set_input(audio_tok_inputs[c]);
        i32_inputs.push_back({name, stacked_audio[c]});
    }

    ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, total_len);
    ggml_set_name(pos, "magpietts_decoder_positions");
    ggml_set_input(pos);
    i32_inputs.push_back({"magpietts_decoder_positions", positions(total_len)});

    ggml_tensor* ctx_flat = ggml_get_rows(ctx, model.baked_context, speaker_in);
    ggml_tensor* ctx_emb = ggml_reshape_2d(ctx, ctx_flat, h.n_embd, h.baked_context_length);
    if (!conditional) {
        ctx_emb = ggml_scale(ctx, ctx_emb, 0.0f);
    }

    ggml_tensor* audio_emb = build_audio_embedding(ctx, model, audio_tok_inputs);
    ggml_tensor* dec_in = ggml_concat(ctx, ctx_emb, audio_emb, 1);

    ggml_tensor* cond = nullptr;
    if (conditional) {
        if (text_cond_device && text_cond_device->tensor) {
            cond = text_cond_device->tensor;
        } else {
            cond = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h.n_embd, text_len);
            ggml_set_name(cond, "magpietts_decoder_text_cond");
            ggml_set_input(cond);
            f32_inputs.push_back({"magpietts_decoder_text_cond", text_cond});
        }
    }

    ggml_tensor* attn_prior = nullptr;
    std::vector<ggml_tensor*> alignment_outputs;
    if (conditional &&
        !prepare_attention_prior_input(ctx, text_len, attention, f32_inputs, attn_prior)) {
        ggml_free(ctx);
        return false;
    }

    const bool collect_alignment = conditional && attention && attention->alignment_scores;
    ggml_tensor* dec_out = transformer_forward(
        ctx, model.decoder, dec_in, pos, cond, attn_prior,
        collect_alignment ? &alignment_outputs : nullptr);
    dec_out = ggml_cont(ctx, ggml_cast(ctx, dec_out, GGML_TYPE_F32));
    ggml_set_name(dec_out, "magpietts_decoder_out");
    ggml_set_output(dec_out);

    const bool compute_logits = cuda_sample || result.logits_required;
    ggml_tensor* logits = nullptr;
    if (compute_logits) {
        logits = linear(ctx, model.final_proj_w, dec_out, model.final_proj_b);
        logits = ggml_cont(ctx, ggml_cast(ctx, logits, GGML_TYPE_F32));
        ggml_set_name(logits, "magpietts_decoder_logits");
        ggml_set_output(logits);
    }

    ggml_gallocr_t allocr = nullptr;
    const size_t hidden_off = (size_t)h.n_embd * (total_len - 1) * sizeof(float);
    ggml_tensor* hidden_last = nullptr;
    if (hidden_out) {
        hidden_last = ggml_view_2d(ctx, dec_out, h.n_embd, 1, dec_out->nb[1], hidden_off);
        ggml_set_name(hidden_last, "magpietts_decoder_hidden_last");
        ggml_set_output(hidden_last);
    }
    if (logits) {
        ggml_build_forward_expand(gf, logits);
    }
    ggml_build_forward_expand(gf, dec_out);
    if (hidden_last) {
        ggml_build_forward_expand(gf, hidden_last);
    }
    for (ggml_tensor* t : alignment_outputs) {
        ggml_build_forward_expand(gf, t);
    }

    const bool ok = compute_graph(model, ctx, gf, i32_inputs, f32_inputs, threads, &allocr);
    if (!ok) {
        ggml_free(ctx);
        return false;
    }
    if (!read_alignment_outputs(
            model, output_staging, alignment_outputs, text_len,
            conditional ? attention : nullptr)) {
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        return false;
    }

    const size_t logits_last_size = (size_t)h.stacked_audio_codebooks() * h.audio_vocab_size;
    const size_t logits_off_floats = logits_last_size * (total_len - 1);
    if (hidden_out && hidden_last) {
        ggml_backend_tensor_copy(hidden_last, hidden_out->tensor);
    }
    if (cuda_sample) {
        const bool sampled = MagpieCodebookSampler::runCuda(
            model.backend, h, cuda_sample, logits, nullptr, logits_off_floats,
            h.stacked_audio_codebooks(), 0);
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        return sampled;
    }
    if (hidden_out) {
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        return true;
    }

    if (result.logits_required) {
        result.logits_last.resize(logits_last_size);
    }
    result.hidden_last.resize(h.n_embd);
    const size_t logits_off = logits_off_floats * sizeof(float);
    if (result.logits_required) {
        magpietts_backend_tensor_get_staged(
            model, output_staging, logits, result.logits_last.data(), logits_off,
            result.logits_last.size() * sizeof(float));
    }
    magpietts_backend_tensor_get_staged(
        model, output_staging, dec_out, result.hidden_last.data(), hidden_off,
        result.hidden_last.size() * sizeof(float));
    ggml_gallocr_free(allocr);
    ggml_free(ctx);
    return true;
}

static bool
decoder_eval_pair_impl(
    const magpietts_model& model, const std::vector<float>& text_cond, int text_len,
    const std::vector<std::vector<int32_t>>& audio_codes, int speaker, int threads,
    decoder_result& cond_result, decoder_result& uncond_result,
    magpietts_cuda_sample_request* cuda_sample, const magpietts_backend_tensor* text_cond_device,
    magpietts_backend_tensor* cond_hidden_out, magpietts_backend_tensor* uncond_hidden_out,
    MagpiePinnedHostScratch& output_staging, const magpietts_decoder_attention* attention) {
    const ggml_nvtx::range nvtx_range("magpietts_decoder_eval_pair");
    const auto& h = model.hparams;
    std::vector<std::vector<int32_t>> stacked_audio;
    if (!stack_audio_codes(audio_codes, h, stacked_audio)) {
        fprintf(stderr, "decoder_eval_pair requires at least one audio token\n");
        return false;
    }
    const int audio_len = (int)stacked_audio[0].size();
    const int total_len = h.baked_context_length + audio_len;

    ggml_context* ctx = new_graph_context();
    ggml_cgraph* gf = ggml_new_graph_custom(ctx, MAGPIETTS_MAX_NODES, false);

    std::vector<ggml_tensor*> audio_tok_inputs(h.stacked_audio_codebooks());
    std::vector<std::pair<std::string, std::vector<int32_t>>> i32_inputs;
    std::vector<std::pair<std::string, std::vector<float>>> f32_inputs;

    ggml_tensor* speaker_in = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_set_name(speaker_in, "magpietts_decoder_speaker");
    ggml_set_input(speaker_in);
    i32_inputs.push_back({"magpietts_decoder_speaker", {speaker}});

    for (int c = 0; c < h.stacked_audio_codebooks(); ++c) {
        const std::string name = "magpietts_decoder_audio_tokens_" + std::to_string(c);
        audio_tok_inputs[c] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, audio_len);
        ggml_set_name(audio_tok_inputs[c], name.c_str());
        ggml_set_input(audio_tok_inputs[c]);
        i32_inputs.push_back({name, stacked_audio[c]});
    }

    ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, total_len);
    ggml_set_name(pos, "magpietts_decoder_positions");
    ggml_set_input(pos);
    i32_inputs.push_back({"magpietts_decoder_positions", positions(total_len)});

    ggml_tensor* text = nullptr;
    if (text_cond_device && text_cond_device->tensor) {
        text = text_cond_device->tensor;
    } else {
        text = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h.n_embd, text_len);
        ggml_set_name(text, "magpietts_decoder_text_cond");
        ggml_set_input(text);
        f32_inputs.push_back({"magpietts_decoder_text_cond", text_cond});
    }

    ggml_tensor* attn_prior = nullptr;
    std::vector<ggml_tensor*> alignment_outputs;
    if (!prepare_attention_prior_input(ctx, text_len, attention, f32_inputs, attn_prior)) {
        ggml_free(ctx);
        return false;
    }

    ggml_tensor* ctx_flat = ggml_get_rows(ctx, model.baked_context, speaker_in);
    ggml_tensor* ctx_emb_cond = ggml_reshape_2d(ctx, ctx_flat, h.n_embd, h.baked_context_length);
    ggml_tensor* ctx_emb_uncond = ggml_scale(ctx, ctx_emb_cond, 0.0f);
    ggml_tensor* audio_emb = build_audio_embedding(ctx, model, audio_tok_inputs);

    ggml_tensor* dec_in_cond = ggml_concat(ctx, ctx_emb_cond, audio_emb, 1);
    ggml_tensor* dec_in_uncond = ggml_concat(ctx, ctx_emb_uncond, audio_emb, 1);

    const bool collect_alignment = attention && attention->alignment_scores;
    ggml_tensor* dec_out_cond = transformer_forward(
        ctx, model.decoder, dec_in_cond, pos, text, attn_prior,
        collect_alignment ? &alignment_outputs : nullptr);
    dec_out_cond = ggml_cont(ctx, ggml_cast(ctx, dec_out_cond, GGML_TYPE_F32));
    ggml_set_name(dec_out_cond, "magpietts_decoder_out_cond");
    ggml_set_output(dec_out_cond);

    const bool compute_logits =
        cuda_sample || cond_result.logits_required || uncond_result.logits_required;
    ggml_tensor* logits_cond = nullptr;
    if (compute_logits) {
        logits_cond = linear(ctx, model.final_proj_w, dec_out_cond, model.final_proj_b);
        logits_cond = ggml_cont(ctx, ggml_cast(ctx, logits_cond, GGML_TYPE_F32));
        ggml_set_name(logits_cond, "magpietts_decoder_logits_cond");
        ggml_set_output(logits_cond);
    }

    ggml_tensor* dec_out_uncond =
        transformer_forward(ctx, model.decoder, dec_in_uncond, pos, nullptr);
    dec_out_uncond = ggml_cont(ctx, ggml_cast(ctx, dec_out_uncond, GGML_TYPE_F32));
    ggml_set_name(dec_out_uncond, "magpietts_decoder_out_uncond");
    ggml_set_output(dec_out_uncond);

    ggml_tensor* logits_uncond = nullptr;
    if (compute_logits) {
        logits_uncond = linear(ctx, model.final_proj_w, dec_out_uncond, model.final_proj_b);
        logits_uncond = ggml_cont(ctx, ggml_cast(ctx, logits_uncond, GGML_TYPE_F32));
        ggml_set_name(logits_uncond, "magpietts_decoder_logits_uncond");
        ggml_set_output(logits_uncond);
    }

    if (logits_cond) {
        ggml_build_forward_expand(gf, logits_cond);
    }
    ggml_build_forward_expand(gf, dec_out_cond);
    if (logits_uncond) {
        ggml_build_forward_expand(gf, logits_uncond);
    }
    ggml_build_forward_expand(gf, dec_out_uncond);
    for (ggml_tensor* t : alignment_outputs) {
        ggml_build_forward_expand(gf, t);
    }

    ggml_gallocr_t allocr = nullptr;
    const size_t hidden_off = (size_t)h.n_embd * (total_len - 1) * sizeof(float);
    ggml_tensor* cond_hidden_last = nullptr;
    ggml_tensor* uncond_hidden_last = nullptr;
    if (cond_hidden_out) {
        cond_hidden_last =
            ggml_view_2d(ctx, dec_out_cond, h.n_embd, 1, dec_out_cond->nb[1], hidden_off);
        ggml_set_name(cond_hidden_last, "magpietts_decoder_hidden_last_cond");
        ggml_set_output(cond_hidden_last);
        ggml_build_forward_expand(gf, cond_hidden_last);
    }
    if (uncond_hidden_out) {
        uncond_hidden_last =
            ggml_view_2d(ctx, dec_out_uncond, h.n_embd, 1, dec_out_uncond->nb[1], hidden_off);
        ggml_set_name(uncond_hidden_last, "magpietts_decoder_hidden_last_uncond");
        ggml_set_output(uncond_hidden_last);
        ggml_build_forward_expand(gf, uncond_hidden_last);
    }

    const bool ok = compute_graph(model, ctx, gf, i32_inputs, f32_inputs, threads, &allocr);
    if (!ok) {
        ggml_free(ctx);
        return false;
    }
    if (!read_alignment_outputs(model, output_staging, alignment_outputs, text_len, attention)) {
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        return false;
    }

    const size_t logits_last_size = (size_t)h.stacked_audio_codebooks() * h.audio_vocab_size;
    const size_t logits_off_floats = logits_last_size * (total_len - 1);
    if (cond_hidden_out && cond_hidden_last) {
        ggml_backend_tensor_copy(cond_hidden_last, cond_hidden_out->tensor);
    }
    if (uncond_hidden_out && uncond_hidden_last) {
        ggml_backend_tensor_copy(uncond_hidden_last, uncond_hidden_out->tensor);
    }
    if (cuda_sample) {
        const bool sampled = MagpieCodebookSampler::runCuda(
            model.backend, h, cuda_sample, logits_cond, logits_uncond, logits_off_floats,
            h.stacked_audio_codebooks(), 0);
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        return sampled;
    }
    if (cond_hidden_out || uncond_hidden_out) {
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        return true;
    }

    if (cond_result.logits_required) {
        cond_result.logits_last.resize(logits_last_size);
    }
    cond_result.hidden_last.resize(h.n_embd);
    if (uncond_result.logits_required) {
        uncond_result.logits_last.resize(logits_last_size);
    }
    uncond_result.hidden_last.resize(h.n_embd);
    const size_t logits_off = logits_off_floats * sizeof(float);
    if (cond_result.logits_required) {
        magpietts_backend_tensor_get_staged(
            model, output_staging, logits_cond, cond_result.logits_last.data(), logits_off,
            cond_result.logits_last.size() * sizeof(float));
    }
    magpietts_backend_tensor_get_staged(
        model, output_staging, dec_out_cond, cond_result.hidden_last.data(), hidden_off,
        cond_result.hidden_last.size() * sizeof(float));
    if (uncond_result.logits_required) {
        magpietts_backend_tensor_get_staged(
            model, output_staging, logits_uncond, uncond_result.logits_last.data(), logits_off,
            uncond_result.logits_last.size() * sizeof(float));
    }
    magpietts_backend_tensor_get_staged(
        model, output_staging, dec_out_uncond, uncond_result.hidden_last.data(), hidden_off,
        uncond_result.hidden_last.size() * sizeof(float));
    ggml_gallocr_free(allocr);
    ggml_free(ctx);
    return true;
}

static bool
decoder_eval_cached_impl(
    const magpietts_model& model, const std::vector<float>& text_cond, int text_len,
    const std::vector<std::vector<int32_t>>& audio_codes, int speaker, bool conditional,
    int threads, DecoderKvCache& kv_state, decoder_result& result,
    magpietts_cuda_sample_request* cuda_sample, const magpietts_backend_tensor* text_cond_device,
    magpietts_backend_tensor* hidden_out, DecoderCrossKvCache* cross_kv,
    MagpiePinnedHostScratch& output_staging, const magpietts_decoder_attention* attention) {
    const ggml_nvtx::range nvtx_range(
        conditional ? "magpietts_decoder_eval_cached_cond"
                    : "magpietts_decoder_eval_cached_uncond");
    const auto& h = model.hparams;
    std::vector<std::vector<int32_t>> stacked_audio;
    if (!stack_audio_codes(audio_codes, h, stacked_audio)) {
        fprintf(stderr, "decoder_eval_cached requires at least one audio token\n");
        return false;
    }
    const int audio_len = (int)stacked_audio[0].size();
    if (h.dec_kernel != 1) {
        return decoder_eval_impl(
            model, text_cond, text_len, audio_codes, speaker, conditional, threads, result,
            cuda_sample, text_cond_device, hidden_out, output_staging, attention);
    }
    if (!kv_state.init(model)) {
        return false;
    }
    if (conditional && !ensure_decoder_cross_kv_cache(
                           model, text_cond, text_len, threads, cross_kv, text_cond_device)) {
        return false;
    }

    const int total_len = h.baked_context_length + audio_len;
    if (total_len > h.n_ctx) {
        fprintf(
            stderr, "decoder KV cache length %d exceeds context length %d\n", total_len, h.n_ctx);
        return false;
    }
    if (kv_state.n_tokens != 0 && total_len != kv_state.n_tokens + 1) {
        kv_state.n_tokens = 0;
    }

    const int n_past = kv_state.n_tokens;
    const bool refill = n_past == 0;
    const int n_audio_in = refill ? audio_len : 1;
    const int n_graph_tokens = refill ? total_len : 1;

    ggml_context* ctx = new_graph_context();
    ggml_cgraph* gf = ggml_new_graph_custom(ctx, MAGPIETTS_MAX_NODES, false);

    std::vector<ggml_tensor*> audio_tok_inputs(h.stacked_audio_codebooks());
    std::vector<std::pair<std::string, std::vector<int32_t>>> i32_inputs;
    std::vector<std::pair<std::string, std::vector<float>>> f32_inputs;

    ggml_tensor* dec_in = nullptr;
    if (refill) {
        ggml_tensor* speaker_in = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_name(speaker_in, "magpietts_decoder_speaker");
        ggml_set_input(speaker_in);
        i32_inputs.push_back({"magpietts_decoder_speaker", {speaker}});

        ggml_tensor* ctx_flat = ggml_get_rows(ctx, model.baked_context, speaker_in);
        ggml_tensor* ctx_emb = ggml_reshape_2d(ctx, ctx_flat, h.n_embd, h.baked_context_length);
        if (!conditional) {
            ctx_emb = ggml_scale(ctx, ctx_emb, 0.0f);
        }

        for (int c = 0; c < h.stacked_audio_codebooks(); ++c) {
            const std::string name = "magpietts_decoder_audio_tokens_" + std::to_string(c);
            audio_tok_inputs[c] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_audio_in);
            ggml_set_name(audio_tok_inputs[c], name.c_str());
            ggml_set_input(audio_tok_inputs[c]);
            i32_inputs.push_back({name, stacked_audio[c]});
        }
        ggml_tensor* audio_emb = build_audio_embedding(ctx, model, audio_tok_inputs);
        dec_in = ggml_concat(ctx, ctx_emb, audio_emb, 1);
    } else {
        for (int c = 0; c < h.stacked_audio_codebooks(); ++c) {
            const std::string name = "magpietts_decoder_audio_tokens_" + std::to_string(c);
            audio_tok_inputs[c] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_audio_in);
            ggml_set_name(audio_tok_inputs[c], name.c_str());
            ggml_set_input(audio_tok_inputs[c]);
            i32_inputs.push_back({name, {stacked_audio[c].back()}});
        }
        dec_in = build_audio_embedding(ctx, model, audio_tok_inputs);
    }

    ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_graph_tokens);
    ggml_set_name(pos, "magpietts_decoder_positions");
    ggml_set_input(pos);
    i32_inputs.push_back({"magpietts_decoder_positions", positions_range(n_past, n_graph_tokens)});

    const bool use_cached_cross =
        conditional && cross_kv && cross_kv->valid && cross_kv->text_len == text_len;
    ggml_tensor* cond = nullptr;
    if (conditional && !use_cached_cross) {
        if (text_cond_device && text_cond_device->tensor) {
            cond = text_cond_device->tensor;
        } else {
            cond = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h.n_embd, text_len);
            ggml_set_name(cond, "magpietts_decoder_text_cond");
            ggml_set_input(cond);
            f32_inputs.push_back({"magpietts_decoder_text_cond", text_cond});
        }
    }

    ggml_tensor* attn_prior = nullptr;
    std::vector<ggml_tensor*> alignment_outputs;
    if (conditional &&
        !prepare_attention_prior_input(ctx, text_len, attention, f32_inputs, attn_prior)) {
        ggml_free(ctx);
        return false;
    }

    const bool collect_alignment = conditional && attention && attention->alignment_scores;
    ggml_tensor* dec_out = transformer_forward_cached(
        ctx, gf, model.decoder, dec_in, pos, cond, kv_state, conditional ? cross_kv : nullptr,
        n_past, attn_prior, collect_alignment ? &alignment_outputs : nullptr);
    dec_out = ggml_cont(ctx, ggml_cast(ctx, dec_out, GGML_TYPE_F32));
    ggml_set_name(dec_out, "magpietts_decoder_out_cached");
    ggml_set_output(dec_out);

    const bool compute_logits = cuda_sample || result.logits_required;
    ggml_tensor* logits = nullptr;
    if (compute_logits) {
        logits = linear(ctx, model.final_proj_w, dec_out, model.final_proj_b);
        logits = ggml_cont(ctx, ggml_cast(ctx, logits, GGML_TYPE_F32));
        ggml_set_name(logits, "magpietts_decoder_logits_cached");
        ggml_set_output(logits);
        ggml_build_forward_expand(gf, logits);
    }
    ggml_build_forward_expand(gf, dec_out);
    for (ggml_tensor* t : alignment_outputs) {
        ggml_build_forward_expand(gf, t);
    }

    ggml_gallocr_t allocr = nullptr;
    const size_t hidden_off = (size_t)h.n_embd * (n_graph_tokens - 1) * sizeof(float);
    ggml_tensor* hidden_last = nullptr;
    if (hidden_out) {
        hidden_last = ggml_view_2d(ctx, dec_out, h.n_embd, 1, dec_out->nb[1], hidden_off);
        ggml_set_name(hidden_last, "magpietts_decoder_hidden_last_cached");
        ggml_set_output(hidden_last);
        ggml_build_forward_expand(gf, hidden_last);
    }

    const bool ok = compute_graph(model, ctx, gf, i32_inputs, f32_inputs, threads, &allocr);
    if (!ok) {
        ggml_free(ctx);
        return false;
    }
    if (!read_alignment_outputs(
            model, output_staging, alignment_outputs, text_len,
            conditional ? attention : nullptr)) {
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        return false;
    }

    const size_t logits_last_size = (size_t)h.stacked_audio_codebooks() * h.audio_vocab_size;
    const size_t logits_off_floats = logits_last_size * (n_graph_tokens - 1);
    if (hidden_out && hidden_last) {
        ggml_backend_tensor_copy(hidden_last, hidden_out->tensor);
    }
    if (cuda_sample) {
        const bool sampled = MagpieCodebookSampler::runCuda(
            model.backend, h, cuda_sample, logits, nullptr, logits_off_floats,
            h.stacked_audio_codebooks(), 0);
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        if (sampled) {
            kv_state.n_tokens = total_len;
        }
        return sampled;
    }
    if (hidden_out) {
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        kv_state.n_tokens = total_len;
        return true;
    }

    if (result.logits_required) {
        result.logits_last.resize(logits_last_size);
    }
    result.hidden_last.resize(h.n_embd);
    const size_t logits_off = logits_off_floats * sizeof(float);
    if (result.logits_required) {
        magpietts_backend_tensor_get_staged(
            model, output_staging, logits, result.logits_last.data(), logits_off,
            result.logits_last.size() * sizeof(float));
    }
    magpietts_backend_tensor_get_staged(
        model, output_staging, dec_out, result.hidden_last.data(), hidden_off,
        result.hidden_last.size() * sizeof(float));
    ggml_gallocr_free(allocr);
    ggml_free(ctx);

    kv_state.n_tokens = total_len;
    return true;
}

bool
MagpieDecoder::prefillPair(
    const std::vector<float>& text_cond, int text_len,
    const std::vector<std::vector<int32_t>>& audio_codes, int speaker, int threads,
    DecoderKvCache& cond_kv, DecoderKvCache& uncond_kv,
    const magpietts_backend_tensor* text_cond_device, magpietts_backend_tensor* cond_hidden_out,
    magpietts_backend_tensor* uncond_hidden_out, DecoderCrossKvCache* cond_cross_kv,
    const magpietts_decoder_attention* attention, MagpiePinnedHostScratch& staging,
    ggml_backend_t backend, ggml_gallocr_t* keep_allocr, ggml_gallocr_t* cross_allocr) const {
    if (model_.hparams.dec_kernel != 1 || !cond_hidden_out || !uncond_hidden_out) {
        return false;
    }
    decoder_result cond_result;
    decoder_result uncond_result;
    cond_result.logits_required = false;
    uncond_result.logits_required = false;
    cond_kv.clear();
    uncond_kv.clear();
    return decoder_eval_cached_pair_impl(
        model_, text_cond, text_len, audio_codes, speaker, threads, cond_kv, uncond_kv, cond_result,
        uncond_result, nullptr, text_cond_device, cond_hidden_out, uncond_hidden_out, cond_cross_kv,
        staging, attention, backend, keep_allocr, &uncond_prefill_cache_, cross_allocr);
}

struct MagpieDecoder::BucketedGraph {
    ggml_context* ctx = nullptr;
    ggml_cgraph* gf = nullptr;
    ggml_gallocr_t allocr = nullptr;
    ggml_tensor* hidden_last = nullptr;
    std::vector<ggml_tensor*> alignment;  // [bucket, heads] last-row cross-attention per layer
    // the buffers the graph was built on; a change (reallocation) rebuilds it
    const void* text_data = nullptr;
    const void* cross_data = nullptr;
    const void* kv_data = nullptr;
    ~BucketedGraph() {
        if (allocr)
            ggml_gallocr_free(allocr);
        if (ctx)
            ggml_free(ctx);
    }
};

int
MagpieDecoder::prefillPairBucketed(
    int text_len, const std::vector<std::vector<int32_t>>& audio_codes, int speaker, int threads,
    DecoderKvCache& cond_kv, DecoderKvCache& uncond_kv,
    const magpietts_backend_tensor* text_cond_device, magpietts_backend_tensor* cond_hidden_out,
    magpietts_backend_tensor* uncond_hidden_out, DecoderCrossKvCache* cond_cross_kv,
    const magpietts_decoder_attention* attention, ggml_backend_t backend) const {
    const magpietts_hparams& h = model_.hparams;
    const magpietts_transformer& tr = model_.decoder;
    if (!magpietts_text_buckets_enabled() || h.dec_kernel != 1 || !tr.has_cross ||
        !cond_hidden_out || !uncond_hidden_out || !cond_cross_kv || !text_cond_device ||
        !text_cond_device->tensor || text_cond_device->tensor->ne[1] != text_len || text_len <= 0) {
        return -1;
    }
    std::vector<std::vector<int32_t>> stacked_audio;
    if (!stack_audio_codes(audio_codes, h, stacked_audio)) {
        return -1;
    }
    const int audio_len = (int)stacked_audio[0].size();
    const int total_len = h.baked_context_length + audio_len;
    if (total_len > h.n_ctx) {
        return -1;
    }
    std::vector<int32_t> flat_codes;
    for (const auto& codes : stacked_audio) {
        flat_codes.insert(flat_codes.end(), codes.begin(), codes.end());
    }
    magpietts_uncond_prefill_cache& uc = uncond_prefill_cache_;
    if (!uc.ready.load(std::memory_order_acquire) || uc.n_tokens != total_len ||
        uc.codes != flat_codes) {
        return -1;  // the first prefill fills the unconditional cache on the regular path
    }
    const std::vector<float>* prior = attention ? attention->prior : nullptr;
    if (prior && (int)prior->size() != text_len) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(bucketed_mutex_);
    if (!cond_kv.init(model_) || !uncond_kv.init(model_)) {
        return 0;
    }
    if (uc.n_layers != uncond_kv.n_layers || uc.n_embd != uncond_kv.n_embd) {
        return -1;
    }
    const int nb = magpietts_text_bucket(text_len, h.n_ctx);
    if (!cond_cross_kv->ctx || cond_cross_kv->capacity < nb ||
        cond_cross_kv->n_layers != h.n_dec_layer) {
        if (!cond_cross_kv->init(model_, nb)) {
            return 0;
        }
    }
    if (cond_cross_kv->capacity < nb) {
        return -1;
    }
    const int text_rows = cond_cross_kv->capacity;
    if (!bucketed_text_.tensor || bucketed_text_.tensor->ne[1] < text_rows) {
        if (!bucketed_text_.alloc2d(model_, GGML_TYPE_F32, h.n_embd, text_rows, "bucketed_text")) {
            return 0;
        }
        // padded rows only need to be finite (they are masked out)
        ggml_backend_tensor_memset(bucketed_text_.tensor, 0, 0, ggml_nbytes(bucketed_text_.tensor));
    }
    if (!backend) {
        backend = model_.backend;
    }

    // the text's rows into the padded text buffer
    {
        ggml_init_params params = {ggml_tensor_overhead(), nullptr, true};
        ggml_context* vctx = ggml_init(params);
        ggml_tensor* dst = ggml_view_2d(
            vctx, bucketed_text_.tensor, h.n_embd, text_len, bucketed_text_.tensor->nb[1], 0);
        ggml_backend_view_init(dst);
        ggml_backend_tensor_copy_async(backend, backend, text_cond_device->tensor, dst);
        ggml_free(vctx);
    }

    const int64_t cross_dim = (int64_t)tr.n_cross_head * tr.n_cross_dhead;
    auto graph_for = [&](int kind) -> BucketedGraph* {
        auto& slot = bucketed_graphs_[{backend, kind, nb}];
        if (slot && slot->text_data == bucketed_text_.tensor->data &&
            slot->cross_data == cond_cross_kv->memory_k->data &&
            slot->kv_data == cond_kv.memory_k->data) {
            return slot.get();
        }
        auto g = std::make_shared<BucketedGraph>();
        g->text_data = bucketed_text_.tensor->data;
        g->cross_data = cond_cross_kv->memory_k->data;
        g->kv_data = cond_kv.memory_k->data;
        g->ctx = new_graph_context();
        g->gf = ggml_new_graph_custom(g->ctx, MAGPIETTS_MAX_NODES, false);
        ggml_context* ctx = g->ctx;
        if (kind == 0) {
            // cross K/V over the padded text
            ggml_tensor* memory = ggml_view_2d(
                ctx, bucketed_text_.tensor, h.n_embd, nb, bucketed_text_.tensor->nb[1], 0);
            for (int il = 0; il < (int)tr.layers.size(); ++il) {
                const magpietts_layer& layer = tr.layers[il];
                if (!layer.has_cross) {
                    continue;
                }
                ggml_tensor* mem_norm = layer_norm(ctx, memory, layer.norm_xattn_memory);
                ggml_tensor* kv = linear(ctx, layer.cross_kv, mem_norm);
                ggml_tensor* kcur = ggml_view_2d(ctx, kv, cross_dim, nb, kv->nb[1], 0);
                ggml_tensor* vcur = ggml_view_2d(
                    ctx, kv, cross_dim, nb, kv->nb[1], (size_t)ggml_element_size(kv) * cross_dim);
                const size_t layer_offset = (size_t)il * cond_cross_kv->capacity * cross_dim *
                                            ggml_element_size(cond_cross_kv->memory_k);
                ggml_tensor* k_dst =
                    ggml_view_1d(ctx, cond_cross_kv->memory_k, nb * cross_dim, layer_offset);
                ggml_tensor* v_dst =
                    ggml_view_1d(ctx, cond_cross_kv->memory_v, nb * cross_dim, layer_offset);
                ggml_build_forward_expand(g->gf, ggml_cpy(ctx, kcur, k_dst));
                ggml_build_forward_expand(g->gf, ggml_cpy(ctx, vcur, v_dst));
            }
        } else {
            ggml_tensor* speaker_in = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
            ggml_set_name(speaker_in, "magpietts_decoder_speaker");
            ggml_set_input(speaker_in);
            std::vector<ggml_tensor*> audio_in(h.stacked_audio_codebooks());
            for (int c = 0; c < h.stacked_audio_codebooks(); ++c) {
                const std::string name = "magpietts_decoder_audio_tokens_" + std::to_string(c);
                audio_in[c] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, audio_len);
                ggml_set_name(audio_in[c], name.c_str());
                ggml_set_input(audio_in[c]);
            }
            ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, total_len);
            ggml_set_name(pos, "magpietts_decoder_positions");
            ggml_set_input(pos);
            ggml_tensor* bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nb, total_len);
            ggml_set_name(bias, "magpietts_decoder_cross_bias");
            ggml_set_input(bias);
            ggml_tensor* bias_prior = nullptr;
            if (kind & 2) {
                bias_prior = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nb, total_len);
                ggml_set_name(bias_prior, "magpietts_decoder_cross_bias_prior");
                ggml_set_input(bias_prior);
            }
            ggml_tensor* ctx_flat = ggml_get_rows(ctx, model_.baked_context, speaker_in);
            ggml_tensor* ctx_emb = ggml_reshape_2d(ctx, ctx_flat, h.n_embd, h.baked_context_length);
            ggml_tensor* dec_in =
                ggml_concat(ctx, ctx_emb, build_audio_embedding(ctx, model_, audio_in), 1);
            ggml_tensor* out = transformer_forward_cached(
                ctx, g->gf, tr, dec_in, pos, nullptr, cond_kv, cond_cross_kv, 0, nullptr,
                (kind & 4) ? &g->alignment : nullptr, bias, bias_prior, nb);
            out = ggml_cont(ctx, ggml_cast(ctx, out, GGML_TYPE_F32));
            ggml_set_name(out, "magpietts_decoder_out_cond_bucketed");
            g->hidden_last = ggml_view_2d(
                ctx, out, h.n_embd, 1, out->nb[1],
                (size_t)h.n_embd * (total_len - 1) * sizeof(float));
            ggml_set_name(g->hidden_last, "magpietts_decoder_hidden_last_cond_bucketed");
            ggml_set_output(g->hidden_last);
            ggml_build_forward_expand(g->gf, g->hidden_last);
            for (ggml_tensor* t : g->alignment) {
                ggml_build_forward_expand(g->gf, t);
            }
        }
        g->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!g->allocr) {
            return nullptr;
        }
        slot = std::move(g);
        return slot.get();
    };

    // the cached cross-attention reads the cache as valid
    cond_cross_kv->text_len = text_len;
    cond_cross_kv->valid = true;

    BucketedGraph* cross_graph = graph_for(0);
    if (!cross_graph) {
        cond_cross_kv->clear();
        return 0;
    }
    ggml_gallocr_t allocr = cross_graph->allocr;
    if (!compute_graph(
            model_, cross_graph->ctx, cross_graph->gf, {}, {}, threads, &allocr, backend)) {
        cond_cross_kv->clear();
        return 0;
    }

    const bool collect_alignment = attention && attention->alignment_scores;
    BucketedGraph* prefill_graph = graph_for(1 | (prior ? 2 : 0) | (collect_alignment ? 4 : 0));
    if (!prefill_graph) {
        cond_cross_kv->clear();
        return 0;
    }
    std::vector<std::pair<std::string, std::vector<int32_t>>> i32_inputs;
    i32_inputs.push_back({"magpietts_decoder_speaker", {speaker}});
    for (int c = 0; c < h.stacked_audio_codebooks(); ++c) {
        i32_inputs.push_back(
            {"magpietts_decoder_audio_tokens_" + std::to_string(c), stacked_audio[c]});
    }
    i32_inputs.push_back({"magpietts_decoder_positions", positions_range(0, total_len)});
    std::vector<std::pair<std::string, std::vector<float>>> f32_inputs;
    {
        std::vector<float> row((size_t)nb, -INFINITY);
        std::fill(row.begin(), row.begin() + text_len, 0.0f);
        std::vector<float> bias((size_t)nb * total_len);
        for (int q = 0; q < total_len; ++q) {
            std::copy(row.begin(), row.end(), bias.begin() + (size_t)q * nb);
        }
        f32_inputs.push_back({"magpietts_decoder_cross_bias", std::move(bias)});
        if (prior) {
            // softmax(s) * prior, renormalized == softmax(s + log prior)
            for (int i = 0; i < text_len; ++i) {
                row[(size_t)i] = std::log((*prior)[(size_t)i]);
            }
            std::vector<float> bias_prior((size_t)nb * total_len);
            for (int q = 0; q < total_len; ++q) {
                std::copy(row.begin(), row.end(), bias_prior.begin() + (size_t)q * nb);
            }
            f32_inputs.push_back({"magpietts_decoder_cross_bias_prior", std::move(bias_prior)});
        }
    }
    allocr = prefill_graph->allocr;
    if (!compute_graph(
            model_, prefill_graph->ctx, prefill_graph->gf, i32_inputs, f32_inputs, threads, &allocr,
            backend)) {
        cond_cross_kv->clear();
        return 0;
    }
    ggml_backend_tensor_copy(prefill_graph->hidden_last, cond_hidden_out->tensor);
    if (collect_alignment) {
        // mean over the alignment layers' heads of the last row; padded columns are masked (0)
        std::vector<float>& scores = *attention->alignment_scores;
        scores.assign((size_t)text_len, 0.0f);
        int count = 0;
        std::vector<float> tmp;
        for (ggml_tensor* t : prefill_graph->alignment) {
            const int heads = (int)t->ne[1];
            tmp.resize((size_t)nb * heads);
            ggml_backend_tensor_get(t, tmp.data(), 0, tmp.size() * sizeof(float));
            for (int hd = 0; hd < heads; ++hd) {
                for (int i = 0; i < text_len; ++i) {
                    scores[(size_t)i] += tmp[(size_t)hd * nb + i];
                }
            }
            count += heads;
        }
        if (count > 0) {
            for (float& v : scores) {
                v /= (float)count;
            }
        } else {
            scores.clear();
        }
    }

    // unconditional lane: from the cache
    {
        ggml_init_params params = {
            ggml_tensor_overhead() * 4 * (size_t)uncond_kv.n_layers, nullptr, true};
        ggml_context* vctx = ggml_init(params);
        const size_t rows = (size_t)total_len * uncond_kv.n_embd;
        const size_t kv_layer_bytes = (size_t)uncond_kv.n_ctx * uncond_kv.n_embd * sizeof(float);
        for (int il = 0; il < uncond_kv.n_layers; ++il) {
            for (int plane = 0; plane < 2; ++plane) {
                ggml_tensor* src = ggml_view_1d(
                    vctx, plane == 0 ? uc.k : uc.v, rows, (size_t)il * rows * sizeof(float));
                ggml_tensor* dst = ggml_view_1d(
                    vctx, plane == 0 ? uncond_kv.memory_k : uncond_kv.memory_v, rows,
                    (size_t)il * kv_layer_bytes);
                ggml_backend_view_init(src);
                ggml_backend_view_init(dst);
                ggml_backend_tensor_copy_async(backend, backend, src, dst);
            }
        }
        ggml_backend_tensor_copy(uc.hidden, uncond_hidden_out->tensor);
        ggml_backend_synchronize(backend);
        ggml_free(vctx);
    }
    cond_kv.n_tokens = total_len;
    uncond_kv.n_tokens = total_len;
    return 1;
}

namespace {

// x: [C, T * R] (R sequences of T tokens). Causal convolution per sequence: the shift pads each
// sequence's own start with zeros.
ggml_tensor*
batched_causal_conv1d(
    ggml_context* ctx, ggml_tensor* x, int64_t T, int64_t R,
    const std::vector<ggml_tensor*>& kernels, ggml_tensor* joined = nullptr) {
    const int K = (int)kernels.size();
    ggml_tensor* x3 = ggml_reshape_3d(ctx, x, x->ne[0], T, R);
    if (K > 1 && joined) {
        // one GEMM: inputs shifted by K-1 .. 0 stacked along the channels, against the joined taps
        ggml_tensor* padded = ggml_pad_ext(ctx, x3, 0, 0, K - 1, 0, 0, 0, 0, 0);
        ggml_tensor* stacked = nullptr;
        for (int k = 0; k < K; ++k) {
            ggml_tensor* v = ggml_view_3d(
                ctx, padded, x->ne[0], T, R, padded->nb[1], padded->nb[2],
                (size_t)k * padded->nb[1]);
            stacked = stacked ? ggml_concat(ctx, stacked, v, 0) : ggml_cont(ctx, v);
        }
        return ggml_mul_mat(ctx, joined, ggml_reshape_2d(ctx, stacked, x->ne[0] * K, T * R));
    }
    ggml_tensor* y = nullptr;
    for (int k = 0; k < K; ++k) {
        const int shift = K - 1 - k;
        ggml_tensor* xs = x;
        if (shift > 0) {
            ggml_tensor* padded = ggml_pad_ext(ctx, x3, 0, 0, shift, 0, 0, 0, 0, 0);
            xs = ggml_cont_2d(
                ctx, ggml_view_3d(ctx, padded, x->ne[0], T, R, padded->nb[1], padded->nb[2], 0),
                x->ne[0], T * R);
        }
        ggml_tensor* part = ggml_mul_mat(ctx, kernels[k], xs);
        y = y ? ggml_add(ctx, y, part) : part;
    }
    return y;
}

// Causal self-attention of R sequences of T tokens each ([E, T * R]); k_out / v_out (optional)
// receive [E, T, R] views of the keys and values.
bool
prefill_flash_attention_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("NEMO_SPEECH_TTS_PREFILL_FA");
        return !(v && (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0));
    }();
    return on;
}

ggml_tensor*
batched_self_attention(
    ggml_context* ctx, const magpietts_transformer& tr, const magpietts_layer& layer,
    ggml_tensor* x, int64_t T, int64_t R, ggml_tensor** k_out, ggml_tensor** v_out,
    ggml_tensor* causal_mask_f16 = nullptr) {
    const int64_t E = tr.n_embd;
    const int64_t H = tr.n_head;
    const int64_t D = E / H;
    ggml_tensor* qkv = linear(ctx, layer.self_qkv, x);
    const size_t es = ggml_element_size(qkv);
    ggml_tensor* qcur = ggml_view_3d(ctx, qkv, E, T, R, qkv->nb[1], qkv->nb[1] * T, 0);
    ggml_tensor* kcur = ggml_view_3d(ctx, qkv, E, T, R, qkv->nb[1], qkv->nb[1] * T, es * E);
    ggml_tensor* vcur = ggml_view_3d(ctx, qkv, E, T, R, qkv->nb[1], qkv->nb[1] * T, es * E * 2);
    if (k_out)
        *k_out = kcur;
    if (v_out)
        *v_out = vcur;
    if (causal_mask_f16) {
        // one fused attention kernel (F16 K/V, F32 accumulation); mask [T, T] broadcast over
        // heads and requests
        ggml_tensor* q = ggml_permute(ctx, ggml_cont_4d(ctx, qcur, D, H, T, R), 0, 2, 1, 3);
        ggml_tensor* k = ggml_permute(
            ctx, ggml_cast(ctx, ggml_cont_4d(ctx, kcur, D, H, T, R), GGML_TYPE_F16), 0, 2, 1, 3);
        ggml_tensor* v = ggml_permute(
            ctx, ggml_cast(ctx, ggml_cont_4d(ctx, vcur, D, H, T, R), GGML_TYPE_F16), 0, 2, 1, 3);
        ggml_tensor* o = ggml_flash_attn_ext(
            ctx, q, k, v, causal_mask_f16, 1.0f / std::sqrt((float)D), 0.0f, 0.0f);
        ggml_prec_set_acc(o, GGML_PREC_F32);
        return linear(ctx, layer.self_o, ggml_reshape_2d(ctx, o, E, T * R));  // o: [D, H, T, R]
    }
    ggml_tensor* q = ggml_permute(ctx, ggml_cont_4d(ctx, qcur, D, H, T, R), 0, 2, 1, 3);
    ggml_tensor* k = ggml_permute(ctx, ggml_cont_4d(ctx, kcur, D, H, T, R), 0, 2, 1, 3);
    ggml_tensor* kq = ggml_mul_mat(ctx, k, q);  // [T, T, H, R]
    kq = ggml_scale(ctx, kq, 1.0f / std::sqrt((float)D));
    ggml_tensor* kq_soft = nullptr;
    if (tr.causal && T > 1) {
        // additive causal mask [T, T] broadcast over heads and requests, as causal_soft_max
        // builds it (ggml has no GGML_OP_DIAG_MASK_INF)
        ggml_tensor* storage = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, T);
        ggml_tensor* mask = ggml_tri(ctx, ggml_fill(ctx, storage, -1.0e9f), GGML_TRI_TYPE_UPPER);
        kq_soft = ggml_soft_max_ext(ctx, kq, mask, 1.0f, 0.0f);
    } else {
        kq_soft = ggml_soft_max(ctx, kq);
    }
    ggml_tensor* v_t = ggml_cont_4d(
        ctx, ggml_permute(ctx, ggml_cont_4d(ctx, vcur, D, H, T, R), 1, 2, 0, 3), T, D, H, R);
    ggml_tensor* kqv = ggml_mul_mat(ctx, v_t, kq_soft);  // [D, T, H, R]
    ggml_tensor* out = ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), E, T * R);
    return linear(ctx, layer.self_o, out);
}

}  // namespace

struct MagpieDecoder::BatchedGraph {
    ggml_context* ctx = nullptr;
    ggml_cgraph* gf = nullptr;
    ggml_gallocr_t allocr = nullptr;
    ggml_tensor* hidden = nullptr;        // [E, R]
    std::vector<ggml_tensor*> alignment;  // per alignment layer: [nb, heads, R]
    const void* arena_data[4] = {};
    ~BatchedGraph() {
        if (allocr)
            ggml_gallocr_free(allocr);
        if (ctx)
            ggml_free(ctx);
    }
};

int
MagpieDecoder::prefillBatched(
    const std::vector<MagpieBatchedPrefillRow>& rows,
    const std::vector<std::vector<int32_t>>& audio_codes, int threads, DecoderKvCache& uncond_kv,
    magpietts_backend_tensor* uncond_hidden_out, MagpieBatchedPrefillOutput& out) const {
    const ggml_nvtx::range nvtx_range("magpietts_decoder_prefill_batched");
    const magpietts_hparams& h = model_.hparams;
    const magpietts_transformer& enc = model_.encoder;
    const magpietts_transformer& dec = model_.decoder;
    const int R = (int)rows.size();
    if (R <= 0 || h.dec_kernel != 1 || !dec.has_cross || !uncond_hidden_out) {
        return -1;
    }
    std::vector<std::vector<int32_t>> stacked_audio;
    if (!stack_audio_codes(audio_codes, h, stacked_audio)) {
        return -1;
    }
    const int A = (int)stacked_audio[0].size();
    const int L = h.baked_context_length + A;
    if (L > h.n_ctx) {
        return -1;
    }
    std::vector<int32_t> flat_codes;
    for (const auto& codes : stacked_audio) {
        flat_codes.insert(flat_codes.end(), codes.begin(), codes.end());
    }
    magpietts_uncond_prefill_cache& uc = uncond_prefill_cache_;
    if (!uc.ready.load(std::memory_order_acquire) || uc.n_tokens != L || uc.codes != flat_codes) {
        return -1;
    }
    int max_len = 0;
    for (const auto& r : rows) {
        if (!r.tokens || r.tokens->empty() || (r.prior && r.prior->size() != r.tokens->size())) {
            return -1;
        }
        max_len = std::max(max_len, (int)r.tokens->size());
    }
    if (max_len > h.n_ctx) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(bucketed_mutex_);
    if (!uncond_kv.init(model_) || uc.n_layers != uncond_kv.n_layers ||
        uc.n_embd != uncond_kv.n_embd) {
        return 0;
    }
    int R_pad = 1;
    while (R_pad < R) R_pad *= 2;
    const int nb = magpietts_text_bucket(max_len, h.n_ctx);
    const int64_t E = h.n_embd;
    const int n_layers = h.n_dec_layer;
    const int64_t cd = (int64_t)dec.n_cross_head * dec.n_cross_dhead;
    const int64_t dc = dec.n_cross_dhead;
    const int64_t hc = dec.n_cross_head;
    ggml_backend_t backend = model_.backend;

    // arenas: per request [layers][L][E] self K/V and [layers][nb][cd] cross K/V
    auto ensure = [&](magpietts_backend_tensor& t, int64_t n, const char* name) {
        if (t.tensor && ggml_nelements(t.tensor) >= n)
            return true;
        return t.alloc2d(model_, GGML_TYPE_F32, n, 1, name);
    };
    const int64_t self_per_req = (int64_t)n_layers * L * E;
    const int64_t cross_per_req = (int64_t)n_layers * nb * cd;
    if (!ensure(batched_k_, self_per_req * R_pad, "batched_prefill_k") ||
        !ensure(batched_v_, self_per_req * R_pad, "batched_prefill_v") ||
        !ensure(batched_cross_k_, cross_per_req * R_pad, "batched_prefill_cross_k") ||
        !ensure(batched_cross_v_, cross_per_req * R_pad, "batched_prefill_cross_v")) {
        return 0;
    }
    const void* arena_data[4] = {
        batched_k_.tensor->data, batched_v_.tensor->data, batched_cross_k_.tensor->data,
        batched_cross_v_.tensor->data};

    auto& slot = batched_graphs_[{R_pad, nb}];
    if (!slot || !std::equal(arena_data, arena_data + 4, slot->arena_data)) {
        auto g = std::make_shared<BatchedGraph>();
        std::copy(arena_data, arena_data + 4, g->arena_data);
        g->ctx = new_graph_context();
        g->gf = ggml_new_graph_custom(g->ctx, MAGPIETTS_MAX_NODES, false);
        ggml_context* ctx = g->ctx;
        ggml_cgraph* gf = g->gf;
        auto input = [&](ggml_type type, int64_t n0, int64_t n1, int64_t n2, int64_t n3,
                         const char* name) {
            ggml_tensor* t = ggml_new_tensor_4d(ctx, type, n0, n1, n2, n3);
            ggml_set_name(t, name);
            ggml_set_input(t);
            return t;
        };
        // text encoder over R_pad texts of nb tokens
        const bool use_fa = prefill_flash_attention_enabled();
        ggml_tensor* enc_mask = nullptr;
        ggml_tensor* dec_mask = nullptr;
        if (use_fa) {
            enc_mask =
                ggml_cast(ctx, input(GGML_TYPE_F32, nb, nb, 1, 1, "bp_enc_mask"), GGML_TYPE_F16);
            dec_mask =
                ggml_cast(ctx, input(GGML_TYPE_F32, L, L, 1, 1, "bp_dec_mask"), GGML_TYPE_F16);
        }
        ggml_tensor* tok = input(GGML_TYPE_I32, (int64_t)nb * R_pad, 1, 1, 1, "bp_tokens");
        ggml_tensor* epos = input(GGML_TYPE_I32, (int64_t)nb * R_pad, 1, 1, 1, "bp_enc_pos");
        ggml_tensor* x = ggml_get_rows(ctx, model_.text_embedding, tok);
        x = ggml_add(ctx, x, ggml_get_rows(ctx, enc.pos_emb, epos));
        const bool joined_convs = magpietts_joined_convs_enabled();
        for (const magpietts_layer& layer : enc.layers) {
            ggml_tensor* cur = layer_norm(ctx, x, layer.norm_self);
            cur = batched_self_attention(
                ctx, enc, layer, cur, nb, R_pad, nullptr, nullptr, enc.causal ? enc_mask : nullptr);
            x = ggml_add(ctx, x, cur);
            cur = layer_norm(ctx, x, layer.norm_ff);
            cur = batched_causal_conv1d(
                ctx, cur, nb, R_pad, layer.ff_proj, joined_convs ? layer.ff_proj_cat : nullptr);
            cur = ggml_gelu(ctx, cur);
            cur = batched_causal_conv1d(
                ctx, cur, nb, R_pad, layer.ff_out, joined_convs ? layer.ff_out_cat : nullptr);
            x = ggml_add(ctx, x, cur);
        }
        ggml_tensor* text = enc.norm_out ? layer_norm(ctx, x, enc.norm_out) : x;
        text = ggml_cast(ctx, text, GGML_TYPE_F32);  // [E, nb * R_pad]

        // decoder prefill: baked context + BOS frame per request
        ggml_tensor* spk = input(GGML_TYPE_I32, R_pad, 1, 1, 1, "bp_speaker");
        std::vector<ggml_tensor*> audio_in(h.stacked_audio_codebooks());
        for (int c = 0; c < h.stacked_audio_codebooks(); ++c) {
            const std::string name = "bp_audio_" + std::to_string(c);
            audio_in[c] = input(GGML_TYPE_I32, (int64_t)A * R_pad, 1, 1, 1, name.c_str());
        }
        ggml_tensor* dpos = input(GGML_TYPE_I32, (int64_t)L * R_pad, 1, 1, 1, "bp_dec_pos");
        // per request one bias row (the same for every query row), expanded on the device
        ggml_tensor* bias_shape = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, nb, L, 1, R_pad);
        ggml_tensor* bias =
            ggml_repeat(ctx, input(GGML_TYPE_F32, nb, 1, 1, R_pad, "bp_bias"), bias_shape);
        ggml_tensor* bias_prior =
            ggml_repeat(ctx, input(GGML_TYPE_F32, nb, 1, 1, R_pad, "bp_bias_prior"), bias_shape);
        ggml_tensor* ctx_emb = ggml_reshape_3d(
            ctx, ggml_get_rows(ctx, model_.baked_context, spk), E, h.baked_context_length, R_pad);
        ggml_tensor* audio_emb =
            ggml_reshape_3d(ctx, build_audio_embedding(ctx, model_, audio_in), E, A, R_pad);
        ggml_tensor* y =
            ggml_reshape_2d(ctx, ggml_concat(ctx, ctx_emb, audio_emb, 1), E, L * R_pad);
        y = ggml_add(ctx, y, ggml_get_rows(ctx, dec.pos_emb, dpos));
        const size_t f4 = sizeof(float);
        for (int il = 0; il < (int)dec.layers.size(); ++il) {
            const magpietts_layer& layer = dec.layers[il];
            ggml_tensor* kc = nullptr;
            ggml_tensor* vc = nullptr;
            ggml_tensor* cur = layer_norm(ctx, y, layer.norm_self);
            cur = batched_self_attention(
                ctx, dec, layer, cur, L, R_pad, &kc, &vc, dec.causal ? dec_mask : nullptr);
            // K/V of request r, layer il -> arena rows [r][il][0, L)
            const size_t self_off = (size_t)il * L * E * f4;
            ggml_tensor* k_dst = ggml_view_3d(
                ctx, batched_k_.tensor, E, L, R_pad, E * f4, self_per_req * f4, self_off);
            ggml_tensor* v_dst = ggml_view_3d(
                ctx, batched_v_.tensor, E, L, R_pad, E * f4, self_per_req * f4, self_off);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, kc, k_dst));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, vc, v_dst));
            y = ggml_add(ctx, y, cur);

            if (layer.has_cross) {
                cur = layer_norm(ctx, y, layer.norm_xattn_query);
                ggml_tensor* mem = layer_norm(ctx, text, layer.norm_xattn_memory);
                ggml_tensor* kv = linear(ctx, layer.cross_kv, mem);  // [2 cd, nb * R_pad]
                const size_t kes = ggml_element_size(kv);
                ggml_tensor* kx =
                    ggml_view_3d(ctx, kv, cd, nb, R_pad, kv->nb[1], kv->nb[1] * nb, 0);
                ggml_tensor* vx =
                    ggml_view_3d(ctx, kv, cd, nb, R_pad, kv->nb[1], kv->nb[1] * nb, kes * cd);
                const size_t cross_off = (size_t)il * nb * cd * f4;
                ggml_build_forward_expand(
                    gf, ggml_cpy(
                            ctx, kx,
                            ggml_view_3d(
                                ctx, batched_cross_k_.tensor, cd, nb, R_pad, cd * f4,
                                cross_per_req * f4, cross_off)));
                ggml_build_forward_expand(
                    gf, ggml_cpy(
                            ctx, vx,
                            ggml_view_3d(
                                ctx, batched_cross_v_.tensor, cd, nb, R_pad, cd * f4,
                                cross_per_req * f4, cross_off)));
                ggml_tensor* q = linear(ctx, layer.cross_q, cur);  // [cd, L * R_pad]
                ggml_tensor* qh =
                    ggml_permute(ctx, ggml_cont_4d(ctx, q, dc, hc, L, R_pad), 0, 2, 1, 3);
                ggml_tensor* kh =
                    ggml_permute(ctx, ggml_cont_4d(ctx, kx, dc, hc, nb, R_pad), 0, 2, 1, 3);
                ggml_tensor* kq = ggml_mul_mat(ctx, kh, qh);  // [nb, L, hc, R_pad]
                const bool prior_layer = dec.apply_attention_prior &&
                                         runtime_layer_selected(dec.apply_prior_to_layers, il);
                ggml_tensor* kq_soft = ggml_soft_max_ext(
                    ctx, kq, prior_layer ? bias_prior : bias, 1.0f / std::sqrt((float)dc), 0.0f);
                if (runtime_layer_selected(dec.estimate_alignment_from_layers, il)) {
                    ggml_tensor* last = ggml_view_3d(
                        ctx, kq_soft, nb, hc, R_pad, kq_soft->nb[2], kq_soft->nb[3],
                        (size_t)(L - 1) * kq_soft->nb[1]);
                    last = ggml_cont(ctx, last);
                    ggml_set_output(last);
                    g->alignment.push_back(last);
                }
                ggml_tensor* v_t = ggml_cont_4d(
                    ctx, ggml_permute(ctx, ggml_cont_4d(ctx, vx, dc, hc, nb, R_pad), 1, 2, 0, 3),
                    nb, dc, hc, R_pad);
                ggml_tensor* kqv = ggml_mul_mat(ctx, v_t, kq_soft);  // [dc, L, hc, R_pad]
                ggml_tensor* att =
                    ggml_cont_2d(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3), cd, L * R_pad);
                y = ggml_add(ctx, y, linear(ctx, layer.cross_o, att));
            }

            cur = layer_norm(ctx, y, layer.norm_ff);
            cur = batched_causal_conv1d(ctx, cur, L, R_pad, layer.ff_proj);
            cur = ggml_gelu(ctx, cur);
            cur = batched_causal_conv1d(ctx, cur, L, R_pad, layer.ff_out);
            y = ggml_add(ctx, y, cur);
        }
        if (dec.norm_out)
            y = layer_norm(ctx, y, dec.norm_out);
        y = ggml_cast(ctx, y, GGML_TYPE_F32);
        g->hidden =
            ggml_cont(ctx, ggml_view_2d(ctx, y, E, R_pad, y->nb[1] * L, y->nb[1] * (L - 1)));
        ggml_set_name(g->hidden, "bp_hidden");
        ggml_set_output(g->hidden);
        ggml_build_forward_expand(gf, g->hidden);
        for (ggml_tensor* t : g->alignment) ggml_build_forward_expand(gf, t);
        g->allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!g->allocr)
            return 0;
        slot = std::move(g);
    }
    BatchedGraph& g = *slot;

    // inputs (padding rows repeat row 0)
    std::vector<int32_t> tokens((size_t)nb * R_pad), epos((size_t)nb * R_pad);
    std::vector<int32_t> spk((size_t)R_pad), dpos((size_t)L * R_pad);
    std::vector<float> bias((size_t)nb * R_pad), bias_prior((size_t)nb * R_pad);
    std::vector<float> row_mask((size_t)nb), row_prior((size_t)nb);
    for (int r = 0; r < R_pad; ++r) {
        const MagpieBatchedPrefillRow& row = rows[(size_t)(r < R ? r : 0)];
        const std::vector<int32_t>& t = *row.tokens;
        const int n = (int)t.size();
        for (int i = 0; i < nb; ++i) {
            tokens[(size_t)r * nb + i] = i < n ? t[(size_t)i] : t.back();
            epos[(size_t)r * nb + i] = i;
            row_mask[(size_t)i] = i < n ? 0.0f : -INFINITY;
            row_prior[(size_t)i] =
                i < n ? (row.prior ? std::log((*row.prior)[(size_t)i]) : 0.0f) : -INFINITY;
        }
        spk[(size_t)r] = row.speaker;
        for (int q = 0; q < L; ++q) {
            dpos[(size_t)r * L + q] = q;
        }
        std::copy(row_mask.begin(), row_mask.end(), bias.begin() + (size_t)r * nb);
        std::copy(row_prior.begin(), row_prior.end(), bias_prior.begin() + (size_t)r * nb);
    }
    std::vector<std::pair<std::string, std::vector<int32_t>>> i32_inputs = {
        {"bp_tokens", tokens}, {"bp_enc_pos", epos}, {"bp_speaker", spk}, {"bp_dec_pos", dpos}};
    for (int c = 0; c < h.stacked_audio_codebooks(); ++c) {
        std::vector<int32_t> codes;
        for (int r = 0; r < R_pad; ++r)
            codes.insert(codes.end(), stacked_audio[c].begin(), stacked_audio[c].end());
        i32_inputs.push_back({"bp_audio_" + std::to_string(c), std::move(codes)});
    }
    std::vector<std::pair<std::string, std::vector<float>>> f32_inputs = {
        {"bp_bias", std::move(bias)}, {"bp_bias_prior", std::move(bias_prior)}};
    if (prefill_flash_attention_enabled()) {
        auto causal = [](int n) {
            std::vector<float> m((size_t)n * n);
            for (int q = 0; q < n; ++q)
                for (int k = 0; k < n; ++k) m[(size_t)q * n + k] = k <= q ? 0.0f : -INFINITY;
            return m;
        };
        f32_inputs.push_back({"bp_enc_mask", causal(nb)});
        f32_inputs.push_back({"bp_dec_mask", causal(L)});
    }
    ggml_gallocr_t allocr = g.allocr;
    if (!compute_graph(model_, g.ctx, g.gf, i32_inputs, f32_inputs, threads, &allocr, backend)) {
        return 0;
    }

    // alignment: mean over the alignment layers' heads of the last row
    std::vector<float> tmp;
    for (int r = 0; r < R; ++r) {
        if (!rows[(size_t)r].alignment)
            continue;
        const int n = (int)rows[(size_t)r].tokens->size();
        std::vector<float>& scores = *rows[(size_t)r].alignment;
        scores.assign((size_t)n, 0.0f);
        int count = 0;
        for (ggml_tensor* t : g.alignment) {
            const int heads = (int)t->ne[1];
            tmp.resize((size_t)nb * heads);
            ggml_backend_tensor_get(
                t, tmp.data(), (size_t)r * t->nb[2], tmp.size() * sizeof(float));
            for (int hd = 0; hd < heads; ++hd)
                for (int i = 0; i < n; ++i) scores[(size_t)i] += tmp[(size_t)hd * nb + i];
            count += heads;
        }
        if (count > 0) {
            for (float& v : scores) v /= (float)count;
        } else {
            scores.clear();
        }
    }

    // per-request views of the arenas
    out.cond_kv.clear();
    out.cross.clear();
    out.cond_kv.resize((size_t)R);
    out.cross.resize((size_t)R);
    for (int r = 0; r < R; ++r) {
        ggml_init_params params = {ggml_tensor_overhead() * 2, nullptr, true};
        DecoderKvCache& kv = out.cond_kv[(size_t)r];
        kv.ctx = ggml_init(params);
        kv.memory_k = ggml_view_1d(
            kv.ctx, batched_k_.tensor, self_per_req, (size_t)r * self_per_req * sizeof(float));
        kv.memory_v = ggml_view_1d(
            kv.ctx, batched_v_.tensor, self_per_req, (size_t)r * self_per_req * sizeof(float));
        ggml_backend_view_init(kv.memory_k);
        ggml_backend_view_init(kv.memory_v);
        kv.n_ctx = L;
        kv.n_layers = n_layers;
        kv.n_embd = (int)E;
        kv.n_tokens = L;
        DecoderCrossKvCache& cross = out.cross[(size_t)r];
        cross.ctx = ggml_init(params);
        cross.memory_k = ggml_view_1d(
            cross.ctx, batched_cross_k_.tensor, cross_per_req,
            (size_t)r * cross_per_req * sizeof(float));
        cross.memory_v = ggml_view_1d(
            cross.ctx, batched_cross_v_.tensor, cross_per_req,
            (size_t)r * cross_per_req * sizeof(float));
        ggml_backend_view_init(cross.memory_k);
        ggml_backend_view_init(cross.memory_v);
        cross.text_len = (int)rows[(size_t)r].tokens->size();
        cross.capacity = nb;
        cross.n_layers = n_layers;
        cross.n_cross_dim = (int)cd;
        cross.valid = true;
    }
    out.hidden = g.hidden;

    // unconditional lane: identical for every request, from the cache
    if (uncond_kv.n_tokens != L) {
        ggml_init_params params = {ggml_tensor_overhead() * 4 * (size_t)n_layers, nullptr, true};
        ggml_context* vctx = ggml_init(params);
        const size_t rows_n = (size_t)L * uncond_kv.n_embd;
        const size_t kv_layer_bytes = (size_t)uncond_kv.n_ctx * uncond_kv.n_embd * sizeof(float);
        for (int il = 0; il < uncond_kv.n_layers; ++il) {
            for (int plane = 0; plane < 2; ++plane) {
                ggml_tensor* src = ggml_view_1d(
                    vctx, plane == 0 ? uc.k : uc.v, rows_n, (size_t)il * rows_n * sizeof(float));
                ggml_tensor* dst = ggml_view_1d(
                    vctx, plane == 0 ? uncond_kv.memory_k : uncond_kv.memory_v, rows_n,
                    (size_t)il * kv_layer_bytes);
                ggml_backend_view_init(src);
                ggml_backend_view_init(dst);
                ggml_backend_tensor_copy_async(backend, backend, src, dst);
            }
        }
        ggml_backend_synchronize(backend);
        ggml_free(vctx);
        uncond_kv.n_tokens = L;
    }
    if (!uncond_hidden_out->tensor &&
        !uncond_hidden_out->alloc2d(model_, GGML_TYPE_F32, E, 1, "batched_prefill_uncond_hidden")) {
        return 0;
    }
    ggml_backend_tensor_copy(uc.hidden, uncond_hidden_out->tensor);
    return 1;
}

bool
MagpieDecoder::completeAlignment(const magpietts_decoder_attention* attention) const {
#if defined(MAGPIETTS_CUDA_SAMPLING)
    if (persistent_runtime_ && attention && attention->alignment_scores)
        return persistent_runtime_->completeAlignment(attention->alignment_scores);
#else
    (void)attention;
#endif
    return true;
}

bool
MagpieDecoder::fusedStepExclusive() const {
#if defined(MAGPIETTS_CUDA_SAMPLING)
    return persistent_runtime_ && persistent_runtime_->fusedStepExclusive();
#else
    return false;
#endif
}

bool
MagpieDecoder::adoptPrefill(
    const DecoderKvCache& prefetched_cond_kv, const DecoderKvCache& prefetched_uncond_kv,
    const DecoderCrossKvCache& prefetched_cross_kv, DecoderKvCache& cond_kv,
    DecoderKvCache& uncond_kv, DecoderCrossKvCache& cond_cross_kv, int text_len,
    int stacked_position_budget) const {
    const ggml_nvtx::range nvtx_range("magpietts_decoder_adopt_prefill");
#if defined(MAGPIETTS_CUDA_SAMPLING)
    if (persistent_runtime_) {
        persistent_runtime_->discardPendingAlignment();
    }
#endif
    const int n_tokens = prefetched_cond_kv.n_tokens;
    if (n_tokens <= 0 || prefetched_uncond_kv.n_tokens != n_tokens ||
        !prefetched_cross_kv.validFor(model_, text_len)) {
        return false;
    }
    ggml_backend_t backend = model_.backend;
    ggml_context* ctx = new_graph_context();

    // Cross K/V: the live cache keeps its buffer (and so the persistent runtime its graph) when
    // the capacity suffices; rows [0, text_len) of every layer are copied from the prefetch.
    if (!cond_cross_kv.init(model_, text_len)) {
        ggml_free(ctx);
        return false;
    }
    if (cond_cross_kv.capacity == prefetched_cross_kv.capacity) {
        ggml_backend_tensor_copy_async(
            backend, backend, prefetched_cross_kv.memory_k, cond_cross_kv.memory_k);
        ggml_backend_tensor_copy_async(
            backend, backend, prefetched_cross_kv.memory_v, cond_cross_kv.memory_v);
    } else {
        const size_t dim = static_cast<size_t>(cond_cross_kv.n_cross_dim);
        const size_t rows = static_cast<size_t>(text_len) * dim;
        for (int il = 0; il < cond_cross_kv.n_layers; ++il) {
            for (int plane = 0; plane < 2; ++plane) {
                ggml_tensor* src_base =
                    plane == 0 ? prefetched_cross_kv.memory_k : prefetched_cross_kv.memory_v;
                ggml_tensor* dst_base =
                    plane == 0 ? cond_cross_kv.memory_k : cond_cross_kv.memory_v;
                ggml_tensor* src = ggml_view_1d(
                    ctx, src_base, rows,
                    static_cast<size_t>(il) * prefetched_cross_kv.capacity * dim * sizeof(float));
                ggml_tensor* dst = ggml_view_1d(
                    ctx, dst_base, rows,
                    static_cast<size_t>(il) * cond_cross_kv.capacity * dim * sizeof(float));
                ggml_backend_tensor_copy_async(backend, backend, src, dst);
            }
        }
    }
    cond_cross_kv.text_len = text_len;
    cond_cross_kv.valid = true;

    // Self K/V: seed the persistent arena directly from the prefetched caches when the runtime
    // built for this cross cache is still valid; otherwise copy the rows into the live caches
    // and let evalCachedPair (re)build and seed the runtime as usual.
    bool seeded = false;
    if (persistent_runtime_ &&
        persistent_runtime_->matches(&cond_cross_kv, text_len, stacked_position_budget)) {
        try {
            persistent_runtime_->set_text_len(text_len);
            persistent_runtime_->seed(prefetched_cond_kv, prefetched_uncond_kv);
            seeded = true;
        }
        catch (const std::exception& e) {
            fprintf(stderr, "MagpieTTS persistent decoder seed failed: %s\n", e.what());
            persistent_runtime_.reset();
        }
    }
    if (!seeded) {
        if (!cond_kv.init(model_) || !uncond_kv.init(model_)) {
            ggml_free(ctx);
            return false;
        }
        const DecoderKvCache* sources[2] = {&prefetched_cond_kv, &prefetched_uncond_kv};
        DecoderKvCache* targets[2] = {&cond_kv, &uncond_kv};
        for (int lane = 0; lane < 2; ++lane) {
            const DecoderKvCache& src_kv = *sources[lane];
            DecoderKvCache& dst_kv = *targets[lane];
            const size_t rows = static_cast<size_t>(n_tokens) * src_kv.n_embd;
            for (int il = 0; il < src_kv.n_layers; ++il) {
                for (int plane = 0; plane < 2; ++plane) {
                    ggml_tensor* src = ggml_view_1d(
                        ctx, plane == 0 ? src_kv.memory_k : src_kv.memory_v, rows,
                        static_cast<size_t>(il) * src_kv.n_ctx * src_kv.n_embd * sizeof(float));
                    ggml_tensor* dst = ggml_view_1d(
                        ctx, plane == 0 ? dst_kv.memory_k : dst_kv.memory_v, rows,
                        static_cast<size_t>(il) * dst_kv.n_ctx * dst_kv.n_embd * sizeof(float));
                    ggml_backend_tensor_copy_async(backend, backend, src, dst);
                }
            }
        }
    }
    ggml_free(ctx);
    cond_kv.n_tokens = n_tokens;
    uncond_kv.n_tokens = n_tokens;
    persistent_owns_kv_ = seeded;
    return true;
}

static bool
decoder_eval_cached_pair_impl(
    const magpietts_model& model, const std::vector<float>& text_cond, int text_len,
    const std::vector<std::vector<int32_t>>& audio_codes, int speaker, int threads,
    DecoderKvCache& cond_kv, DecoderKvCache& uncond_kv, decoder_result& cond_result,
    decoder_result& uncond_result, magpietts_cuda_sample_request* cuda_sample,
    const magpietts_backend_tensor* text_cond_device, magpietts_backend_tensor* cond_hidden_out,
    magpietts_backend_tensor* uncond_hidden_out, DecoderCrossKvCache* cond_cross_kv,
    MagpiePinnedHostScratch& output_staging, const magpietts_decoder_attention* attention,
    ggml_backend_t backend, ggml_gallocr_t* keep_allocr,
    magpietts_uncond_prefill_cache* uncond_cache, ggml_gallocr_t* cross_allocr) {
    const ggml_nvtx::range nvtx_range("magpietts_decoder_eval_cached_pair");
    const auto& h = model.hparams;
    std::vector<std::vector<int32_t>> stacked_audio;
    if (!stack_audio_codes(audio_codes, h, stacked_audio)) {
        fprintf(stderr, "decoder_eval_cached_pair requires at least one audio token\n");
        return false;
    }
    const int audio_len = (int)stacked_audio[0].size();
    if (h.dec_kernel != 1) {
        return decoder_eval_pair_impl(
            model, text_cond, text_len, audio_codes, speaker, threads, cond_result, uncond_result,
            cuda_sample, text_cond_device, cond_hidden_out, uncond_hidden_out, output_staging,
            attention);
    }
    if (!cond_kv.init(model) || !uncond_kv.init(model)) {
        return false;
    }
    if (!ensure_decoder_cross_kv_cache(
            model, text_cond, text_len, threads, cond_cross_kv, text_cond_device, backend,
            cross_allocr)) {
        return false;
    }

    const int total_len = h.baked_context_length + audio_len;
    if (total_len > h.n_ctx) {
        fprintf(
            stderr, "decoder KV cache length %d exceeds context length %d\n", total_len, h.n_ctx);
        return false;
    }
    if (cond_kv.n_tokens != 0 && total_len != cond_kv.n_tokens + 1) {
        cond_kv.n_tokens = 0;
    }
    if (uncond_kv.n_tokens != 0 && total_len != uncond_kv.n_tokens + 1) {
        uncond_kv.n_tokens = 0;
    }
    if (cond_kv.n_tokens != uncond_kv.n_tokens) {
        if (cuda_sample) {
            cond_kv.n_tokens = 0;
            uncond_kv.n_tokens = 0;
        } else {
            const bool cond_ok = decoder_eval_cached_impl(
                model, text_cond, text_len, audio_codes, speaker, true, threads, cond_kv,
                cond_result, nullptr, text_cond_device, cond_hidden_out, cond_cross_kv,
                output_staging, attention);
            const bool uncond_ok =
                cond_ok && decoder_eval_cached_impl(
                               model, text_cond, text_len, audio_codes, speaker, false, threads,
                               uncond_kv, uncond_result, nullptr, text_cond_device,
                               uncond_hidden_out, nullptr, output_staging, nullptr);
            return cond_ok && uncond_ok;
        }
    }

    const int n_past = cond_kv.n_tokens;
    const bool refill = n_past == 0;
    const int n_audio_in = refill ? audio_len : 1;
    const int n_graph_tokens = refill ? total_len : 1;

    ggml_context* ctx = new_graph_context();
    ggml_cgraph* gf = ggml_new_graph_custom(ctx, MAGPIETTS_MAX_NODES, false);

    std::vector<ggml_tensor*> audio_tok_inputs(h.stacked_audio_codebooks());
    std::vector<std::pair<std::string, std::vector<int32_t>>> i32_inputs;
    std::vector<std::pair<std::string, std::vector<float>>> f32_inputs;

    ggml_tensor* dec_in_cond = nullptr;
    ggml_tensor* dec_in_uncond = nullptr;
    if (refill) {
        ggml_tensor* speaker_in = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_name(speaker_in, "magpietts_decoder_speaker");
        ggml_set_input(speaker_in);
        i32_inputs.push_back({"magpietts_decoder_speaker", {speaker}});

        for (int c = 0; c < h.stacked_audio_codebooks(); ++c) {
            const std::string name = "magpietts_decoder_audio_tokens_" + std::to_string(c);
            audio_tok_inputs[c] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_audio_in);
            ggml_set_name(audio_tok_inputs[c], name.c_str());
            ggml_set_input(audio_tok_inputs[c]);
            i32_inputs.push_back({name, stacked_audio[c]});
        }

        ggml_tensor* ctx_flat = ggml_get_rows(ctx, model.baked_context, speaker_in);
        ggml_tensor* ctx_emb_cond =
            ggml_reshape_2d(ctx, ctx_flat, h.n_embd, h.baked_context_length);
        ggml_tensor* ctx_emb_uncond = ggml_scale(ctx, ctx_emb_cond, 0.0f);
        ggml_tensor* audio_emb = build_audio_embedding(ctx, model, audio_tok_inputs);
        dec_in_cond = ggml_concat(ctx, ctx_emb_cond, audio_emb, 1);
        dec_in_uncond = ggml_concat(ctx, ctx_emb_uncond, audio_emb, 1);
    } else {
        for (int c = 0; c < h.stacked_audio_codebooks(); ++c) {
            const std::string name = "magpietts_decoder_audio_tokens_" + std::to_string(c);
            audio_tok_inputs[c] = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_audio_in);
            ggml_set_name(audio_tok_inputs[c], name.c_str());
            ggml_set_input(audio_tok_inputs[c]);
            i32_inputs.push_back({name, {stacked_audio[c].back()}});
        }
        ggml_tensor* audio_emb = build_audio_embedding(ctx, model, audio_tok_inputs);
        dec_in_cond = audio_emb;
        dec_in_uncond = audio_emb;
    }

    ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_graph_tokens);
    ggml_set_name(pos, "magpietts_decoder_positions");
    ggml_set_input(pos);
    i32_inputs.push_back({"magpietts_decoder_positions", positions_range(n_past, n_graph_tokens)});

    const bool use_cached_cross =
        cond_cross_kv && cond_cross_kv->valid && cond_cross_kv->text_len == text_len;
    ggml_tensor* text = nullptr;
    if (!use_cached_cross) {
        if (text_cond_device && text_cond_device->tensor) {
            text = text_cond_device->tensor;
        } else {
            text = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, h.n_embd, text_len);
            ggml_set_name(text, "magpietts_decoder_text_cond");
            ggml_set_input(text);
            f32_inputs.push_back({"magpietts_decoder_text_cond", text_cond});
        }
    }

    ggml_tensor* attn_prior = nullptr;
    std::vector<ggml_tensor*> alignment_outputs;
    if (!prepare_attention_prior_input(ctx, text_len, attention, f32_inputs, attn_prior)) {
        ggml_free(ctx);
        return false;
    }

    const bool collect_alignment = attention && attention->alignment_scores;
    ggml_tensor* dec_out_cond = transformer_forward_cached(
        ctx, gf, model.decoder, dec_in_cond, pos, text, cond_kv, cond_cross_kv, n_past, attn_prior,
        collect_alignment ? &alignment_outputs : nullptr);
    dec_out_cond = ggml_cont(ctx, ggml_cast(ctx, dec_out_cond, GGML_TYPE_F32));
    ggml_set_name(dec_out_cond, "magpietts_decoder_out_cond_cached");
    ggml_set_output(dec_out_cond);

    const bool compute_logits =
        cuda_sample || cond_result.logits_required || uncond_result.logits_required;

    // Unconditional lane of a refill: no text, zero context embedding, BOS frame -> identical for
    // every text chunk. Served from the decoder-level cache once it has been computed once.
    std::vector<int32_t> flat_codes;
    for (const auto& codes : stacked_audio) {
        flat_codes.insert(flat_codes.end(), codes.begin(), codes.end());
    }
    // Only the lane's last hidden state leaves the graph (no logits), on device or host.
    const bool cache_eligible = refill && uncond_cache && !compute_logits;
    const bool use_uncond_cache =
        cache_eligible && uncond_cache->ready.load(std::memory_order_acquire) &&
        uncond_cache->n_tokens == total_len && uncond_cache->n_layers == uncond_kv.n_layers &&
        uncond_cache->n_embd == uncond_kv.n_embd && uncond_cache->codes == flat_codes;
    const bool fill_uncond_cache =
        cache_eligible && !uncond_cache->ready.load(std::memory_order_acquire);
    ggml_tensor* logits_cond = nullptr;
    if (compute_logits) {
        logits_cond = linear(ctx, model.final_proj_w, dec_out_cond, model.final_proj_b);
        logits_cond = ggml_cont(ctx, ggml_cast(ctx, logits_cond, GGML_TYPE_F32));
        ggml_set_name(logits_cond, "magpietts_decoder_logits_cond_cached");
        ggml_set_output(logits_cond);
    }

    ggml_tensor* dec_out_uncond = nullptr;
    if (!use_uncond_cache) {
        dec_out_uncond = transformer_forward_cached(
            ctx, gf, model.decoder, dec_in_uncond, pos, nullptr, uncond_kv, nullptr, n_past);
        dec_out_uncond = ggml_cont(ctx, ggml_cast(ctx, dec_out_uncond, GGML_TYPE_F32));
        ggml_set_name(dec_out_uncond, "magpietts_decoder_out_uncond_cached");
        ggml_set_output(dec_out_uncond);
    }

    ggml_tensor* logits_uncond = nullptr;
    if (compute_logits) {
        logits_uncond = linear(ctx, model.final_proj_w, dec_out_uncond, model.final_proj_b);
        logits_uncond = ggml_cont(ctx, ggml_cast(ctx, logits_uncond, GGML_TYPE_F32));
        ggml_set_name(logits_uncond, "magpietts_decoder_logits_uncond_cached");
        ggml_set_output(logits_uncond);
    }

    if (logits_cond) {
        ggml_build_forward_expand(gf, logits_cond);
    }
    ggml_build_forward_expand(gf, dec_out_cond);
    if (logits_uncond) {
        ggml_build_forward_expand(gf, logits_uncond);
    }
    if (dec_out_uncond) {
        ggml_build_forward_expand(gf, dec_out_uncond);
    }
    for (ggml_tensor* t : alignment_outputs) {
        ggml_build_forward_expand(gf, t);
    }

    ggml_gallocr_t allocr = keep_allocr ? *keep_allocr : nullptr;
    auto release_allocr = [&]() {
        if (keep_allocr) {
            *keep_allocr = allocr;
        } else {
            ggml_gallocr_free(allocr);
        }
    };
    const size_t hidden_off = (size_t)h.n_embd * (n_graph_tokens - 1) * sizeof(float);
    ggml_tensor* cond_hidden_last = nullptr;
    ggml_tensor* uncond_hidden_last = nullptr;
    if (cond_hidden_out) {
        cond_hidden_last =
            ggml_view_2d(ctx, dec_out_cond, h.n_embd, 1, dec_out_cond->nb[1], hidden_off);
        ggml_set_name(cond_hidden_last, "magpietts_decoder_hidden_last_cond_cached");
        ggml_set_output(cond_hidden_last);
        ggml_build_forward_expand(gf, cond_hidden_last);
    }
    if ((uncond_hidden_out || fill_uncond_cache) && dec_out_uncond) {
        uncond_hidden_last =
            ggml_view_2d(ctx, dec_out_uncond, h.n_embd, 1, dec_out_uncond->nb[1], hidden_off);
        ggml_set_name(uncond_hidden_last, "magpietts_decoder_hidden_last_uncond_cached");
        ggml_set_output(uncond_hidden_last);
        ggml_build_forward_expand(gf, uncond_hidden_last);
    }

    const bool ok =
        compute_graph(model, ctx, gf, i32_inputs, f32_inputs, threads, &allocr, backend, refill);
    if (!ok) {
        ggml_free(ctx);
        return false;
    }
    if (!read_alignment_outputs(model, output_staging, alignment_outputs, text_len, attention)) {
        release_allocr();
        ggml_free(ctx);
        return false;
    }

    const size_t logits_last_size = (size_t)h.stacked_audio_codebooks() * h.audio_vocab_size;
    const size_t logits_off_floats = logits_last_size * (n_graph_tokens - 1);
    if (cond_hidden_out && cond_hidden_last) {
        ggml_backend_tensor_copy(cond_hidden_last, cond_hidden_out->tensor);
    }
    if (uncond_hidden_out && uncond_hidden_last) {
        ggml_backend_tensor_copy(uncond_hidden_last, uncond_hidden_out->tensor);
    }
    if (use_uncond_cache || fill_uncond_cache) {
        ggml_backend_t copy_backend = backend ? backend : model.backend;
        const size_t rows = (size_t)total_len * uncond_kv.n_embd;
        const size_t kv_layer_bytes = (size_t)uncond_kv.n_ctx * uncond_kv.n_embd * sizeof(float);
        if (fill_uncond_cache) {
            // Fill once: the chunk-prefetch thread and the main thread can both see !ready.
            std::lock_guard<std::mutex> fill_lock(uncond_cache->fill_mutex);
            if (!uncond_cache->ready.load(std::memory_order_acquire)) {
                uncond_cache->reset();
                ggml_init_params cache_params = {
                    /*.mem_size   =*/ggml_tensor_overhead() * 3,
                    /*.mem_buffer =*/nullptr,
                    /*.no_alloc   =*/true,
                };
                uncond_cache->ctx = ggml_init(cache_params);
                const int64_t n = (int64_t)uncond_kv.n_layers * total_len * uncond_kv.n_embd;
                uncond_cache->k = ggml_new_tensor_1d(uncond_cache->ctx, GGML_TYPE_F32, n);
                uncond_cache->v = ggml_new_tensor_1d(uncond_cache->ctx, GGML_TYPE_F32, n);
                uncond_cache->hidden =
                    ggml_new_tensor_1d(uncond_cache->ctx, GGML_TYPE_F32, h.n_embd);
                uncond_cache->buffer =
                    ggml_backend_alloc_ctx_tensors(uncond_cache->ctx, model.backend);
                if (!uncond_cache->buffer || !uncond_hidden_last) {
                    uncond_cache->reset();
                }
            }
            if (!uncond_cache->ready.load(std::memory_order_acquire) && uncond_cache->buffer) {
                for (int il = 0; il < uncond_kv.n_layers; ++il) {
                    for (int plane = 0; plane < 2; ++plane) {
                        ggml_tensor* src = ggml_view_1d(
                            ctx, plane == 0 ? uncond_kv.memory_k : uncond_kv.memory_v, rows,
                            (size_t)il * kv_layer_bytes);
                        ggml_tensor* dst = ggml_view_1d(
                            ctx, plane == 0 ? uncond_cache->k : uncond_cache->v, rows,
                            (size_t)il * rows * sizeof(float));
                        // bind the views to their parents' buffers (CPU copies need them)
                        ggml_backend_view_init(src);
                        ggml_backend_view_init(dst);
                        ggml_backend_tensor_copy_async(copy_backend, copy_backend, src, dst);
                    }
                }
                ggml_backend_tensor_copy(uncond_hidden_last, uncond_cache->hidden);
                ggml_backend_synchronize(copy_backend);
                uncond_cache->n_tokens = total_len;
                uncond_cache->n_layers = uncond_kv.n_layers;
                uncond_cache->n_embd = uncond_kv.n_embd;
                uncond_cache->codes = flat_codes;
                uncond_cache->ready.store(true, std::memory_order_release);
            }
        } else {
            for (int il = 0; il < uncond_kv.n_layers; ++il) {
                for (int plane = 0; plane < 2; ++plane) {
                    ggml_tensor* src = ggml_view_1d(
                        ctx, plane == 0 ? uncond_cache->k : uncond_cache->v, rows,
                        (size_t)il * rows * sizeof(float));
                    ggml_tensor* dst = ggml_view_1d(
                        ctx, plane == 0 ? uncond_kv.memory_k : uncond_kv.memory_v, rows,
                        (size_t)il * kv_layer_bytes);
                    ggml_backend_view_init(src);
                    ggml_backend_view_init(dst);
                    ggml_backend_tensor_copy_async(copy_backend, copy_backend, src, dst);
                }
            }
            if (uncond_hidden_out) {
                ggml_backend_tensor_copy(uncond_cache->hidden, uncond_hidden_out->tensor);
            }
            ggml_backend_synchronize(copy_backend);
        }
    }
    if (cuda_sample) {
        const bool sampled = MagpieCodebookSampler::runCuda(
            model.backend, h, cuda_sample, logits_cond, logits_uncond, logits_off_floats,
            h.stacked_audio_codebooks(), 0);
        release_allocr();
        ggml_free(ctx);
        if (sampled) {
            cond_kv.n_tokens = total_len;
            uncond_kv.n_tokens = total_len;
        }
        return sampled;
    }
    if (cond_hidden_out || uncond_hidden_out) {
        release_allocr();
        ggml_free(ctx);
        cond_kv.n_tokens = total_len;
        uncond_kv.n_tokens = total_len;
        return true;
    }

    if (cond_result.logits_required) {
        cond_result.logits_last.resize(logits_last_size);
    }
    cond_result.hidden_last.resize(h.n_embd);
    if (uncond_result.logits_required) {
        uncond_result.logits_last.resize(logits_last_size);
    }
    uncond_result.hidden_last.resize(h.n_embd);
    const size_t logits_off = logits_off_floats * sizeof(float);
    if (cond_result.logits_required) {
        magpietts_backend_tensor_get_staged(
            model, output_staging, logits_cond, cond_result.logits_last.data(), logits_off,
            cond_result.logits_last.size() * sizeof(float));
    }
    magpietts_backend_tensor_get_staged(
        model, output_staging, dec_out_cond, cond_result.hidden_last.data(), hidden_off,
        cond_result.hidden_last.size() * sizeof(float));
    if (uncond_result.logits_required) {
        magpietts_backend_tensor_get_staged(
            model, output_staging, logits_uncond, uncond_result.logits_last.data(), logits_off,
            uncond_result.logits_last.size() * sizeof(float));
    }
    if (dec_out_uncond) {
        magpietts_backend_tensor_get_staged(
            model, output_staging, dec_out_uncond, uncond_result.hidden_last.data(), hidden_off,
            uncond_result.hidden_last.size() * sizeof(float));
    } else {
        ggml_backend_tensor_get(
            uncond_cache->hidden, uncond_result.hidden_last.data(), 0,
            uncond_result.hidden_last.size() * sizeof(float));
    }
    release_allocr();
    ggml_free(ctx);

    cond_kv.n_tokens = total_len;
    uncond_kv.n_tokens = total_len;
    return true;
}

static void
clear_forbidden_logits(
    std::vector<float>& logits, const magpietts_hparams& h, bool forbid_audio_eos) {
    const int base = h.audio_codebook_size;
    const int forbidden[] = {
        base + 0,  // AUDIO_BOS
        base + 2,  // AUDIO_CONTEXT_BOS
        base + 3,  // AUDIO_CONTEXT_EOS
        base + 4,  // MASK_TOKEN
        base + 5, base + 6, base + 7,
    };
    for (int id : forbidden) {
        if (0 <= id && id < (int)logits.size()) {
            logits[id] = -INFINITY;
        }
    }
    if (forbid_audio_eos && 0 <= h.audio_eos_id && h.audio_eos_id < (int)logits.size()) {
        logits[h.audio_eos_id] = -INFINITY;
    }
}

struct prepared_codebook_sample {
    std::vector<int> top_ids;
    std::vector<double> weights;
    int greedy = 0;
};

static prepared_codebook_sample
prepare_codebook_sample(
    std::vector<float> logits, const magpietts_hparams& h, float temperature, int top_k,
    bool forbid_audio_eos) {
    clear_forbidden_logits(logits, h, forbid_audio_eos);

    prepared_codebook_sample prepared;
    prepared.greedy = (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());

    top_k = std::max(1, std::min(top_k, (int)logits.size()));
    std::vector<int> idx(logits.size());
    for (int i = 0; i < (int)idx.size(); ++i) {
        idx[i] = i;
    }
    std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), [&](int a, int b) {
        return logits[a] > logits[b];
    });
    idx.resize(top_k);

    prepared.top_ids = std::move(idx);
    if (temperature > 0.0f) {
        float max_logit = -INFINITY;
        for (int id : prepared.top_ids) {
            max_logit = std::max(max_logit, logits[id]);
        }
        prepared.weights.reserve(prepared.top_ids.size());
        for (int id : prepared.top_ids) {
            const double w =
                std::isfinite(logits[id]) ? std::exp((logits[id] - max_logit) / temperature) : 0.0;
            prepared.weights.push_back(w);
        }
    }
    return prepared;
}

static int
sample_from_prepared_codebook(
    const prepared_codebook_sample& prepared, float temperature, std::mt19937& rng) {
    if (temperature <= 0.0f) {
        return prepared.top_ids[0];
    }
    std::discrete_distribution<int> dist(prepared.weights.begin(), prepared.weights.end());
    return prepared.top_ids[dist(rng)];
}

int
MagpieCodebookSampler::sampleFromLogits(
    std::vector<float> logits, const magpietts_hparams& h, float temperature, int top_k,
    std::mt19937& rng, bool forbid_audio_eos) {
    const prepared_codebook_sample prepared =
        prepare_codebook_sample(std::move(logits), h, temperature, top_k, forbid_audio_eos);
    return sample_from_prepared_codebook(prepared, temperature, rng);
}

int
MagpieCodebookSampler::argmaxFromLogits(
    std::vector<float> logits, const magpietts_hparams& h, bool forbid_audio_eos) {
    clear_forbidden_logits(logits, h, forbid_audio_eos);
    return (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

static std::vector<float>
slice_codebook_logits(const std::vector<float>& logits, const magpietts_hparams& h, int codebook) {
    std::vector<float> out(h.audio_vocab_size);
    const size_t off = (size_t)codebook * h.audio_vocab_size;
    std::copy(logits.begin() + off, logits.begin() + off + h.audio_vocab_size, out.begin());
    return out;
}

std::vector<int32_t>
MagpieCodebookSampler::sampleParallel(
    const std::vector<float>& cond_logits, const std::vector<float>& uncond_logits,
    const magpietts_hparams& h, bool use_cfg, float cfg_scale, float temperature, int top_k,
    bool forbid_audio_eos, std::mt19937& rng, std::vector<int32_t>* argmax_codes) {
    const ggml_nvtx::range nvtx_range("magpietts_sample_parallel_codebooks");
    std::vector<int32_t> codes(h.stacked_audio_codebooks());
    if (argmax_codes) {
        argmax_codes->assign(h.stacked_audio_codebooks(), 0);
    }

    std::vector<std::future<prepared_codebook_sample>> futures;
    futures.reserve(h.stacked_audio_codebooks());
    for (int c = 0; c < h.stacked_audio_codebooks(); ++c) {
        futures.push_back(std::async(std::launch::async, [&, c]() {
            std::vector<float> logits = slice_codebook_logits(cond_logits, h, c);
            if (use_cfg) {
                const size_t off = (size_t)c * h.audio_vocab_size;
                for (int i = 0; i < h.audio_vocab_size; ++i) {
                    logits[i] = cfg_scale * logits[i] + (1.0f - cfg_scale) * uncond_logits[off + i];
                }
            }
            return prepare_codebook_sample(
                std::move(logits), h, temperature, top_k, forbid_audio_eos);
        }));
    }

    std::vector<prepared_codebook_sample> prepared((size_t)h.stacked_audio_codebooks());
    for (int c = 0; c < h.stacked_audio_codebooks(); ++c) {
        prepared[(size_t)c] = futures[(size_t)c].get();
    }
    for (int c = 0; c < h.stacked_audio_codebooks(); ++c) {
        codes[c] = sample_from_prepared_codebook(prepared[(size_t)c], temperature, rng);
        if (argmax_codes) {
            (*argmax_codes)[c] = prepared[(size_t)c].greedy;
        }
    }
    return codes;
}

bool
MagpieCodebookSampler::hasEos(
    const std::vector<int32_t>& a, const std::vector<int32_t>& b, int eos_id) {
    return std::find(a.begin(), a.end(), eos_id) != a.end() ||
           std::find(b.begin(), b.end(), eos_id) != b.end();
}

}  // namespace nemo_speech::tts
