// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Phonon TTS (gradium/phonon-*): a causal transformer flow LM that emits one 32-d latent per
// 80 ms frame through a one-step flow-matching head, and a streaming Mimi decoder (depthwise
// upsample, windowed transformer, SEANet) that turns latents into 24 kHz PCM.
//
// Activations are channel-major: a [C, T] ggml tensor holds T frames of C channels each, so
// linear layers and per-tap conv GEMMs read contiguous frames. Every streaming state (KV caches,
// conv histories, transposed-conv overlap tails, the previous latent) lives in persistent backend
// tensors that graphs read and write back in place; per call only small index/mask inputs and the
// latent/PCM cross the host boundary.
#pragma once

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "phonon/tokenizer.h"

struct gguf_context;

namespace nemo_speech::tts::phonon {

struct Hparams {
    int d_model = 512;
    int n_heads = 8;
    int n_layers = 6;
    int d_ff = 2048;
    float max_period = 10000.0f;
    int ldim = 32;
    int flow_dim = 512;
    int flow_depth = 6;
    int text_vocab = 4001;

    int sample_rate = 24000;
    float frame_rate = 12.5f;
    int mimi_dim = 512;
    int n_filters = 64;
    std::vector<int> ratios;
    int kernel_size = 7;
    int last_kernel_size = 3;
    int residual_kernel_size = 3;
    int compress = 2;
    int tf_heads = 8;
    int tf_layers = 2;
    int tf_context = 250;
    float tf_max_period = 10000.0f;
    int tf_ff = 2048;
    int upsample_stride = 16;

    float eos_threshold = 4.0f;
    float default_temperature = 0.3f;

    int frame_samples() const;  // PCM samples per latent frame (1920)
    int head_dim() const { return d_model / n_heads; }
};

struct TfLayer {
    ggml_tensor* ln1_w = nullptr;
    ggml_tensor* ln1_b = nullptr;
    ggml_tensor* qkv = nullptr;
    ggml_tensor* out = nullptr;
    ggml_tensor* ln2_w = nullptr;
    ggml_tensor* ln2_b = nullptr;
    ggml_tensor* ff1 = nullptr;
    ggml_tensor* ff2 = nullptr;
    ggml_tensor* ls1 = nullptr;  // Mimi layer scale
    ggml_tensor* ls2 = nullptr;
};

struct ResBlockW {
    ggml_tensor* ln_w = nullptr;
    ggml_tensor* ln_b = nullptr;
    ggml_tensor* mlp0_w = nullptr;
    ggml_tensor* mlp0_b = nullptr;
    ggml_tensor* mlp2_w = nullptr;
    ggml_tensor* mlp2_b = nullptr;
};

// Causal conv, stride 1: w ne [Cin, Cout, K] (one GEMM per tap), b [Cout].
struct ConvW {
    ggml_tensor* w = nullptr;
    ggml_tensor* b = nullptr;
    int k = 1;
    int cin = 0;
    int cout = 0;
};

// Transposed conv with kernel 2*stride: w ne [Cin, 2*stride*Cout], b [Cout] (may be null).
struct ConvTrW {
    ggml_tensor* w = nullptr;
    ggml_tensor* b = nullptr;
    int stride = 1;
    int cin = 0;
    int cout = 0;
};

struct SeanetStage {
    ConvTrW up;
    ConvW r1;  // residual k3, C -> C/compress
    ConvW r2;  // residual k1, C/compress -> C
};

struct Weights {
    // flow LM
    ggml_tensor* text_embd = nullptr;  // [d, vocab]
    ggml_tensor* input_w = nullptr;    // [ldim, d]
    ggml_tensor* input_b = nullptr;    // summed conditioners
    ggml_tensor* bos = nullptr;        // [ldim]
    ggml_tensor* out_norm_w = nullptr;
    ggml_tensor* out_norm_b = nullptr;
    ggml_tensor* eos_w = nullptr;
    ggml_tensor* eos_b = nullptr;
    ggml_tensor* spk_proj = nullptr;  // [mimi_dim, d]
    std::vector<TfLayer> lm;
    // flow head
    ggml_tensor* fn_in_w = nullptr;
    ggml_tensor* fn_in_b = nullptr;
    ggml_tensor* fn_cond_w = nullptr;
    ggml_tensor* fn_cond_b = nullptr;  // includes the constant time embedding
    ggml_tensor* fn_ada_w = nullptr;   // all adaLN projections concatenated
    ggml_tensor* fn_ada_b = nullptr;
    std::vector<ResBlockW> fn_res;
    ggml_tensor* fn_final_w = nullptr;
    ggml_tensor* fn_final_b = nullptr;
    // Mimi
    ggml_tensor* mm_qproj_w = nullptr;  // de-normalization folded in
    ggml_tensor* mm_qproj_b = nullptr;
    ggml_tensor* mm_up_w = nullptr;  // [C, 2*stride]
    std::vector<TfLayer> mm_tf;
    ConvW dec_init;
    std::vector<SeanetStage> dec_stages;
    ConvW dec_final;
    // voices: raw speaker latents [mimi_dim, frames]
    std::vector<ggml_tensor*> voices;
};

struct ModelOptions {
    bool use_gpu = true;
    int gpu_device = 0;
    int flow_threads = 0;   // CPU: 0 = auto
    int codec_threads = 0;  // CPU: 0 = auto
    bool verbose = false;
};

// Loaded checkpoint: hyperparameters, weights in one backend buffer, tokenizer, voice names,
// and the two backends the flow LM and Mimi run on (separate CPU thread pools or CUDA streams).
class Model {
   public:
    static std::unique_ptr<Model> load(const std::string& path, const ModelOptions& opts);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const Hparams& hparams() const { return hp_; }
    const Weights& weights() const { return w_; }
    const UnigramTokenizer& tokenizer() const { return tok_; }
    const std::vector<std::string>& voice_names() const { return voice_names_; }
    const std::string& name() const { return name_; }
    const std::vector<std::string>& languages() const { return languages_; }
    int find_voice(const std::string& name) const;  // -1 if unknown

    ggml_backend_t flow_backend() const { return flow_backend_; }
    ggml_backend_t codec_backend() const { return codec_backend_; }
    bool is_gpu() const { return is_gpu_; }
    ggml_type kv_type() const { return is_gpu_ ? GGML_TYPE_F16 : GGML_TYPE_F32; }

    // Projects voice `index` into flow-LM space: [frames * d_model] row-major (frame-major).
    std::vector<float> voice_embedding(int index) const;
    int voice_frames(int index) const;

   private:
    Model() = default;

    Hparams hp_;
    Weights w_;
    UnigramTokenizer tok_;
    std::vector<std::string> voice_names_;
    std::vector<std::string> languages_;
    std::string name_;

    ggml_context* ctx_ = nullptr;
    gguf_context* gguf_ = nullptr;
    ggml_backend_buffer_t buffer_ = nullptr;
    ggml_backend_t flow_backend_ = nullptr;
    ggml_backend_t codec_backend_ = nullptr;
    bool is_gpu_ = false;
};

// A ggml graph with its own allocator; fixed-shape graphs are built and allocated once and then
// recomputed with fresh inputs.
struct Graph {
    ggml_context* ctx = nullptr;
    ggml_cgraph* gf = nullptr;
    ggml_gallocr_t alloc = nullptr;
    Graph() = default;
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    ~Graph();
    void init(size_t max_nodes);
    bool allocate(ggml_backend_t backend);
};

// Persistent backend tensors owned together (states).
struct StateBuffer {
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    StateBuffer() = default;
    StateBuffer(const StateBuffer&) = delete;
    StateBuffer& operator=(const StateBuffer&) = delete;
    ~StateBuffer();
    void init(size_t n_tensors);
    void allocate(ggml_backend_t backend);
    void clear();
};

// The flow LM's KV cache, previous latent and step graphs. One instance per concurrent stream.
class CudaFlowStep;

class FlowLm {
   public:
    FlowLm(const Model& model, int capacity);
    ~FlowLm();

    int capacity() const { return capacity_; }
    // Fill KV rows [pos, pos + rows) from embeddings [rows, d_model] (frame-major).
    void prefill_embeddings(const float* x, int rows, int pos);
    // Fill KV rows [pos, pos + n) from text tokens.
    void prefill_tokens(const std::vector<int32_t>& tokens, int pos);
    // Start a new sequence: the next step is conditioned on the BOS latent.
    void reset_latent();
    // One sampling step at KV row `pos` (the KV holds rows [0, pos)) with the already scaled
    // noise [ldim]; writes latent [ldim] and returns the raw EOS logit.
    float step(int pos, int n_kv, const float* noise, float* latent);
    // Steps that may be queued ahead of collection (1 = synchronous). With depth > 1, submit()
    // queues a step conditioned on the previous submitted one and collect() returns results in
    // order; the caller rewinds its RNG and discards the extra frames if it stops early.
    int pipeline_depth() const;
    void submit(int pos, int n_kv, const float* noise);
    float collect(float* latent);
    // KV length bucket for a sequence that reaches `needed` rows.
    int bucket(int needed) const;

   private:
    struct StepGraph;
    struct PrefillGraph;
    void run_prefill(const float* x, const std::vector<int32_t>* tokens, int rows, int pos);

    const Model& model_;
    int capacity_ = 0;
    StateBuffer state_;
    std::vector<ggml_tensor*> k_;
    std::vector<ggml_tensor*> v_;
    ggml_tensor* prev_ = nullptr;
    std::vector<std::unique_ptr<StepGraph>> steps_;
    std::map<std::pair<int, int>, std::unique_ptr<PrefillGraph>> prefill_;
    std::vector<float> bos_;
    std::unique_ptr<CudaFlowStep> fast_;  // CUDA fused step, when available
    std::vector<float> sync_noise_;       // synchronous fallback for submit()/collect()
    int sync_pos_ = 0, sync_n_kv_ = 0;
};

// Streaming Mimi decoder state and per-batch-size decode graphs.
class MimiDecoder {
   public:
    explicit MimiDecoder(const Model& model);
    ~MimiDecoder();

    void reset();
    // Decode `frames` latents [frames, ldim] (frame-major) into frames * frame_samples PCM samples.
    void decode(const float* latents, int frames, float* pcm);
    static constexpr int kMaxBatch = 16;

   private:
    struct DecodeGraph;
    DecodeGraph& graph_for(int frames);

    const Model& model_;
    StateBuffer state_;
    std::vector<ggml_tensor*> cache_k_;
    std::vector<ggml_tensor*> cache_v_;
    ggml_tensor* up_partial_ = nullptr;
    ggml_tensor* init_prev_ = nullptr;
    std::vector<ggml_tensor*> stage_partial_;
    std::vector<ggml_tensor*> stage_prev_;
    ggml_tensor* final_prev_ = nullptr;
    std::vector<std::unique_ptr<DecodeGraph>> graphs_;
    int64_t steps_done_ = 0;  // transformer steps decoded since the last reset
    int ring_ = 0;            // KV ring slots
    int ring_head_ = 0;
    std::vector<int64_t> ring_step_;  // step held by each ring slot, -1 if empty
};

}  // namespace nemo_speech::tts::phonon
