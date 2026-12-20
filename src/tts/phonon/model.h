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

// The flow head's sampler (ptts FlowType). Lsd: one solver step conditioned on two times (folded
// into fn.cond.b), latent = noise + head. Drifting: one time-free evaluation, latent = head.
// Pointwise: one time-free evaluation, latent = noise + head.
enum class FlowType { Lsd = 0, Drifting = 1, Pointwise = 2 };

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
    FlowType flow_type = FlowType::Lsd;
    // Whether the latent is the noise plus the head's output (Lsd, Pointwise) or the output alone.
    bool latent_adds_noise() const { return flow_type != FlowType::Drifting; }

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
    // Mimi transformer width (mm.tf.in.w projects mimi_dim to it when they differ) and the SEANet
    // decoder's input width (mm.tf.out.w projects to it); both default to mimi_dim.
    int tf_dim = 512;
    int dec_dim = 512;
    int tf_head_dim() const { return tf_dim / tf_heads; }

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
    ggml_tensor* spk_proj = nullptr;  // [mimi_dim, d]; null without a voice prompt
    // Without a voice prompt: one summed-conditioner vector per voice [d, n_voices] (the bias of
    // input_linear for that voice; input_b holds the default voice's). Null otherwise.
    ggml_tensor* voice_cond = nullptr;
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
    ggml_tensor* mm_up_w = nullptr;    // [C, 2*stride]
    ggml_tensor* mm_tf_in = nullptr;   // [mimi_dim -> tf_dim] or null
    ggml_tensor* mm_tf_out = nullptr;  // [tf_dim -> dec_dim] or null
    std::vector<TfLayer> mm_tf;
    ConvW dec_init;
    std::vector<SeanetStage> dec_stages;
    ConvW dec_final;
    // voices: raw speaker latents [mimi_dim, frames] (empty without a voice prompt)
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
    // Voice-table checkpoints: each voice's table value ("<voice id>.<ext>"); empty otherwise.
    const std::vector<std::string>& voice_ids() const { return voice_ids_; }
    const std::string& name() const { return name_; }
    const std::vector<std::string>& languages() const { return languages_; }
    int find_voice(const std::string& name) const;  // -1 if unknown
    // False for checkpoints conditioned on a voice table instead of a voice prompt: every voice
    // then has 0 prompt frames and its own input bias (Weights::voice_cond).
    bool voice_prompt() const { return w_.voice_cond == nullptr; }

    ggml_backend_t flow_backend() const { return flow_backend_; }
    ggml_backend_t codec_backend() const { return codec_backend_; }
    bool is_gpu() const { return is_gpu_; }
    ggml_type kv_type() const { return is_gpu_ ? GGML_TYPE_F16 : GGML_TYPE_F32; }

    // Projects voice `index` into flow-LM space: [frames * d_model] row-major (frame-major).
    std::vector<float> voice_embedding(int index) const;
    int voice_frames(int index) const;
    // Voice `index`'s input bias [d_model] (Weights::voice_cond row); empty with a voice prompt.
    const std::vector<float>& voice_condition(int index) const;

   private:
    Model() = default;

    Hparams hp_;
    Weights w_;
    UnigramTokenizer tok_;
    std::vector<std::string> voice_names_;
    std::vector<std::string> voice_ids_;  // voice-table values (phonon.voice_ids), else empty
    std::vector<std::vector<float>> voice_conds_;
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
// recomputed with fresh inputs. A graph may instead use an allocator shared with other graphs
// (`owns_alloc` false); it must then be re-allocated before each compute that follows another
// graph's.
struct Graph {
    ggml_context* ctx = nullptr;
    ggml_cgraph* gf = nullptr;
    ggml_gallocr_t alloc = nullptr;
    bool owns_alloc = true;
    Graph() = default;
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    ~Graph();
    void init(size_t max_nodes);
    bool allocate(ggml_backend_t backend);
    bool allocate_shared(ggml_gallocr_t shared);
    size_t buffer_bytes() const;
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
    // Condition the following steps on voice `voice`'s input bias (voice-table checkpoints; a
    // no-op with a voice prompt, whose voice is in the KV prefix).
    void set_voice(int voice);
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
    // Per-layer KV caches [head_dim, capacity, heads] (a FlowBatch slot starts from them).
    const std::vector<ggml_tensor*>& k_cache() const { return k_; }
    const std::vector<ggml_tensor*>& v_cache() const { return v_; }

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
    ggml_tensor* cond_ = nullptr;  // [d, 1] the voice's input bias (voice-table checkpoints)
    int cond_voice_ = -1;
    std::vector<std::unique_ptr<StepGraph>> steps_;
    std::map<std::pair<int, int>, std::unique_ptr<PrefillGraph>> prefill_;
    std::vector<float> bos_;
    std::unique_ptr<CudaFlowStep> fast_;  // CUDA fused step, when available
    std::vector<float> sync_noise_;       // synchronous fallback for submit()/collect()
    int sync_pos_ = 0, sync_n_kv_ = 0;
};

// The flow-LM state of many concurrent streams on the GPU (in-flight batching): one KV slot and
// previous latent per stream, stepped together by the fused CUDA step. A stream starts from the
// voice and text prefix of a single-stream FlowLm (the staging sequence), copied into its slot.
class FlowBatch {
   public:
    // nullptr unless the fused CUDA flow step is available.
    static std::unique_ptr<FlowBatch> create(const Model& model, int capacity, int n_slots);
    ~FlowBatch();

    int n_slots() const { return n_slots_; }
    int capacity() const { return capacity_; }
    int pipeline_depth() const;
    int pending() const;
    // Batched fused text prefill into slots (see CudaFlowStep::prefill).
    // Per-layer KV caches [head_dim, capacity, heads, n_slots] (evaluation/debug access).
    const std::vector<ggml_tensor*>& k_cache() const { return k_; }
    const std::vector<ggml_tensor*>& v_cache() const { return v_; }
    // Previous latent of each slot [ldim, n_slots] (evaluation/debug access).
    ggml_tensor* prev_latent() const { return prev_; }
    bool can_prefill() const;
    uint64_t prefill(
        int n_seq, const int* slot, const int* pos0, const int* n_tok,
        const int32_t* const* tokens);
    bool prefill_skip_mode() const;
    bool prefill_done(uint64_t ticket);
    void prefill_wait(uint64_t ticket);

    // Start `slot` (no queued step may use it) on a sequence of voice `voice` whose KV rows
    // [0, rows) are those of `staging` (rows may be 0: no voice prompt); its next step is
    // conditioned on BOS.
    void start(int slot, const FlowLm& staging, int rows, int voice);
    // As above, from per-layer caches [head_dim, >= rows, heads] (a cached voice prefix).
    void start(
        int slot, const std::vector<ggml_tensor*>& k, const std::vector<ggml_tensor*>& v, int rows,
        int voice);
    // Wait until the last start() no longer reads the staging caches.
    void wait_staging();
    // Queue one step for n streams (distinct slots): stream b samples row pos[b] of slot slot[b]
    // with noise [b * ldim ...]. collect() returns the oldest step's latents [n * ldim] and EOS
    // logits [n] in the same order, and n.
    void submit(int n, const int* slot, const int* pos, const float* noise);
    int collect(float* latents, float* eos);
    // True once a device failure left the flow step unusable (every later call throws); a
    // rejected call (bad arguments) does not set it.
    bool unusable() const;
    // Testing hook: makes the flow step unusable as a failed device wait does (only while no other
    // thread uses it).
    void simulate_failure();
    size_t state_bytes() const;

   private:
    explicit FlowBatch(const Model& model);

    const Model& model_;
    int capacity_ = 0;
    int n_slots_ = 0;
    StateBuffer state_;
    std::vector<ggml_tensor*> k_;  // [head_dim, capacity, heads, n_slots]
    std::vector<ggml_tensor*> v_;
    ggml_tensor* prev_ = nullptr;  // [ldim, n_slots]
    ggml_tensor* cond_ = nullptr;  // [d, n_slots] per-slot input bias (voice-table checkpoints)
    std::unique_ptr<CudaFlowStep> step_;
};

// Streaming Mimi decoder state and decode graphs. With one slot it decodes a single stream, up to
// kMaxBatch consecutive frames per call. With n_slots > 1 it holds the streaming state of that many
// independent streams and decodes `frames` (<= kMaxStreamFrames) frames of several streams in one
// call (in-flight batching); each stream's state is gathered from and scattered back to its slot.
class MimiDecoder {
   public:
    explicit MimiDecoder(const Model& model, int n_slots = 1);
    ~MimiDecoder();

    int n_slots() const { return n_slots_; }
    void reset();  // every slot
    void reset(int slot);
    // Single stream (slot 0): decode `frames` latents [frames, ldim] (frame-major) into
    // frames * frame_samples PCM samples.
    void decode(const float* latents, int frames, float* pcm);
    // n streams: latents [n][frames][ldim] for slots[0..n), pcm [n][frames * frame_samples].
    void decode(int n, const int* slots, const float* latents, int frames, float* pcm);
    size_t state_bytes() const;
    size_t compute_bytes() const;
    // The decoder that runs: "ggml" (whole decoder as ggml graphs; always with one slot),
    // "ggml-tf" (ggml transformer, CUDA SEANet) or "cuda" (all raw CUDA).
    const char* decoder_path() const;
    static constexpr int kMaxBatch = 16;
    static constexpr int kMaxStreamFrames = 4;

   private:
    struct DecodeGraph;
    DecodeGraph& graph_for(int frames);
    DecodeGraph& batch_graph_for(int streams, int frames);
    void allocate_batch_graph(DecodeGraph& dg);
    void fold_layer_scales();
    int batch_bucket(int n) const;
    void warm_up();

    const Model& model_;
    int n_slots_ = 1;
    StateBuffer state_;
    std::vector<ggml_tensor*> cache_k_;  // [hd, ring, H] or, batched, [hd, ring, H, n_slots + 1]
    std::vector<ggml_tensor*> cache_v_;
    // Conv/convtr state: one stream's tensors, or, batched, [elements, n_slots + 1] arenas (the
    // extra slot absorbs padding streams).
    ggml_tensor* up_partial_ = nullptr;
    ggml_tensor* init_prev_ = nullptr;
    std::vector<ggml_tensor*> stage_partial_;
    std::vector<ggml_tensor*> stage_prev_;
    ggml_tensor* final_prev_ = nullptr;
    std::vector<std::unique_ptr<DecodeGraph>> graphs_;
    std::map<std::pair<int, int>, std::unique_ptr<DecodeGraph>> batch_graphs_;
    // CUDA SEANet decoder after the ggml transformer (batched GPU decoders; PHONON_MIMI_FAST=0
    // off).
    std::unique_ptr<class MimiSeanetCuda> seanet_;
    bool kv_f16_ = false;  // batched GPU decoder: KV arena stored as F16
    // Batched ggml transformer on a patched CUDA ggml: attention is ggml_fused_attn_window over
    // per-layer F16 rings [hd, win_ring_, H, 2 * (n_slots + 1)] (K, V planes per slot), read in
    // place; no mask, row tables or gather (PHONON_MIMI_WINDOW_ATTN=0 off).
    bool window_attn_ = false;
    int win_ring_ = 0;
    std::vector<ggml_tensor*> win_kv_;
    // Batched ggml decoder on a patched CUDA ggml without the CUDA SEANet: the SEANet decoder as
    // ggml_conv1d_stream / ggml_conv_transpose1d_stream nodes, reading each stream's conv history
    // (F16 arenas init_prev_, stage_prev_, final_prev_) and carry in place, with the conv weights
    // packed as F16 [K * Cin, Cout] in seanet_w_ (PHONON_MIMI_SEANET_FUSED=0 off). fused_up_: the
    // transformer's front-end upsample as a depthwise ggml_conv_transpose1d_stream.
    bool fused_seanet_ = false;
    bool fused_up_ = false;
    StateBuffer seanet_w_;
    ggml_tensor* sw_init_ = nullptr;
    std::vector<ggml_tensor*> sw_up_, sw_r1_, sw_r2_;
    ggml_tensor* sw_final_ = nullptr;
    void pack_seanet_weights();
    // Batched ggml transformer: the output and FF2 weights with the layer scales folded in (one
    // per layer; empty when the weights are not F32), so each residual add follows its GEMM
    // directly (ggml-cuda then runs the pair as one GEMM accumulating into the residual).
    StateBuffer folded_;
    std::vector<ggml_tensor*> tf_out_ls_;
    std::vector<ggml_tensor*> tf_ff2_ls_;
    ggml_gallocr_t shared_alloc_ = nullptr;  // batched graphs share one compute buffer
    size_t shared_bytes_ = 0;
    int ring_ = 0;  // KV ring slots
    // Per slot: transformer steps decoded since the last reset, ring head, and the step held by
    // each ring slot (-1 if empty).
    std::vector<int64_t> steps_done_;
    std::vector<int> ring_head_;
    std::vector<std::vector<int64_t>> ring_step_;
};

}  // namespace nemo_speech::tts::phonon
