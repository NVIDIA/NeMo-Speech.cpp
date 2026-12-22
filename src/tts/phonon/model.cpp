// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "phonon/model.h"

#include <ggml-cpu.h>
#include <gguf.h>

#include "phonon/runtime.h"
#if defined(GGML_USE_CUDA) && defined(NEMO_SPEECH_GGML_PATCHED)
#include <ggml-cuda.h>
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace nemo_speech::tts::phonon {

namespace {

constexpr const char* kArch = "phonon";

std::string
key(const char* k) {
    return std::string(kArch) + "." + k;
}

int64_t
find_key(const gguf_context* g, const std::string& k, bool required) {
    const int64_t id = gguf_find_key(g, k.c_str());
    if (id < 0 && required)
        throw std::runtime_error("phonon GGUF: missing key " + k);
    return id;
}

// The gguf_get_val_* / gguf_get_arr_* accessors assert on a type mismatch; check the stored type
// first so a malformed file is a load error, not an abort.
int64_t
find_typed(const gguf_context* g, const std::string& k, gguf_type type) {
    const int64_t id = find_key(g, k, true);
    if (gguf_get_kv_type(g, id) != type)
        throw std::runtime_error("phonon GGUF: key " + k + " must be " + gguf_type_name(type));
    return id;
}

int64_t
find_array(const gguf_context* g, const std::string& k, gguf_type elem) {
    const int64_t id = find_typed(g, k, GGUF_TYPE_ARRAY);
    if (gguf_get_arr_type(g, id) != elem) {
        throw std::runtime_error(
            "phonon GGUF: key " + k + " must be an array of " + gguf_type_name(elem));
    }
    return id;
}

uint32_t
get_u32(const gguf_context* g, const char* k) {
    return gguf_get_val_u32(g, find_typed(g, key(k), GGUF_TYPE_UINT32));
}

float
get_f32(const gguf_context* g, const char* k) {
    return gguf_get_val_f32(g, find_typed(g, key(k), GGUF_TYPE_FLOAT32));
}

uint32_t
get_u32_or(const gguf_context* g, const char* k, uint32_t fallback) {
    return find_key(g, key(k), false) < 0 ? fallback : get_u32(g, k);
}

std::vector<std::string>
get_str_array(const gguf_context* g, const char* k) {
    const int64_t id = find_array(g, key(k), GGUF_TYPE_STRING);
    std::vector<std::string> out;
    const size_t n = gguf_get_arr_n(g, id);
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) out.emplace_back(gguf_get_arr_str(g, id, i));
    return out;
}

std::string
lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

ggml_tensor*
require(ggml_context* ctx, const std::string& name) {
    ggml_tensor* t = ggml_get_tensor(ctx, name.c_str());
    if (!t)
        throw std::runtime_error("phonon GGUF: missing tensor " + name);
    return t;
}

TfLayer
load_layer(ggml_context* ctx, const std::string& p, bool layer_scale) {
    TfLayer l;
    l.ln1_w = require(ctx, p + "ln1.w");
    l.ln1_b = require(ctx, p + "ln1.b");
    l.qkv = require(ctx, p + "qkv.w");
    l.out = require(ctx, p + "out.w");
    l.ln2_w = require(ctx, p + "ln2.w");
    l.ln2_b = require(ctx, p + "ln2.b");
    l.ff1 = require(ctx, p + "ff1.w");
    l.ff2 = require(ctx, p + "ff2.w");
    if (layer_scale) {
        l.ls1 = require(ctx, p + "ls1");
        l.ls2 = require(ctx, p + "ls2");
    }
    return l;
}

ConvW
load_conv(ggml_context* ctx, const std::string& p) {
    ConvW c;
    c.w = require(ctx, p + ".w");
    c.b = require(ctx, p + ".b");
    c.cin = (int)c.w->ne[0];
    c.cout = (int)c.w->ne[1];
    c.k = (int)c.w->ne[2];
    return c;
}

int
default_threads(int requested, int fallback) {
    if (requested > 0)
        return requested;
    const unsigned hc = std::max(1u, std::thread::hardware_concurrency());
    return std::max(1, std::min<int>(fallback, (int)hc));
}

}  // namespace

bool
is_phonon_gguf(const std::string& path) {
    gguf_init_params params = {/*.no_alloc =*/true, /*.ctx =*/nullptr};
    gguf_context* g = gguf_init_from_file(path.c_str(), params);
    if (!g)
        return false;
    const int64_t arch = gguf_find_key(g, "general.architecture");
    const bool ok = arch >= 0 && gguf_get_kv_type(g, arch) == GGUF_TYPE_STRING &&
                    std::string(gguf_get_val_str(g, arch)) == kArch;
    gguf_free(g);
    return ok;
}

int
Hparams::frame_samples() const {
    return (int)std::lround(sample_rate / frame_rate);
}

std::unique_ptr<Model>
Model::load(const std::string& path, const ModelOptions& opts) {
    std::unique_ptr<Model> m(new Model());
    gguf_init_params params = {/*.no_alloc =*/true, /*.ctx =*/&m->ctx_};
    m->gguf_ = gguf_init_from_file(path.c_str(), params);
    if (!m->gguf_ || !m->ctx_)
        throw std::runtime_error("failed to read Phonon GGUF: " + path);
    const gguf_context* g = m->gguf_;
    {
        const int64_t arch = gguf_find_key(g, "general.architecture");
        if (arch < 0 || gguf_get_kv_type(g, arch) != GGUF_TYPE_STRING ||
            std::string(gguf_get_val_str(g, arch)) != kArch) {
            throw std::runtime_error(path + " is not a Phonon GGUF (general.architecture)");
        }
        const int64_t name = gguf_find_key(g, "general.name");
        m->name_ = name >= 0 && gguf_get_kv_type(g, name) == GGUF_TYPE_STRING
                       ? gguf_get_val_str(g, name)
                       : "phonon";
    }

    Hparams& h = m->hp_;
    h.d_model = (int)get_u32(g, "flow_lm.d_model");
    h.n_heads = (int)get_u32(g, "flow_lm.num_heads");
    h.n_layers = (int)get_u32(g, "flow_lm.num_layers");
    h.d_ff = (int)get_u32(g, "flow_lm.dim_feedforward");
    h.max_period = get_f32(g, "flow_lm.max_period");
    h.ldim = (int)get_u32(g, "flow_lm.ldim");
    h.flow_dim = (int)get_u32(g, "flow_lm.flow_dim");
    h.flow_depth = (int)get_u32(g, "flow_lm.flow_depth");
    h.text_vocab = (int)get_u32(g, "flow_lm.text_vocab");
    h.sample_rate = (int)get_u32(g, "mimi.sample_rate");
    h.frame_rate = get_f32(g, "mimi.frame_rate");
    h.mimi_dim = (int)get_u32(g, "mimi.dimension");
    h.n_filters = (int)get_u32(g, "mimi.n_filters");
    {
        const int64_t id = find_array(g, key("mimi.ratios"), GGUF_TYPE_INT32);
        const size_t n = gguf_get_arr_n(g, id);
        const auto* data = (const int32_t*)gguf_get_arr_data(g, id);
        h.ratios.assign(data, data + n);
    }
    h.kernel_size = (int)get_u32(g, "mimi.kernel_size");
    h.last_kernel_size = (int)get_u32(g, "mimi.last_kernel_size");
    h.residual_kernel_size = (int)get_u32(g, "mimi.residual_kernel_size");
    h.compress = (int)get_u32(g, "mimi.compress");
    h.tf_heads = (int)get_u32(g, "mimi.tf_num_heads");
    h.tf_layers = (int)get_u32(g, "mimi.tf_num_layers");
    h.tf_context = (int)get_u32(g, "mimi.tf_context");
    h.tf_max_period = get_f32(g, "mimi.tf_max_period");
    h.tf_ff = (int)get_u32(g, "mimi.tf_dim_feedforward");
    h.upsample_stride = (int)get_u32(g, "mimi.upsample_stride");
    // Keys newer conversions write only when they differ from the defaults.
    h.tf_dim = (int)get_u32_or(g, "mimi.tf_d_model", (uint32_t)h.mimi_dim);
    h.dec_dim = (int)get_u32_or(g, "mimi.decoder_dimension", (uint32_t)h.mimi_dim);
    if (find_key(g, key("flow_lm.flow_type"), false) >= 0) {
        const std::string ft =
            gguf_get_val_str(g, find_typed(g, key("flow_lm.flow_type"), GGUF_TYPE_STRING));
        if (ft == "lsd")
            h.flow_type = FlowType::Lsd;
        else if (ft == "drifting")
            h.flow_type = FlowType::Drifting;
        else if (ft == "pointwise")
            h.flow_type = FlowType::Pointwise;
        else
            throw std::runtime_error("phonon GGUF: unknown flow_lm.flow_type " + ft);
    }
    h.eos_threshold = get_f32(g, "eos_threshold");
    h.default_temperature = get_f32(g, "default_temperature");
    // Reject geometry the runtime would divide by or size buffers from inconsistently.
    if (h.d_model <= 0 || h.n_heads <= 0 || h.d_model % h.n_heads != 0)
        throw std::runtime_error("phonon GGUF: flow_lm.num_heads must divide flow_lm.d_model");
    if (h.mimi_dim <= 0 || h.dec_dim <= 0 || h.tf_heads <= 0 || h.tf_dim <= 0 ||
        h.tf_dim % h.tf_heads != 0)
        throw std::runtime_error("phonon GGUF: mimi.tf_num_heads must divide mimi.tf_d_model");
    if (h.ratios.empty() || h.sample_rate <= 0 || h.upsample_stride <= 0 ||
        !(h.frame_rate > 0.0f) || !(h.sample_rate / h.frame_rate < 1e7f))
        throw std::runtime_error("phonon GGUF: invalid Mimi frame geometry");
    {
        int64_t hop = h.upsample_stride;
        for (int r : h.ratios) {
            if (r <= 0 || hop > (1 << 20))
                throw std::runtime_error("phonon GGUF: invalid mimi.ratios");
            hop *= r;
        }
        // The decoder emits upsample_stride * prod(ratios) samples per latent frame; the runtime
        // sizes its PCM buffers from frame_samples().
        if (hop != h.frame_samples()) {
            throw std::runtime_error(
                "phonon GGUF: mimi.sample_rate / mimi.frame_rate (" +
                std::to_string(h.frame_samples()) +
                ") does not match the decoder's samples per frame (" + std::to_string(hop) + ")");
        }
    }
    m->languages_ = get_str_array(g, "languages");
    m->voice_names_ = get_str_array(g, "voice_names");
    bool voice_prompt = true;
    if (find_key(g, key("voice_prompt"), false) >= 0)
        voice_prompt = gguf_get_val_bool(g, find_typed(g, key("voice_prompt"), GGUF_TYPE_BOOL));
    if (find_key(g, key("voice_ids"), false) >= 0) {
        m->voice_ids_ = get_str_array(g, "voice_ids");
        if (m->voice_ids_.size() != m->voice_names_.size())
            throw std::runtime_error("phonon GGUF: voice_ids and voice_names differ in length");
    }

    // Tokenizer.
    {
        std::vector<std::string> pieces = get_str_array(g, "tokenizer.pieces");
        const int64_t sid = find_array(g, key("tokenizer.scores"), GGUF_TYPE_FLOAT32);
        const auto* sdata = (const float*)gguf_get_arr_data(g, sid);
        std::vector<float> scores(sdata, sdata + gguf_get_arr_n(g, sid));
        const int32_t unk = (int32_t)get_u32(g, "tokenizer.unk_id");
        const bool fallback =
            gguf_get_val_bool(g, find_typed(g, key("tokenizer.byte_fallback"), GGUF_TYPE_BOOL));
        m->tok_ = UnigramTokenizer(std::move(pieces), std::move(scores), unk, fallback);
    }

    // Backends.
    ggml_backend_load_all();
    if (opts.use_gpu) {
        ggml_backend_dev_t dev = nullptr;
        int seen = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            // Integrated GPUs (Jetson) report IGPU and are counted like discrete ones.
            const auto type = ggml_backend_dev_type(d);
            if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU)
                continue;
            if (seen++ == opts.gpu_device) {
                dev = d;
                break;
            }
        }
        if (dev) {
            m->flow_backend_ = ggml_backend_dev_init(dev, nullptr);
            m->codec_backend_ = ggml_backend_dev_init(dev, nullptr);
            m->is_gpu_ = m->flow_backend_ && m->codec_backend_;
#if defined(GGML_USE_CUDA) && defined(NEMO_SPEECH_GGML_PATCHED)
            if (m->is_gpu_ && ggml_backend_is_cuda(m->flow_backend_)) {
                // The flow LM's small per-frame kernels are the critical path; the Mimi decoder's
                // larger batched work fills in around them.
                ggml_backend_cuda_set_stream_priority(m->flow_backend_, -100);
                ggml_backend_cuda_set_stream_priority(m->codec_backend_, 0);
            }
#endif
        }
    }
    if (!m->is_gpu_) {
        if (m->flow_backend_)
            ggml_backend_free(m->flow_backend_);
        if (m->codec_backend_)
            ggml_backend_free(m->codec_backend_);
        m->flow_backend_ = ggml_backend_cpu_init();
        m->codec_backend_ = ggml_backend_cpu_init();
        if (!m->flow_backend_ || !m->codec_backend_)
            throw std::runtime_error("failed to init CPU backend");
        // The flow LM is a chain of small GEMVs and saturates early; the Mimi decoder takes the
        // rest of the machine (half the logical CPUs, about one thread per physical core).
        const int hc = (int)std::max(2u, std::thread::hardware_concurrency());
        ggml_backend_cpu_set_n_threads(
            m->flow_backend_, default_threads(opts.flow_threads, std::clamp(hc / 4, 1, 6)));
        ggml_backend_cpu_set_n_threads(
            m->codec_backend_, default_threads(opts.codec_threads, std::clamp(hc / 2, 1, 12)));
    }
    if (opts.verbose) {
        fprintf(stderr, "Phonon backend: %s\n", ggml_backend_name(m->flow_backend_));
    }

    m->buffer_ = ggml_backend_alloc_ctx_tensors(m->ctx_, m->flow_backend_);
    if (!m->buffer_)
        throw std::runtime_error("failed to allocate Phonon weights");
    ggml_backend_buffer_set_usage(m->buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f)
            throw std::runtime_error("failed to open " + path);
        std::vector<char> buf;
        const int64_t n = gguf_get_n_tensors(g);
        for (int64_t i = 0; i < n; ++i) {
            const char* name = gguf_get_tensor_name(g, i);
            ggml_tensor* t = ggml_get_tensor(m->ctx_, name);
            const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i);
            const size_t nbytes = ggml_nbytes(t);
            buf.resize(nbytes);
            if (fseek(f, (long)off, SEEK_SET) != 0 || fread(buf.data(), 1, nbytes, f) != nbytes) {
                fclose(f);
                throw std::runtime_error(std::string("failed to read tensor ") + name);
            }
            ggml_backend_tensor_set(t, buf.data(), 0, nbytes);
        }
        fclose(f);
    }

    ggml_context* c = m->ctx_;
    Weights& w = m->w_;
    w.text_embd = require(c, "lm.text_embd");
    w.input_w = require(c, "lm.input.w");
    w.input_b = require(c, "lm.input.b");
    w.bos = require(c, "lm.bos");
    w.out_norm_w = require(c, "lm.out_norm.w");
    w.out_norm_b = require(c, "lm.out_norm.b");
    w.eos_w = require(c, "lm.eos.w");
    w.eos_b = require(c, "lm.eos.b");
    if (voice_prompt) {
        w.spk_proj = require(c, "lm.spk_proj.w");
    } else {
        w.voice_cond = require(c, "lm.voice_cond");
        if (w.voice_cond->type != GGML_TYPE_F32 || w.voice_cond->ne[0] != h.d_model ||
            w.voice_cond->ne[1] != (int64_t)m->voice_names_.size())
            throw std::runtime_error("phonon GGUF: lm.voice_cond must be F32 [d_model, voices]");
        std::vector<float> all(ggml_nelements(w.voice_cond));
        ggml_backend_tensor_get(w.voice_cond, all.data(), 0, ggml_nbytes(w.voice_cond));
        for (size_t i = 0; i < m->voice_names_.size(); ++i)
            m->voice_conds_.emplace_back(
                all.begin() + (ptrdiff_t)(i * h.d_model),
                all.begin() + (ptrdiff_t)((i + 1) * h.d_model));
    }
    for (int i = 0; i < h.n_layers; ++i) {
        w.lm.push_back(load_layer(c, "lm.blk." + std::to_string(i) + ".", false));
    }
    w.fn_in_w = require(c, "fn.in.w");
    w.fn_in_b = require(c, "fn.in.b");
    w.fn_cond_w = require(c, "fn.cond.w");
    w.fn_cond_b = require(c, "fn.cond.b");
    w.fn_ada_w = require(c, "fn.ada.w");
    w.fn_ada_b = require(c, "fn.ada.b");
    for (int i = 0; i < h.flow_depth; ++i) {
        const std::string p = "fn.res." + std::to_string(i) + ".";
        ResBlockW r;
        r.ln_w = require(c, p + "ln.w");
        r.ln_b = require(c, p + "ln.b");
        r.mlp0_w = require(c, p + "mlp0.w");
        r.mlp0_b = require(c, p + "mlp0.b");
        r.mlp2_w = require(c, p + "mlp2.w");
        r.mlp2_b = require(c, p + "mlp2.b");
        w.fn_res.push_back(r);
    }
    w.fn_final_w = require(c, "fn.final.w");
    w.fn_final_b = require(c, "fn.final.b");
    w.mm_qproj_w = require(c, "mm.qproj.w");
    w.mm_qproj_b = require(c, "mm.qproj.b");
    w.mm_up_w = require(c, "mm.up.w");
    w.mm_tf_in = ggml_get_tensor(c, "mm.tf.in.w");
    w.mm_tf_out = ggml_get_tensor(c, "mm.tf.out.w");
    if ((w.mm_tf_in != nullptr) != (h.tf_dim != h.mimi_dim) ||
        (w.mm_tf_in && (w.mm_tf_in->ne[0] != h.mimi_dim || w.mm_tf_in->ne[1] != h.tf_dim)))
        throw std::runtime_error("phonon GGUF: mm.tf.in.w does not match mimi.tf_d_model");
    if ((w.mm_tf_out != nullptr) != (h.dec_dim != h.tf_dim) ||
        (w.mm_tf_out && (w.mm_tf_out->ne[0] != h.tf_dim || w.mm_tf_out->ne[1] != h.dec_dim)))
        throw std::runtime_error("phonon GGUF: mm.tf.out.w does not match mimi.decoder_dimension");
    for (int i = 0; i < h.tf_layers; ++i) {
        w.mm_tf.push_back(load_layer(c, "mm.tf." + std::to_string(i) + ".", true));
    }
    w.dec_init = load_conv(c, "mm.dec.init");
    for (size_t s = 0; s < h.ratios.size(); ++s) {
        const std::string p = "mm.dec." + std::to_string(s);
        SeanetStage st;
        st.up.w = require(c, p + ".up.w");
        st.up.b = require(c, p + ".up.b");
        st.up.stride = h.ratios[s];
        st.up.cin = (int)st.up.w->ne[0];
        st.up.cout = (int)(st.up.w->ne[1] / (2 * h.ratios[s]));
        st.r1 = load_conv(c, p + ".r1");
        st.r2 = load_conv(c, p + ".r2");
        w.dec_stages.push_back(st);
    }
    w.dec_final = load_conv(c, "mm.dec.final");
    if (w.dec_init.cin != h.dec_dim)
        throw std::runtime_error("phonon GGUF: the SEANet input is not mimi.decoder_dimension");
    for (size_t i = 0; voice_prompt && i < m->voice_names_.size(); ++i) {
        w.voices.push_back(require(c, "voice." + std::to_string(i)));
    }
    if (h.upsample_stride * 2 != (int)w.mm_up_w->ne[1]) {
        throw std::runtime_error("phonon GGUF: Mimi upsample kernel is not 2*stride");
    }
    return m;
}

Model::~Model() {
    if (buffer_)
        ggml_backend_buffer_free(buffer_);
    if (ctx_)
        ggml_free(ctx_);
    if (gguf_)
        gguf_free(gguf_);
    if (codec_backend_)
        ggml_backend_free(codec_backend_);
    if (flow_backend_)
        ggml_backend_free(flow_backend_);
}

int
Model::find_voice(const std::string& name) const {
    const std::string want = lower(name);
    for (size_t i = 0; i < voice_names_.size(); ++i) {
        if (lower(voice_names_[i]) == want)
            return (int)i;
    }
    // A voice-table checkpoint's voices also answer to their table value
    // ("4rdlkbxRv4m3UQTW.ba7a5a45@300") and its voice id ("4rdlkbxRv4m3UQTW").
    for (size_t i = 0; i < voice_ids_.size(); ++i) {
        const std::string id = lower(voice_ids_[i]);
        if (id == want || id.substr(0, id.find('.')) == want)
            return (int)i;
    }
    // Bare names ("Easton") match "<locale>_Easton".
    int found = -1;
    for (size_t i = 0; i < voice_names_.size(); ++i) {
        const std::string v = lower(voice_names_[i]);
        if (v.size() > want.size() && v.compare(v.size() - want.size(), want.size(), want) == 0 &&
            v[v.size() - want.size() - 1] == '_') {
            if (found >= 0)
                return -1;  // ambiguous
            found = (int)i;
        }
    }
    return found;
}

int
Model::voice_frames(int index) const {
    if (!voice_prompt()) {
        (void)voice_names_.at(index);
        return 0;
    }
    return (int)w_.voices.at(index)->ne[1];
}

const std::vector<float>&
Model::voice_condition(int index) const {
    static const std::vector<float> none;
    return voice_prompt() ? none : voice_conds_.at(index);
}

std::vector<float>
Model::voice_embedding(int index) const {
    if (!voice_prompt()) {
        (void)voice_names_.at(index);
        return {};
    }
    ggml_tensor* raw = w_.voices.at(index);
    Graph g;
    g.init(16);
    ggml_tensor* x = raw;
    if (raw->type != GGML_TYPE_F32)
        x = ggml_cast(g.ctx, raw, GGML_TYPE_F32);
    ggml_tensor* y = ggml_mul_mat(g.ctx, w_.spk_proj, x);  // [d, frames]
    ggml_set_output(y);
    ggml_build_forward_expand(g.gf, y);
    if (!g.allocate(flow_backend_))
        throw std::runtime_error("phonon: voice graph alloc failed");
    if (ggml_backend_graph_compute(flow_backend_, g.gf) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("phonon: voice projection failed");
    std::vector<float> out(ggml_nelements(y));
    ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
    return out;
}

Graph::~Graph() {
    if (alloc && owns_alloc)
        ggml_gallocr_free(alloc);
    if (ctx)
        ggml_free(ctx);
}

void
Graph::init(size_t max_nodes) {
    const size_t size =
        ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    ggml_init_params p = {size, nullptr, /*.no_alloc =*/true};
    ctx = ggml_init(p);
    gf = ggml_new_graph_custom(ctx, max_nodes, false);
}

bool
Graph::allocate(ggml_backend_t backend) {
    alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    return ggml_gallocr_alloc_graph(alloc, gf);
}

bool
Graph::allocate_shared(ggml_gallocr_t shared) {
    alloc = shared;
    owns_alloc = false;
    return ggml_gallocr_alloc_graph(alloc, gf);
}

size_t
Graph::buffer_bytes() const {
    return alloc && owns_alloc ? ggml_gallocr_get_buffer_size(alloc, 0) : 0;
}

StateBuffer::~StateBuffer() {
    if (buffer)
        ggml_backend_buffer_free(buffer);
    if (ctx)
        ggml_free(ctx);
}

void
StateBuffer::init(size_t n_tensors) {
    ggml_init_params p = {ggml_tensor_overhead() * n_tensors, nullptr, /*.no_alloc =*/true};
    ctx = ggml_init(p);
}

void
StateBuffer::allocate(ggml_backend_t backend) {
    buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer)
        throw std::runtime_error("phonon: state allocation failed");
    clear();
}

void
StateBuffer::clear() {
    ggml_backend_buffer_clear(buffer, 0);
}

}  // namespace nemo_speech::tts::phonon
