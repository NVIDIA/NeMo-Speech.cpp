// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "salm_drafter.h"

namespace nemo_speech::speechlm {

void
DeviceDrafter::draft() {
    bool any = false;
    for (const Request& r : requests_) any = any || r.drafting;
    if (any)
        draft_impl();
    for (size_t seq = 0; seq < requests_.size(); ++seq) {
        Request& r = requests_[seq];
        if (r.drafting && r.result && !r.result->empty())
            drafted_[seq] = 1;
        r.drafting = false;
    }
}

void
DeviceDrafter::accept(llama_seq_id seq, int n_accepted) {
    if (seq < 0 || static_cast<size_t>(seq) >= requests_.size() || !drafted_[seq])
        return;
    accept_impl(seq, n_accepted);
}

}  // namespace nemo_speech::speechlm

#if defined(NEMO_SPEECH_GGML_PATCHED) && defined(GGML_USE_CUDA)

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_set>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "llama-serving.h"

namespace nemo_speech::speechlm {

namespace {

void
batch_add(llama_batch& batch, llama_token id, llama_pos pos, llama_seq_id seq, bool output) {
    batch.token[batch.n_tokens] = id;
    batch.pos[batch.n_tokens] = pos;
    batch.n_seq_id[batch.n_tokens] = 1;
    batch.seq_id[batch.n_tokens][0] = seq;
    batch.logits[batch.n_tokens] = output;
    batch.n_tokens++;
}

llama_seq_id
seq_of(const llama_batch& batch, int32_t i) {
    return (batch.seq_id && batch.n_seq_id && batch.n_seq_id[i] > 0) ? batch.seq_id[i][0] : 0;
}

// A pass the drafters ingest: token rows, or token rows mixed with supplied embedding rows.
bool
has_token_rows(const llama_batch& batch) {
    return batch.n_tokens > 0 && batch.token &&
           (batch.token[0] != LLAMA_TOKEN_NULL || batch.embd_input != nullptr);
}

// ---- MTP: the target model's NextN head ---------------------------------------------------------
//
// - Verify batches are not ingested on their own. process() stashes their target hidden rows (one
//   bulk copy); the next draft() feeds the accepted rows (positions before pos0) in front of its
//   first draft row, so the drafter's catch-up costs no extra decode and rejected rows never enter
//   its KV.
// - The draft decodes are issued back to back; each reads the previous one's argmax ids and head
//   hidden rows from device buffers (llama_set_mtp_chain) and the ids are read once at the end.
// - Row moves and the drafter's decodes are ordered on the GPU by an event recorded on the target
//   stream instead of a host wait, so the drafter's host work overlaps the target pass (the drafter
//   reads the target's hidden rows in place).
class MtpDrafter final : public DeviceDrafter {
   public:
    MtpDrafter(llama_context* ctx_tgt, llama_context* ctx_dft, int n_draft, int n_seq)
        : DeviceDrafter(n_seq), ctx_tgt_(ctx_tgt), ctx_dft_(ctx_dft), n_seq_(n_seq),
          n_max_(n_draft) {
        n_embd_ = llama_model_n_embd_out(llama_get_model(ctx_dft));
        if (n_embd_ != llama_model_n_embd_out(llama_get_model(ctx_tgt)))
            throw std::runtime_error("MTP: the draft row width differs from the target's");
        const int n_heads = std::max(1, (int)llama_model_n_layer_nextn(llama_get_model(ctx_dft)));
        if (n_heads != 1 || llama_get_ctx_other(ctx_dft) == ctx_tgt)
            throw std::runtime_error(
                "MTP: batched serving drafts with one NextN head and a draft memory of its own");
        const llama_serving_params serving = llama_get_serving_params(ctx_tgt);
        if (serving.mtp_replay > 0)
            defer_maxt_ = serving.mtp_replay;

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_host_.assign((size_t)n_seq * n_embd_, 0.0f);
        i_batch_beg_.assign(n_seq, -1);
        i_batch_end_.assign(n_seq, -1);
        st_beg_.assign(n_seq, 0);
        st_rows_.assign(n_seq, 0);
        st_pos0_.assign(n_seq, 0);
        st_tok_.assign(n_seq, {});
        verify_rows_.assign(n_seq, 0);

        dev_batch_ = llama_batch_init(llama_n_batch(ctx_dft), 0, n_seq);
        llama_set_embeddings_nextn_device(ctx_tgt, true);
    }

    ~MtpDrafter() override {
        if (hidden_backend_)
            ggml_backend_synchronize(hidden_backend_);
        if (hidden_event_)
            ggml_backend_event_free(hidden_event_);
        llama_set_embeddings_nextn_device(ctx_tgt_, false);
        llama_batch_free(dev_batch_);
    }

    bool process(const llama_batch& batch) override {
        if (!has_token_rows(batch))
            return true;
        const int32_t n_tokens = batch.n_tokens;

        // the first and last batch index of each sequence
        std::fill(i_batch_beg_.begin(), i_batch_beg_.end(), -1);
        std::fill(i_batch_end_.begin(), i_batch_end_.end(), -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq = seq_of(batch, k);
            if (seq >= 0 && seq < n_seq_) {
                i_batch_end_[seq] = k;
                if (i_batch_beg_[seq] < 0)
                    i_batch_beg_[seq] = k;
            }
        }

        verify_device_ = llama_get_embeddings_nextn_device(ctx_tgt_, &hidden_backend_);
        init_device_hidden();
        bool verify = true;
        for (llama_seq_id seq = 0; verify && seq < n_seq_; ++seq) {
            if (i_batch_beg_[seq] >= 0)
                verify = i_batch_end_[seq] - i_batch_beg_[seq] + 1 <= defer_maxt_;
        }
        if (verify) {
            flush_rows();
            copy_device_rows(verify_device_, stash_device_, 0, 0, n_tokens);
            for (llama_seq_id seq = 0; seq < n_seq_; ++seq) {
                if (i_batch_beg_[seq] < 0)
                    continue;
                st_beg_[seq] = i_batch_beg_[seq];
                st_rows_[seq] = i_batch_end_[seq] - i_batch_beg_[seq] + 1;
                st_pos0_[seq] = batch.pos[i_batch_beg_[seq]];
                st_tok_[seq].resize((size_t)st_rows_[seq]);
                for (int32_t j = 0; j < st_rows_[seq]; ++j)
                    st_tok_[seq][j] = batch.token[i_batch_beg_[seq] + j];
                verify_rows_[seq] = 0;  // accept() leaves pending alone; draft() takes the stash
            }
            return true;
        }
        for (llama_seq_id seq = 0; seq < n_seq_; ++seq) {
            if (i_batch_beg_[seq] >= 0)
                st_rows_[seq] = 0;
        }

        // catch-up decode: reads the target's hidden rows (and device embedding rows) in place
        dev_batch_.n_tokens = 0;
        llama_synchronize(ctx_dft_);  // the drafter's previous graph may still read input_device
        for (int32_t k = 1; k < n_tokens; ++k) queue_row(verify_device_, k - 1, input_device_, k);
        for (int32_t k = 0; k < n_tokens; ++k)
            batch_add(dev_batch_, batch.token[k], batch.pos[k], seq_of(batch, k), false);
        for (llama_seq_id seq = 0; seq < n_seq_; ++seq) {
            if (i_batch_beg_[seq] >= 0)
                queue_row(pending_device_, seq, input_device_, i_batch_beg_[seq]);
        }
        dev_batch_.embd_input = batch.embd_input;
        dev_batch_.embd_input_device = batch.embd_input_device;
        dev_batch_.embd_device = input_device_;
        moves_ready_for_drafter();
        const int32_t rc = llama_decode(ctx_dft_, dev_batch_);
        dev_batch_.embd_input = nullptr;
        dev_batch_.embd_input_device = nullptr;
        dev_batch_.embd_device = nullptr;
        if (rc != 0) {
            std::fprintf(
                stderr, "[salm] MTP: llama_decode(draft) failed rc=%d (pos=%d)\n", (int)rc,
                (int)batch.pos[0]);
            return false;
        }
        for (llama_seq_id seq = 0; seq < n_seq_; ++seq) {
            if (i_batch_end_[seq] < 0)
                continue;
            verify_rows_[seq] = i_batch_end_[seq] - i_batch_beg_[seq] + 1;
            queue_row(verify_device_, i_batch_end_[seq], pending_device_, seq);
        }
        flush_rows(false);  // stream-ordered before the next target decode overwrites the rows
        return true;
    }

    void accept_impl(llama_seq_id seq, int n_accepted) override {
        const int32_t n_rows = verify_rows_[seq];
        if (n_rows <= 0)
            return;
        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        queue_row(verify_device_, i_batch_beg_[seq] + i_h, pending_device_, seq);
    }

    void copy_state(llama_seq_id src, llama_seq_id dst) override {
        if (src < 0 || src >= n_seq_ || dst < 0 || dst >= n_seq_)
            throw std::logic_error("MTP: copy_state sequence out of range");
        if (pending_device_) {
            queue_row(pending_device_, src, pending_device_, dst);
            st_rows_[dst] = 0;
        } else {
            // uploaded with the others when the device rows are made
            std::copy_n(
                pending_host_.begin() + (size_t)src * n_embd_, n_embd_,
                pending_host_.begin() + (size_t)dst * n_embd_);
        }
        verify_rows_[dst] = 0;
    }

   protected:
    void draft_impl() override {
        dev_batch_.n_tokens = 0;
        llama_synchronize(ctx_dft_);     // an async prompt ingest may still read input_device
        std::vector<llama_seq_id> rows;  // draft rows (one per drafting sequence) in batch order
        for (llama_seq_id seq = 0; seq < n_seq_; ++seq) {
            const Request& dp = requests_[seq];
            if (!dp.drafting)
                continue;
            rows.push_back(seq);
            if (st_rows_[seq] > 0) {
                // deferred catch-up: the accepted verify rows (positions < pos0) go in front of
                // the draft row
                const int32_t n_acc = dp.pos0 - st_pos0_[seq];
                if (n_acc < 1 || n_acc > st_rows_[seq])
                    throw std::logic_error("MTP: deferred ingest at an unexpected draft position");
                for (int32_t k = 0; k < n_acc; ++k) {
                    batch_add(dev_batch_, st_tok_[seq][k], st_pos0_[seq] + k, seq, false);
                    if (k == 0)
                        queue_row(pending_device_, seq, input_device_, dev_batch_.n_tokens - 1);
                    else
                        queue_row(
                            stash_device_, st_beg_[seq] + k - 1, input_device_,
                            dev_batch_.n_tokens - 1);
                }
                batch_add(dev_batch_, dp.id_last, dp.pos0, seq, true);
                queue_row(
                    stash_device_, st_beg_[seq] + n_acc - 1, input_device_,
                    dev_batch_.n_tokens - 1);
                queue_row(stash_device_, st_beg_[seq] + n_acc - 1, pending_device_, seq);
                st_rows_[seq] = 0;
            } else {
                batch_add(dev_batch_, dp.id_last, dp.pos0, seq, true);
                queue_row(pending_device_, seq, input_device_, dev_batch_.n_tokens - 1);
            }
        }
        if (rows.empty())
            return;
        dev_batch_.embd_device = input_device_;
        moves_ready_for_drafter();
        const int64_t nr = (int64_t)rows.size();
        int done = 0;
        for (int it = 0; it < n_max_; ++it) {
            llama_set_mtp_chain(
                ctx_dft_, chain_tok_, it == 0 ? -1 : (it - 1) * nr, it * nr,
                it == 0 ? nullptr : chain_hb_[(it - 1) % 2], chain_hb_[it % 2]);
            if (it > 0) {
                dev_batch_.n_tokens = 0;
                dev_batch_.embd_device = nullptr;
                for (llama_seq_id seq : rows)
                    batch_add(dev_batch_, 0, requests_[seq].pos0 + it, seq, true);
            }
            const int ret = llama_decode(ctx_dft_, dev_batch_);
            if (ret != 0) {
                std::fprintf(stderr, "[salm] MTP: chained llama_decode[%d] returned %d\n", it, ret);
                break;
            }
            done = it + 1;
        }
        llama_set_mtp_chain(ctx_dft_, nullptr, -1, -1, nullptr, nullptr);
        dev_batch_.embd_device = nullptr;
        if (done > 0) {
            std::vector<int32_t> ids((size_t)done * nr);
            llama_synchronize(ctx_dft_);
            ggml_backend_tensor_get(chain_tok_, ids.data(), 0, ids.size() * sizeof(int32_t));
            for (int64_t r = 0; r < nr; ++r) {
                auto& result = *requests_[rows[r]].result;
                for (int it = 0; it < done; ++it) result.push_back(ids[(size_t)it * nr + r]);
            }
        }
    }

   private:
    void init_device_hidden() {
        if (hidden_buffer_)
            return;
        hidden_ctx_.reset(ggml_init({6 * ggml_tensor_overhead(), nullptr, true}));
        ggml_context* c = hidden_ctx_.get();
        pending_device_ = ggml_new_tensor_2d(c, GGML_TYPE_F32, n_embd_, n_seq_);
        input_device_ = ggml_new_tensor_2d(c, GGML_TYPE_F32, n_embd_, llama_n_batch(ctx_dft_));
        stash_device_ = ggml_new_tensor_2d(c, GGML_TYPE_F32, n_embd_, llama_n_batch(ctx_tgt_));
        chain_tok_ = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t)n_seq_ * std::max(1, n_max_));
        for (auto& t : chain_hb_) t = ggml_new_tensor_2d(c, GGML_TYPE_F32, n_embd_, n_seq_);
        hidden_buffer_.reset(ggml_backend_alloc_ctx_tensors(c, hidden_backend_));
        if (!hidden_buffer_)
            throw std::runtime_error("MTP: failed to allocate the device draft rows");
        ggml_backend_tensor_set(
            pending_device_, pending_host_.data(), 0, pending_host_.size() * sizeof(float));
    }

    // after the queued moves are issued: the drafter's next graph waits for them on the GPU
    void moves_ready_for_drafter() {
        flush_rows(false);
        if (!hidden_event_)
            hidden_event_ = ggml_backend_event_new(ggml_backend_get_device(hidden_backend_));
        ggml_backend_event_record(hidden_event_, hidden_backend_);
        llama_set_input_wait_event(ctx_dft_, hidden_event_);
    }

    // Single-row moves on the hidden backend: queued (src row -> dst row) pairs run as one
    // get_rows/set_rows graph per flush instead of one synchronous copy each. They are grouped by
    // (src, dst) pair: a flush gathers every group's rows, then scatters them, two kernels per
    // pair. A move that reads or rewrites a row an earlier queued move writes starts a new phase,
    // so a flush equals the moves done one by one in queue order.
    struct RowMove {
        ggml_tensor* src;
        ggml_tensor* dst;
        int phase;
        std::vector<int32_t> s, d;
    };

    uint64_t row_key(const ggml_tensor* t, int64_t row) {
        size_t id = std::find(mv_tensors_.begin(), mv_tensors_.end(), t) - mv_tensors_.begin();
        if (id == mv_tensors_.size())
            mv_tensors_.push_back(t);
        return ((uint64_t)id << 40) | (uint64_t)row;
    }

    void queue_row(ggml_tensor* src, int64_t from, ggml_tensor* dst, int64_t to) {
        const uint64_t written = row_key(dst, to);
        if (mv_written_.count(row_key(src, from)) || mv_written_.count(written)) {
            ++mv_phase_;
            mv_written_.clear();
        }
        mv_written_.insert(written);
        RowMove* m = nullptr;
        for (auto it = moves_.rbegin(); it != moves_.rend() && it->phase == mv_phase_; ++it) {
            if (it->src == src && it->dst == dst) {
                m = &*it;
                break;
            }
        }
        if (m == nullptr) {
            moves_.push_back({src, dst, mv_phase_, {}, {}});
            m = &moves_.back();
        }
        m->s.push_back((int32_t)from);
        m->d.push_back((int32_t)to);
    }

    // Runs the queued moves on the hidden backend's stream without a host wait (stream-ordered
    // after the target's outputs); sync = true also waits for completion.
    void flush_rows(bool sync = true) {
        if (moves_.empty())
            return;
        int64_t total = 0;
        for (auto& m : moves_) total += (int64_t)m.s.size();
        if (total > mv_cap_) {
            if (mv_buf_)
                ggml_backend_synchronize(hidden_backend_);
            mv_cap_ = std::max<int64_t>(total, 4096) * 2;
            mv_ctx_.reset(ggml_init({2 * ggml_tensor_overhead(), nullptr, true}));
            mv_idx_ = ggml_new_tensor_1d(mv_ctx_.get(), GGML_TYPE_I32, 2 * mv_cap_);
            mv_rows_ = ggml_new_tensor_2d(mv_ctx_.get(), GGML_TYPE_F32, n_embd_, mv_cap_);
            mv_buf_.reset(ggml_backend_alloc_ctx_tensors(mv_ctx_.get(), hidden_backend_));
            if (!mv_buf_)
                throw std::runtime_error("MTP: failed to allocate the row mover");
        }
        // indices: all sources first, then all destinations (one async upload, stream-ordered)
        mv_host_.resize(2 * total);
        int64_t o = 0;
        for (auto& m : moves_) {
            std::copy(m.s.begin(), m.s.end(), mv_host_.begin() + o);
            o += (int64_t)m.s.size();
        }
        for (auto& m : moves_) {
            std::copy(m.d.begin(), m.d.end(), mv_host_.begin() + o);
            o += (int64_t)m.d.size();
        }
        ggml_backend_tensor_set_async(
            hidden_backend_, mv_idx_, mv_host_.data(), 0, 2 * total * sizeof(int32_t));
        const size_t n_nodes = moves_.size() * 6 + 16;
        ggml_init_params ip = {
            ggml_tensor_overhead() * n_nodes + ggml_graph_overhead_custom(n_nodes, false), nullptr,
            true};
        ggml_context* ctx = ggml_init(ip);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, n_nodes, false);
        // per phase: every gather, then every scatter (the graph runs in node order on one stream)
        std::vector<ggml_tensor*> gathered(moves_.size());
        int64_t off = 0;
        for (size_t a = 0, b = 0; a < moves_.size(); a = b) {
            int64_t og = off;
            for (b = a; b < moves_.size() && moves_[b].phase == moves_[a].phase; ++b) {
                const int64_t k = (int64_t)moves_[b].s.size();
                ggml_tensor* si = ggml_view_1d(ctx, mv_idx_, k, og * sizeof(int32_t));
                ggml_tensor* g = ggml_get_rows(ctx, moves_[b].src, si);
                // the gathered rows live in the persistent scratch (no allocator, no reallocation)
                ggml_tensor* gv =
                    ggml_view_2d(ctx, mv_rows_, n_embd_, k, mv_rows_->nb[1], og * mv_rows_->nb[1]);
                g->data = gv->data;
                g->buffer = mv_rows_->buffer;
                g->view_src = nullptr;
                ggml_build_forward_expand(gf, g);
                gathered[b] = g;
                og += k;
            }
            for (size_t i = a; i < b; ++i) {
                const int64_t k = (int64_t)moves_[i].d.size();
                ggml_tensor* di = ggml_view_1d(ctx, mv_idx_, k, (total + off) * sizeof(int32_t));
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, moves_[i].dst, gathered[i], di));
                off += k;
            }
        }
        if (ggml_backend_graph_compute_async(hidden_backend_, gf) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("MTP: the row mover failed");
        if (sync)
            ggml_backend_synchronize(hidden_backend_);
        ggml_free(ctx);
        moves_.clear();
        mv_phase_ = 0;
        mv_written_.clear();
    }

    void copy_device_rows(
        const ggml_tensor* src, ggml_tensor* dst, int64_t from, int64_t to, int64_t rows) const {
        if (rows == 0)
            return;
        auto source = llama_tensor_row_view(src, from, rows);
        auto target = llama_tensor_row_view(dst, to, rows);
        ggml_backend_tensor_copy_async(hidden_backend_, hidden_backend_, &source, &target);
    }

    llama_context* ctx_tgt_;
    llama_context* ctx_dft_;
    int n_seq_;
    int n_max_;
    int n_embd_ = 0;
    int defer_maxt_ = 8;  // tokens per verify step (llama_serving_params.mtp_replay)
    llama_batch dev_batch_{};

    // Per-sequence carryover (h_p, x_{p+1}): the last hidden row of one pass pairs with the first
    // token of the next. On the host until the device rows exist.
    std::vector<float> pending_host_;
    std::vector<int32_t> i_batch_beg_, i_batch_end_;
    std::vector<int32_t> verify_rows_;  // rows of the last ingested pass, 0 after a stashed one

    ggml_backend_t hidden_backend_ = nullptr;
    ggml_context_ptr hidden_ctx_;
    ggml_backend_buffer_ptr hidden_buffer_;
    ggml_tensor* pending_device_ = nullptr;
    ggml_tensor* input_device_ = nullptr;
    ggml_tensor* verify_device_ = nullptr;
    ggml_tensor* stash_device_ = nullptr;
    ggml_tensor* chain_tok_ = nullptr;
    ggml_tensor* chain_hb_[2] = {nullptr, nullptr};  // ping-pong head hidden rows of chained drafts
    ggml_backend_event_t hidden_event_ = nullptr;

    // the stashed verify pass of each sequence: first row, rows, first position, tokens
    std::vector<int32_t> st_beg_, st_rows_;
    std::vector<llama_pos> st_pos0_;
    std::vector<std::vector<llama_token>> st_tok_;

    std::vector<RowMove> moves_;
    int mv_phase_ = 0;
    std::vector<const ggml_tensor*> mv_tensors_;  // small ids for the written-row keys
    std::unordered_set<uint64_t> mv_written_;     // rows written in the current phase
    // persistent mover buffers: indices [2, cap] I32 and gathered rows [n_embd, cap] F32
    ggml_context_ptr mv_ctx_;
    ggml_backend_buffer_ptr mv_buf_;
    ggml_tensor* mv_idx_ = nullptr;
    ggml_tensor* mv_rows_ = nullptr;
    int64_t mv_cap_ = 0;
    std::vector<int32_t> mv_host_;
};

// ---- DFlash2: a block drafter that reads target layers ------------------------------------------
//
// The target writes its features to a device tensor that the drafter's injection pass reads in
// place, GPU events order the two contexts, and the selector walk runs on the device, so a step
// reads back n_draft ids per sequence after one wait.
class Dflash2Drafter final : public DeviceDrafter {
   public:
    Dflash2Drafter(llama_context* ctx_tgt, llama_context* ctx_dft, int n_draft, int n_seq)
        : DeviceDrafter(n_seq), ctx_tgt_(ctx_tgt), ctx_dft_(ctx_dft), n_seq_(n_seq),
          n_max_(n_draft) {
        const llama_model* model_dft = llama_get_model(ctx_dft);
        const int32_t* layers = llama_model_target_layer_ids(model_dft);
        const uint32_t n_layers = llama_model_target_layer_ids_n(model_dft);
        if (n_layers == 0)
            throw std::runtime_error("DFlash2: the draft model names no target layers");
        if (!llama_get_serving_params(ctx_dft).batched)
            throw std::runtime_error("DFlash2: the draft context needs batched serving");

        int block_size = 16;
        bool causal_attn = false;
        char buf[32] = {};
        if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0)
            block_size = std::atoi(buf);
        if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0)
            causal_attn = std::strcmp(buf, "true") == 0;
        mask_token_ = llama_vocab_mask(llama_model_get_vocab(model_dft));
        // the input is [id_last, <mask> * (block_size - 1)]: at most block_size - 1 draft tokens
        if (n_max_ > block_size - 1) {
            std::fprintf(
                stderr, "[salm] DFlash2: draft size %d exceeds the trained block, using %d\n",
                n_max_, block_size - 1);
            n_max_ = block_size - 1;
        }

        dev_batch_ = llama_batch_init(llama_n_batch(ctx_dft), 0, n_seq);
        dev_batch_inject_ = llama_batch_init(llama_n_ubatch(ctx_dft), 0, n_seq);
        std::free(dev_batch_inject_.token);
        dev_batch_inject_.token = nullptr;
        dev_batch_inject_.embd = &dummy_embd_;
        llama_set_layer_features_device(ctx_tgt, layers, (int32_t)n_layers);
        features_ = llama_get_layer_features_device(ctx_tgt, &features_backend_);
        if (!features_ || !features_backend_)
            throw std::runtime_error("DFlash2: the target has no device features");
        ev_target_ = ggml_backend_event_new(ggml_backend_get_device(features_backend_));
        ev_inject_ = ggml_backend_event_new(ggml_backend_get_device(features_backend_));
        if (!ev_target_ || !ev_inject_)
            throw std::runtime_error("DFlash2: failed to create the ordering events");
        llama_set_causal_attn(ctx_dft, causal_attn);
    }

    ~Dflash2Drafter() override {
        llama_synchronize(ctx_dft_);
        llama_synchronize(ctx_tgt_);
        llama_set_input_wait_event(ctx_tgt_, nullptr);
        llama_set_input_wait_event(ctx_dft_, nullptr);
        llama_set_layer_features_device(ctx_tgt_, nullptr, 0);
        if (ev_target_)
            ggml_backend_event_free(ev_target_);
        if (ev_inject_)
            ggml_backend_event_free(ev_inject_);
        dev_batch_inject_.embd = nullptr;
        llama_batch_free(dev_batch_);
        llama_batch_free(dev_batch_inject_);
    }

    // Every row of the target pass, in its order (feature row = batch index), at the target's
    // positions; rejected verify rows are removed by the caller (llama_memory_seq_rm), so they
    // never reach a draft.
    bool process(const llama_batch& batch) override {
        if (!has_token_rows(batch))
            return true;
        const int32_t n_tokens = batch.n_tokens;
        if (n_tokens > (int32_t)llama_n_ubatch(ctx_dft_) || n_tokens > features_->ne[1])
            throw std::logic_error("DFlash2: the target pass exceeds the draft micro-batch");
        dev_batch_inject_.n_tokens = n_tokens;
        for (int32_t i = 0; i < n_tokens; ++i) {
            dev_batch_inject_.pos[i] = batch.pos[i];
            dev_batch_inject_.n_seq_id[i] = 1;
            dev_batch_inject_.seq_id[i][0] = seq_of(batch, i);
            dev_batch_inject_.logits[i] = false;
        }
        dev_batch_inject_.embd_device = features_;
        llama_record_event(ctx_tgt_, ev_target_);
        llama_set_input_wait_event(ctx_dft_, ev_target_);
        const int32_t rc = llama_decode(ctx_dft_, dev_batch_inject_);
        dev_batch_inject_.embd_device = nullptr;
        // the target's next pass rewrites the features: it waits for this injection on the GPU
        llama_record_event(ctx_dft_, ev_inject_);
        llama_set_input_wait_event(ctx_tgt_, ev_inject_);
        if (rc != 0) {
            std::fprintf(
                stderr, "[salm] DFlash2: llama_decode(draft) failed rc=%d (n_tokens=%d)\n", (int)rc,
                (int)n_tokens);
            return false;
        }
        return true;
    }

    void accept_impl(llama_seq_id, int) override {}
    // the drafter's state is its memory, which the caller copies
    void copy_state(llama_seq_id, llama_seq_id) override {}

   protected:
    // one decode of every drafting sequence's block [id_last, mask x n_draft]; the ids come back
    // after one wait
    void draft_impl() override {
        dev_batch_.n_tokens = 0;
        std::vector<llama_seq_id> rows;
        for (llama_seq_id seq = 0; seq < n_seq_; ++seq) {
            const Request& dp = requests_[seq];
            if (!dp.drafting)
                continue;
            for (int32_t i = 0; i <= n_max_; ++i)
                batch_add(dev_batch_, i == 0 ? dp.id_last : mask_token_, dp.pos0 + i, seq, false);
            rows.push_back(seq);
        }
        if (rows.empty() || n_max_ <= 0)
            return;
        if (dev_batch_.n_tokens > (int32_t)llama_n_ubatch(ctx_dft_))
            throw std::logic_error("DFlash2: the draft blocks must fit one micro-batch");
        const int ret = llama_decode(ctx_dft_, dev_batch_);
        if (ret != 0) {
            std::fprintf(stderr, "[salm] DFlash2: llama_decode returned %d\n", ret);
            return;
        }
        int32_t nd = 0, nb = 0;
        const float* ids = llama_get_draft_ids(ctx_dft_, &nd, &nb);
        if (!ids || nd != n_max_ || nb != (int32_t)rows.size())
            throw std::logic_error("DFlash2: unexpected draft ids");
        for (size_t r = 0; r < rows.size(); ++r) {
            auto& result = *requests_[rows[r]].result;
            for (int32_t j = 0; j < nd; ++j) result.push_back((llama_token)ids[r * nd + j]);
        }
    }

   private:
    llama_context* ctx_tgt_;
    llama_context* ctx_dft_;
    int n_seq_;
    int n_max_;
    llama_token mask_token_ = 0;
    llama_batch dev_batch_{};
    llama_batch dev_batch_inject_{};
    ggml_tensor* features_ = nullptr;
    ggml_backend_t features_backend_ = nullptr;
    ggml_backend_event_t ev_target_ = nullptr;  // after a target pass: its features are written
    ggml_backend_event_t ev_inject_ = nullptr;  // after an injection: the target may overwrite them
    float dummy_embd_ = 0.0f;  // an injection batch's host embd pointer (never read)
};

}  // namespace

std::unique_ptr<DeviceDrafter>
DeviceDrafter::create(llama_context* ctx_tgt, llama_context* ctx_dft, int n_draft, int n_seq) {
    if (!ctx_tgt || !ctx_dft)
        throw std::logic_error("DeviceDrafter: missing context");
    if (!llama_get_serving_params(ctx_tgt).batched)
        throw std::logic_error("DeviceDrafter: the target context needs batched serving");
    switch (llama_model_dflash_variant(llama_get_model(ctx_dft))) {
        case LLAMA_DFLASH_VARIANT_NONE:
            return std::make_unique<MtpDrafter>(ctx_tgt, ctx_dft, n_draft, n_seq);
        case LLAMA_DFLASH_VARIANT_DFLASH2:
            return std::make_unique<Dflash2Drafter>(ctx_tgt, ctx_dft, n_draft, n_seq);
        default:
            throw std::runtime_error("the draft model is not a DFlash2 drafter");
    }
}

}  // namespace nemo_speech::speechlm

#endif  // NEMO_SPEECH_GGML_PATCHED && GGML_USE_CUDA
