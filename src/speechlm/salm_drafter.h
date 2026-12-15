// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Drafters of the batched serving path: they keep the draft inputs on the device and order the
// target and draft contexts with GPU events, so that a draft step needs no host round trip.
//
// The upstream path drafts with llama.cpp's common speculative driver instead.
#pragma once

#include <memory>
#include <vector>

#include "llama.h"

namespace nemo_speech::speechlm {

class DeviceDrafter {
   public:
    // One sequence of the next draft() call. `result` receives the drafted tokens.
    struct Request {
        bool drafting = false;
        llama_pos pos0 = 0;  // position of id_last
        llama_token id_last = LLAMA_TOKEN_NULL;
        std::vector<llama_token>* result = nullptr;
    };

    // MTP with the target model's NextN head (ctx_dft: an MTP context of the target model with its
    // own memory), or a DFlash2 draft model (ctx_dft: its context). Both contexts use batched
    // serving. Throws std::runtime_error for a drafter this path does not run.
    static std::unique_ptr<DeviceDrafter> create(
        llama_context* ctx_tgt, llama_context* ctx_dft, int n_draft, int n_seq);

    virtual ~DeviceDrafter() = default;

    // The drafter ingests the rows of the target pass that just ran (same batch, the drafter's
    // positions). False if its decode failed.
    virtual bool process(const llama_batch& batch) = 0;

    Request& request(llama_seq_id seq) { return requests_[static_cast<size_t>(seq)]; }
    // Drafts for every sequence whose request has drafting set, then clears the flags.
    void draft();
    // The target kept n_accepted of the sequence's last draft.
    void accept(llama_seq_id seq, int n_accepted);
    // The drafter state of sequence dst becomes that of src (their memory is copied by the caller).
    virtual void copy_state(llama_seq_id src, llama_seq_id dst) = 0;

   protected:
    explicit DeviceDrafter(int n_seq)
        : requests_(static_cast<size_t>(n_seq)), drafted_(static_cast<size_t>(n_seq), 0) {}
    virtual void draft_impl() = 0;
    virtual void accept_impl(llama_seq_id seq, int n_accepted) = 0;
    std::vector<Request> requests_;

   private:
    std::vector<char> drafted_;  // the sequence has had a draft
};

}  // namespace nemo_speech::speechlm
