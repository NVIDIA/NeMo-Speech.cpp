// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "json.h"

namespace nemo_speech::http {

// One model request can emit several function calls. Keep its ordered results
// until the decoder acknowledges the whole request or leaves its wait state.
class PendingToolCalls {
   public:
    void expect(std::string id) { calls_.push_back({std::move(id), std::nullopt}); }

    void reply(const std::string& id, const json::Value& output) {
        const auto found = std::find_if(
            calls_.begin(), calls_.end(), [&](const Call& call) { return call.id == id; });
        if (found == calls_.end())
            throw std::invalid_argument("unknown or expired tool call_id");
        if (found->output)
            throw std::invalid_argument("duplicate tool call_id");
        found->output = output;
    }

    std::string response() const {
        if (calls_.empty())
            return {};
        if (std::any_of(calls_.begin(), calls_.end(), [](const Call& c) { return !c.output; }))
            return {};
        std::string outputs = "<TOOL_RESPONSE>[";
        bool first = true;
        for (const auto& call : calls_) {
            if (!first)
                outputs += ',';
            first = false;
            // OpenAI clients typically return JSON-encoded strings. Leave
            // non-JSON strings intact as a single tool result.
            if (call.output->is_string()) {
                const auto& text = call.output->string();
                if (calls_.size() == 1 && text.rfind("<TOOL_RESPONSE>", 0) == 0)
                    return text;
                try {
                    // Validate without re-encoding integer IDs through a double.
                    (void)json::Value::parse(text);
                    outputs += text;
                    continue;
                }
                catch (const std::runtime_error&) {
                }
            }
            outputs += call.output->dump();
        }
        return outputs + "]</TOOL_RESPONSE>";
    }

    void complete_step(bool accepted, bool awaiting, bool busy) {
        if (accepted || (!busy && !awaiting))
            calls_.clear();
    }

   private:
    struct Call {
        std::string id;
        std::optional<json::Value> output;
    };
    std::vector<Call> calls_;
};

// Never advance the resampler beyond the session's sample budget. Processing
// the valid prefix gives the same accepted duration for any packet split.
inline size_t
accepted_audio_samples(uint64_t consumed, size_t incoming, uint64_t limit) {
    return static_cast<size_t>(std::min<uint64_t>(incoming, limit - std::min(limit, consumed)));
}

}  // namespace nemo_speech::http
