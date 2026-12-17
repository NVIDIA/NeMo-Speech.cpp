// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Streaming JSON output in a fixed field order, with exact string escaping and float formatting:
// what the HTTP API and the C ABI's JSON accessors write, which clients match.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nemo_speech::json {

class Writer {
   public:
    Writer& begin_object() { return open('{'); }
    Writer& end_object() { return close('}'); }
    Writer& begin_array() { return open('['); }
    Writer& end_array() { return close(']'); }

    Writer& key(std::string_view name) {
        separate();
        escape(name);
        out_ += ':';
        after_key_ = true;
        return *this;
    }
    Writer& string(std::string_view value) {
        separate();
        escape(value);
        return *this;
    }
    // The shortest digits that read back as `value`: decimal notation with a fractional part
    // in [1e-5, 1e16), an exponent outside ("1e16", "1.5e-7"); null when not finite.
    Writer& number(double value);
    Writer& integer(int64_t value) {
        separate();
        out_ += std::to_string(value);
        return *this;
    }
    Writer& boolean(bool value) {
        separate();
        out_ += value ? "true" : "false";
        return *this;
    }
    Writer& null() {
        separate();
        out_ += "null";
        return *this;
    }
    std::string take() { return std::move(out_); }

   private:
    Writer& open(char c) {
        separate();
        out_ += c;
        first_.push_back(true);
        return *this;
    }
    Writer& close(char c) {
        out_ += c;
        first_.pop_back();
        return *this;
    }
    void separate() {
        if (after_key_) {
            after_key_ = false;
            return;
        }
        if (!first_.empty()) {
            if (!first_.back())
                out_ += ',';
            first_.back() = false;
        }
    }
    // Invalid UTF-8 becomes U+FFFD so the output stays valid JSON.
    void escape(std::string_view value);

    std::string out_;
    std::vector<bool> first_;
    bool after_key_ = false;
};

}  // namespace nemo_speech::json
