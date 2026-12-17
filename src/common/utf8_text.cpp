// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "utf8_text.h"

namespace nemo_speech::common {

namespace {

constexpr char32_t kReplacement = 0xFFFD;

void
append_utf8(std::string& out, char32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// Lead byte `c` of a multi-byte UTF-8 sequence: the sequence length (0 when `c` cannot start
// one) and the allowed range of the first continuation byte.
size_t
utf8_lead(unsigned char c, unsigned char& lo, unsigned char& hi) {
    lo = 0x80;
    hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF)
        return 2;
    if (c >= 0xE0 && c <= 0xEF) {
        if (c == 0xE0)
            lo = 0xA0;
        if (c == 0xED)
            hi = 0x9F;
        return 3;
    }
    if (c >= 0xF0 && c <= 0xF4) {
        if (c == 0xF0)
            lo = 0x90;
        if (c == 0xF4)
            hi = 0x8F;
        return 4;
    }
    return 0;
}

}  // namespace

size_t
utf8_decode(std::string_view s, size_t i, char32_t& cp) {
    const auto b0 = static_cast<unsigned char>(s[i]);
    if (b0 < 0x80) {
        cp = b0;
        return 1;
    }
    size_t len = 0;
    unsigned char lo = 0x80, hi = 0xBF;  // allowed range of the second byte
    if (b0 >= 0xC2 && b0 <= 0xDF) {
        len = 2;
    } else if (b0 == 0xE0) {
        len = 3, lo = 0xA0;
    } else if ((b0 >= 0xE1 && b0 <= 0xEC) || b0 == 0xEE || b0 == 0xEF) {
        len = 3;
    } else if (b0 == 0xED) {
        len = 3, hi = 0x9F;
    } else if (b0 == 0xF0) {
        len = 4, lo = 0x90;
    } else if (b0 >= 0xF1 && b0 <= 0xF3) {
        len = 4;
    } else if (b0 == 0xF4) {
        len = 4, hi = 0x8F;
    } else {
        cp = kReplacement;
        return 1;
    }
    char32_t value = len == 2 ? (b0 & 0x1F) : len == 3 ? (b0 & 0x0F) : (b0 & 0x07);
    for (size_t k = 1; k < len; ++k) {
        if (i + k >= s.size()) {
            cp = kReplacement;
            return k;
        }
        const auto b = static_cast<unsigned char>(s[i + k]);
        const unsigned char l = k == 1 ? lo : 0x80, h = k == 1 ? hi : 0xBF;
        if (b < l || b > h) {
            cp = kReplacement;
            return k;
        }
        value = (value << 6) | (b & 0x3F);
    }
    cp = value;
    return len;
}

std::string
utf8_lossy(std::string_view bytes) {
    std::string out;
    out.reserve(bytes.size());
    for (size_t i = 0; i < bytes.size();) {
        char32_t cp;
        i += utf8_decode(bytes, i, cp);
        append_utf8(out, cp);
    }
    return out;
}

std::string
utf8_finish(std::string_view in) {
    std::string out;
    out.reserve(in.size());
    const auto* b = reinterpret_cast<const unsigned char*>(in.data());
    const size_t n = in.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = b[i];
        if (c < 0x80) {
            out += static_cast<char>(c);
            ++i;
            continue;
        }
        unsigned char lo, hi;  // allowed range of the first continuation byte
        const size_t len = utf8_lead(c, lo, hi);
        if (len == 0) {
            out += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        size_t k = 1;
        while (k < len && i + k < n) {
            const unsigned char d = b[i + k];
            if (k == 1 ? (d < lo || d > hi) : (d < 0x80 || d > 0xBF))
                break;
            ++k;
        }
        if (k == len) {
            out.append(in, i, len);
            i += len;
            continue;
        }
        if (i + k == n)
            break;  // incomplete at the end: not emitted yet
        out += "\xEF\xBF\xBD";
        i += k;
    }
    return out;
}

size_t
utf8_pending(std::string_view in) {
    const auto* b = reinterpret_cast<const unsigned char*>(in.data());
    const size_t n = in.size();
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
        const unsigned char c = b[n - back];
        if (c >= 0x80 && c <= 0xBF)
            continue;  // a continuation byte: its lead is further back
        unsigned char lo, hi;
        if (utf8_lead(c, lo, hi) <= back)
            return 0;  // ASCII, an invalid byte, or a sequence that is already complete or invalid
        // the bytes after the lead are continuation bytes; only the first has a narrower range
        if (back > 1 && (b[n - back + 1] < lo || b[n - back + 1] > hi))
            return 0;
        return back;
    }
    return 0;
}

std::string
Utf8Stream::push(std::string_view bytes) {
    pending_.append(bytes);
    const size_t settled = pending_.size() - utf8_pending(pending_);
    std::string text = utf8_lossy(std::string_view(pending_).substr(0, settled));
    pending_.erase(0, settled);
    return text;
}

}  // namespace nemo_speech::common
