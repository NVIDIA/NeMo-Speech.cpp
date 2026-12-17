// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "json_writer.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace nemo_speech::json {

namespace {

// Moves `digits` x 10^exponent (first digit before the point) one unit in the last digit up or
// down, keeping the digit count.
void
step_last_digit(std::string& digits, int& exponent, bool up) {
    size_t i = digits.size();
    while (i-- > 0) {
        if (up ? digits[i] != '9' : digits[i] != '0') {
            digits[i] = static_cast<char>(digits[i] + (up ? 1 : -1));
            break;
        }
        digits[i] = up ? '0' : '9';
    }
    if (up && digits[0] == '0') {  // 9.99 -> 1.00 x 10
        digits[0] = '1';
        ++exponent;
    } else if (!up && digits[0] == '0') {  // 1.00 -> 9.99 / 10
        digits.assign(digits.size(), '9');
        --exponent;
    }
}

// The fewest significant digits that read back as `magnitude` (finite, positive), the closest of
// them if several do, and the decimal exponent of the first: the digits std::to_chars chooses.
// Floating-point std::to_chars needs libstdc++ from GCC 11; the Linux release image builds with
// GCC 9. snprintf and strtod round correctly on every supported C library.
void
shortest_digits(double magnitude, std::string& digits, int& exponent) {
    char text[40];
    for (int precision = 0; precision < 17; ++precision) {
        std::snprintf(text, sizeof(text), "%.*e", precision, magnitude);
        const char* e = std::strchr(text, 'e');
        digits.assign(1, text[0]);
        if (precision > 0)
            digits.append(text + 2, static_cast<size_t>(e - text - 2));
        exponent = std::atoi(e + 1);
        const double nearest = std::strtod(text, nullptr);
        if (nearest == magnitude)
            break;
        // The values that read back as `magnitude` extend further to one side at powers of two,
        // so the next digit string on the far side can read back when the nearest does not.
        std::string candidate = digits;
        int candidate_exponent = exponent;
        step_last_digit(candidate, candidate_exponent, nearest < magnitude);
        std::string candidate_text(1, candidate[0]);
        if (precision > 0)
            candidate_text += text[1] + candidate.substr(1);  // text[1]: the locale's radix
        candidate_text += "e" + std::to_string(candidate_exponent);
        if (std::strtod(candidate_text.c_str(), nullptr) == magnitude) {
            digits = candidate;
            exponent = candidate_exponent;
            break;
        }
    }
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
}

// Shortest round-trip digits, decimal notation with a fractional part in [1e-5, 1e16), exponent
// outside ("1e16", "1.5e-7").
std::string
format_double(double value) {
    if (!std::isfinite(value))
        return "null";
    if (value == 0.0)
        return std::signbit(value) ? "-0.0" : "0.0";
    const double magnitude = std::fabs(value);
    std::string digits;
    int exponent = 0;
    shortest_digits(magnitude, digits, exponent);
    std::string text = value < 0 ? "-" : "";
    if (magnitude >= 1e16 || magnitude < 1e-5) {
        text += digits[0];
        if (digits.size() > 1)
            text += "." + digits.substr(1);
        return text + "e" + std::to_string(exponent);
    }
    if (exponent < 0)
        return text + "0." + std::string(static_cast<size_t>(-exponent - 1), '0') + digits;
    const size_t integer_digits = static_cast<size_t>(exponent) + 1;
    if (digits.size() <= integer_digits)
        return text + digits + std::string(integer_digits - digits.size(), '0') + ".0";
    return text + digits.substr(0, integer_digits) + "." + digits.substr(integer_digits);
}

// The byte length of the valid UTF-8 sequence at s[i], or 0.
size_t
utf8_length(std::string_view s, size_t i) {
    const auto b = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
    const unsigned char lead = b(i);
    size_t length = lead >= 0xC2 && lead <= 0xDF   ? 2
                    : lead >= 0xE0 && lead <= 0xEF ? 3
                    : lead >= 0xF0 && lead <= 0xF4 ? 4
                                                   : 0;
    if (length == 0 || i + length > s.size())
        return 0;
    uint32_t cp = lead & (length == 2 ? 0x1F : length == 3 ? 0x0F : 0x07);
    for (size_t k = 1; k < length; ++k) {
        if ((b(i + k) & 0xC0) != 0x80)
            return 0;
        cp = (cp << 6) | (b(i + k) & 0x3F);
    }
    if ((length == 3 && (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))) ||
        (length == 4 && (cp < 0x10000 || cp > 0x10FFFF)))
        return 0;
    return length;
}

}  // namespace

Writer&
Writer::number(double value) {
    separate();
    out_ += format_double(value);
    return *this;
}

void
Writer::escape(std::string_view value) {
    static const char* hex = "0123456789abcdef";
    out_ += '"';
    for (size_t i = 0; i < value.size();) {
        const auto c = static_cast<unsigned char>(value[i]);
        if (c < 0x80) {
            switch (c) {
                case '"':
                    out_ += "\\\"";
                    break;
                case '\\':
                    out_ += "\\\\";
                    break;
                case '\b':
                    out_ += "\\b";
                    break;
                case '\f':
                    out_ += "\\f";
                    break;
                case '\n':
                    out_ += "\\n";
                    break;
                case '\r':
                    out_ += "\\r";
                    break;
                case '\t':
                    out_ += "\\t";
                    break;
                default:
                    if (c < 0x20) {
                        out_ += "\\u00";
                        out_ += hex[c >> 4];
                        out_ += hex[c & 15];
                    } else {
                        out_ += static_cast<char>(c);
                    }
            }
            ++i;
            continue;
        }
        const size_t length = utf8_length(value, i);
        if (length == 0) {
            out_ += "\xEF\xBF\xBD";
            ++i;
        } else {
            out_.append(value.substr(i, length));
            i += length;
        }
    }
    out_ += '"';
}

}  // namespace nemo_speech::json
