// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Audio decoding (include/nemo_speech/audio.h).
#include "nemo_speech/audio.h"

#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>

#include <utility>

#include "common.h"

namespace nemo_speech_py {

namespace {

using Samples = nb::ndarray<nb::numpy, const float, nb::ndim<1>>;

// Runs a decode call without the GIL; returns its samples, an array that views them and owns
// the decoded handle, with their sample rate.
template <class F>
std::pair<Samples, int>
decode(F&& decode_call) {
    nemo_speech_audio* handle = nullptr;
    run([&] { return decode_call(&handle); }, nemo_speech_asr_last_error);
    nb::capsule owner(handle, [](void* p) noexcept {
        nemo_speech_audio_destroy(static_cast<nemo_speech_audio*>(p));
    });
    return {
        Samples(nemo_speech_audio_samples(handle), {nemo_speech_audio_sample_count(handle)}, owner),
        nemo_speech_audio_sample_rate(handle)};
}

nemo_speech_audio_decode_options
options(double max_duration_seconds) {
    nemo_speech_audio_decode_options o{};
    o.size = sizeof(o);
    o.max_duration_seconds = max_duration_seconds;
    return o;
}

nemo_speech_audio_raw_encoding
raw_encoding(const std::string& name) {
    if (name == "pcm16" || name == "linear16" || name == "s16le")
        return NEMO_SPEECH_AUDIO_RAW_PCM16;
    if (name == "mulaw" || name == "ulaw")
        return NEMO_SPEECH_AUDIO_RAW_MULAW;
    if (name == "alaw")
        return NEMO_SPEECH_AUDIO_RAW_ALAW;
    raise_status(kInvalidArgument, "unknown raw encoding '" + name + "' (pcm16, mulaw, alaw)");
}

}  // namespace

void
bind_audio(nb::module_& m) {
    m.def(
        "decode_file",
        [](const std::string& path, double max_duration_seconds) {
            const auto o = options(max_duration_seconds);
            return decode([&](nemo_speech_audio** out) {
                return nemo_speech_audio_decode_file(path.c_str(), &o, out);
            });
        },
        nb::arg("path"), nb::arg("max_duration_seconds") = 0.0,
        "Decode a WAV, FLAC or MP3 file (detected by content) to (16 kHz mono float32, rate).");

    m.def(
        "decode_bytes",
        [](nb::bytes data, double max_duration_seconds) {
            const auto o = options(max_duration_seconds);
            return decode([&](nemo_speech_audio** out) {
                return nemo_speech_audio_decode_memory(data.c_str(), data.size(), &o, out);
            });
        },
        nb::arg("data"), nb::arg("max_duration_seconds") = 0.0,
        "Decode an in-memory WAV, FLAC or MP3 file to (16 kHz mono float32, rate).");

    m.def(
        "decode_raw",
        [](nb::bytes data, const std::string& encoding, int sample_rate, int channels,
           double max_duration_seconds) {
            const auto e = raw_encoding(encoding);
            const auto o = options(max_duration_seconds);
            return decode([&](nemo_speech_audio** out) {
                return nemo_speech_audio_decode_raw(
                    data.c_str(), data.size(), e, sample_rate, channels, &o, out);
            });
        },
        nb::arg("data"), nb::arg("encoding"), nb::arg("sample_rate"), nb::arg("channels") = 1,
        nb::arg("max_duration_seconds") = 0.0,
        "Decode headerless interleaved samples ('pcm16', 'mulaw' or 'alaw').");
}

}  // namespace nemo_speech_py
