// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// The ASR C ABI as a binary built against an earlier header calls it. Such a binary declares
// nemo_speech_asr_recognition_options with the fields through max_speaker_count and calls
// nemo_speech_asr_recognition_options_default(), which returns the struct by value into storage
// the caller sized for that layout: the library must fill exactly that much. (On Windows the DLL
// keeps its name whatever the struct's size, so such a binary loads the current library.)
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

#include "nemo_speech/asr.h"

namespace {

// The struct as asr.h declared it through SOVERSION 2.
struct ReleasedOptions {
    size_t size;
    const char* request_id;
    const char* language_code;
    bool interim_results;
    bool enable_word_time_offsets;
    bool enable_automatic_punctuation;
    bool verbatim_transcripts;
    bool profanity_filter;
    int32_t stop_history_eou_ms;
    const nemo_speech_asr_speech_context* speech_contexts;
    size_t speech_context_count;
    int32_t max_alternatives;
    bool enable_speaker_diarization;
    int32_t max_speaker_count;
};
static_assert(
    offsetof(ReleasedOptions, max_speaker_count) ==
        offsetof(nemo_speech_asr_recognition_options, max_speaker_count),
    "the released fields keep their offsets");

constexpr unsigned char kGuard = 0xA5;

// The released struct with guard bytes after it. The user-provided destructor makes the type
// non-trivial, so a function returning it by value constructs the result in the caller's storage
// (no temporary): the guard bytes show whether the callee wrote past the released size.
struct Guarded {
    ReleasedOptions options;
    unsigned char guard[64];
    ~Guarded() {}
};

void
require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

}  // namespace

// As the earlier header declared it (asr.h no longer does).
extern "C" ReleasedOptions nemo_speech_asr_recognition_options_default(void);

int
main() {
    const ReleasedOptions plain = nemo_speech_asr_recognition_options_default();
    require(plain.size == sizeof(ReleasedOptions), "the old function reports the released size");
    require(
        plain.max_alternatives == 1 && plain.interim_results && !plain.enable_speaker_diarization,
        "the old function returns the defaults");

    // Call it as the old binary's code does at the ABI level: it passes the address of the
    // result's storage (sret), which here is followed by guard bytes. Both return types go
    // through that hidden pointer on the supported ABIs (System V x86-64, Windows x64, AArch64).
    using GuardedFn = Guarded (*)();
    const auto call = reinterpret_cast<GuardedFn>(
        reinterpret_cast<void (*)()>(&nemo_speech_asr_recognition_options_default));
    alignas(Guarded) unsigned char storage[sizeof(Guarded)];
    std::memset(storage, kGuard, sizeof(storage));
    Guarded* result = new (storage) Guarded(call());
    require(result->options.size == sizeof(ReleasedOptions), "released size through the sret");
    for (unsigned char b : result->guard)
        require(b == kGuard, "nothing is written past the released struct");
    result->~Guarded();

    nemo_speech_asr_recognition_options current;
    require(
        nemo_speech_asr_recognition_options_init(&current, sizeof(current)) == NEMO_SPEECH_ASR_OK &&
            current.size == sizeof(current) && current.max_alternatives == 1,
        "init fills the current layout");
    std::printf(
        "[asr C ABI compat OK] released options: %zu bytes, current: %zu bytes\n",
        sizeof(ReleasedOptions), sizeof(nemo_speech_asr_recognition_options));
    return 0;
}
