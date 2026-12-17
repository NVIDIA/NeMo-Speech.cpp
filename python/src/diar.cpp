// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Standalone speaker diarization (include/nemo_speech/diar.h).
#include "nemo_speech/diar.h"

#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <optional>

#include "common.h"

namespace nemo_speech_py {

namespace {

struct Segment {
    double start = 0.0;  // seconds
    double end = 0.0;
    int speaker = 0;  // 1-based
};

struct SegmentationOptions {
    float onset = 0.0f;  // <= 0 = library default, as every field here
    float offset = 0.0f;
    double pad_onset = 0.0;
    double pad_offset = 0.0;
    double min_gap = 0.0;
    double min_duration = 0.0;
};

// A diarization job: a live stream or a finished offline result. One thread at a time. Closing
// its diarizer closes it, offline results included, as every job.
class Job {
   public:
    Job(Owned<nemo_speech_diar_stream> h, int num_speakers, const EngineCall& opened_by)
        : h_(std::move(h), nemo_speech_asr_last_error, "diarization job is closed", opened_by),
          num_speakers_(num_speakers) {}

    void push(const AudioArray& samples, int sample_rate) {
        h_.run([&](nemo_speech_diar_stream* s) {
            return nemo_speech_diar_stream_push_f32(
                s, samples.data(), samples.shape(0), sample_rate);
        });
    }
    void finish() { h_.run(nemo_speech_diar_stream_finish); }
    std::vector<Segment> segments(const SegmentationOptions& o) {
        nemo_speech_diar_segmentation_config cfg{};
        cfg.size = sizeof(cfg);
        cfg.onset = o.onset;
        cfg.offset = o.offset;
        cfg.pad_onset_sec = o.pad_onset;
        cfg.pad_offset_sec = o.pad_offset;
        cfg.min_gap_sec = o.min_gap;
        cfg.min_duration_sec = o.min_duration;
        std::vector<nemo_speech_diar_segment> raw;
        h_.run([&](nemo_speech_diar_stream* s) {
            size_t n = 0;
            auto status = nemo_speech_diar_segments(s, &cfg, nullptr, 0, &n);
            if (status != NEMO_SPEECH_ASR_OK)
                return status;
            raw.resize(n);
            return n ? nemo_speech_diar_segments(s, &cfg, raw.data(), raw.size(), &n) : status;
        });
        std::vector<Segment> out;
        out.reserve(raw.size());
        for (const auto& s : raw) out.push_back({s.start_time, s.end_time, s.speaker});
        return out;
    }
    int64_t frame_count() {
        int64_t n = 0;
        h_.run([&](nemo_speech_diar_stream* s) {
            n = nemo_speech_diar_frame_count(s);
            return NEMO_SPEECH_ASR_OK;
        });
        return n;
    }
    int64_t frame_probs_start() {
        int64_t n = 0;
        h_.run([&](nemo_speech_diar_stream* s) {
            n = nemo_speech_diar_frame_probs_start(s);
            return NEMO_SPEECH_ASR_OK;
        });
        return n;
    }
    // Retained per-frame speaker probabilities, shape (frames, num_speakers).
    nb::ndarray<nb::numpy, float> frame_probabilities() {
        std::vector<float> probs;
        size_t frames = 0;
        h_.run([&](nemo_speech_diar_stream* s) {
            frames = static_cast<size_t>(
                nemo_speech_diar_frame_count(s) - nemo_speech_diar_frame_probs_start(s));
            probs.resize(frames * num_speakers_);
            return probs.empty() ? NEMO_SPEECH_ASR_OK
                                 : nemo_speech_diar_frame_probs(s, probs.data(), probs.size());
        });
        return to_numpy(std::move(probs), {frames, static_cast<size_t>(num_speakers_)});
    }
    void close() { h_.close(); }
    bool closed() const { return h_.closed(); }

   private:
    Exclusive<nemo_speech_diar_stream> h_;
    int num_speakers_ = 0;
};

class Diarizer {
   public:
    Diarizer(
        const std::string& model_path, int gpu, const std::optional<std::string>& preset,
        int chunk_frames, int right_context_frames, int left_context_frames, int fifo_frames,
        int spkcache_frames, int update_period_frames, bool batching)
        : engine_("diarizer", nemo_speech_asr_last_error) {
        nemo_speech_asr_batching_config b{};
        b.size = sizeof(b);
        b.enable = batching;
        b.max_queue_delay_us = -1;
        b.ingress_cohort_delay_us = -1;
        nemo_speech_diar_model_config cfg{};
        cfg.size = sizeof(cfg);
        cfg.model_path = model_path.c_str();
        cfg.gpu = gpu;
        cfg.preset = preset ? preset->c_str() : nullptr;
        cfg.chunk_frames = chunk_frames;
        cfg.right_context_frames = right_context_frames;
        cfg.left_context_frames = left_context_frames;
        cfg.fifo_frames = fifo_frames;
        cfg.spkcache_frames = spkcache_frames;
        cfg.update_period_frames = update_period_frames;
        cfg.batching = batching ? &b : nullptr;
        engine_.create(
            [&](nemo_speech_diar_model** out) { return nemo_speech_diar_create(&cfg, out); },
            nemo_speech_diar_destroy);
    }

    int num_speakers() const { return nemo_speech_diar_num_speakers(engine_.use().get()); }
    double seconds_per_frame() const {
        return nemo_speech_diar_seconds_per_frame(engine_.use().get());
    }

    std::unique_ptr<Job> stream() {
        const auto use = engine_.use();
        auto s = open_handle(
            [&](nemo_speech_diar_stream** out) {
                return nemo_speech_diar_stream_open(use.get(), out);
            },
            nemo_speech_diar_stream_close, nemo_speech_asr_last_error);
        return std::make_unique<Job>(std::move(s), nemo_speech_diar_num_speakers(use.get()), use);
    }
    std::unique_ptr<Job> diarize(const AudioArray& samples, int sample_rate) {
        const auto use = engine_.use();
        auto s = open_handle(
            [&](nemo_speech_diar_stream** out) {
                return nemo_speech_diar_offline_f32(
                    use.get(), samples.data(), samples.shape(0), sample_rate, out);
            },
            nemo_speech_diar_stream_close, nemo_speech_asr_last_error);
        return std::make_unique<Job>(std::move(s), nemo_speech_diar_num_speakers(use.get()), use);
    }
    void close() { engine_.close(); }
    bool closed() const { return engine_.closed(); }

   private:
    Engine<nemo_speech_diar_model> engine_;
};

}  // namespace

void
bind_diar(nb::module_& m) {
    nb::class_<Segment>(m, "Segment", "A speaker turn; times in seconds.")
        .def(nb::init<double, double, int>(), nb::arg("start"), nb::arg("end"), nb::arg("speaker"))
        .def_rw("start", &Segment::start)
        .def_rw("end", &Segment::end)
        .def_rw("speaker", &Segment::speaker, "1-based speaker id.")
        .def("__repr__", [](const Segment& s) {
            return "Segment(" + std::to_string(s.start) + ", " + std::to_string(s.end) +
                   ", speaker=" + std::to_string(s.speaker) + ")";
        });

    nb::class_<SegmentationOptions>(m, "SegmentationOptions")
        .def(nb::init<>())
        .def_rw("onset", &SegmentationOptions::onset)
        .def_rw("offset", &SegmentationOptions::offset)
        .def_rw("pad_onset", &SegmentationOptions::pad_onset)
        .def_rw("pad_offset", &SegmentationOptions::pad_offset)
        .def_rw("min_gap", &SegmentationOptions::min_gap)
        .def_rw("min_duration", &SegmentationOptions::min_duration);

    nb::class_<Job> job(m, "DiarizationJob", "A streaming or finished offline diarization.");
    job.def("push", &Job::push, nb::arg("samples").noconvert(), nb::arg("sample_rate") = 0)
        .def("finish", &Job::finish)
        .def("segments", &Job::segments, nb::arg("options") = SegmentationOptions{})
        .def_prop_ro("frame_count", &Job::frame_count)
        .def_prop_ro("frame_probs_start", &Job::frame_probs_start)
        .def("frame_probabilities", &Job::frame_probabilities);
    bind_closing(job, "Close the job; closing its diarizer closes it too.");

    nb::class_<Diarizer> diarizer(m, "Diarizer");
    diarizer
        .def(
            nb::init<
                const std::string&, int, const std::optional<std::string>&, int, int, int, int, int,
                int, bool>(),
            nb::arg("model_path"), nb::arg("gpu") = 0, nb::arg("preset").none() = nb::none(),
            nb::kw_only(), nb::arg("chunk_frames") = 0, nb::arg("right_context_frames") = 0,
            nb::arg("left_context_frames") = -1, nb::arg("fifo_frames") = 0,
            nb::arg("spkcache_frames") = 0, nb::arg("update_period_frames") = 0,
            nb::arg("batching") = false)
        .def_prop_ro("num_speakers", &Diarizer::num_speakers)
        .def_prop_ro("seconds_per_frame", &Diarizer::seconds_per_frame)
        .def(
            "stream", &Diarizer::stream, nb::keep_alive<0, 1>(),
            "A live job: push(samples, sample_rate) as audio arrives, segments() at any time, "
            "finish() at the end.")
        .def(
            "diarize", &Diarizer::diarize, nb::arg("samples").noconvert(),
            nb::arg("sample_rate") = 0, nb::keep_alive<0, 1>());
    bind_closing(
        diarizer,
        "Free the model and its device memory now, after the calls in flight and with the jobs "
        "it opened.");
}

}  // namespace nemo_speech_py
