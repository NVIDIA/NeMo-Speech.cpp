#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CLI smoke test with real models: ASR, diarization, and a TTS round trip.

With --asr-model, the ASR checks run on that model instead of the default one; a Canary
model also translates natively with --translate-to.

With grammar directories, it also checks text normalization: TN must turn digits
into words before synthesis, and ITN must turn them back in the transcript.

Models are pulled by the CLI from the indexed Hugging Face repos into
NEMO_SPEECH_MODEL_DIR, so a warm cache makes this cheap. Text comparisons use a
similarity ratio rather than exact match so backend numerics cannot flake it.
"""

import argparse
import difflib
import itertools
import json
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import wave

JFK_TEXT = (
    "and so my fellow americans ask not what your country can do for you "
    "ask what you can do for your country"
)
TTS_TEXT = "The quick brown fox jumps over the lazy dog."
NORM_TEXT = "I paid 25 dollars for 3 tickets."
NORM_SPOKEN = "i paid twenty five dollars for three tickets"
FIXTURES = pathlib.Path(__file__).resolve().parents[2] / "test_files" / "diar"
COMMAND_TIMEOUT_S = 1800


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).strip()


def similarity(actual: str, expected: str) -> float:
    return difflib.SequenceMatcher(None, normalize(actual), normalize(expected)).ratio()


def run(binary: str, *args: str, allowed_codes: tuple = (0,)) -> str:
    command = [binary, *args]
    print("+", " ".join(command), flush=True)
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=COMMAND_TIMEOUT_S)
    except subprocess.TimeoutExpired as expired:
        # The exception carries what the command printed before it was killed. Without it a
        # timeout cannot be told apart from a hang, and the log shows only a traceback.
        for name, captured in (("stdout", expired.stdout), ("stderr", expired.stderr)):
            if isinstance(captured, bytes):
                captured = captured.decode(errors="replace")
            if captured:
                sys.stderr.write(f"--- {name} before the timeout ---\n{captured}\n")
        raise SystemExit(f"command timed out after {COMMAND_TIMEOUT_S} s") from None
    sys.stderr.write(result.stderr)
    if result.returncode not in allowed_codes:
        raise SystemExit(f"command failed with exit code {result.returncode}")
    return result.stdout


def build_features(binary: str) -> dict:
    # doctor exits 1 when the build has a GPU backend but finds no usable device (the Windows
    # Vulkan runner); its JSON still lists the build's features.
    return json.loads(run(binary, "doctor", "--json", allowed_codes=(0, 1)))["features"]


def check(condition: bool, message: str) -> None:
    print(("[PASS] " if condition else "[FAIL] ") + message, flush=True)
    if not condition:
        raise SystemExit(1)


def read_wav_stats(path: pathlib.Path) -> tuple[float, int, int]:
    with wave.open(str(path)) as audio:
        frames = audio.getnframes()
        samples = struct.unpack(f"<{frames}h", audio.readframes(frames))
        seconds = frames / audio.getframerate()
    return seconds, len(set(samples)), max(abs(s) for s in samples)


def speaker_frames(segments, step=0.01):
    frames = {}
    for speaker, start, end in segments:
        frames.setdefault(speaker, set()).update(range(round(start / step), round(end / step)))
    return frames


def diarization_errors(reference, hypothesis) -> tuple[float, float]:
    """Frame-level DER and speaker confusion (no collar) under the best speaker mapping."""
    ref, hyp = speaker_frames(reference), speaker_frames(hypothesis)
    frames = set().union(*ref.values(), *hyp.values())
    ref_count = {f: sum(f in s for s in ref.values()) for f in frames}
    hyp_count = {f: sum(f in s for s in hyp.values()) for f in frames}
    ref_ids, hyp_ids = list(ref), list(hyp) + [None] * max(0, len(ref) - len(hyp))
    best = max(
        (
            sum(len(ref[r] & hyp[h]) for r, h in zip(ref_ids, perm) if h is not None)
            for perm in itertools.permutations(hyp_ids, len(ref_ids))
        ),
        default=0,
    )
    total = sum(ref_count.values())
    miss = sum(max(ref_count[f] - hyp_count[f], 0) for f in frames)
    false_alarm = sum(max(hyp_count[f] - ref_count[f], 0) for f in frames)
    confusion = sum(min(ref_count[f], hyp_count[f]) for f in frames) - best
    return (miss + false_alarm + confusion) / total, confusion / total


FILLERS = {"mm", "hmm", "mm-hmm", "mhm", "uh", "um", "uh-huh"}


def meeting_words(text: str) -> list[str]:
    # AMI spells letters as "D_N_L_G_"; fillers are not scored.
    text = re.sub(r"[^a-z0-9'_ -]+", " ", text.lower().replace("_", ""))
    return [w for w in text.split() if w not in FILLERS]


def edit_distance(a: list[str], b: list[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def cp_wer(reference: dict[str, list[str]], hypothesis: dict[str, list[str]]) -> float:
    """Concatenated minimum-permutation WER over speaker assignments."""
    ref_ids = list(reference)
    hyp_ids = list(hypothesis) + [None] * max(0, len(reference) - len(hypothesis))
    best = None
    for perm in itertools.permutations(hyp_ids, len(ref_ids)):
        errors = sum(
            edit_distance(reference[r], hypothesis.get(h, [])) for r, h in zip(ref_ids, perm)
        )
        # Hypothesis speakers left unassigned are pure insertions.
        errors += sum(len(hypothesis[h]) for h in hypothesis if h not in perm)
        best = errors if best is None else min(best, errors)
    return best / sum(len(words) for words in reference.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--audio", required=True)
    parser.add_argument("--skip-tts", action="store_true")
    parser.add_argument("--asr-model", help="ASR GGUF path or indexed repo for the ASR checks")
    parser.add_argument(
        "--asr-model-type",
        choices=("generic", "canary"),
        default="generic",
        help="Select the Canary-specific translation check and skip unsupported diarized transcription",
    )
    parser.add_argument("--itn-model-dir", help="ITN grammar directory")
    parser.add_argument("--tn-model-dir", help="TN grammar directory")
    args = parser.parse_args()
    asr_model = ["--model", args.asr_model] if args.asr_model else []

    is_canary = args.asr_model_type == "canary"
    if is_canary and not args.asr_model:
        parser.error("--asr-model-type canary requires --asr-model")
    if args.asr_model:
        asr_model += ["--language", "en"]

    with tempfile.TemporaryDirectory(prefix="nemo-speech-smoke-") as temporary:
        work = pathlib.Path(temporary)

        features = build_features(args.binary)
        if args.itn_model_dir or args.tn_model_dir:
            check(
                features.get("text_normalization") is True,
                "build includes text normalization",
            )

        text = run(args.binary, "transcribe", args.audio, "--backend", args.backend, *asr_model)
        ratio = similarity(text, JFK_TEXT)
        print(f"asr transcript: {text.strip()!r} (similarity {ratio:.2f})")
        check(ratio >= 0.9, "ASR offline transcript matches the reference")

        if is_canary:
            translated = run(
                args.binary,
                "transcribe",
                args.audio,
                "--backend",
                args.backend,
                *asr_model,
                "--translate-to",
                "de",
            )
            print(f"asr native translation: {translated.strip()!r}")
            check(
                bool(translated.strip()) and similarity(translated, JFK_TEXT) < 0.6,
                "Canary translates natively",
            )

        if args.itn_model_dir:
            text = run(
                args.binary,
                "transcribe",
                args.audio,
                "--backend",
                args.backend,
                *asr_model,
                "--itn-model-dir",
                args.itn_model_dir,
            )
            ratio = similarity(text, JFK_TEXT)
            print(f"asr transcript with itn: {text.strip()!r} (similarity {ratio:.2f})")
            check(ratio >= 0.9, "ASR transcript with ITN matches the reference")

        streamed = run(
            args.binary,
            "transcribe",
            args.audio,
            "--backend",
            args.backend,
            *asr_model,
            "--stream",
            "--endpointing",
        )
        ratio = similarity(streamed, JFK_TEXT)
        print(f"asr streaming transcript: {streamed.strip()!r} (similarity {ratio:.2f})")
        check(
            ratio >= 0.8,
            "ASR streaming transcript with endpointing matches the reference",
        )

        diar = json.loads(
            run(
                args.binary,
                "diarize",
                args.audio,
                "--backend",
                args.backend,
                "--format",
                "json",
            )
        )
        segments = diar.get("segments", [])
        speech = sum(s["end"] - s["start"] for s in segments)
        speakers = {s["speaker"] for s in segments}
        print(f"diarization: {len(segments)} segments, {speech:.1f}s speech, speakers {speakers}")
        check(len(segments) >= 1 and speech >= 8.0, "diarization covers the utterance")
        check(len(speakers) == 1, "single-speaker audio yields one speaker")

        meeting = FIXTURES / "ami_en2002d_2132.wav"
        diar = json.loads(
            run(
                args.binary,
                "diarize",
                str(meeting),
                "--backend",
                args.backend,
                "--format",
                "json",
            )
        )
        hypothesis = [(s["speaker"], s["start"], s["end"]) for s in diar.get("segments", [])]
        reference = []
        for line in meeting.with_suffix(".rttm").read_text().splitlines():
            fields = line.split()
            start = float(fields[3])
            reference.append((fields[7], start, start + float(fields[4])))
        der, confusion = diarization_errors(reference, hypothesis)
        speakers = {s for s, _, _ in hypothesis}
        print(
            f"meeting diarization: {len(speakers)} speakers, DER {der:.1%}, confusion {confusion:.1%}"
        )
        check(len(speakers) == 3, "meeting yields its three main speakers")
        check(confusion < 0.06 and der < 0.32, "meeting diarization matches the reference")

        if is_canary:
            print("Skipping diarized transcription for Canary")
        else:
            transcript = json.loads(
                run(
                    args.binary,
                    "transcribe",
                    str(meeting),
                    "--diarize",
                    "--backend",
                    args.backend,
                    *asr_model,
                    "--format",
                    "json",
                )
            )
            hypothesis_words = {}
            for word in transcript.get("words", []):
                hypothesis_words.setdefault(word.get("speaker", 0), []).extend(
                    meeting_words(word["word"])
                )
            reference_words = {}
            for segment in json.loads(meeting.with_suffix(".json").read_text()):
                reference_words.setdefault(segment["speaker"], []).extend(
                    meeting_words(segment["words"])
                )
            score = cp_wer(reference_words, hypothesis_words)
            print(f"meeting transcription: {len(hypothesis_words)} speakers, cpWER {score:.1%}")
            check(score < 0.30, "diarized meeting transcript matches the reference")

        if args.skip_tts:
            return

        wav = work / "tts.wav"
        run(
            args.binary,
            "synthesize",
            TTS_TEXT,
            "--backend",
            args.backend,
            "--output",
            str(wav),
        )
        seconds, distinct, peak = read_wav_stats(wav)
        print(f"tts: {seconds:.2f}s, {distinct} distinct sample values, peak {peak}")
        check(0.5 <= seconds <= 6.0, "TTS output has a plausible duration")
        # An all-NaN decode clamps to a single constant value (see #19).
        check(distinct > 100 and peak < 32767, "TTS output is real audio, not a constant")

        round_trip = run(args.binary, "transcribe", str(wav), "--backend", args.backend, *asr_model)
        ratio = similarity(round_trip, TTS_TEXT)
        print(f"tts round trip: {round_trip.strip()!r} (similarity {ratio:.2f})")
        check(ratio >= 0.8, "TTS output transcribes back to the input text")

        if features.get("tts_batching"):
            # In-flight batching: four concurrent requests share batched decoder steps.
            texts = [
                TTS_TEXT,
                "Batched requests share every decoder step.",
                "Each one streams its own audio.",
                "Short one.",
            ]
            bench_args = [
                "bench",
                "tts",
                "--backend",
                args.backend,
                "--concurrency",
                "4",
            ]
            bench_args += ["--max-batch-size", "4", "--warmup", "0", "--json"]
            for text in texts:
                bench_args += ["--text", text]
            batched = json.loads(run(args.binary, *bench_args))
            durations = [
                item["metrics"]["audio_seconds"]["mean"] for item in batched["runs"][0]["inputs"]
            ]
            print(
                f"batched tts: {['%.2fs' % d for d in durations]}, rtfx {batched['runs'][0]['rtfx']:.1f}"
            )
            check(len(durations) == len(texts), "every batched request returned a result")
            check(
                all(0.3 <= d <= 8.0 for d in durations),
                "batched TTS outputs have plausible durations",
            )

        if args.tn_model_dir:
            wav = work / "tn.wav"
            run(
                args.binary,
                "synthesize",
                NORM_TEXT,
                "--backend",
                args.backend,
                "--tn-model-dir",
                args.tn_model_dir,
                "--output",
                str(wav),
            )
            spoken = run(
                args.binary,
                "transcribe",
                str(wav),
                "--backend",
                args.backend,
                *asr_model,
            )
            ratio = similarity(spoken, NORM_SPOKEN)
            print(f"tn round trip: {spoken.strip()!r} (similarity {ratio:.2f})")
            check(ratio >= 0.8, "TN spells out numbers before synthesis")
            if args.itn_model_dir:
                written = run(
                    args.binary,
                    "transcribe",
                    str(wav),
                    "--backend",
                    args.backend,
                    *asr_model,
                    "--itn-model-dir",
                    args.itn_model_dir,
                )
                print(f"itn round trip: {written.strip()!r}")
                check("$25" in written, "ITN writes spoken numbers in written form")


if __name__ == "__main__":
    main()
