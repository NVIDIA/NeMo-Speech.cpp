#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Speech-LLM (SALM) check with real weights: concurrent requests keep their own transcripts.

Transcribes a directory of different clips one request at a time, then again with
several requests at once in each decoder configuration, and compares every clip's
transcript with its own single-request transcript. A request that returns another
request's text, or a configuration that changes the output, fails the check. The
unit tests cannot see either: they run the engine without weights.

The clips must differ from each other: with one clip repeated, a swapped transcript
looks correct. With --refs the single-request transcripts are also scored against
reference texts.

Text is compared by word error rate after normalization, with tolerances, because
greedy decoding may pick another word when the batch composition changes.

Each concurrent run must also have used the configuration it is named after. The engine
reports the path it ran, and a run that fell back to another one fails the check.
"""

import argparse
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata

# name -> extra `nemo-speech transcribe` arguments. "batched" is the default CUDA path.
VARIANTS = {
    "batched": [],
    "no-mtp": ["--asr.salm.mtp_draft", "0"],
    "upstream": ["--asr.salm.batched=false"],
}

# What the engine must report for a run to count as the named configuration: (batched path,
# drafting, DFlash2 drafter). The engine falls back without an error: to the llama.cpp path on a
# build or GPU without the batched one, and to no drafting when the GGUF has no MTP layers.
EXPECTED = {
    "batched": (True, True, False),
    "no-mtp": (True, False, False),
    "upstream": (False, False, False),
}
# "[salm] path=batched (patched ggml, CUDA) mtp_draft=7 (DFlash2 drafter) slots=..."
_ENGINE = re.compile(r"\[salm\] path=(\w+).*?\bmtp_draft=(\d+)( \(DFlash2 drafter\))?")


# Han and kana are written without spaces, so each character is a token. Other scripts
# are split into words of letters, digits and combining marks (the vowel signs of Indic
# scripts are marks), with apostrophes kept inside a word.
def _is_cjk(ch: str) -> bool:
    return "\u3040" <= ch <= "\u30ff" or "\u3400" <= ch <= "\u4dbf" or "\u4e00" <= ch <= "\u9fff"


def words(text: str) -> list[str]:
    tokens: list[str] = []
    word = ""
    chars = text.lower()
    for i, ch in enumerate(chars):
        if _is_cjk(ch):
            if word:
                tokens.append(word)
                word = ""
            tokens.append(ch)
        elif unicodedata.category(ch)[0] in "LNM":
            word += ch
        elif (
            ch == "'"
            and word
            and i + 1 < len(chars)
            and unicodedata.category(chars[i + 1])[0] in "LNM"
            and not _is_cjk(chars[i + 1])
        ):
            word += ch
        else:
            if word:
                tokens.append(word)
            word = ""
    if word:
        tokens.append(word)
    return tokens


def edit_distance(a: list[str], b: list[str]) -> int:
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def word_error(hypothesis: list[str], reference: list[str]) -> float:
    return edit_distance(hypothesis, reference) / max(len(reference), 1)


def read_transcripts(directory: pathlib.Path) -> dict[str, list[str]]:
    return {p.stem: words(p.read_text(errors="replace")) for p in sorted(directory.glob("*.txt"))}


def compare(
    name: str,
    outputs: dict[str, list[str]],
    baseline: dict[str, list[str]],
    max_clip_error: float,
    max_mean_error: float,
) -> list[str]:
    """Problems of one run against the single-request transcripts (empty if none)."""
    problems = []
    missing = sorted(set(baseline) - set(outputs))
    if missing:
        problems.append(f"{name}: no transcript for {len(missing)} clips, e.g. {missing[0]}")
    errors = 0
    total = 0
    for clip, own in baseline.items():
        if clip not in outputs:
            continue
        hypothesis = outputs[clip]
        distance = edit_distance(hypothesis, own)
        errors += distance
        total += len(own)
        if distance / max(len(own), 1) <= max_clip_error:
            continue
        # which clip does this transcript belong to?
        nearest = min(baseline, key=lambda other: word_error(hypothesis, baseline[other]))
        if nearest != clip and word_error(hypothesis, baseline[nearest]) < 0.5:
            problems.append(f"{name}: {clip} returned the transcript of {nearest}")
        else:
            problems.append(
                f"{name}: {clip} differs from its single-request transcript "
                f"({distance}/{len(own)} words)"
            )
    mean = errors / max(total, 1)
    print(f"  {name}: {len(outputs)} clips, {100 * mean:.2f}% words differ from single requests")
    if mean > max_mean_error:
        problems.append(
            f"{name}: {100 * mean:.2f}% of all words differ (limit {100 * max_mean_error:.1f}%)"
        )
    return problems


def engine_report(log: str) -> tuple[bool, bool, bool] | None:
    """(batched path, drafting, DFlash2 drafter) from the engine's configuration line."""
    found = _ENGINE.findall(log)
    if not found:
        return None
    path, drafts, dflash = found[-1]
    return (path == "batched", int(drafts) > 0, bool(dflash))


def describe(report: tuple[bool, bool, bool]) -> str:
    batched, drafting, dflash = report
    drafts = "DFlash2 drafts" if dflash else "MTP drafts" if drafting else "no drafts"
    return f"{'batched' if batched else 'llama.cpp'} path with {drafts}"


def check_engine(name: str, log: str) -> list[str]:
    """A run counts only when the engine used the configuration the run is named after."""
    got = engine_report(log)
    if got is None:
        return [f"{name}: the engine did not report the path it ran"]
    print(f"  {name}: the engine ran the {describe(got)}", flush=True)
    want = EXPECTED[name]
    if got != want:
        return [
            f"{name}: the engine ran the {describe(got)}, not the {describe(want)}; this build, "
            "GPU or model cannot run this configuration (name the ones it can with --variants)"
        ]
    return []


def check_distinct(baseline: dict[str, list[str]], min_clips: int) -> list[str]:
    """The clips must have different, non-empty transcripts, or a swap would go unnoticed."""
    problems = []
    empty = sorted(clip for clip, text in baseline.items() if not text)
    if empty:
        problems.append(
            f"single requests: empty transcript for {len(empty)} clips, e.g. {empty[0]}"
        )
    distinct = {" ".join(text) for text in baseline.values() if text}
    if len(distinct) < min_clips:
        problems.append(
            f"single requests: {len(distinct)} different transcripts, need at least {min_clips} "
            "(use clips with different content)"
        )
    return problems


def transcribe(
    cli: str,
    clips: pathlib.Path,
    output: pathlib.Path,
    model_args: list[str],
    extra: list[str],
    concurrency: int,
) -> str:
    """Runs the CLI and returns its log, which carries the engine's configuration line."""
    # a reused work directory must not keep transcripts of an earlier run
    shutil.rmtree(output, ignore_errors=True)
    command = [
        cli,
        "transcribe",
        str(clips),
        *model_args,
        "--concurrency",
        str(concurrency),
        *extra,
        "--output-dir",
        str(output),
    ]
    print("+", " ".join(command), flush=True)
    result = subprocess.run(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=3600
    )
    if result.returncode != 0:
        sys.stderr.write(result.stderr[-4000:])
        raise SystemExit(f"nemo-speech transcribe failed with exit code {result.returncode}")
    return result.stderr


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cli", default="nemo-speech", help="nemo-speech binary")
    parser.add_argument("--model", required=True, help="SALM decoder GGUF or model index alias")
    parser.add_argument("--encoder", help="SALM encoder GGUF (default: the one the decoder names)")
    parser.add_argument(
        "--audio-dir", required=True, type=pathlib.Path, help="directory of different WAV clips"
    )
    parser.add_argument(
        "--refs", type=pathlib.Path, help="directory of <clip>.txt reference transcripts"
    )
    parser.add_argument("--max-clips", type=int, default=32, help="use the first N clips by name")
    parser.add_argument(
        "--concurrency", type=int, default=8, help="requests at once in the concurrent runs"
    )
    parser.add_argument(
        "--variants",
        default=",".join(VARIANTS),
        help=f"comma-separated decoder configurations to run concurrently (known: {', '.join(VARIANTS)})",
    )
    parser.add_argument(
        "--max-clip-error", type=float, default=0.3, help="word error of one clip against itself"
    )
    parser.add_argument(
        "--max-mean-error", type=float, default=0.05, help="word error over all clips"
    )
    parser.add_argument(
        "--max-wer", type=float, default=0.15, help="with --refs: word error of single requests"
    )
    parser.add_argument("--work-dir", type=pathlib.Path, help="keep the transcripts here")
    parser.add_argument(
        "--compare",
        nargs=2,
        action="append",
        metavar=("NAME", "DIR"),
        help="score existing transcript directories against --baseline instead of running the CLI",
    )
    parser.add_argument(
        "--baseline", type=pathlib.Path, help="with --compare: single-request transcripts"
    )
    args = parser.parse_args()

    names = [name for name in args.variants.split(",") if name]
    unknown = [name for name in names if name not in VARIANTS]
    if unknown:
        parser.error(f"unknown variants: {', '.join(unknown)}")
    if args.concurrency < 2:
        parser.error("--concurrency must be at least 2")

    problems: list[str] = []
    if args.compare:
        if not args.baseline:
            parser.error("--compare needs --baseline")
        baseline = read_transcripts(args.baseline)
        problems += check_distinct(baseline, min(2, args.concurrency))
        for name, directory in args.compare:
            problems += compare(
                name,
                read_transcripts(pathlib.Path(directory)),
                baseline,
                args.max_clip_error,
                args.max_mean_error,
            )
    else:
        clips = sorted(args.audio_dir.glob("*.wav"))[: args.max_clips]
        if len(clips) < 2:
            raise SystemExit(f"{args.audio_dir}: need at least 2 WAV clips, found {len(clips)}")
        work = args.work_dir or pathlib.Path(tempfile.mkdtemp(prefix="salm-check-"))
        work.mkdir(parents=True, exist_ok=True)
        # the work directory is cleared below, so the inputs must not be inside it
        for option, given in (("--audio-dir", args.audio_dir), ("--refs", args.refs)):
            if given and work.resolve() in (given.resolve(), *given.resolve().parents):
                parser.error(f"{option} {given} is inside the work directory {work}")
        subset = work / "clips"
        # a reused work directory must not keep clips of an earlier run
        shutil.rmtree(subset, ignore_errors=True)
        subset.mkdir()
        for clip in clips:
            shutil.copyfile(clip, subset / clip.name)
        model_args = ["--model", args.model] + (
            ["--salm-encoder", args.encoder] if args.encoder else []
        )

        single = engine_report(transcribe(args.cli, subset, work / "single", model_args, [], 1))
        if single:
            print(f"  single requests: the engine ran the {describe(single)}", flush=True)
        baseline = read_transcripts(work / "single")
        if len(baseline) != len(clips):
            problems.append(f"single requests: {len(baseline)} transcripts for {len(clips)} clips")
        problems += check_distinct(baseline, min(2, len(clips)))
        if args.refs:
            references = {
                p.stem: words(p.read_text(errors="replace")) for p in args.refs.glob("*.txt")
            }
            scored = [clip for clip in baseline if clip in references]
            errors = sum(edit_distance(baseline[clip], references[clip]) for clip in scored)
            total = sum(len(references[clip]) for clip in scored)
            wer = errors / max(total, 1)
            print(
                f"  single requests: WER {100 * wer:.2f}% over {len(scored)} clips with a reference"
            )
            if not scored:
                problems.append(f"{args.refs}: no reference matches a clip name")
            elif wer > args.max_wer:
                problems.append(
                    f"single requests: WER {100 * wer:.2f}% (limit {100 * args.max_wer:.1f}%)"
                )
        for name in names:
            log = transcribe(
                args.cli, subset, work / name, model_args, VARIANTS[name], args.concurrency
            )
            problems += check_engine(name, log)
            problems += compare(
                name,
                read_transcripts(work / name),
                baseline,
                args.max_clip_error,
                args.max_mean_error,
            )
        if not args.work_dir:
            shutil.rmtree(work, ignore_errors=True)

    for problem in problems[:40]:
        print("[FAIL] " + problem, flush=True)
    if problems:
        print(f"[FAIL] {len(problems)} problems")
        return 1
    print("[PASS] concurrent requests match their single-request transcripts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
