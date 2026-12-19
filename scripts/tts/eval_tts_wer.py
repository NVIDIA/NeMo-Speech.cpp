#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score synthesized speech intelligibility with Whisper.

Transcribes every WAV in --audio-dir with a Whisper checkpoint (default
openai/whisper-large-v3) and reports corpus WER/CER against reference texts,
after Whisper's EnglishTextNormalizer on both sides.

References come from --refs, a text file with one utterance per line. WAVs are
matched to lines by the first integer in their file name (1-based line number,
e.g. audio/0003.wav -> line 3), or, with --sorted, by sorted file order.

Requires torch, transformers, jiwer, soundfile and whisper_normalizer.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--audio-dir", required=True, type=Path)
    p.add_argument("--refs", required=True, type=Path, help="text file, one reference per line")
    p.add_argument("--out", type=Path, help="write the JSON report here as well as stdout")
    p.add_argument("--model", default="openai/whisper-large-v3")
    p.add_argument("--language", default="en")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--sorted", action="store_true", help="match WAVs to lines by sorted order")
    return p.parse_args()


def match_files(audio_dir: Path, refs: list[str], by_order: bool) -> list[tuple[int, Path]]:
    wavs = sorted(audio_dir.glob("*.wav"))
    if not wavs:
        sys.exit(f"no .wav files in {audio_dir}")
    if by_order:
        if len(wavs) != len(refs):
            sys.exit(f"{len(wavs)} wavs but {len(refs)} references")
        return list(enumerate(wavs))
    pairs = []
    for wav in wavs:
        m = re.search(r"\d+", wav.stem)
        if not m:
            sys.exit(f"no line number in {wav.name}; use --sorted")
        line = int(m.group())
        if not 1 <= line <= len(refs):
            sys.exit(f"{wav.name}: line {line} outside 1..{len(refs)}")
        pairs.append((line - 1, wav))
    return pairs


def main() -> None:
    args = parse_args()
    import jiwer
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import pipeline
    from whisper_normalizer.english import EnglishTextNormalizer

    refs = [line.rstrip("\n") for line in args.refs.read_text(encoding="utf-8").splitlines()]
    pairs = match_files(args.audio_dir, refs, args.sorted)

    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    asr = pipeline(
        "automatic-speech-recognition", model=args.model, torch_dtype=dtype, device=args.device
    )

    audio = []
    for _, wav in pairs:
        data, rate = sf.read(str(wav), dtype="float32", always_2d=True)
        audio.append({"raw": np.ascontiguousarray(data.mean(axis=1)), "sampling_rate": rate})
    outputs = asr(
        audio,
        batch_size=args.batch_size,
        generate_kwargs={"language": args.language, "task": "transcribe"},
        return_timestamps=True,  # allows inputs longer than 30 s
    )

    norm = EnglishTextNormalizer()
    rows, ref_norm, hyp_norm = [], [], []
    for (index, wav), out in zip(pairs, outputs):
        hyp = out["text"].strip()
        r, h = norm(refs[index]), norm(hyp)
        rows.append(
            {
                "line": index + 1,
                "wav": wav.name,
                "ref": refs[index],
                "hyp": hyp,
                "wer": 100 * jiwer.wer(r, h) if r.strip() else None,
                "cer": 100 * jiwer.cer(r, h) if r.strip() else None,
            }
        )
        if r.strip():
            ref_norm.append(r)
            hyp_norm.append(h)

    report = {
        "model": args.model,
        "audio_dir": str(args.audio_dir.resolve()),
        "refs": str(args.refs.resolve()),
        "n": len(rows),
        "wer": 100 * jiwer.wer(ref_norm, hyp_norm),
        "cer": 100 * jiwer.cer(ref_norm, hyp_norm),
        "normalizer": "whisper_normalizer.english.EnglishTextNormalizer",
        "utterances": rows,
    }
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n", "wer", "cer")}))


if __name__ == "__main__":
    main()
