# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model resolver of the bundled native CLI (``NEMO_SPEECH_MODEL_RESOLVER``, set by
:mod:`nemo_speech_cpp.cli`; the protocol is described in ``app/model_download.h``): it downloads
indexed artifacts and resolves Hugging Face references outside the index through
:mod:`nemo_speech_cpp.hub`. Not a public interface."""

from __future__ import annotations

import argparse
import logging
import os
import pathlib
import sys
from typing import Sequence

from . import hub

_MISSING_MODEL = 3  # the CLI's exit code for a missing model


def _resolve(reference: str, role: str, with_encoder: bool, progress: bool) -> pathlib.Path:
    if role == "file":
        return hub.resolve_file(reference, progress=progress)
    if role == "directory":
        return hub.resolve_directory(reference, progress=progress)
    return hub.resolve(reference, role, progress=progress, with_encoder=with_encoder)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nemo_speech_cpp._resolver")
    parser.add_argument("operation", choices=("fetch", "resolve"))
    parser.add_argument("--result", required=True, help="file for the path or error message")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--repo")
    parser.add_argument("--revision")
    parser.add_argument("--filename")
    parser.add_argument("--output")
    parser.add_argument("--size", type=int)
    parser.add_argument("--range", action="append", default=[], help="START-END, inclusive")
    parser.add_argument("--role")
    parser.add_argument("--no-encoder", action="store_true")
    parser.add_argument("--reference", default="")
    args = parser.parse_args(argv)
    if not args.progress:  # keep stderr to the CLI's own messages (--json, --quiet)
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    try:
        if args.operation == "fetch":
            ranges = [tuple(int(value) for value in item.split("-", 1)) for item in args.range]
            hub._fetch(
                args.repo,
                args.revision,
                args.filename,
                args.output,
                ranges,
                args.size,
                progress=args.progress,
            )
            text = ""
        else:
            text = os.fspath(
                _resolve(args.reference, args.role, not args.no_encoder, args.progress)
            )
        status = 0
    except hub.ModelNotFoundError as error:
        text, status = str(error), _MISSING_MODEL
    except Exception as error:  # reported by the CLI
        text, status = str(error) or type(error).__name__, 1
    # The CLI names a file that does not exist yet: never write through one that does (a link).
    with open(args.result, "x", encoding="utf-8") as result:
        result.write(text)
    return status


if __name__ == "__main__":
    sys.exit(main())
