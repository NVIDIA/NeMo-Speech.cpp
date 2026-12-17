# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``nemo-speech`` command installed by the Python package.

It runs the native ``nemo-speech`` CLI bundled in the wheel with the arguments unchanged, so every
command, flag, configuration file and output format behaves exactly as documented in docs/cli.md:
transcribe (files, directories, streaming, live microphone, subtitles), diarize, translate,
synthesize, serve (HTTP/OpenAI-compatible server), bench, model, pull, doctor and health. Only
the downloads differ: the native CLI fetches indexed models, and resolves ``org/repo[:pattern]``
Hugging Face references, through this package's ``huggingface_hub`` transport
(:mod:`nemo_speech_cpp._resolver`) instead of curl, so ``HF_TOKEN``, ``HF_ENDPOINT`` and
``HF_HUB_OFFLINE`` apply.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Sequence

from ._native import native_cli, native_cli_environment


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    binary = native_cli()
    if binary is None:
        sys.stderr.write(
            "nemo-speech: this install has no native CLI (it was built with "
            "NEMO_SPEECH_BUILD_CLI=OFF). Use the Python API, or reinstall nemo-speech-cpp.\n"
        )
        return 1
    env = native_cli_environment()
    if sys.executable:
        # The native CLI runs the resolver in the user's working directory, which `python -m`
        # would put first on sys.path: -P keeps it off, so the resolver imports this package
        # from its installation, never a nemo_speech_cpp/ that happens to be in that directory.
        env["NEMO_SPEECH_MODEL_RESOLVER"] = json.dumps(
            [sys.executable, "-P", "-m", "nemo_speech_cpp._resolver"]
        )
    if sys.platform == "win32":
        return subprocess.call([os.fspath(binary), *argv], env=env)
    os.execve(binary, [os.fspath(binary), *argv], env)
    return 1  # pragma: no cover - execve does not return


if __name__ == "__main__":  # python -m nemo_speech_cpp.cli
    sys.exit(main())
