# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NeMo-Speech.cpp for Python: on-device speech recognition, speaker diarization, text
translation and speech synthesis with NVIDIA NeMo models, running on CPU, CUDA, Vulkan or Metal.

    >>> from nemo_speech_cpp import Recognizer
    >>> asr = Recognizer("nemotron-3.5")          # downloads through huggingface_hub
    >>> print(asr.transcribe("meeting.wav").text)

The native ``nemo-speech`` command-line tool is installed with the package.
"""

from __future__ import annotations

from ._config import build_info, devices
from ._native import _core
from .errors import (
    CancelledError,
    InvalidArgumentError,
    NemoSpeechError,
    OutOfMemoryError,
    ResourceExhaustedError,
    UnavailableError,
)

__version__: str = _core.__version__
#: Components compiled into this install, e.g. ["asr", "diarization", "audio", "tts", "nmt"].
components: tuple[str, ...] = tuple(_core.components)

__all__ = [
    "CancelledError",
    "InvalidArgumentError",
    "NemoSpeechError",
    "OutOfMemoryError",
    "ResourceExhaustedError",
    "UnavailableError",
    "__version__",
    "build_info",
    "components",
    "devices",
]

if "asr" in components:
    from .asr import CancelToken, Recognizer, Result, Stream, Transcript, Word, render
    from .audio import as_samples, decode_raw, load_audio, wav_bytes, write_wav
    from .diar import Diarizer, Segment

    __all__ += [
        "CancelToken",
        "Diarizer",
        "Recognizer",
        "Result",
        "Segment",
        "Stream",
        "Transcript",
        "Word",
        "as_samples",
        "decode_raw",
        "load_audio",
        "render",
        "wav_bytes",
        "write_wav",
    ]
if "tts" in components:
    from .tts import Synthesizer

    __all__ += ["Synthesizer"]
if "nmt" in components:
    from .nmt import Translator

    __all__ += ["Translator"]
if "voicechat" in components:
    from .voicechat import VoiceChat

    __all__ += ["VoiceChat"]
