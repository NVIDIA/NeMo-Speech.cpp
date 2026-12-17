# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exceptions raised by nemo_speech_cpp.

Every failure of the native library raises a :class:`NemoSpeechError` subclass that also derives
from the matching builtin, so ``except ValueError`` keeps working for bad arguments.
"""


class NemoSpeechError(RuntimeError):
    """A failure reported by the native library."""


class InvalidArgumentError(NemoSpeechError, ValueError):
    """A bad argument, configuration, model file or audio input."""


class OutOfMemoryError(NemoSpeechError, MemoryError):
    """The library ran out of host or device memory."""


class CancelledError(NemoSpeechError):
    """The request was cancelled through its CancelToken."""


class ResourceExhaustedError(NemoSpeechError):
    """Capacity is exhausted right now (e.g. a full speech-LLM queue); retry later."""


class UnavailableError(NemoSpeechError):
    """The engine cannot take requests (it is shutting down)."""


__all__ = [
    "CancelledError",
    "InvalidArgumentError",
    "NemoSpeechError",
    "OutOfMemoryError",
    "ResourceExhaustedError",
    "UnavailableError",
]
