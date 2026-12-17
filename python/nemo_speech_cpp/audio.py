# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Audio input and output.

Decoding uses the library's own decoder, so files read here give exactly the samples the
``nemo-speech`` CLI and servers would: WAV (PCM 8-32 bit, float, A-law, mu-law, RF64), FLAC and
MP3, any channel count and any rate from 8 to 96 kHz, delivered as 16 kHz mono float32.
"""

from __future__ import annotations

import io
import os
import wave
from pathlib import Path
from typing import Union

import numpy as np

from ._native import _core

#: Anything the recognizer and diarizer accept as audio: a file path, the bytes of an encoded
#: file, or samples (with their sample rate) as a NumPy array.
AudioInput = Union[str, os.PathLike, bytes, bytearray, memoryview, np.ndarray]


def load_audio(
    source: str | os.PathLike | bytes | bytearray | memoryview,
    *,
    max_duration: float | None = None,
) -> tuple[np.ndarray, int]:
    """Decode a file or in-memory file to ``(samples, 16000)``: mono float32 at 16 kHz.

    The format is detected from the content. ``max_duration`` (seconds) rejects longer audio
    without decoding all of it.
    """
    limit = float(max_duration or 0.0)
    if isinstance(source, (bytes, bytearray, memoryview)):
        return _core.decode_bytes(bytes(source), limit)
    return _core.decode_file(os.fspath(source), limit)


def decode_raw(
    data: bytes, encoding: str, sample_rate: int, channels: int = 1
) -> tuple[np.ndarray, int]:
    """Decode headerless interleaved ``pcm16``, ``mulaw`` or ``alaw`` samples to 16 kHz mono."""
    return _core.decode_raw(bytes(data), encoding, int(sample_rate), int(channels))


def as_samples(audio: AudioInput, sample_rate: int | None = None) -> tuple[np.ndarray, int]:
    """Normalize any :data:`AudioInput` to C-contiguous mono float32 and its sample rate.

    Arrays need ``sample_rate`` (8-96 kHz; the library resamples). Integer arrays are scaled
    from their full range; 2-D arrays are ``(frames, channels)`` and are averaged to mono. A
    copy is made only when the input is not already contiguous mono float32.
    """
    if not isinstance(audio, np.ndarray):
        if sample_rate is not None:
            raise ValueError("sample_rate applies to sample arrays, not files or encoded bytes")
        return load_audio(audio)
    if sample_rate is None:
        raise ValueError("a sample array needs its sample_rate")
    if audio.ndim not in (1, 2):
        raise ValueError(f"audio must be 1-D or (frames, channels), got shape {audio.shape}")
    samples = audio
    if samples.dtype.kind == "i":  # full-scale signed integers, e.g. int16 / 32768
        samples = samples.astype(np.float32) / np.float32(-int(np.iinfo(samples.dtype).min))
    elif samples.dtype.kind == "u":  # offset unsigned, e.g. uint8 (u - 128) / 128
        mid = (int(np.iinfo(samples.dtype).max) + 1) // 2
        samples = (samples.astype(np.float32) - np.float32(mid)) / np.float32(mid)
    elif samples.dtype.kind != "f":
        raise ValueError(f"audio samples must be integer or float, got {samples.dtype}")
    if samples.ndim == 2:
        samples = samples.mean(axis=1, dtype=np.float32)
    return np.ascontiguousarray(samples, dtype=np.float32), int(sample_rate)


def to_pcm16(samples: np.ndarray) -> np.ndarray:
    """Float samples in [-1, 1] (or int16 as is) as little-endian int16."""
    if samples.dtype == np.int16:
        return samples
    return (np.clip(samples, -1.0, 1.0) * 32767.0).round().astype("<i2")


def write_wav(
    destination: str | os.PathLike | io.BufferedIOBase, samples: np.ndarray, sample_rate: int
) -> None:
    """Write mono samples (float in [-1, 1] or int16) as a 16-bit PCM WAV file."""
    pcm = to_pcm16(np.asarray(samples).reshape(-1))
    target = os.fspath(destination) if isinstance(destination, (str, Path)) else destination
    with wave.open(target, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())


def wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    """The bytes of a 16-bit PCM WAV file holding ``samples``."""
    buffer = io.BytesIO()
    write_wav(buffer, samples, sample_rate)
    return buffer.getvalue()


__all__ = [
    "AudioInput",
    "as_samples",
    "decode_raw",
    "load_audio",
    "to_pcm16",
    "wav_bytes",
    "write_wav",
]
