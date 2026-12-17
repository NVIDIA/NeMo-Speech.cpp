# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Standalone speaker diarization ("who spoke when") with Sortformer models."""

from __future__ import annotations

import os
from typing import Iterable

from ._config import resolve_device
from ._native import _core
from .audio import AudioInput, as_samples

Segment = _core.Segment
DiarizationJob = _core.DiarizationJob


def _segmentation(
    onset: float | None = None,
    offset: float | None = None,
    pad_onset: float | None = None,
    pad_offset: float | None = None,
    min_gap: float | None = None,
    min_duration: float | None = None,
) -> _core.SegmentationOptions:
    o = _core.SegmentationOptions()
    for name, value in (
        ("onset", onset),
        ("offset", offset),
        ("pad_onset", pad_onset),
        ("pad_offset", pad_offset),
        ("min_gap", min_gap),
        ("min_duration", min_duration),
    ):
        if value is not None:
            setattr(o, name, value)
    return o


class Diarizer(_core.Diarizer):
    """A Sortformer diarizer. ``model`` is a path, an index name (``nemotron-3-diarization``),
    a Hugging Face reference, or ``None`` for the default.

    ``preset`` selects the streaming geometry ("streaming", "offline", "v3-streaming",
    "v3-offline"), and ``chunk_frames``, ``right_context_frames``, ``left_context_frames``,
    ``fifo_frames``, ``spkcache_frames`` and ``update_period_frames`` override it;
    ``batching=True`` batches concurrent jobs on one model.

    :meth:`close`, or the end of a ``with`` block, frees the model and its GPU memory at once,
    after the calls in flight and with the jobs it opened; then every call on the diarizer or
    its jobs raises :class:`~nemo_speech_cpp.InvalidArgumentError`.
    """

    def __init__(
        self,
        model: str | os.PathLike | None = None,
        *,
        device: str | int = "auto",
        preset: str | None = None,
        batching: bool = False,
        local_files_only: bool = False,
        **geometry: int,
    ) -> None:
        from . import hub

        path = hub.resolve(model, "diarization", local_files_only=local_files_only)
        super().__init__(
            os.fspath(path),
            gpu=resolve_device(device),
            preset=preset,
            batching=batching,
            **geometry,
        )

    def diarize(
        self,
        audio: AudioInput,
        sample_rate: int | None = None,
        *,
        streaming: bool = False,
        **segmentation: float,
    ) -> list[Segment]:
        """Speaker segments of a recording, sorted by start time.

        By default one full-attention pass (bounded by the model's positional limit); use
        ``streaming=True`` for long audio. Segmentation options: ``onset``, ``offset``,
        ``pad_onset``, ``pad_offset``, ``min_gap``, ``min_duration`` (seconds).
        """
        return self.job(audio, sample_rate, streaming=streaming).segments(
            _segmentation(**segmentation)
        )

    def job(
        self, audio: AudioInput, sample_rate: int | None = None, *, streaming: bool = False
    ) -> DiarizationJob:
        """A finished job, for segments under several settings or the frame probabilities."""
        samples, rate = as_samples(audio, sample_rate)
        if not streaming:
            return super().diarize(samples, rate)
        job = self.stream()
        job.push(samples, rate)
        job.finish()
        return job


def to_rttm(segments: Iterable[Segment], recording_id: str = "audio") -> str:
    """Segments as RTTM lines (speaker ids ``speaker_N``)."""
    return "".join(
        f"SPEAKER {recording_id} 1 {s.start:.3f} {s.end - s.start:.3f} <NA> <NA> "
        f"speaker_{s.speaker} <NA> <NA>\n"
        for s in segments
    )


__all__ = ["DiarizationJob", "Diarizer", "Segment", "to_rttm"]
