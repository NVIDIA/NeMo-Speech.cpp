# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Text-to-speech with MagpieTTS and the NeMo NanoCodec."""

from __future__ import annotations

import os
import queue
import threading
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from ._config import config_file_values, config_overrides, resolve_device, take_model_reference
from ._native import _core
from .audio import wav_bytes, write_wav

PreparedSynthesis = _core.PreparedSynthesis


@dataclass
class Audio:
    """Synthesized speech: mono int16 samples at ``sample_rate``, plus timing statistics."""

    samples: np.ndarray
    sample_rate: int
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate if self.sample_rate else 0.0

    def to_float(self) -> np.ndarray:
        """float32 samples in [-1, 1)."""
        return self.samples.astype(np.float32) / np.float32(32768.0)

    def save(self, path: str | os.PathLike) -> None:
        """Write a 16-bit PCM WAV file."""
        write_wav(path, self.samples, self.sample_rate)

    def to_wav(self) -> bytes:
        return wav_bytes(self.samples, self.sample_rate)

    def _repr_html_(self) -> str:  # notebooks: an inline player
        import base64

        data = base64.b64encode(self.to_wav()).decode("ascii")
        return f'<audio controls src="data:audio/wav;base64,{data}"></audio>'


class Synthesizer(_core.Synthesizer):
    """A MagpieTTS synthesizer; thread-safe.

    :meth:`close`, or the end of a ``with`` block, frees the models and their GPU memory at
    once, after the calls in flight; then every call raises
    :class:`~nemo_speech_cpp.InvalidArgumentError`. Prepared requests stay readable.

    ``model`` is a path to the Magpie GGUF, an index name (``magpie``) or ``None`` for the
    default; the codec and tokenizer come from the model index unless given. ``device="cpu"``
    keeps both models on the CPU; otherwise they run on the first GPU when the build has one
    (MagpieTTS selects no other GPU). ``config`` sets any ``tts.*`` key of
    docs/tts/configuration.md; ``config_file`` reads the ``tts:`` section of a CLI/server YAML
    file. A model set there (``magpie-model``, ``codec-model``, ``tokenizer-model-dir``;
    ``config`` over ``config_file``) replaces the default for its role, and the arguments win
    over both.
    """

    def __init__(
        self,
        model: str | os.PathLike | None = None,
        *,
        codec_model: str | os.PathLike | None = None,
        tokenizer_dir: str | os.PathLike | None = None,
        text_normalizer_dir: str | os.PathLike | None = None,
        language: str | None = None,
        voice: str | None = None,
        device: str | int = "auto",
        threads: int | None = None,
        config: Mapping[str, Any] | None = None,
        config_file: str | os.PathLike | None = None,
        local_files_only: bool = False,
    ) -> None:
        from . import hub

        config = dict(config or {})
        file_values = config_file_values(config_file, "tts")

        def resolve(argument: Any, key: str, role: str) -> str:
            # The model that config or config_file names, if any, replaces the default.
            reference = take_model_reference(argument, config, file_values, "tts", key)
            return os.fspath(hub.resolve(reference, role, local_files_only=local_files_only))

        keys: dict[str, Any] = {}
        gpu = resolve_device(device)
        if gpu < 0:
            keys["tts.magpie-cpu"] = True
            keys["tts.codec-cpu"] = True
        elif gpu > 0:
            raise ValueError("MagpieTTS runs on the first GPU or the CPU")
        if threads:
            keys["tts.threads"] = threads
        magpie = resolve(model, "magpie-model", "tts")
        codec = resolve(codec_model, "codec-model", "codec")
        tokenizer = resolve(tokenizer_dir, "tokenizer-model-dir", "tokenizer")
        keys.update(config)
        super().__init__(
            magpie,
            codec,
            tokenizer_dir=tokenizer,
            text_normalizer_dir=os.fspath(text_normalizer_dir) if text_normalizer_dir else None,
            default_language=language,
            default_voice=voice,
            config_file=os.fspath(config_file) if config_file else None,
            overrides=config_overrides(keys),
        )

    def synthesize(self, text: str, **options: Any) -> Audio:  # type: ignore[override]
        """Synthesize ``text``. Options: ``language``, ``voice`` (name or speaker index),
        ``seed``, ``steps``, ``top_k``, ``temperature``, ``cfg_scale``, ``sample_rate``."""
        samples, stats = super().synthesize(text, None, **options)
        return Audio(samples, int(stats["sample_rate"]), stats)

    def stream(self, text: str, **options: Any) -> Iterator[np.ndarray]:
        """Yield int16 audio chunks as they are synthesized (first audio after a fraction of
        the full time). Stopping the iteration early cancels the synthesis."""
        chunks: queue.Queue[Any] = queue.Queue()
        stop = threading.Event()
        done = object()

        def on_pcm(pcm: bytes) -> bool:
            if stop.is_set():
                return False
            chunks.put(np.frombuffer(pcm, dtype="<i2").copy())
            return True

        def worker() -> None:
            try:
                super(Synthesizer, self).synthesize(text, on_pcm, **options)
                chunks.put(done)
            except BaseException as exc:  # noqa: BLE001 - re-raised in the consumer
                chunks.put(exc)

        thread = threading.Thread(target=worker, name="nemo-speech-tts", daemon=True)
        thread.start()
        try:
            while (item := chunks.get()) is not done:
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()  # an early close cancels the synthesis
            thread.join()

    def prepare(self, text: str, **options: Any) -> PreparedSynthesis:  # type: ignore[override]
        """Normalize and tokenize ``text`` without synthesizing; inspect ``processed_text`` and
        ``tokens``, then pass it to :meth:`synthesize_prepared` (any number of times)."""
        return super().prepare(text, **options)

    def synthesize_prepared(self, prepared: PreparedSynthesis) -> Audio:  # type: ignore[override]
        samples, stats = super().synthesize_prepared(prepared, None)
        return Audio(samples, int(stats["sample_rate"]), stats)

    def synthesize_tokens(self, tokens: Sequence[int], **options: Any) -> Audio:  # type: ignore[override]
        """Synthesize pre-tokenized Magpie text tokens as one chunk. Options as for
        :meth:`synthesize` except ``language``: the tokens are already in one."""
        if "language" in options:
            raise TypeError("synthesize_tokens() takes no language: tokens are already in one")
        samples, stats = super().synthesize_tokens(list(tokens), None, **options)
        return Audio(samples, int(stats["sample_rate"]), stats)

    def save(self, text: str, path: str | os.PathLike, **options: Any) -> Audio:
        """Synthesize ``text`` into a WAV file and return the audio."""
        audio = self.synthesize(text, **options)
        audio.save(path)
        return audio


__all__ = ["Audio", "PreparedSynthesis", "Synthesizer"]
