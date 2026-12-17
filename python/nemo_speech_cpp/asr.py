# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Speech recognition: offline files, streams, word timestamps, speakers, speech-LLMs."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

from ._config import (
    config_file_values,
    config_overrides,
    configured_value,
    resolve_device,
    take_model_reference,
)
from ._native import _core
from .audio import AudioInput, as_samples

Word = _core.Word
Result = _core.Result
CancelToken = _core.CancelToken

BoostSpec = Sequence[str] | Mapping[str, float] | Sequence[tuple[Sequence[str], float]] | None


def _boost(boost: BoostSpec, default: float) -> list[tuple[list[str], float]]:
    """Word boosting in any of: ["phrase", ...], {"phrase": weight}, [(["phrases"], weight)]."""
    if not boost:
        return []
    if isinstance(boost, Mapping):
        return [([str(p)], float(w)) for p, w in boost.items()]
    items = list(boost)
    if all(isinstance(p, str) for p in items):
        return [([str(p) for p in items], float(default))]
    return [([str(p) for p in phrases], float(w)) for phrases, w in items]


def _request(options: dict[str, Any]) -> dict[str, Any]:
    """The request options for the native layer, which starts from the library defaults: adds
    the conveniences of this package (punctuation on, word timestamps with ``diarize``, the
    :data:`BoostSpec` forms of ``boost`` with ``boost_weight``)."""
    options.setdefault("punctuation", True)
    if options.get("diarize"):
        options["word_timestamps"] = True
    if "boost" in options or "boost_weight" in options:
        options["boost"] = _boost(options.pop("boost", None), options.pop("boost_weight", 4.0))
    return options


@dataclass
class Transcript:
    """A complete recording's transcript, as the ``nemo-speech`` CLI outputs it."""

    text: str = ""
    words: list[Word] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    duration: float = 0.0
    confidence: float = 0.0
    #: False when a speech-LLM could not align every word: ``text`` has words ``words`` lacks.
    words_cover_text: bool = True
    #: Speech-LLM details (alignment, diarization turns, usage).
    details: dict[str, Any] | None = None

    def render(self, format: str) -> str:
        """``"srt"``, ``"vtt"`` or ``"turns"``, as the CLI. ``"turns"`` is the CLI's text output:
        speaker-labelled paragraphs, or the plain text when no word has a speaker or a speech-LLM
        could not align every word (turns of the aligned words would drop the others)."""
        if format in ("turns", "speaker_turns", "text") and not (
            self.words_cover_text and any(word.speaker > 0 for word in self.words)
        ):
            return f"{self.text}\n" if self.text else ""
        return _core.render(self.words, format, self.text, int(round(self.duration * 1000)))

    def to_srt(self) -> str:
        return self.render("srt")

    def to_vtt(self) -> str:
        return self.render("vtt")

    def to_speaker_turns(self) -> str:
        return self.render("turns")

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serializable form."""
        return {
            "text": self.text,
            "duration": self.duration,
            "confidence": self.confidence,
            "languages": list(self.languages),
            "words_cover_text": self.words_cover_text,
            "words": [
                {
                    "word": w.text,
                    "display": w.display,
                    "start": w.start,
                    "end": w.end,
                    "confidence": w.confidence,
                    "speaker": w.speaker or None,
                    "joins_previous": w.joins_previous,
                }
                for w in self.words
            ],
            **({"details": self.details} if self.details is not None else {}),
        }

    def __str__(self) -> str:
        return self.text


def _transcript(result: Result) -> Transcript:
    """The transcript of an offline recognition's single final result."""
    details = json.loads(result.details_json) if result.details_json else None
    transcript = Transcript(
        duration=result.audio_processed,
        details=details,
        words_cover_text=not (details and details.get("unaligned_words", 0) > 0),
    )
    if result.alternative_count:
        transcript.text = result.transcript(0)
        transcript.words = result.words(0)
        transcript.languages = result.languages(0)
        transcript.confidence = result.confidence(0)
    return transcript


class Stream:
    """A streaming recognition. Push audio as it arrives and read results as they are ready.

    Use it as a context manager (it closes itself) and from one thread at a time. Closing its
    :class:`Recognizer` closes it too.
    """

    def __init__(self, native: _core.Stream, recognizer: Recognizer) -> None:
        self._native = native  # keeps its recognizer alive
        self._sample_rate = recognizer.sample_rate
        self._finished = False

    def push(self, audio: np.ndarray, sample_rate: int | None = None) -> list[Result]:
        """Buffer samples and return every result now available."""
        samples, rate = as_samples(audio, sample_rate or self._sample_rate)
        self._native.push(samples, rate)
        return self.drain()

    def drain(self) -> list[Result]:
        """Every result available without more audio."""
        results = []
        while (result := self._native.next()) is not None:
            results.append(result)
        return results

    def force_endpoint(self) -> list[Result]:
        """End the current utterance now; returns the results it produced."""
        self._native.force_endpoint()
        return self.drain()

    def finish(self) -> list[Result]:
        """No more audio: flush and return the remaining results, ending with the last final."""
        if not self._finished:
            self._native.finish()
            self._finished = True
        return self.drain()

    @property
    def stable_speaker_time(self) -> float:
        """Audio time (s) before which speaker labels no longer change (live diarization)."""
        return self._native.stable_speaker_time

    def refresh_speakers(self, result: Result) -> None:
        """Retag a final's words with the diarizer's latest labels."""
        self._native.refresh_speakers(result)

    def close(self) -> None:
        self._native.close()

    @property
    def closed(self) -> bool:
        """True once this stream or its recognizer is closed."""
        return self._native.closed

    def __enter__(self) -> Stream:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class Recognizer(_core.Recognizer):
    """A speech recognizer for one model; thread-safe, so share it across threads.

    :meth:`close`, or the end of a ``with`` block, frees the model and its GPU memory at once;
    otherwise that waits until no reference is left, and a kept exception (its traceback holds
    the frame that held the recognizer) or a notebook's output history can hold one. Closing
    waits for the calls in flight and closes the streams it opened; every call after that, on the
    recognizer or its streams, raises :class:`~nemo_speech_cpp.InvalidArgumentError`. An
    ``on_text`` callback cannot close its own recognizer (that raises): close it once the call
    returns.

    ``model`` is a local GGUF path, a model name or Hugging Face repo from the model index
    (``nemotron-3.5``, ``nvidia/parakeet-tdt-0.6b-v3``), any ``org/repo:pattern`` Hugging Face
    reference, or ``None`` for the default model. Downloads go through ``huggingface_hub``.

    ``config`` sets any key of docs/asr/configuration.md (``{"vad.masker.onset": 0.4}``); the
    keyword arguments are shortcuts for the common ones. ``config_file`` reads the ``asr:``
    section of a CLI/server YAML file. A model path set there (``model.path``,
    ``diar.model_path``; ``config`` over ``config_file``) takes any reference ``model`` does and
    replaces the default model; the ``model`` and ``diarization_model`` arguments win over both,
    as the CLI's ``--model`` does.
    """

    def __init__(
        self,
        model: str | os.PathLike | None = None,
        *,
        device: str | int = "auto",
        threads: int | None = None,
        diarization_model: str | os.PathLike | bool | None = None,
        diarization_preset: str | None = None,
        vad_model: str | os.PathLike | None = None,
        pnc_model: str | os.PathLike | None = None,
        itn_dir: str | os.PathLike | None = None,
        profanity_list: str | os.PathLike | None = None,
        endpointing: bool | None = None,
        batching: bool | Mapping[str, Any] | None = None,
        speech_llm_encoder: str | os.PathLike | None = None,
        config: Mapping[str, Any] | None = None,
        config_file: str | os.PathLike | None = None,
        local_files_only: bool = False,
    ) -> None:
        from . import hub

        config = dict(config or {})
        file_values = config_file_values(config_file, "asr")
        # The model that config or config_file names, if any, replaces the default: resolve only
        # the model that will load.
        reference = take_model_reference(model, config, file_values, "asr", "model.path")
        encoder = speech_llm_encoder or configured_value(
            config, file_values, "asr", "salm.encoder_path"
        )
        model_path = hub.resolve(
            reference, "asr", local_files_only=local_files_only, with_encoder=not encoder
        )
        # A speech-LLM draft model may be named by its index alias (e.g.
        # "nemotron-transcribe-dflash2"), as with the CLI's --asr.salm.dflash_path.
        for key in ("salm.dflash_path", "asr.salm.dflash_path"):
            if config.get(key):
                config[key] = hub.resolve(config[key], "draft", local_files_only=local_files_only)
        keys: dict[str, Any] = {}
        if threads:
            keys["backend.threads"] = threads
        diarization = take_model_reference(
            None if diarization_model is True else diarization_model or None,
            config,
            file_values,
            "asr",
            "diar.model_path",
        )
        if diarization_model or diarization:
            keys["diar.model_path"] = hub.resolve(
                diarization, "diarization", local_files_only=local_files_only
            )
        if diarization_preset:
            keys["diar.preset"] = diarization_preset
        if vad_model:
            keys["vad.model_path"] = hub.resolve_file(vad_model, local_files_only=local_files_only)
        if pnc_model:
            keys["postproc.pnc_model_path"] = hub.resolve_file(
                pnc_model, local_files_only=local_files_only
            )
        if itn_dir:
            keys["postproc.itn_model_dir"] = itn_dir
        if profanity_list:
            keys["postproc.profanity_list_path"] = profanity_list
        if endpointing is not None:
            keys["endpointing.enable"] = endpointing
        if batching is not None:
            if isinstance(batching, Mapping):
                keys["batching.enabled"] = True
                keys.update({f"batching.{k}": v for k, v in batching.items()})
            else:
                keys["batching.enabled"] = batching
        if speech_llm_encoder:
            keys["salm.encoder_path"] = hub.resolve_file(
                speech_llm_encoder, local_files_only=local_files_only
            )
        keys.update(config)
        super().__init__(
            os.fspath(model_path),
            gpu=resolve_device(device),
            config_file=os.fspath(config_file) if config_file else None,
            overrides=config_overrides(keys),
        )

    # ---- offline ----

    def recognize(
        self, audio: AudioInput, sample_rate: int | None = None, **options: Any
    ) -> Result:
        """Decode a complete utterance and return its single final :class:`Result`.

        ``audio`` is a file path, encoded file bytes, or samples with ``sample_rate``. Options:
        ``language``, ``word_timestamps``, ``punctuation`` (default True), ``verbatim``,
        ``profanity_filter``, ``max_alternatives``, ``diarize``, ``boost`` (phrases to favor),
        ``boost_weight``, and for speech-LLMs ``task`` ("translate"), ``target_language``,
        ``instructions``, ``temperature``, ``seed`` and ``on_text`` (streams the generated
        text). ``cancel`` takes a :class:`CancelToken`.
        """
        samples, rate = as_samples(audio, sample_rate)
        return super().recognize(samples, rate, **_request(options))

    def transcribe(
        self, audio: AudioInput, sample_rate: int | None = None, **options: Any
    ) -> Transcript:
        """Recognize a complete recording into a :class:`Transcript` (text, words, subtitles).

        Word timestamps are on by default here (``word_timestamps=False`` turns them off).
        """
        options.setdefault("word_timestamps", self.supports_word_timestamps)
        return _transcript(self.recognize(audio, sample_rate, **options))

    # ---- streaming ----

    def stream(self, **options: Any) -> Stream:
        """Start a streaming recognition (same options as :meth:`recognize`, plus
        ``interim_results`` (default True) and ``interim_words``)."""
        return Stream(super().stream(**_request(options)), self)

    def transcribe_stream(
        self,
        chunks: Iterable[np.ndarray],
        sample_rate: int | None = None,
        **options: Any,
    ) -> Iterator[Result]:
        """Feed an iterable of sample chunks (e.g. from a microphone) and yield results as
        they become available, ending with the final of the last utterance."""
        with self.stream(**options) as stream:
            for chunk in chunks:
                yield from stream.push(chunk, sample_rate)
            yield from stream.finish()

    def stream_file(
        self, audio: AudioInput, sample_rate: int | None = None, chunk_ms: int = 160, **options: Any
    ) -> Iterator[Result]:
        """Run a recording through the streaming recognizer in ``chunk_ms`` pieces (as
        ``nemo-speech transcribe --stream``) and yield its results."""
        samples, rate = as_samples(audio, sample_rate)
        step = max(1, rate * chunk_ms // 1000)
        return self.transcribe_stream(
            (samples[i : i + step] for i in range(0, len(samples), step)), rate, **options
        )


def render(
    words: Sequence[Word], format: str, *, fallback_text: str = "", duration: float = 0.0
) -> str:
    """Render words as ``"srt"``, ``"vtt"`` or speaker ``"turns"`` exactly as the CLI does."""
    return _core.render(list(words), format, fallback_text, int(round(duration * 1000)))


__all__ = ["CancelToken", "Recognizer", "Result", "Stream", "Transcript", "Word", "render"]
