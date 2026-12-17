# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Full-duplex speech-to-speech conversations with NVIDIA NemotronLabs VoiceChat."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator, Mapping

import numpy as np

from ._config import config_overrides, resolve_device
from ._native import _core
from .audio import AudioInput, as_samples
from .errors import NemoSpeechError

VoiceChatOutput = _core.VoiceChatOutput


@dataclass
class Turn:
    """What one :meth:`Conversation.talk` produced."""

    agent_text: str = ""
    user_text: str = ""
    function_calls: list[str] = field(default_factory=list)
    audio: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    sample_rate: int = 0

    def add(self, output: VoiceChatOutput) -> None:
        self.agent_text += output.text
        self.user_text += output.asr_text
        if output.function_text:
            self.function_calls.append(output.function_text)
        if len(output.audio):
            self.audio = np.concatenate([self.audio, output.audio])

    def save(self, path: str | os.PathLike) -> None:
        from .audio import write_wav

        write_wav(path, self.audio, self.sample_rate)


class Conversation:
    """One dialogue. The model listens and speaks at once: push user audio continuously
    (silence included, in real time for live audio) and play the agent audio of each output.

    Use it as a context manager, from one thread at a time. Closing its :class:`VoiceChat`
    closes it too.
    """

    def __init__(self, native: _core.VoiceChatConversation, voicechat: VoiceChat) -> None:
        self._native = native  # keeps its VoiceChat alive
        self._input_sample_rate = voicechat.input_sample_rate
        self._output_sample_rate = voicechat.output_sample_rate
        self._finished = False

    @property
    def output_sample_rate(self) -> int:
        return self._output_sample_rate

    def push(self, audio: np.ndarray, sample_rate: int | None = None) -> list[VoiceChatOutput]:
        """Buffer user audio and return the outputs now complete: one per
        :attr:`VoiceChat.samples_per_step` input samples (160 ms by default, two 80 ms model
        steps). When a step fails, the error's ``outputs`` holds those completed before it."""
        samples, rate = as_samples(audio, sample_rate or self._input_sample_rate)
        self._native.push(samples, rate)
        return self._native.drain()

    def respond(self, function_response: str | Mapping[str, Any]) -> None:
        """Answer the agent's tool call (an output's ``function_text``); the model sees it on the
        next step."""
        if not isinstance(function_response, str):
            function_response = json.dumps(function_response)
        self._native.function_response(function_response)

    def finish(self) -> list[VoiceChatOutput]:
        """No more user audio: run the buffered tail and flush."""
        if self._finished:
            return []
        self._native.finish()
        self._finished = True
        return self._native.drain()

    def stream(
        self, chunks: Iterable[np.ndarray], sample_rate: int | None = None
    ) -> Iterator[VoiceChatOutput]:
        """Push each chunk (e.g. from a microphone) and yield outputs as they are produced."""
        for chunk in chunks:
            yield from self.push(chunk, sample_rate)

    def talk(
        self,
        audio: AudioInput,
        sample_rate: int | None = None,
        *,
        listen_seconds: float = 8.0,
        chunk_ms: int = 80,
    ) -> Turn:
        """Say ``audio`` (a file, encoded bytes or samples) and then stay silent for
        ``listen_seconds`` while the agent answers; returns the turn's text and agent audio.
        When a step fails, the error's ``outputs`` holds every output of the turn before it."""
        samples, rate = as_samples(audio, sample_rate)
        silence = np.zeros(int(listen_seconds * rate), dtype=np.float32)
        signal = np.concatenate([samples, silence])
        step = max(1, rate * chunk_ms // 1000)
        turn = Turn(sample_rate=self.output_sample_rate)
        outputs: list[VoiceChatOutput] = []
        try:
            for output in self.stream(
                (signal[i : i + step] for i in range(0, len(signal), step)), rate
            ):
                outputs.append(output)
                turn.add(output)
        except NemoSpeechError as error:
            # The error holds the outputs of the push that failed; the turn's earlier pushes
            # returned theirs to this loop.
            error.outputs = [*outputs, *getattr(error, "outputs", ())]
            raise
        return turn

    def close(self) -> None:
        self._native.close()

    @property
    def closed(self) -> bool:
        """True once this conversation or its VoiceChat is closed."""
        return self._native.closed

    def __enter__(self) -> Conversation:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class VoiceChat(_core.VoiceChat):
    """A VoiceChat model serving concurrent conversations (``max_streams`` reserves capacity).

    ``model`` is a converted model directory (docs/s2s/models.md converts the checkpoint) or a
    Hugging Face repository holding one (``org/name[@revision]``). ``config`` sets the tuning
    keys of :meth:`config_help` (``{"temperature": 0.7}``); ``config_file`` reads a YAML
    ``s2s:`` section.

    The model takes much GPU memory: free it with :meth:`close` or a ``with`` block rather than
    waiting until no reference is left, which a kept exception (its traceback holds the frame
    that held the model) or a notebook's output history can delay. Closing waits for the calls
    in flight and ends the conversations it opened; every call after that, on the model or its
    conversations, raises :class:`~nemo_speech_cpp.InvalidArgumentError`.
    """

    def __init__(
        self,
        model: str | os.PathLike,
        *,
        device: str | int = "auto",
        max_streams: int | None = None,
        config: Mapping[str, Any] | None = None,
        config_file: str | os.PathLike | None = None,
        local_files_only: bool = False,
    ) -> None:
        from . import hub

        path = hub.resolve_directory(model, local_files_only=local_files_only)
        super().__init__(
            os.fspath(path),
            gpu=resolve_device(device),
            max_streams=int(max_streams or 0),
            config_file=os.fspath(config_file) if config_file else None,
            overrides=config_overrides(config or {}),
        )

    def conversation(self, system_prompt: str | None = None) -> Conversation:  # type: ignore[override]
        """Start a dialogue, optionally with a system prompt."""
        return Conversation(super().conversation(system_prompt), self)


__all__ = ["Conversation", "Turn", "VoiceChat", "VoiceChatOutput"]
