# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Text translation with Riva Translate models (llama.cpp decoder)."""

from __future__ import annotations

import os
from typing import Any, Mapping, Sequence, overload

from ._config import config_overrides, resolve_device
from ._native import _core


class Translator(_core.Translator):
    """A text translator; thread-safe (``contexts`` sets how many requests decode at once).

    ``model`` is a local GGUF or an ``org/name[@revision][:pattern]`` Hugging Face reference. ``config``
    sets any ``nmt.*`` key of docs/nmt/configuration.md.

    :meth:`close`, or the end of a ``with`` block, frees the model and its GPU memory at once,
    after the translations in flight; then every call raises
    :class:`~nemo_speech_cpp.InvalidArgumentError`.
    """

    def __init__(
        self,
        model: str | os.PathLike,
        *,
        device: str | int = "auto",
        context_length: int | None = None,
        max_new_tokens: int | None = None,
        contexts: int | None = None,
        config: Mapping[str, Any] | None = None,
        config_file: str | os.PathLike | None = None,
        local_files_only: bool = False,
    ) -> None:
        from . import hub

        path = hub.resolve_file(model, local_files_only=local_files_only)
        super().__init__(
            os.fspath(path),
            gpu=resolve_device(device),
            n_ctx=int(context_length or 0),
            max_new_tokens=int(max_new_tokens or 0),
            contexts=int(contexts or 0),
            config_file=os.fspath(config_file) if config_file else None,
            overrides=config_overrides(config or {}),
        )

    @overload
    def translate(self, text: str, source_language: str, target_language: str) -> str: ...
    @overload
    def translate(
        self, text: Sequence[str], source_language: str, target_language: str
    ) -> list[str]: ...

    def translate(self, text, source_language, target_language):  # type: ignore[override]
        """Translate one string or a batch (two-letter codes such as ``"en"``/``"de"``)."""
        if isinstance(text, str):
            return super().translate([text], source_language, target_language)[0]
        return super().translate(list(text), source_language, target_language)


__all__ = ["Translator"]
