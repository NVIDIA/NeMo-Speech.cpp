# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configuration helpers: config overrides and device selection."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any, Mapping

from ._native import _core


def _format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    return str(value)


def config_overrides(keys: Mapping[str, Any]) -> list[str]:
    """``{"vad.masker.onset": 0.4}`` -> ``["vad.masker.onset=0.4"]``; ``None`` values are
    skipped. Keys are those of the CLI/YAML configuration (the component prefix is optional)."""
    return [f"{key}={_format_value(value)}" for key, value in keys.items() if value is not None]


def config_file_values(config_file: str | os.PathLike | None, section: str) -> dict[str, str]:
    """The keys a CLI/server YAML file sets under ``section`` (``{"asr.model.path": ...}``), read
    by the native libraries' parser; ``{}`` without a file."""
    if not config_file:
        return {}
    return dict(_core._config_file_values(os.fspath(config_file), section))


def configured_value(
    config: Mapping[str, Any], file_values: Mapping[str, str], section: str, key: str
) -> Any:
    """The value of ``section.key`` as the native libraries apply them: ``config`` (``key`` or
    ``section.key``, the last one given) over the config file's (:func:`config_file_values`);
    ``None`` when neither sets it."""
    value: Any = file_values.get(f"{section}.{key}")
    for name, item in config.items():
        if name in (key, f"{section}.{key}") and item is not None:
            value = item
    return value


def take_model_reference(
    argument: Any,
    config: dict[str, Any],
    file_values: Mapping[str, str],
    section: str,
    key: str,
) -> Any:
    """The model reference for the path key ``section.key``: ``argument`` unless it is ``None``
    (as the CLI's ``--model`` wins over ``--asr.model.path`` and the config file), else
    :func:`configured_value`; ``None`` (the index default) when nothing names one. Removes the
    key from ``config``: the caller passes the resolved path in its place."""
    configured = configured_value(config, file_values, section, key)
    for name in (key, f"{section}.{key}"):
        config.pop(name, None)
    return configured if argument is None or argument == "" else argument


@lru_cache(maxsize=1)
def build_info() -> dict[str, Any]:
    """What this build of the native library contains (components, GPU backends, version)."""
    return json.loads(_core.build_info())


def devices() -> list[dict[str, Any]]:
    """Compute devices: name, description, type (cpu, gpu, igpu, accel), memory_free,
    memory_total, and gpu_index, the value to pass as ``device`` to select it (-1 = CPU)."""
    return list(_core.devices())


def resolve_device(device: str | int | None) -> int:
    """The library's GPU index for a device: ``"auto"`` (the first GPU when the build has a GPU
    backend, else CPU), ``"cpu"``, ``"cuda[:N]"``, ``"vulkan[:N]"``, ``"metal"``, ``"gpu[:N]"``
    (as the CLI's ``--device``) or an index (-1 = CPU)."""
    if isinstance(device, int):
        return device
    return _core._parse_device("auto" if device is None else str(device))
