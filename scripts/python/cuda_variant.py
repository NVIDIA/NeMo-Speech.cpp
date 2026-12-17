#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Turn pyproject.toml into a CUDA package: nemo-speech-cpp-cu12 or nemo-speech-cpp-cu13.

Wheel tags cannot express a CUDA version, so each CUDA major is its own PyPI project. It installs
the same nemo_speech_cpp module and takes the CUDA runtime and cuBLAS from NVIDIA's pip packages
(loaded by nemo_speech_cpp/_native.py), so a system needs only the GPU driver.

    python scripts/python/cuda_variant.py 13.0     # the CUDA toolkit the wheel is built with

edits the repository's pyproject.toml and prints the new project name. Needs Python 3.11+.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"

# NVIDIA's packages for each CUDA major. The floor is the toolkit the wheel is built with: the
# libraries are compatible within a major version, newer to older builds.
_DEPENDENCIES = {
    12: ("nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12"),
    13: ("nvidia-cuda-runtime", "nvidia-cublas"),
}


def _toml_value(value: str | list[str]) -> str:
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)  # a JSON string is a TOML basic string
    return "[" + ", ".join(map(_toml_value, value)) + "]"


def _set_project_keys(text: str, values: dict[str, str | list[str]]) -> str:
    """Rewrites keys of the [project] table whatever their layout, and nothing else."""
    lines = text.splitlines(keepends=True)
    header = re.compile(r"\s*\[project\]\s*(#.*)?\s*")
    i = next((n + 1 for n, line in enumerate(lines) if header.fullmatch(line)), None)
    if i is None:
        raise SystemExit("pyproject.toml: no [project] table")
    remaining = dict(values)
    # Walk the table one statement at a time: the shortest run of lines that parses on its own,
    # so a multi-line value is never mistaken for the next table's header.
    while i < len(lines) and not lines[i].lstrip().startswith("["):
        end = i + 1
        while True:
            try:
                statement = tomllib.loads("".join(lines[i:end]))
                break
            except tomllib.TOMLDecodeError:
                if end == len(lines):
                    raise SystemExit(f"pyproject.toml: cannot parse line {i + 1}") from None
                end += 1
        key = next(iter(statement), None)
        if key in remaining:
            lines[i:end] = [f"{key} = {_toml_value(remaining.pop(key))}\n"]
            end = i + 1
        i = end
    if remaining:
        raise SystemExit(f"pyproject.toml: [project] has no {', '.join(remaining)}")

    result = "".join(lines)
    expected = tomllib.loads(text)
    expected["project"].update(values)
    if tomllib.loads(result) != expected:
        raise SystemExit("pyproject.toml: rewriting [project] would change other settings")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cuda", help="CUDA toolkit version (e.g. 13.0 or 13.0.0)")
    args = parser.parse_args()

    match = re.fullmatch(r"(\d+)\.(\d+)(?:\.\d+)?", args.cuda)
    if not match or int(match[1]) not in _DEPENDENCIES:
        raise SystemExit(f"unsupported CUDA version {args.cuda!r} (use 12.x or 13.x)")
    major = int(match[1])
    floor = f">={major}.{match[2]},<{major + 1}"

    text = _PYPROJECT.read_text(encoding="utf-8")
    project = tomllib.loads(text).get("project", {})
    missing = [key for key in ("name", "description", "dependencies") if key not in project]
    if missing:
        raise SystemExit(f"pyproject.toml: [project] has no {', '.join(missing)}")
    if re.search(r"-cu\d+$", project["name"]):
        raise SystemExit(f"pyproject.toml: {project['name']} is already a CUDA package")
    name = f"{project['name']}-cu{major}"
    extra = [f"{package}{floor}" for package in _DEPENDENCIES[major]]
    text = _set_project_keys(
        text,
        {
            "name": name,
            "description": f"{project['description']}, for NVIDIA GPUs with CUDA {major}",
            "dependencies": project["dependencies"] + extra,
        },
    )
    _PYPROJECT.write_text(text, encoding="utf-8")
    print(f"{_PYPROJECT}: {name}, CUDA {args.cuda} ({', '.join(extra)})", file=sys.stderr)
    print(name)


if __name__ == "__main__":
    main()
