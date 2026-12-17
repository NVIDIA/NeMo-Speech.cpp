# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Locates and imports the native extension and the bundled native tools."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import platform
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent

try:  # written by python/CMakeLists.txt
    from ._build_config import CUDA_MAJOR
except ImportError:  # pragma: no cover - a source tree without a build
    CUDA_MAJOR = None

# The CUDA libraries of NVIDIA's pip packages (nvidia-cuda-runtime, nvidia-cublas), which the
# CUDA packages (nemo-speech-cpp-cu12, -cu13) depend on: (directory under site-packages/nvidia,
# file), in load order.
_WIN_CU13 = f"cu13/bin/{'arm64' if platform.machine() == 'ARM64' else 'x86_64'}"
_CUDA_LIBRARIES = {
    ("linux", 12): (
        ("cuda_runtime/lib", "libcudart.so.12"),
        ("cublas/lib", "libcublasLt.so.12"),
        ("cublas/lib", "libcublas.so.12"),
    ),
    ("linux", 13): (
        ("cu13/lib", "libcudart.so.13"),
        ("cu13/lib", "libcublasLt.so.13"),
        ("cu13/lib", "libcublas.so.13"),
    ),
    ("win32", 12): (
        ("cuda_runtime/bin", "cudart64_12.dll"),
        ("cublas/bin", "cublasLt64_12.dll"),
        ("cublas/bin", "cublas64_12.dll"),
    ),
    ("win32", 13): (
        (_WIN_CU13, "cudart64_13.dll"),
        (_WIN_CU13, "cublasLt64_13.dll"),
        (_WIN_CU13, "cublas64_13.dll"),
    ),
}


def _nvidia_roots() -> list[Path]:
    try:
        spec = importlib.util.find_spec("nvidia")
    except (ImportError, ValueError):
        return []
    return [Path(p) for p in spec.submodule_search_locations or []] if spec else []


def _find_cuda_libraries() -> list[Path]:
    system = (
        "win32" if sys.platform == "win32" else "linux" if sys.platform.startswith("linux") else ""
    )
    wanted = _CUDA_LIBRARIES.get((system, CUDA_MAJOR), ())
    roots = _nvidia_roots() if wanted else []
    found = []
    for subdir, name in wanted:
        for root in roots:
            if (root / subdir / name).is_file():
                found.append(root / subdir / name)
                break
    return found


CUDA_LIBRARIES = _find_cuda_libraries()


def cuda_library_dirs() -> list[str]:
    """Directories of the NVIDIA pip CUDA libraries this install uses (empty when the CUDA
    libraries come from the system, or for a build without CUDA)."""
    return list(dict.fromkeys(str(p.parent) for p in CUDA_LIBRARIES))


if sys.platform == "win32":  # the C libraries are DLLs in bin/, which the loader must search
    for _dir in (PACKAGE_DIR / "bin", PACKAGE_DIR / "lib", *map(Path, cuda_library_dirs())):
        if _dir.is_dir():
            os.add_dll_directory(str(_dir))
else:
    # Load them by path first: the extension's libraries then resolve libcudart / libcublas to
    # these, without LD_LIBRARY_PATH. Without them, the system loader looks (a CUDA toolkit).
    for _library in CUDA_LIBRARIES:
        try:
            ctypes.CDLL(str(_library), mode=ctypes.RTLD_GLOBAL)
        except OSError:  # a broken install: leave it to the system loader
            pass

try:
    from . import _core  # noqa: E402
except ImportError as exc:  # pragma: no cover - only for broken installs
    hint = ""
    if CUDA_MAJOR and not CUDA_LIBRARIES and ("libcu" in str(exc) or "DLL" in str(exc)):
        hint = (
            f" This is a CUDA {CUDA_MAJOR} build: it needs an NVIDIA driver and the CUDA runtime "
            "and cuBLAS, from NVIDIA's pip packages (installed with nemo-speech-cpp-cu"
            f"{CUDA_MAJOR}) or a CUDA {CUDA_MAJOR} toolkit."
        )
    raise ImportError(
        "nemo_speech_cpp could not load its native extension. Reinstall the package "
        "(pip install --force-reinstall nemo-speech-cpp) or, for a source build, check that "
        f"the build completed.{hint} Cause: {exc}"
    ) from exc


def native_cli() -> Path | None:
    """The bundled native ``nemo-speech`` executable, if this install has one."""
    name = "nemo-speech.exe" if sys.platform == "win32" else "nemo-speech"
    override = os.environ.get("NEMO_SPEECH_NATIVE_CLI")
    if override:
        return Path(override)
    candidate = PACKAGE_DIR / "bin" / name
    return candidate if candidate.is_file() else None


def native_cli_environment() -> dict[str, str]:
    """The environment for running the native CLI: it loads the same CUDA libraries."""
    env = dict(os.environ)
    dirs = cuda_library_dirs()
    if dirs:
        var = "PATH" if sys.platform == "win32" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join([*dirs, *filter(None, [env.get(var)])])
    return env
