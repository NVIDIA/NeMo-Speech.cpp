# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model resolution and download for NeMo-Speech.cpp.

References work as in the native ``nemo-speech`` CLI, whose model store this module uses:

* an existing local path is used as-is and never touches the network;
* ``None`` or ``""`` selects the index default for the role;
* a repository id or alias from the pinned model index (``models/index.json``) selects that
  model's artifact for the role, at the pinned revision. It is installed into the model cache
  that the ``nemo-speech`` CLI shares (:func:`model_dir`) and verified once against the pinned
  size and SHA-256;
* any other ``org/name[@revision][:pattern]`` selects a single ``.gguf`` file from an arbitrary
  Hugging Face repository (file roles only), downloaded into the Hugging Face cache.

The native model store selects, verifies and installs indexed artifacts; this module downloads
them through ``huggingface_hub``, so ``HF_TOKEN``, ``HF_ENDPOINT`` and ``HF_HUB_OFFLINE`` apply.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import functools
import json
import os
import pathlib
import posixpath
import re
import time
from collections.abc import Sequence
from typing import Any, BinaryIO

import huggingface_hub
from huggingface_hub import constants as hf_constants
from huggingface_hub import errors as hf_errors
from huggingface_hub.utils import build_hf_headers, hf_raise_for_status
from huggingface_hub.utils import tqdm as hf_tqdm

from ._native import _core

__all__ = [
    "ROLES",
    "Artifact",
    "ModelInfo",
    "ModelNotFoundError",
    "list_models",
    "model_dir",
    "pull",
    "resolve",
    "resolve_directory",
    "resolve_file",
]

ROLES: tuple[str, ...] = tuple(_core._model_roles)
"""Artifact roles known to the model index. ``asr_encoder`` is a speech-LLM decoder's encoder
file, fetched next to it; ``draft`` is a speech-LLM draft model (``salm.dflash_path``)."""

_DIRECTORY_ROLES = frozenset(role for role, directory in _core._model_roles.items() if directory)
_LIBRARY_NAME = "nemo-speech-cpp"
_CHUNK_SIZE = 1024 * 1024
_ATTEMPTS = 3
_PULL_HINT = "run 'nemo-speech model list' or call nemo_speech_cpp.hub.list_models()"
_AUTH_HINT = (
    "if the repository is gated or private, accept its terms on huggingface.co and "
    "authenticate with 'hf auth login' or the HF_TOKEN environment variable"
)


class ModelNotFoundError(LookupError):
    """A model reference could not be resolved to a verified local file or directory."""


@dataclasses.dataclass(frozen=True)
class Artifact:
    """One materialized model artifact."""

    repo: str
    """Hugging Face repository id, e.g. ``nvidia/magpie_tts_multilingual_357m``."""
    role: str
    """One of :data:`ROLES`."""
    path: pathlib.Path
    """Local file (model roles) or directory (``tokenizer``)."""
    revision: str
    """Commit the artifact was fetched from."""


@dataclasses.dataclass(frozen=True)
class ModelInfo:
    """A model from the pinned model index."""

    repo: str
    aliases: tuple[str, ...]
    revision: str
    license: str
    license_url: str
    roles: tuple[str, ...]
    """Roles this model provides, in index order."""
    companions: tuple[str, ...]
    """Repositories that :func:`pull` fetches together with this model."""
    is_default_for: tuple[str, ...]
    """Roles for which this model is the default."""


# ---------------------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------------------


def list_models() -> list[ModelInfo]:
    """Return the models of the pinned index, in index order."""
    index = json.loads(_core._model_index_json(_index_path()))
    return [
        ModelInfo(
            repo=model["repo"],
            aliases=tuple(model["aliases"]),
            revision=model["revision"],
            license=model["license"],
            license_url=model["license_url"],
            roles=tuple(model["roles"]),
            companions=tuple(model["companions"]),
            is_default_for=tuple(model["default_for"]),
        )
        for model in index["models"]
    ]


def model_dir() -> pathlib.Path:
    """Return the model cache root shared with the native CLI (not created).

    ``NEMO_SPEECH_MODEL_DIR`` overrides the platform default:
    ``%LOCALAPPDATA%\\NeMoSpeech\\models`` on Windows, ``~/Library/Caches/NeMoSpeech/models``
    on macOS, and ``$XDG_CACHE_HOME/nemo-speech/models`` (``~/.cache/nemo-speech/models``)
    elsewhere.
    """
    return pathlib.Path(_core._model_cache_root())


def resolve(
    reference: str | os.PathLike[str] | None,
    role: str,
    *,
    local_files_only: bool = False,
    progress: bool = True,
    with_encoder: bool = True,
) -> pathlib.Path:
    """Resolve a model reference for ``role`` to a local file or directory.

    Args:
        reference: A local path, ``None``/``""`` for the index default, an index
            repository id or alias (e.g. ``"magpie"``), or ``"org/name[@revision][:pattern]"`` for a
            ``.gguf`` file in any Hugging Face repository (``pattern`` is a glob or a
            case-insensitive substring such as ``"q8_0"``).
        role: One of :data:`ROLES`. The ``tokenizer`` role resolves to a directory,
            every other role to a file.
        local_files_only: Never touch the network; only return cached artifacts.
            ``HF_HUB_OFFLINE=1`` has the same effect.
        progress: Show download progress bars and the license notice on stderr.
        with_encoder: For a speech-LLM decoder (``asr``), also fetch the encoder file it
            loads from its own directory. Pass ``False`` when another encoder is set
            (``salm.encoder_path``).

    Companions (e.g. the codec of a TTS model) are not fetched; resolve their roles
    separately or use :func:`pull`.

    Raises:
        ModelNotFoundError: The reference cannot be resolved, downloaded or verified.
        ValueError: ``role`` is not one of :data:`ROLES`.
    """
    if role not in ROLES:
        raise ValueError(f"unknown model role {role!r}; expected one of {', '.join(ROLES)}")
    directory = role in _DIRECTORY_ROLES
    kind = "directory" if directory else "file"
    text = os.fspath(reference) if reference is not None else ""
    if text:
        local = pathlib.Path(text).expanduser()
        if local.is_dir() if directory else local.is_file():
            return local.absolute()
    offline = _offline(local_files_only)
    path = _core._model_resolve(
        _index_path(), text, role, with_encoder, _fetcher(offline, progress), progress
    )
    if path is not None:
        return pathlib.Path(path)
    hf_reference = _parse_hf_reference(text)
    if hf_reference is None:
        raise ModelNotFoundError(
            f"{role} {kind} does not exist: {text} (not a local path, an indexed model "
            f"name or an 'org/name[@revision][:pattern]' Hugging Face reference; {_PULL_HINT})"
        )
    if directory:
        raise ModelNotFoundError(
            f"unknown {role} repository: {text}; the {role} {kind} is only available "
            f"from indexed models or a local path ({_PULL_HINT})"
        )
    return _resolve_hf_gguf(
        *hf_reference,
        offline=offline,
        progress=progress,
        with_encoder=with_encoder and role == "asr",
    )


def resolve_file(
    reference: str | os.PathLike[str],
    *,
    local_files_only: bool = False,
    progress: bool = True,
) -> pathlib.Path:
    """Resolve a model file that is not in the model index (translation, speech-LLM, VAD or
    punctuation models): a local path, or ``"org/name[@revision][:pattern]"`` for a ``.gguf`` file in any
    Hugging Face repository.

    Raises:
        ModelNotFoundError: The reference cannot be resolved or downloaded.
    """
    text = os.fspath(reference)
    local = pathlib.Path(text).expanduser()
    if local.is_file():
        return local.absolute()
    hf_reference = _parse_hf_reference(text)
    if hf_reference is None:
        raise ModelNotFoundError(
            f"model file does not exist: {text} (not a local path or an 'org/name[@revision][:pattern]' "
            f"Hugging Face reference)"
        )
    return _resolve_hf_gguf(*hf_reference, offline=_offline(local_files_only), progress=progress)


def resolve_directory(
    reference: str | os.PathLike[str],
    *,
    patterns: tuple[str, ...] = ("*.gguf", "*.json"),
    local_files_only: bool = False,
    progress: bool = True,
) -> pathlib.Path:
    """Resolve a model that is a directory of files (e.g. a converted VoiceChat model): a local
    directory, or ``"org/name[@revision]"`` for a Hugging Face repository, downloaded with
    :func:`huggingface_hub.snapshot_download` (only files matching ``patterns``).

    Raises:
        ModelNotFoundError: The reference cannot be resolved or downloaded.
    """
    text = os.fspath(reference)
    local = pathlib.Path(text).expanduser()
    if local.is_dir():
        return local.absolute()
    hf_reference = _parse_hf_reference(text)
    if hf_reference is None or hf_reference[1]:
        raise ModelNotFoundError(
            f"model directory does not exist: {text} (not a local directory or an "
            f"'org/name[@revision]' Hugging Face repository)"
        )
    repo, _, revision = hf_reference
    try:
        return pathlib.Path(
            huggingface_hub.snapshot_download(
                repo_id=repo,
                revision=revision,
                allow_patterns=list(patterns),
                local_files_only=_offline(local_files_only),
                tqdm_class=None if progress else _SilentTqdm,
            )
        )
    except Exception as error:
        translated = _translate_hf_error(error, repo)
        if translated is not None:
            raise translated from error
        raise ModelNotFoundError(f"cannot download {repo}: {error}") from error


def pull(
    reference: str, *, local_files_only: bool = False, progress: bool = True
) -> list[Artifact]:
    """Fetch every artifact of an indexed model and of its companions.

    This is ``nemo-speech pull``: ``pull("magpie")`` returns the TTS model, its
    tokenizer directory and the NanoCodec companion.

    Raises:
        ModelNotFoundError: ``reference`` is not an indexed repository id or alias, or an
            artifact cannot be downloaded or verified.
    """
    fetch = _fetcher(_offline(local_files_only), progress)
    return [
        Artifact(repo, role, pathlib.Path(path), revision)
        for repo, role, revision, path, _cached in _core._model_pull(
            _index_path(), reference, fetch, progress
        )
    ]


# ---------------------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------------------


def _package_dir() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent


def _index_path() -> str:
    """The model index: ``NEMO_SPEECH_MODEL_INDEX``, the package's, or a source checkout's;
    "" when none exists (the model store then reports it missing)."""
    installed = _core._model_index_path(str(_package_dir()))
    if installed:
        return installed
    # Development checkout: <repo>/python/nemo_speech_cpp -> <repo>/models/index.json.
    for parent in _package_dir().parents:
        candidate = parent / "models" / "index.json"
        if candidate.is_file() and (parent / "CMakeLists.txt").is_file():
            return str(candidate)
    return ""


def _offline(local_files_only: bool) -> bool:
    if local_files_only or getattr(hf_constants, "HF_HUB_OFFLINE", False):
        return True
    return os.environ.get("HF_HUB_OFFLINE", "").strip().upper() in ("1", "ON", "YES", "TRUE")


def _endpoint() -> str:
    return (os.environ.get("HF_ENDPOINT") or hf_constants.ENDPOINT).rstrip("/")


def _translate_hf_error(error: Exception, what: str) -> ModelNotFoundError | None:
    if isinstance(error, hf_errors.LocalEntryNotFoundError):
        return ModelNotFoundError(
            f"{what} is not in the local cache and cannot be downloaded ({error}); run "
            "'nemo-speech pull' or nemo_speech_cpp.hub.pull() while online, or check network "
            "access and HF_HUB_OFFLINE"
        )
    if isinstance(error, hf_errors.GatedRepoError):
        return ModelNotFoundError(f"{what}: access is gated; {_AUTH_HINT}")
    if isinstance(error, hf_errors.RepositoryNotFoundError):
        return ModelNotFoundError(f"{what}: repository not found; {_AUTH_HINT}")
    if isinstance(error, hf_errors.RevisionNotFoundError):
        return ModelNotFoundError(f"{what}: revision not found")
    if isinstance(error, hf_errors.EntryNotFoundError):
        return ModelNotFoundError(f"{what}: file not found in the repository")
    if isinstance(error, hf_errors.HfHubHTTPError):
        return ModelNotFoundError(f"{what}: download failed: {error}")
    return None


class _SilentTqdm(hf_tqdm):  # type: ignore[misc, valid-type]
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["disable"] = True
        super().__init__(*args, **kwargs)


# ---------------------------------------------------------------------------------------
# Indexed artifacts: the native model store's transport
# ---------------------------------------------------------------------------------------


def _fetcher(offline: bool, progress: bool) -> Any:
    """The download function the model store calls; None offline (cached artifacts only)."""
    return None if offline else functools.partial(_fetch, progress=progress)


def _fetch(
    repo: str,
    revision: str,
    filename: str,
    output: str,
    ranges: Sequence[tuple[int, int]],
    size: int,
    *,
    progress: bool,
) -> None:
    """Download ``filename`` of ``repo`` at ``revision``, or its byte ``ranges`` concatenated,
    into ``output`` (the model store's FetchRequest; it verifies and installs the result). A
    whole-file download continues the bytes ``output`` holds."""
    if _offline(False):
        raise ModelNotFoundError(
            f"{repo}/{filename} is not in the model cache and network access is disabled "
            "(HF_HUB_OFFLINE)"
        )
    url = huggingface_hub.hf_hub_url(repo, filename, revision=revision, endpoint=_endpoint())
    headers = build_hf_headers(library_name=_LIBRARY_NAME)
    headers["Accept-Encoding"] = "identity"
    what = f"{repo}/{filename}@{revision[:12]}"
    path = pathlib.Path(output)
    held = path.stat().st_size if not ranges and path.is_file() else 0
    held = held if held < size else 0
    with (
        open(path, "r+b" if held else "wb") as stream,
        hf_tqdm(
            total=size,
            initial=held,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=filename,
            disable=not progress,
        ) as bar,
    ):
        stream.seek(held)
        stream.truncate()
        for start, end in ranges or [(0, None)]:
            _fetch_part(url, headers, stream, start, end, bar, what)


def _fetch_part(
    url: str,
    headers: dict[str, str],
    stream: BinaryIO,
    start: int,
    end: int | None,
    bar: Any,
    what: str,
) -> None:
    """Append bytes ``start``..``end`` of ``url`` (``end`` None: the whole file, from ``start`` =
    0, continuing what ``stream`` already holds) to ``stream``. A failed range starts again; a
    failed whole-file download continues where it stopped."""
    origin = stream.tell() if end is not None else 0
    for attempt in range(_ATTEMPTS):
        first = start + stream.tell() - origin
        request = dict(headers)
        if end is not None or first:
            request["Range"] = f"bytes={first}-{'' if end is None else end}"
        try:
            with huggingface_hub.get_session().stream(
                "GET", url, headers=request, follow_redirects=True
            ) as response:
                _raise_for_response(response, what)
                if response.status_code != 206 and "Range" in request:
                    if end is not None:
                        raise ModelNotFoundError(
                            f"{what}: the server ignored the HTTP range request "
                            f"(status {response.status_code})"
                        )
                    bar.update(-stream.tell())  # it sent the whole file again
                    stream.seek(0)
                    stream.truncate()
                for chunk in response.iter_bytes(_CHUNK_SIZE):
                    if end is not None and stream.tell() - origin + len(chunk) > end - start + 1:
                        raise ModelNotFoundError(f"{what}: archive range is larger than expected")
                    stream.write(chunk)
                    bar.update(len(chunk))
            if end is not None and stream.tell() - origin != end - start + 1:
                raise ConnectionError(
                    f"archive range ended after {stream.tell() - origin} of {end - start + 1} bytes"
                )
            return
        except ModelNotFoundError:
            raise
        except Exception as error:
            if end is not None:
                bar.update(origin - stream.tell())
                stream.seek(origin)
                stream.truncate()
            if attempt + 1 == _ATTEMPTS:
                raise ModelNotFoundError(f"{what}: download failed: {error}") from error
            time.sleep(1.0)


def _raise_for_response(response: Any, what: str) -> None:
    if response.status_code < 400:
        return
    try:
        response.read()  # the error body of a streamed response
        hf_raise_for_status(response)
    except Exception as error:
        translated = _translate_hf_error(error, what)
        if translated is None:
            raise
        raise translated from error
    raise ModelNotFoundError(f"{what}: HTTP {response.status_code}")


# ---------------------------------------------------------------------------------------
# Arbitrary Hugging Face repositories: org/name[@revision][:pattern]
# ---------------------------------------------------------------------------------------

_SAFE = re.compile(r"[A-Za-z0-9._-]+")


def _is_repo(value: str) -> bool:
    owner, slash, name = value.partition("/")
    return bool(slash) and all(
        part not in (".", "..") and _SAFE.fullmatch(part) for part in (owner, name)
    )


def _parse_hf_reference(reference: str) -> tuple[str, str, str | None] | None:
    """``org/name[@revision][:pattern]`` -> (repo, pattern, revision or None for main)."""
    target, _, pattern = reference.partition(":")
    repo, at, revision = target.partition("@")
    if not _is_repo(repo) or (at and not revision):
        return None
    if not pattern and not at and repo.lower().endswith(".gguf"):
        return None  # A missing local file such as models/foo.gguf, not a repository.
    return repo, pattern, revision or None


def _hf_download(
    repo: str, filename: str, revision: str | None, *, offline: bool, progress: bool
) -> pathlib.Path:
    try:
        return pathlib.Path(
            huggingface_hub.hf_hub_download(
                repo_id=repo,
                filename=filename,
                revision=revision,
                endpoint=_endpoint(),
                local_files_only=offline,
                library_name=_LIBRARY_NAME,
                tqdm_class=None if progress else _SilentTqdm,
            )
        )
    except Exception as error:
        translated = _translate_hf_error(error, f"{repo}/{filename}")
        if translated is None:
            raise
        raise translated from error


def _select_gguf(repo: str, files: list[str], pattern: str) -> str:
    ggufs = sorted(name for name in files if name.lower().endswith(".gguf"))
    if not ggufs:
        raise ModelNotFoundError(f"{repo} contains no .gguf files")
    lowered = pattern.lower()
    if not pattern:
        matches = ggufs
    elif any(char in pattern for char in "*?["):
        matches = [
            name
            for name in ggufs
            if fnmatch.fnmatchcase(name.lower(), lowered)
            or fnmatch.fnmatchcase(name.rsplit("/", 1)[-1].lower(), lowered)
        ]
    else:
        matches = [name for name in ggufs if lowered in name.rsplit("/", 1)[-1].lower()]
        exact = [name for name in matches if name.rsplit("/", 1)[-1].lower() == lowered]
        matches = exact or matches
    if len(matches) == 1:
        return matches[0]
    shown = "\n  ".join(matches or ggufs)
    if not matches:
        raise ModelNotFoundError(
            f"no .gguf file in {repo} matches {pattern!r}; available files:\n  {shown}"
        )
    raise ModelNotFoundError(
        f"{len(matches)} .gguf files in {repo} match {pattern or 'the reference'}; choose one "
        f"with '{repo}:<pattern>' (a glob or a substring such as q8_0):\n  {shown}"
    )


def _hf_repo_folder(repo: str) -> pathlib.Path:
    return pathlib.Path(hf_constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))


def _is_commit(revision: str) -> bool:
    return re.fullmatch(r"[0-9a-f]{40}", revision) is not None


def _read_small(path: pathlib.Path, limit: int) -> str | None:
    try:
        if not path.is_file() or path.stat().st_size > limit:
            return None
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _cache_ref(repo: str, revision: str, commit: str) -> None:
    """Record that ``revision`` (a branch or tag) is ``commit`` in the cache's ``refs/``, as
    huggingface_hub does for downloads by branch or tag: files fetched at the pinned commit are
    then found offline by the revision too."""
    relative = pathlib.PurePosixPath(revision)
    if _is_commit(revision) or relative.is_absolute() or ".." in relative.parts:
        return
    ref = _hf_repo_folder(repo) / "refs" / relative
    if (_read_small(ref, 256) or "").strip() == commit:
        return
    try:  # A read-only cache only loses offline lookups.
        ref.parent.mkdir(parents=True, exist_ok=True)
        temporary = ref.with_name(ref.name + ".tmp")
        temporary.write_text(commit, encoding="utf-8")
        os.replace(temporary, ref)
    except OSError:
        pass


def _list_cached_repo_files(repo: str, revision: str | None = None) -> tuple[str, list[str]] | None:
    """Files of the cached snapshot of ``repo`` at ``revision`` (a commit, branch or tag;
    ``main`` by default) for offline mode."""
    folder = _hf_repo_folder(repo)
    if revision and _is_commit(revision):
        commit = revision
    else:
        commit = _read_small(folder / "refs" / (revision or "main"), 256)
    if not commit:
        return None
    snapshot = folder / "snapshots" / commit.strip()
    if not snapshot.is_dir():
        return None
    files = [
        path.relative_to(snapshot).as_posix() for path in snapshot.rglob("*") if path.is_file()
    ]
    return commit.strip(), files


def _list_repo_files(repo: str, revision: str | None = None) -> tuple[str, list[str]]:
    """Return the commit and file list of ``repo`` at ``revision`` (``main`` by default)."""
    info = huggingface_hub.HfApi(endpoint=_endpoint(), library_name=_LIBRARY_NAME).model_info(
        repo, revision=revision
    )
    return str(info.sha), [sibling.rfilename for sibling in info.siblings or []]


def _resolve_hf_gguf(
    repo: str,
    pattern: str,
    revision: str | None,
    *,
    offline: bool,
    progress: bool,
    with_encoder: bool = True,
) -> pathlib.Path:
    listing = None
    if not offline:
        try:
            listing = _list_repo_files(repo, revision)
        except Exception as error:
            translated = _translate_hf_error(error, repo)
            if translated is not None and not isinstance(error, hf_errors.LocalEntryNotFoundError):
                raise translated from error
            listing = _list_cached_repo_files(repo, revision)  # Network failure: try the cache.
            if listing is None:
                raise ModelNotFoundError(f"cannot list files of {repo}: {error}") from error
    else:
        listing = _list_cached_repo_files(repo, revision)
        if listing is None:
            raise ModelNotFoundError(
                f"{repo} is not in the Hugging Face cache and network access is disabled "
                "(local_files_only or HF_HUB_OFFLINE)"
            )
    requested = revision or "main"
    revision, files = listing
    filename = _select_gguf(repo, files, pattern)
    path = _hf_download(repo, filename, revision, offline=offline, progress=progress)
    if not offline:  # Downloads by commit leave no refs/<branch or tag>.
        _cache_ref(repo, requested, revision)
    # A speech-LLM (SALM) decoder names the encoder file that must sit next to it; fetch it from
    # the same revision so it lands in the same snapshot directory.
    companion = _core._salm_encoder_file(os.fspath(path)) if with_encoder else ""
    if companion:
        encoder = _companion_path(repo, filename, companion)
        if encoder != filename and encoder in files:
            _hf_download(repo, encoder, revision, offline=offline, progress=progress)
    return path


def _companion_path(repo: str, filename: str, companion: str) -> str:
    """The repository path of a file that ``filename`` names next to itself (joined to its
    directory, as the native loader does)."""
    joined = posixpath.normpath(posixpath.join(posixpath.dirname(filename), companion))
    if (
        posixpath.isabs(companion)
        or pathlib.PureWindowsPath(companion).drive
        or joined == ".."
        or joined.startswith("../")
    ):
        raise ModelNotFoundError(
            f"{repo}/{filename} names an encoder file outside the repository: {companion!r}"
        )
    return joined
