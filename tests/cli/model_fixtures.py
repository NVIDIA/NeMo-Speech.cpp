# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Synthetic models, model indexes and a local Hugging Face endpoint for the model-store tests of
the native CLI (tests/cli/model_store_test.py) and of the Python package
(python/tests/test_hub.py)."""

from __future__ import annotations

import hashlib
import http.server
import io
import struct
import tarfile
import threading
import urllib.parse
from typing import Any


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def gguf(**strings: str) -> bytes:
    """A GGUF v3 file with no tensors and string metadata, e.g. a speech-LLM decoder header that
    names its encoder file: gguf(**{"nemo_speech.speech_model": "encoder.gguf"})."""

    def text(item: str) -> bytes:
        return struct.pack("<Q", len(item.encode())) + item.encode()

    data = b"GGUF" + struct.pack("<IQQ", 3, 0, len(strings))
    for key, value in strings.items():
        data += text(key) + struct.pack("<I", 8) + text(value)
    return data + b"\0" * (-len(data) % 32)


def nemo_archive(
    head: dict[str, bytes], tail: dict[str, bytes] | None = None, weights: int = 4096
) -> tuple[bytes, list[dict[str, Any]], bytes]:
    """A .nemo-like TAR with PAX headers (as .nemo files have): the `head` members, model weights
    of `weights` bytes, then the `tail` members. Returns the archive, the ranges of a tar-ranges
    artifact that skip the weights, and the bytes those ranges select (the artifact)."""
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.PAX_FORMAT) as archive:
        members = [*head.items(), ("model_weights.ckpt", b"x" * weights), *(tail or {}).items()]
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 1_700_000_000
            info.pax_headers = {"mtime": "1700000000.25"}
            archive.addfile(info, io.BytesIO(data))
    data = stream.getvalue()
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        infos = archive.getmembers()
    position = [info.name for info in infos].index("model_weights.ckpt")
    ranges: list[dict[str, Any]] = [
        {"start": 0, "end": infos[position].offset_data - 1, "stop_before": "model_weights.ckpt"}
    ]
    if position + 1 < len(infos):
        ranges.append({"start": infos[position + 1].offset, "end": len(data) - 1})
    selected = b"".join(data[item["start"] : item["end"] + 1] for item in ranges)
    return data, ranges, selected


def file_artifact(role: str, filename: str, payload: bytes, digest: str | None = None) -> dict:
    return {
        "role": role,
        "type": "file",
        "filename": filename,
        "size": len(payload),
        "sha256": digest or sha256(payload),
    }


def members(files: dict[str, bytes]) -> list[dict[str, Any]]:
    return [
        {"name": name, "size": len(data), "sha256": sha256(data)}
        for name, data in sorted(files.items())
    ]


def prefix_artifact(filename: str, archive: bytes, files: dict[str, bytes], **extra: Any) -> dict:
    """A tokenizer directory: the members `files` of the archive up to its model weights."""
    return {
        "role": "tokenizer",
        "type": "tar-prefix",
        "filename": filename,
        "directory": "tokenizer",
        "size": len(archive),
        "range_end": len(archive) - 1,
        "sha256": sha256(archive),
        "stop_before": "model_weights.ckpt",
        "members": members(files),
        **extra,
    }


def ranges_artifact(
    filename: str, ranges: list[dict[str, Any]], selected: bytes, files: dict[str, bytes]
) -> dict:
    """A tokenizer directory: the members `files` of the archive `ranges` (nemo_archive())."""
    return {
        "role": "tokenizer",
        "type": "tar-ranges",
        "filename": filename,
        "directory": "tokenizer",
        "size": len(selected),
        "sha256": sha256(selected),
        "ranges": ranges,
        "members": members(files),
    }


def model_entry(
    repo: str, revision: str, aliases: list[str], artifacts: list[dict], companions=()
) -> dict:
    return {
        "repo": repo,
        "aliases": list(aliases),
        "revision": revision,
        "license": "Test only",
        "license_url": "https://example.invalid/license",
        "companions": list(companions),
        "artifacts": artifacts,
    }


def model_index(defaults: dict[str, str], models: list[dict]) -> dict:
    return {"schema_version": 1, "defaults": defaults, "models": models}


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        pass  # Clients abort downloads on purpose (a server that ignores a range).


class FakeHub:
    """A local Hugging Face endpoint: GET and HEAD of /<repo>/resolve/<revision>/<filename>, with
    byte ranges and the ETag and X-Repo-Commit headers of the Hub. `redirect` sends downloads
    through /cdn/ (as the Hub does to its CDN); `ignore_range` answers ranges with the whole
    file; repositories in `gated` refuse access."""

    def __init__(self) -> None:
        self.files: dict[tuple[str, str, str], tuple[bytes, str]] = {}
        # (method, path without the query, Range header)
        self.requests: list[tuple[str, str, str | None]] = []
        self.headers: list[dict[str, str]] = []  # of each request, with lowercase names
        self.redirect = False
        self.ignore_range = False
        self.gated: set[str] = set()  # repositories that answer 403 GatedRepo
        self.lock = threading.Lock()
        self.server = _Server(("127.0.0.1", 0), _Handler)
        self.server.hub = self  # type: ignore[attr-defined]
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        self.thread.start()

    def add(self, repo: str, revision: str, filename: str, data: bytes, etag: str = "") -> None:
        self.files[(repo, revision, filename)] = (data, etag or sha256(data))

    def gets(self) -> list[tuple[str, str | None]]:
        """(path, Range header) of the GET requests so far."""
        with self.lock:
            return [(path, ranges) for method, path, ranges in self.requests if method == "GET"]

    def count(self, filename: str) -> int:
        """GET requests of `filename`."""
        return sum(path.endswith("/" + filename) for path, _ in self.gets())

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def __enter__(self) -> FakeHub:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args: Any) -> None:
        pass

    def do_HEAD(self) -> None:
        self._serve(head=True)

    def do_GET(self) -> None:
        self._serve(head=False)

    def _reply(self, status: int, headers: dict[str, str], body: bytes = b"", head=False) -> None:
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def _serve(self, head: bool) -> None:
        hub: FakeHub = self.server.hub  # type: ignore[attr-defined]
        path = urllib.parse.unquote(urllib.parse.urlsplit(self.path).path)
        with hub.lock:
            hub.requests.append((self.command, path, self.headers.get("Range")))
            hub.headers.append({key.lower(): value for key, value in self.headers.items()})
        parts = path.strip("/").split("/")
        cdn = parts[0] == "cdn"
        if cdn:
            parts = parts[1:]
        if len(parts) < 5 or parts[2] != "resolve":
            self._reply(404, {"X-Error-Code": "RepoNotFound"}, head=head)
            return
        repo, revision, filename = f"{parts[0]}/{parts[1]}", parts[3], "/".join(parts[4:])
        if repo in hub.gated:
            self._reply(403, {"X-Error-Code": "GatedRepo"}, b"gated", head)
            return
        entry = hub.files.get((repo, revision, filename))
        if entry is None:
            self._reply(404, {"X-Error-Code": "EntryNotFound"}, head=head)
            return
        data, etag = entry
        if hub.redirect and not cdn and not head:
            self._reply(302, {"Location": f"{hub.url}/cdn{path}"})
            return
        headers = {
            "X-Repo-Commit": revision,
            "ETag": f'"{etag}"',
            "Accept-Ranges": "bytes",
            "Content-Type": "application/octet-stream",
        }
        requested = self.headers.get("Range")
        if requested and not hub.ignore_range:
            start_text, _, end_text = requested.removeprefix("bytes=").partition("-")
            start = int(start_text)
            end = min(int(end_text) if end_text else len(data) - 1, len(data) - 1)
            headers["Content-Range"] = f"bytes {start}-{end}/{len(data)}"
            self._reply(206, headers, data[start : end + 1], head)
        else:
            self._reply(200, headers, data, head)
