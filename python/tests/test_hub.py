# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for nemo_speech_cpp.hub against a local fake Hugging Face endpoint.

The synthetic models and the endpoint are shared with the native CLI's model-store test
(tests/cli/model_fixtures.py). Set NEMO_SPEECH_TEST_NETWORK=1 to also run the test that
downloads the real Magpie tokenizer (~31 MB) from huggingface.co.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

import filelock
import pytest
from huggingface_hub import constants as hf_constants

hub = pytest.importorskip("nemo_speech_cpp.hub")
from nemo_speech_cpp import _core, _native  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "model_fixtures", REPO / "tests" / "cli" / "model_fixtures.py"
)
assert _spec and _spec.loader
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)

ASR_REPO = "test-org/fake-asr"
TTS_REPO = "test-org/fake-tts"
CODEC_REPO = "test-org/fake-codec"
SALM_REPO = "test-org/fake-salm"
ASR_REV = "1" * 40
TTS_REV = "2" * 40
CODEC_REV = "3" * 40
SALM_REV = "4" * 40
NEMO = "fake_tts.nemo"


def synthetic_index(path: pathlib.Path, hub_server: fx.FakeHub) -> dict:
    """An index of an ASR model, a TTS model with a ranged tokenizer archive and a codec
    companion, and speech-LLM entries that share a repository; served by `hub_server`."""
    head = {"model_config.yaml": b"sample_rate: 22050\n" * 40, "abc_ipa_dict.txt": os.urandom(3000)}
    tail = {"def_heteronyms": b"read\nlead\n" * 100, "ghi_speakers.json": b'{"a": 0}'}
    nemo, ranges, selected = fx.nemo_archive(head, tail, weights=300_000)
    files = {
        (ASR_REPO, ASR_REV, "asr.q8_0.gguf"): b"GGUF" + os.urandom(5000),
        (TTS_REPO, TTS_REV, "tts.f16.gguf"): b"GGUF" + os.urandom(3000),
        (TTS_REPO, TTS_REV, NEMO): nemo,
        (CODEC_REPO, CODEC_REV, "codec.gguf"): b"GGUF" + os.urandom(2000),
        **{
            (SALM_REPO, SALM_REV, f"salm-{name}.gguf"): b"GGUF" + os.urandom(1000)
            for name in ("q4", "f4", "encoder", "draft")
        },
    }
    for key, data in files.items():
        hub_server.add(*key, data)
    data = {key[2]: value for key, value in files.items()}

    def artifact(role, filename):
        return fx.file_artifact(role, filename, data[filename])

    encoder = artifact("asr_encoder", "salm-encoder.gguf")
    index = fx.model_index(
        {"asr": ASR_REPO, "tts": TTS_REPO, "codec": CODEC_REPO, "tokenizer": TTS_REPO},
        [
            fx.model_entry(ASR_REPO, ASR_REV, ["fake-asr"], [artifact("asr", "asr.q8_0.gguf")]),
            fx.model_entry(
                TTS_REPO,
                TTS_REV,
                ["fake-tts", "fake-magpie"],
                [
                    artifact("tts", "tts.f16.gguf"),
                    fx.ranges_artifact(NEMO, ranges, selected, {**head, **tail}),
                ],
                companions=[CODEC_REPO],
            ),
            fx.model_entry(
                CODEC_REPO, CODEC_REV, ["fake-codec"], [artifact("codec", "codec.gguf")]
            ),
            # Entries sharing one speech-LLM repository: decoders with their encoder, and a draft.
            fx.model_entry(
                SALM_REPO, SALM_REV, ["fake-salm"], [artifact("asr", "salm-q4.gguf"), encoder]
            ),
            fx.model_entry(
                SALM_REPO, SALM_REV, ["fake-salm-f4"], [artifact("asr", "salm-f4.gguf"), encoder]
            ),
            fx.model_entry(
                SALM_REPO, SALM_REV, ["fake-salm-draft"], [artifact("draft", "salm-draft.gguf")]
            ),
        ],
    )
    path.write_text(json.dumps(index, indent=2))
    return {"index": index, "data": data, "files": {**head, **tail}, "ranges": ranges}


@pytest.fixture
def fake_hub():
    with fx.FakeHub() as server:
        yield server


@pytest.fixture
def env(tmp_path, monkeypatch, fake_hub):
    data = synthetic_index(tmp_path / "index.json", fake_hub)
    monkeypatch.setenv("NEMO_SPEECH_MODEL_INDEX", str(tmp_path / "index.json"))
    monkeypatch.setenv("NEMO_SPEECH_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("HF_ENDPOINT", fake_hub.url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path / "hf"))
    monkeypatch.setattr(hf_constants, "HF_TOKEN_PATH", str(tmp_path / "no-token"))
    data.update(tmp=tmp_path, hub=fake_hub)
    return data


def model_cache(repo: str, revision: str, env) -> pathlib.Path:
    return env["tmp"] / "models" / repo / revision


# ---------------------------------------------------------------------------------------
# Reference forms
# ---------------------------------------------------------------------------------------


def test_local_paths_pass_through_without_network(env, tmp_path):
    model = tmp_path / "local.gguf"
    model.write_bytes(b"GGUF")
    tokenizer = tmp_path / "tok"
    tokenizer.mkdir()
    assert hub.resolve(model, "asr") == model
    assert hub.resolve(str(model), "codec") == model
    assert hub.resolve(tokenizer, "tokenizer") == tokenizer
    with pytest.raises(hub.ModelNotFoundError, match="file does not exist"):
        hub.resolve(str(tmp_path / "missing" / "x.bin"), "asr")
    with pytest.raises(hub.ModelNotFoundError, match="file does not exist"):
        hub.resolve("models/missing.gguf", "asr")  # Looks like org/name but is a .gguf path.
    with pytest.raises(hub.ModelNotFoundError, match="tokenizer directory"):
        hub.resolve(model, "tokenizer")  # A file is not a tokenizer directory.
    assert env["hub"].requests == []


def test_default_downloads_into_the_model_cache(env):
    path = hub.resolve(None, "asr", progress=False)
    assert path == hub.model_dir() / ASR_REPO / ASR_REV / "asr.q8_0.gguf"  # the CLI's cache
    assert path.read_bytes() == env["data"]["asr.q8_0.gguf"]
    assert hub.resolve("", "asr", progress=False) == path
    assert len(env["hub"].gets()) == 1


def test_downloads_send_hugging_face_headers(env, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    hub.pull("fake-tts", progress=False)
    headers = env["hub"].headers
    assert headers and all(item.get("authorization") == "Bearer hf_test_token" for item in headers)
    assert all("nemo-speech-cpp" in item.get("user-agent", "") for item in headers)
    env["hub"].gated.add(ASR_REPO)
    with pytest.raises(hub.ModelNotFoundError, match="access is gated"):
        hub.resolve(None, "asr", progress=False)


def test_repo_id_and_alias_lookup(env):
    by_repo = hub.resolve(TTS_REPO, "tts", progress=False)
    assert hub.resolve("fake-tts", "tts", progress=False) == by_repo
    assert hub.resolve("fake-magpie", "tts", progress=False) == by_repo
    assert by_repo.read_bytes() == env["data"]["tts.f16.gguf"]
    # resolve() does not pull companions; pull() does.
    assert not any(CODEC_REPO in path for path, _ in env["hub"].gets())


def test_alias_lookup_is_case_sensitive(env):
    with pytest.raises(hub.ModelNotFoundError, match="does not exist: FAKE-TTS"):
        hub.resolve("FAKE-TTS", "tts", progress=False)


def test_unknown_role_errors(env):
    with pytest.raises(hub.ModelNotFoundError, match=r"provides: tts, tokenizer"):
        hub.resolve("fake-tts", "diarization")
    with pytest.raises(hub.ModelNotFoundError, match="diarization model path is required"):
        hub.resolve(None, "diarization")
    with pytest.raises(ValueError, match="unknown model role"):
        hub.resolve("fake-tts", "vocoder")
    assert env["hub"].requests == []


def test_list_models(env):
    models = {item.repo: item for item in hub.list_models()}
    assert list(models) == [ASR_REPO, TTS_REPO, CODEC_REPO, SALM_REPO]
    tts = models[TTS_REPO]
    assert tts.aliases == ("fake-tts", "fake-magpie")
    assert tts.roles == ("tts", "tokenizer")
    assert tts.companions == (CODEC_REPO,)
    assert set(tts.is_default_for) == {"tts", "tokenizer"}
    assert tts.revision == TTS_REV and tts.license == "Test only"
    assert models[ASR_REPO].is_default_for == ("asr",)
    salm = [item for item in hub.list_models() if item.repo == SALM_REPO]
    assert [item.roles for item in salm] == [
        ("asr", "asr_encoder"),
        ("asr", "asr_encoder"),
        ("draft",),
    ]


def test_speech_llm_entries_share_a_repository(env):
    # The repository ID selects the first entry; later entries only by their own aliases. The
    # decoders share their encoder file, next to them.
    decoder = hub.resolve(SALM_REPO, "asr", progress=False)
    assert decoder.name == "salm-q4.gguf" and decoder.read_bytes() == env["data"]["salm-q4.gguf"]
    assert (decoder.parent / "salm-encoder.gguf").read_bytes() == env["data"]["salm-encoder.gguf"]
    f4 = hub.resolve("fake-salm-f4", "asr", progress=False)
    assert f4.parent == decoder.parent and f4.read_bytes() == env["data"]["salm-f4.gguf"]
    assert env["hub"].count("salm-encoder.gguf") == 1
    draft = hub.resolve("fake-salm-draft", "draft", progress=False)
    assert draft.read_bytes() == env["data"]["salm-draft.gguf"]
    with pytest.raises(hub.ModelNotFoundError, match="provides: draft"):
        hub.resolve("fake-salm-draft", "asr", progress=False)


def test_speech_llm_encoder_is_skipped_on_request(env):
    decoder = hub.resolve("fake-salm", "asr", progress=False, with_encoder=False)
    assert not (decoder.parent / "salm-encoder.gguf").exists()
    assert env["hub"].count("salm-encoder.gguf") == 0


# ---------------------------------------------------------------------------------------
# Ranged TAR artifacts
# ---------------------------------------------------------------------------------------


def test_tar_ranges_extraction(env, monkeypatch):
    cache = model_cache(TTS_REPO, TTS_REV, env)
    fetch = hub._fetch
    held = []

    def locked_fetch(*args, **kwargs):
        # The model store's lock is held while Python downloads.
        with pytest.raises(filelock.Timeout):
            filelock.FileLock(str(cache / "tokenizer.lock"), timeout=0).acquire()
        held.append(True)
        fetch(*args, **kwargs)

    monkeypatch.setattr(hub, "_fetch", locked_fetch)
    path = hub.resolve(None, "tokenizer", progress=False)
    assert held
    assert path == cache / "tokenizer"
    assert sorted(item.name for item in path.iterdir()) == sorted(env["files"])
    for name, data in env["files"].items():
        assert (path / name).read_bytes() == data
    leftovers = {item.name for item in cache.iterdir()} - {"tokenizer", "tokenizer.lock"}
    assert leftovers == set()
    ranges = [item for _, item in env["hub"].gets()]
    assert ranges == [f"bytes={item['start']}-{item['end']}" for item in env["ranges"]]


def test_range_header_survives_redirect(env):
    env["hub"].redirect = True
    path = hub.resolve(None, "tokenizer", progress=False)
    assert sorted(item.name for item in path.iterdir()) == sorted(env["files"])
    cdn = [item for item in env["hub"].gets() if item[0].startswith("/cdn/")]
    assert [item[1] for item in cdn] == [
        f"bytes={item['start']}-{item['end']}" for item in env["ranges"]
    ]


def test_server_ignoring_range_is_rejected(env):
    env["hub"].ignore_range = True
    with pytest.raises(hub.ModelNotFoundError, match="ignored the HTTP range request"):
        hub.resolve(None, "tokenizer", progress=False)


def _rewrite_index(env, mutate) -> None:
    index = env["index"]
    mutate(index["models"][1]["artifacts"][1])
    (env["tmp"] / "index.json").write_text(json.dumps(index))


def test_bad_member_hash_is_rejected(env):
    _rewrite_index(env, lambda art: art["members"][0].update(sha256="0" * 64))
    with pytest.raises(hub.ModelNotFoundError, match="member failed verification"):
        hub.resolve(None, "tokenizer", progress=False)
    cache = model_cache(TTS_REPO, TTS_REV, env)
    assert not (cache / "tokenizer").exists()
    assert not (cache / "tokenizer.extracting").exists()


def test_bad_archive_hash_is_rejected(env):
    _rewrite_index(env, lambda art: art.update(sha256="0" * 64))
    with pytest.raises(hub.ModelNotFoundError, match="failed size or SHA-256 verification"):
        hub.resolve(None, "tokenizer", progress=False)
    cache = model_cache(TTS_REPO, TTS_REV, env)
    assert not (cache / "tokenizer").exists()
    assert not (cache / f"{NEMO}.partial").exists()
    assert not (cache / f"{NEMO}.partial.revision").exists()


def test_cached_tokenizer_is_reused(env):
    first = hub.resolve(None, "tokenizer", progress=False)
    count = len(env["hub"].requests)
    assert hub.resolve("fake-tts", "tokenizer", progress=False) == first
    assert hub.resolve(None, "tokenizer", local_files_only=True) == first
    assert len(env["hub"].requests) == count


def test_tampered_tokenizer_is_downloaded_again(env):
    path = hub.resolve(None, "tokenizer", progress=False)
    (path / "model_config.yaml").write_bytes(b"tampered")
    count = len(env["hub"].gets())
    with pytest.raises(hub.ModelNotFoundError, match="no verified copy"):
        hub.resolve(None, "tokenizer", local_files_only=True)
    hub.resolve(None, "tokenizer", progress=False)
    assert (path / "model_config.yaml").read_bytes() == env["files"]["model_config.yaml"]
    assert len(env["hub"].gets()) == count + len(env["ranges"])


def test_complete_partial_from_interrupted_run_is_reused(env):
    cache = model_cache(TTS_REPO, TTS_REV, env)
    cache.mkdir(parents=True)
    nemo = env["data"][NEMO]
    ranged = b"".join(nemo[item["start"] : item["end"] + 1] for item in env["ranges"])
    (cache / f"{NEMO}.partial").write_bytes(ranged)
    (cache / f"{NEMO}.partial.revision").write_text(TTS_REV + "\n")
    hub.resolve(None, "tokenizer", progress=False)
    assert env["hub"].gets() == []


# ---------------------------------------------------------------------------------------
# Regular files
# ---------------------------------------------------------------------------------------


def test_cached_file_is_hashed_once(env):
    path = hub.resolve(None, "asr", progress=False)
    marker = path.with_name(path.name + ".verified")
    assert marker.read_text().startswith(f"sha256={fx.sha256(path.read_bytes())}\nsize=")
    # The marker (size and modification time) stands for the hash: same-size bytes with the
    # same time are not hashed again.
    stat = path.stat()
    path.write_bytes(bytes(stat.st_size))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert hub.resolve(None, "asr", local_files_only=True) == path
    assert len(env["hub"].gets()) == 1


def test_corrupted_cached_file_is_downloaded_again(env):
    path = hub.resolve(None, "asr", progress=False)
    stat = path.stat()
    path.write_bytes(bytes(stat.st_size))
    # File times advance in coarse kernel ticks; a rewrite in the same tick as the verification
    # keeps the mtime the marker recorded. Date the corruption later, as it would be.
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    with pytest.raises(hub.ModelNotFoundError, match="no verified copy"):
        hub.resolve(None, "asr", local_files_only=True)
    assert hub.resolve(None, "asr", progress=False).read_bytes() == env["data"]["asr.q8_0.gguf"]


def test_interrupted_download_resumes(env):
    data = env["data"]["asr.q8_0.gguf"]
    cache = model_cache(ASR_REPO, ASR_REV, env)
    cache.mkdir(parents=True)
    (cache / "asr.q8_0.gguf.partial").write_bytes(data[:1000])
    (cache / "asr.q8_0.gguf.partial.revision").write_text(ASR_REV + "\n")
    assert hub.resolve(None, "asr", progress=False).read_bytes() == data
    assert [item for _, item in env["hub"].gets()] == ["bytes=1000-"]


def test_wrong_file_hash_is_rejected(env):
    env["hub"].add(ASR_REPO, ASR_REV, "asr.q8_0.gguf", b"GGUF" + bytes(5000))
    with pytest.raises(hub.ModelNotFoundError, match="failed size or SHA-256 verification"):
        hub.resolve(None, "asr", progress=False)


def test_missing_file_errors(env):
    env["hub"].files.pop((ASR_REPO, ASR_REV, "asr.q8_0.gguf"))
    with pytest.raises(hub.ModelNotFoundError, match="file not found"):
        hub.resolve(None, "asr", progress=False)


# ---------------------------------------------------------------------------------------
# Offline
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("role", ["asr", "tokenizer"])
def test_local_files_only_never_touches_network(env, role):
    with pytest.raises(hub.ModelNotFoundError, match="pull"):
        hub.resolve(None, role, local_files_only=True)
    assert env["hub"].requests == []
    path = hub.resolve(None, role, progress=False)
    count = len(env["hub"].requests)
    assert hub.resolve(None, role, local_files_only=True) == path
    assert len(env["hub"].requests) == count


def test_hf_hub_offline_env(env, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(hub.ModelNotFoundError):
        hub.resolve(None, "tokenizer")
    with pytest.raises(hub.ModelNotFoundError):
        hub.resolve(None, "codec")
    with pytest.raises(hub.ModelNotFoundError):
        hub.pull("fake-tts")
    assert env["hub"].requests == []


# ---------------------------------------------------------------------------------------
# pull
# ---------------------------------------------------------------------------------------


def test_pull_fetches_companions(env):
    artifacts = hub.pull("fake-tts", progress=False)
    assert [(item.repo, item.role) for item in artifacts] == [
        (TTS_REPO, "tts"),
        (TTS_REPO, "tokenizer"),
        (CODEC_REPO, "codec"),
    ]
    assert [item.revision for item in artifacts] == [TTS_REV, TTS_REV, CODEC_REV]
    assert artifacts[0].path.read_bytes() == env["data"]["tts.f16.gguf"]
    assert artifacts[1].path.is_dir()
    assert artifacts[2].path.read_bytes() == env["data"]["codec.gguf"]
    count = len(env["hub"].requests)
    assert hub.pull(TTS_REPO, local_files_only=True) == artifacts
    assert len(env["hub"].requests) == count


def test_pull_unknown_model(env):
    with pytest.raises(hub.ModelNotFoundError, match="unknown model repository"):
        hub.pull("someone/else")


# ---------------------------------------------------------------------------------------
# The cache shared with the native CLI
# ---------------------------------------------------------------------------------------


def native_cli(env, *args: str, **extra: str) -> subprocess.CompletedProcess:
    """The bundled native CLI on its own: curl downloads (NEMO_SPEECH_HF_BASE_URL), no Python."""
    binary = _native.native_cli()
    if binary is None:
        pytest.skip("built without the native CLI")
    environment = _native.native_cli_environment()
    environment.pop("NEMO_SPEECH_MODEL_RESOLVER", None)
    environment.update(NEMO_SPEECH_HF_BASE_URL=env["hub"].url, **extra)
    command = [os.fspath(binary), "--json", *args]
    return subprocess.run(command, env=environment, capture_output=True, text=True, timeout=300)


def wheel_cli(env, *args: str, **extra: str) -> subprocess.CompletedProcess:
    """The package's nemo-speech: the native CLI with huggingface_hub downloads."""
    if _native.native_cli() is None:
        pytest.skip("built without the native CLI")
    environment = {
        **os.environ,
        "HF_HUB_CACHE": str(env["tmp"] / "hf"),
        "PATH": str(env["tmp"] / "no-curl"),
        **extra,
    }
    command = [sys.executable, "-m", "nemo_speech_cpp", "--json", *args]
    return subprocess.run(command, env=environment, capture_output=True, text=True, timeout=300)


def test_python_reuses_the_native_cli_cache(env):
    if shutil.which("curl") is None:
        pytest.skip("the native CLI downloads with curl")
    pulled = native_cli(env, "pull", "fake-tts")
    assert pulled.returncode == 0, pulled.stderr
    paths = [pathlib.Path(item["path"]) for item in json.loads(pulled.stdout)["artifacts"]]
    count = len(env["hub"].requests)
    assert [item.path for item in hub.pull("fake-tts", local_files_only=True)] == paths
    assert hub.resolve("fake-magpie", "tts", local_files_only=True) == paths[0]
    assert len(env["hub"].requests) == count


def test_native_cli_reuses_the_python_cache(env):
    artifacts = hub.pull("fake-tts", progress=False)
    count = len(env["hub"].requests)
    pulled = native_cli(env, "pull", "fake-tts", PATH=str(env["tmp"] / "no-curl"))
    assert pulled.returncode == 0, pulled.stderr
    listed = json.loads(pulled.stdout)["artifacts"]
    assert [pathlib.Path(item["path"]) for item in listed] == [item.path for item in artifacts]
    assert all(item["cached"] for item in listed)
    assert len(env["hub"].requests) == count


def test_package_cli_downloads_through_huggingface_hub(env):
    # No curl: the bundled CLI downloads through this package, into the cache Python reads.
    pulled = wheel_cli(env, "pull", "fake-salm", HF_TOKEN="hf_cli_token")
    assert pulled.returncode == 0, pulled.stderr
    paths = [pathlib.Path(item["path"]) for item in json.loads(pulled.stdout)["artifacts"]]
    assert [path.name for path in paths] == ["salm-q4.gguf", "salm-encoder.gguf"]
    # Model downloads carry the token (huggingface_hub may make other, token-less API calls).
    downloads = [
        headers
        for (_, path, _), headers in zip(env["hub"].requests, env["hub"].headers)
        if "/resolve/" in path and not path.startswith("/cdn/")
    ]
    assert downloads
    assert all(item.get("authorization") == "Bearer hf_cli_token" for item in downloads)
    assert hub.resolve("fake-salm", "asr", local_files_only=True) == paths[0]
    offline = wheel_cli(env, "pull", "fake-tts", HF_HUB_OFFLINE="1")
    assert offline.returncode == 3, offline.stderr
    assert "network access is disabled" in json.loads(offline.stderr)["error"]["message"]


@pytest.mark.skipif(os.name == "nt", reason="symbolic links need privileges on Windows")
def test_resolver_never_writes_through_an_existing_result(tmp_path):
    """The CLI names a result file that does not exist yet: one that exists (here a link to
    another file) is refused, not truncated."""
    from nemo_speech_cpp import _resolver

    victim = tmp_path / "victim.txt"
    victim.write_text("unchanged", encoding="utf-8")
    result = tmp_path / "result.txt"
    result.symlink_to(victim)
    local = tmp_path / "model.gguf"
    local.write_bytes(b"GGUF")
    with pytest.raises(FileExistsError):
        _resolver.main(
            ["resolve", "--result", str(result), "--role", "file", f"--reference={local}"]
        )
    assert victim.read_text(encoding="utf-8") == "unchanged"


# ---------------------------------------------------------------------------------------
# Arbitrary repositories: org/name[:pattern]
# ---------------------------------------------------------------------------------------

REPO_FILES = [
    "README.md",
    "model-F16.gguf",
    "model-Q4_K_M.gguf",
    "model-Q8_0.gguf",
    "sub/other-Q8_0.gguf",
]


@pytest.fixture
def arbitrary(env, monkeypatch):
    calls = []

    def fake_list(repo, revision=None):
        calls.append(("list", repo, revision))
        return (revision or "c" * 40), list(REPO_FILES)

    def fake_download(repo, filename, revision, *, offline, progress):
        calls.append(("download", repo, filename, revision, offline))
        return pathlib.Path("/cache") / repo / filename

    monkeypatch.setattr(hub, "_list_repo_files", fake_list)
    monkeypatch.setattr(hub, "_hf_download", fake_download)
    return calls


def test_arbitrary_repo_pattern_selection(arbitrary):
    assert hub.resolve("me/m:q4_k_m", "asr") == pathlib.Path("/cache/me/m/model-Q4_K_M.gguf")
    assert arbitrary[-1] == ("download", "me/m", "model-Q4_K_M.gguf", "c" * 40, False)
    assert hub.resolve("me/m:*F16*", "asr").name == "model-F16.gguf"
    assert hub.resolve("me/m:sub/*.gguf", "asr").name == "other-Q8_0.gguf"
    assert hub.resolve("me/m:model-q8_0.gguf", "asr").name == "model-Q8_0.gguf"  # Exact wins.


def test_arbitrary_repo_ambiguous_or_missing(arbitrary):
    with pytest.raises(hub.ModelNotFoundError, match=r"(?s)2 \.gguf files.*sub/other-Q8_0"):
        hub.resolve("me/m:Q8_0", "asr")
    with pytest.raises(hub.ModelNotFoundError, match="4 .gguf files"):
        hub.resolve("me/m", "asr")
    with pytest.raises(hub.ModelNotFoundError, match=r"(?s)no \.gguf file.*model-F16"):
        hub.resolve("me/m:q2_k", "asr")
    with pytest.raises(hub.ModelNotFoundError, match="only available from indexed models"):
        hub.resolve("me/m:q8_0", "tokenizer")
    assert not any(call[0] == "download" for call in arbitrary)


def test_arbitrary_repo_offline_uses_cached_snapshot(env, arbitrary):
    with pytest.raises(hub.ModelNotFoundError, match="not in the Hugging Face cache"):
        hub.resolve("me/m:q8_0", "asr", local_files_only=True)
    folder = env["tmp"] / "hf" / "models--me--m"
    (folder / "refs").mkdir(parents=True)
    (folder / "refs" / "main").write_text("d" * 40)
    (folder / "snapshots" / ("d" * 40)).mkdir(parents=True)
    (folder / "snapshots" / ("d" * 40) / "model-Q8_0.gguf").write_bytes(b"GGUF")
    hub.resolve("me/m:q8_0", "asr", local_files_only=True)
    assert arbitrary == [("download", "me/m", "model-Q8_0.gguf", "d" * 40, True)]


def test_arbitrary_repo_revision_pin(env, arbitrary):
    sha = "e" * 40
    hub.resolve(f"me/m@{sha}:q4_k_m", "asr")
    assert ("list", "me/m", sha) in arbitrary
    assert arbitrary[-1] == ("download", "me/m", "model-Q4_K_M.gguf", sha, False)
    hub.resolve("me/m@v1.0:q4_k_m", "asr")
    assert ("list", "me/m", "v1.0") in arbitrary
    # Offline: a pinned commit is its own snapshot folder.
    arbitrary.clear()
    folder = env["tmp"] / "hf" / "models--me--m" / "snapshots" / sha
    folder.mkdir(parents=True)
    (folder / "model-Q8_0.gguf").write_bytes(b"GGUF")
    hub.resolve(f"me/m@{sha}:q8_0", "asr", local_files_only=True)
    assert arbitrary == [("download", "me/m", "model-Q8_0.gguf", sha, True)]


@pytest.mark.parametrize("revision", [None, "v1.0"])
def test_arbitrary_repo_resolves_offline_after_download(env, monkeypatch, revision):
    # Downloads are pinned to the commit the listing returned; the branch or tag still has to
    # find that snapshot offline, as with huggingface_hub's own downloads by branch or tag.
    commit = "a" * 40
    env["hub"].add("me/m", commit, "model-Q4_K_M.gguf", b"GGUF" + bytes(100))
    monkeypatch.setattr(hub, "_list_repo_files", lambda repo, rev=None: (commit, REPO_FILES))
    reference = "me/m" + (f"@{revision}" if revision else "") + ":q4_k_m"
    online = hub.resolve(reference, "asr", progress=False)
    count = len(env["hub"].requests)
    assert hub.resolve(reference, "asr", local_files_only=True) == online
    assert len(env["hub"].requests) == count


def test_speech_llm_decoder_fetches_its_encoder(env, monkeypatch, tmp_path):
    files = ["salm-IQ4_NL.gguf", "salm-Encoder-F16.gguf", "README.md"]
    downloads = []

    def fake_download(repo, filename, revision, *, offline, progress):
        downloads.append(filename)
        path = tmp_path / filename
        if filename == "salm-IQ4_NL.gguf":
            path.write_bytes(fx.gguf(**{"nemo_speech.speech_model": "salm-Encoder-F16.gguf"}))
        else:
            path.write_bytes(fx.gguf(**{"general.architecture": "salm-encoder"}))
        return path

    monkeypatch.setattr(hub, "_list_repo_files", lambda repo, revision=None: ("c" * 40, files))
    monkeypatch.setattr(hub, "_hf_download", fake_download)
    assert hub.resolve_file("me/salm:iq4_nl").name == "salm-IQ4_NL.gguf"
    assert downloads == ["salm-IQ4_NL.gguf", "salm-Encoder-F16.gguf"]
    assert _core._salm_encoder_file(str(tmp_path / "salm-Encoder-F16.gguf")) == ""


@pytest.mark.parametrize(
    "named, fetched",
    [
        ("enc.gguf", "q4/enc.gguf"),  # next to the decoder, as the native loader looks
        ("../enc.gguf", "enc.gguf"),
        ("../../enc.gguf", None),  # outside the repository
        ("/enc.gguf", None),
    ],
)
def test_speech_llm_encoder_next_to_a_decoder_in_a_folder(
    env, monkeypatch, tmp_path, named, fetched
):
    files = ["q4/dec.gguf", "q4/enc.gguf", "enc.gguf"]
    downloads = []

    def fake_download(repo, filename, revision, *, offline, progress):
        downloads.append(filename)
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(fx.gguf(**{"nemo_speech.speech_model": named}))
        return path

    monkeypatch.setattr(hub, "_list_repo_files", lambda repo, revision=None: ("c" * 40, files))
    monkeypatch.setattr(hub, "_hf_download", fake_download)
    if fetched is None:
        with pytest.raises(hub.ModelNotFoundError, match="outside the repository"):
            hub.resolve("me/salm:dec", "asr")
        assert downloads == ["q4/dec.gguf"]
    else:
        assert hub.resolve("me/salm:dec", "asr") == tmp_path / "q4/dec.gguf"
        assert downloads == ["q4/dec.gguf", fetched]


# ---------------------------------------------------------------------------------------
# Cache location and index discovery
# ---------------------------------------------------------------------------------------


def test_model_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("NEMO_SPEECH_MODEL_DIR", str(tmp_path / "x"))
    assert hub.model_dir() == tmp_path / "x"
    monkeypatch.delenv("NEMO_SPEECH_MODEL_DIR")
    if sys.platform.startswith("linux"):
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
        assert hub.model_dir() == tmp_path / "xdg" / "nemo-speech" / "models"
        monkeypatch.delenv("XDG_CACHE_HOME")
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        assert hub.model_dir() == tmp_path / "home" / ".cache" / "nemo-speech" / "models"


def test_index_discovery_order(monkeypatch, tmp_path):
    monkeypatch.delenv("NEMO_SPEECH_MODEL_INDEX", raising=False)
    package = tmp_path / "site-packages" / "nemo_speech_cpp"
    installed = package / "share" / "nemo-speech" / "model-index.json"
    installed.parent.mkdir(parents=True)
    installed.write_text("{}")
    monkeypatch.setattr(hub, "_package_dir", lambda: package)
    assert hub._index_path() == str(installed)
    override = tmp_path / "override.json"
    override.write_text("{}")
    monkeypatch.setenv("NEMO_SPEECH_MODEL_INDEX", str(override))
    assert hub._index_path() == str(override)
    monkeypatch.setenv("NEMO_SPEECH_MODEL_INDEX", str(tmp_path / "missing.json"))
    with pytest.raises(hub.ModelNotFoundError, match="cannot read the model index"):
        hub.list_models()
    monkeypatch.delenv("NEMO_SPEECH_MODEL_INDEX")
    installed.unlink()
    with pytest.raises(hub.ModelNotFoundError, match="model index is missing"):
        hub.list_models()
    checkout = tmp_path / "checkout"
    (checkout / "models").mkdir(parents=True)
    (checkout / "models" / "index.json").write_text("{}")
    (checkout / "CMakeLists.txt").write_text("")
    monkeypatch.setattr(hub, "_package_dir", lambda: checkout / "python" / "nemo_speech_cpp")
    assert hub._index_path() == str(checkout / "models" / "index.json")


def test_repository_index_is_valid(monkeypatch):
    source = REPO / "models" / "index.json"
    if not source.is_file():
        pytest.skip("not a source checkout")
    monkeypatch.setenv("NEMO_SPEECH_MODEL_INDEX", str(source))
    models = hub.list_models()
    assert models and all(set(item.roles) <= set(hub.ROLES) for item in models)
    defaults = {role for item in models for role in item.is_default_for}
    assert {"asr", "diarization", "tts", "codec", "tokenizer"} <= defaults


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda index: index["models"][0].update(revision="main"), "full commit SHA"),
        (lambda index: index["models"][1]["aliases"].append("fake-asr"), "duplicate"),
        (lambda index: index["models"].append({**index["models"][0], "aliases": []}), "duplicate"),
        (lambda index: index["models"][0]["artifacts"][0].update(role="vocoder"), "role"),
        (lambda index: index["defaults"].update(asr=CODEC_REPO), "does not provide role"),
        (lambda index: index["models"][1]["artifacts"][1]["ranges"][1].update(start=1), "range"),
        (lambda index: index["models"][0]["artifacts"][0].update(filename="../x"), "unsafe"),
        (lambda index: index["models"][0].pop("license"), "missing key 'license'"),
    ],
)
def test_invalid_index_is_rejected(env, monkeypatch, mutate, message):
    index = json.loads(json.dumps(env["index"]))
    mutate(index)
    path = env["tmp"] / "bad-index.json"
    path.write_text(json.dumps(index))
    monkeypatch.setenv("NEMO_SPEECH_MODEL_INDEX", str(path))
    with pytest.raises(ValueError, match=message):
        hub.list_models()


# ---------------------------------------------------------------------------------------
# Engines resolve the models they load, not the defaults those replace
# ---------------------------------------------------------------------------------------


def engine_settings(tmp_path: pathlib.Path, section: str, source: str, values: dict) -> dict:
    """Model paths ({"model.path": path}) as `config` keys, bare or with the section prefix, or
    in the section of a `config_file`."""
    if source == "config":
        return {"config": dict(values)}
    if source == "prefixed config":
        return {"config": {f"{section}.{key}": value for key, value in values.items()}}
    lines = [f"{section}:"]
    for key, value in values.items():
        *parents, leaf = key.split(".")
        lines += ["  " * depth + f"{parent}:" for depth, parent in enumerate(parents, 1)]
        lines.append("  " * (len(parents) + 1) + f'{leaf}: "{value}"')
    path = tmp_path / "config.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"config_file": path}


def engines(component: str):
    ns = pytest.importorskip("nemo_speech_cpp")
    if component not in ns.components:
        pytest.skip(f"built without {component}")
    return ns


SOURCES = ["config", "prefixed config", "config_file"]


@pytest.mark.parametrize("local_files_only", [True, False], ids=["offline", "online"])
@pytest.mark.parametrize("source", SOURCES)
def test_recognizer_resolves_only_the_configured_model(env, tmp_path, source, local_files_only):
    """A model path in config or config_file replaces the default model, which is not resolved:
    offline it need not be cached, online it is not downloaded."""
    ns = engines("asr")
    local = tmp_path / "configured-asr.gguf"
    local.write_bytes(b"GGUF")
    settings = engine_settings(tmp_path, "asr", source, {"model.path": local})
    with pytest.raises(ns.NemoSpeechError, match="configured-asr.gguf"):
        ns.Recognizer(device="cpu", local_files_only=local_files_only, **settings)
    assert env["hub"].requests == []


@pytest.mark.parametrize("source", SOURCES)
def test_configured_model_takes_model_references(env, tmp_path, source):
    """A configured model path may be an index name, resolved as the model argument would be
    (and as the CLI resolves --asr.model.path)."""
    ns = engines("asr")
    settings = engine_settings(tmp_path, "asr", source, {"model.path": "fake-asr"})
    with pytest.raises(ns.NemoSpeechError, match="asr.q8_0.gguf"):
        ns.Recognizer(device="cpu", **settings)
    assert [path.rsplit("/", 1)[-1] for path, _ in env["hub"].gets()] == ["asr.q8_0.gguf"]


def test_model_argument_wins_over_configured_models(env, tmp_path):
    """As the CLI's --model wins over --asr.model.path and the config file."""
    ns = engines("asr")
    local = tmp_path / "argument-asr.gguf"
    local.write_bytes(b"GGUF")
    settings = engine_settings(tmp_path, "asr", "config_file", {"model.path": "fake-asr"})
    with pytest.raises(ns.NemoSpeechError, match="argument-asr.gguf"):
        ns.Recognizer(local, device="cpu", config={"model.path": "fake-asr"}, **settings)
    assert env["hub"].requests == []


@pytest.mark.parametrize("source", SOURCES)
def test_recognizer_diarizes_with_the_configured_model(env, tmp_path, source):
    """diarization_model=True with a configured diarization model: the index has no default
    diarization model here, so resolving one would fail."""
    ns = engines("asr")
    local = tmp_path / "asr.gguf"
    local.write_bytes(b"GGUF")
    diarizer = tmp_path / "diar.gguf"
    diarizer.write_bytes(b"GGUF")
    settings = engine_settings(tmp_path, "asr", source, {"diar.model_path": diarizer})
    with pytest.raises(ns.NemoSpeechError):
        ns.Recognizer(local, device="cpu", diarization_model=True, **settings)
    assert env["hub"].requests == []


@pytest.mark.parametrize("local_files_only", [True, False], ids=["offline", "online"])
@pytest.mark.parametrize("source", SOURCES)
def test_synthesizer_resolves_only_the_configured_models(env, tmp_path, source, local_files_only):
    ns = engines("tts")
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    values = {
        "magpie-model": tmp_path / "configured-tts.gguf",
        "codec-model": tmp_path / "configured-codec.gguf",
        "tokenizer-model-dir": tokenizer,
    }
    for path in list(values.values())[:2]:
        path.write_bytes(b"GGUF")
    settings = engine_settings(tmp_path, "tts", source, values)
    with pytest.raises(ns.NemoSpeechError):
        ns.Synthesizer(device="cpu", local_files_only=local_files_only, **settings)
    assert env["hub"].requests == []


# ---------------------------------------------------------------------------------------
# Opt-in network test
# ---------------------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("NEMO_SPEECH_TEST_NETWORK") != "1", reason="set NEMO_SPEECH_TEST_NETWORK=1"
)
def test_network_magpie_tokenizer(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_SPEECH_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path / "hf"))
    source = REPO / "models" / "index.json"
    if "NEMO_SPEECH_MODEL_INDEX" not in os.environ and source.is_file():
        monkeypatch.setenv("NEMO_SPEECH_MODEL_INDEX", str(source))
    start = time.monotonic()
    path = hub.resolve(None, "tokenizer")
    elapsed = time.monotonic() - start
    index = json.loads(pathlib.Path(hub._index_path()).read_text())
    magpie = next(m for m in index["models"] if m["repo"] == index["defaults"]["tokenizer"])
    artifact = next(a for a in magpie["artifacts"] if a["role"] == "tokenizer")
    assert {member["name"] for member in artifact["members"]} <= {p.name for p in path.iterdir()}
    assert path == hub.model_dir() / magpie["repo"] / magpie["revision"] / "tokenizer"
    print(f"\nfetched {artifact['size'] / 1048576:.1f} MiB tokenizer in {elapsed:.1f} s")
    start = time.monotonic()
    assert hub.resolve(None, "tokenizer", local_files_only=True) == path
    print(f"cached resolve took {time.monotonic() - start:.3f} s")
