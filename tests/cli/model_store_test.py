#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time

from model_fixtures import (
    FakeHub,
    file_artifact,
    gguf,
    model_entry,
    model_index,
    nemo_archive,
    prefix_artifact,
    ranges_artifact,
)

PAYLOAD = b"NeMo-Speech.cpp model-store fixture\n"
CODEC_PAYLOAD = b"NeMo-Speech.cpp codec fixture\n"
TTS_PAYLOAD = b"NeMo-Speech.cpp TTS fixture\n"
# A speech-LLM decoder names its encoder file.
SALM_PAYLOAD = gguf(**{"nemo_speech.speech_model": "tiny-salm-encoder.gguf"})
SALM_SMALL_PAYLOAD = b"NeMo-Speech.cpp smaller speech-LLM decoder fixture\n"
SALM_ENCODER_PAYLOAD = b"NeMo-Speech.cpp speech-LLM encoder fixture\n"
SALM_DRAFT_PAYLOAD = b"NeMo-Speech.cpp speech-LLM draft fixture\n"
SALM_REVISION = "6" * 40
TOKENIZER_PAYLOAD = b"tokenizer configuration\n"
UPDATED_TOKENIZER_PAYLOAD = b"updated tokenizer configuration\n"
ASR_REVISION = "0" * 40
TTS_REVISION = "1" * 40
TOKENIZER_REVISION = "3" * 40
CODEC_REVISION = "2" * 40
ASR_ARTIFACT_REVISION = "4" * 40
STALE_ASR_ARTIFACT_REVISION = "5" * 40
TOKENIZER_ARCHIVE = nemo_archive({"tokenizer.txt": TOKENIZER_PAYLOAD}, weights=1)[0]


def run(binary: str, environment: dict[str, str], *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [binary, *arguments],
        env=environment,
        check=False,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def write_index(
    path: pathlib.Path, asr_sha256: str | None = None, asr_payload: bytes = PAYLOAD
) -> None:
    salm = ("acme/tiny-salm", SALM_REVISION)
    encoder = file_artifact("asr_encoder", "tiny-salm-encoder.gguf", SALM_ENCODER_PAYLOAD)
    index = model_index(
        {
            "asr": "acme/tiny-asr",
            "tts": "acme/tiny-tts",
            "tokenizer": "acme/tiny-tts",
            "codec": "acme/tiny-codec",
        },
        [
            model_entry(
                "acme/tiny-asr",
                ASR_REVISION,
                ["tiny-asr"],
                [file_artifact("asr", "tiny.gguf", asr_payload, asr_sha256)],
            ),
            model_entry(
                "acme/tiny-tts",
                TTS_REVISION,
                ["tiny-tts"],
                [
                    file_artifact("tts", "tiny-tts.gguf", TTS_PAYLOAD),
                    prefix_artifact(
                        "tiny-tts.nemo",
                        TOKENIZER_ARCHIVE,
                        {"tokenizer.txt": TOKENIZER_PAYLOAD},
                        revision=TOKENIZER_REVISION,
                    ),
                ],
                companions=["acme/tiny-codec"],
            ),
            model_entry(
                "acme/tiny-codec",
                CODEC_REVISION,
                ["tiny-codec"],
                [file_artifact("codec", "tiny-codec.gguf", CODEC_PAYLOAD)],
            ),
            # Three entries of one repository: two decoders that share an encoder file, and a
            # draft model.
            model_entry(
                *salm,
                ["tiny-salm"],
                [file_artifact("asr", "tiny-salm.gguf", SALM_PAYLOAD), encoder],
            ),
            model_entry(
                *salm,
                ["tiny-salm-small"],
                [file_artifact("asr", "tiny-salm-small.gguf", SALM_SMALL_PAYLOAD), encoder],
            ),
            model_entry(
                *salm,
                ["tiny-salm-draft"],
                [file_artifact("draft", "tiny-salm-draft.gguf", SALM_DRAFT_PAYLOAD)],
            ),
        ],
    )
    path.write_text(json.dumps(index), encoding="utf-8")


def serve_models(hub: FakeHub) -> None:
    hub.add("acme/tiny-asr", ASR_REVISION, "tiny.gguf", PAYLOAD)
    hub.add("acme/tiny-tts", TTS_REVISION, "tiny-tts.gguf", TTS_PAYLOAD)
    hub.add("acme/tiny-tts", TOKENIZER_REVISION, "tiny-tts.nemo", TOKENIZER_ARCHIVE)
    hub.add("acme/tiny-codec", CODEC_REVISION, "tiny-codec.gguf", CODEC_PAYLOAD)
    for name, payload in {
        "tiny-salm.gguf": SALM_PAYLOAD,
        "tiny-salm-small.gguf": SALM_SMALL_PAYLOAD,
        "tiny-salm-encoder.gguf": SALM_ENCODER_PAYLOAD,
        "tiny-salm-draft.gguf": SALM_DRAFT_PAYLOAD,
    }.items():
        hub.add("acme/tiny-salm", SALM_REVISION, name, payload)


# A stand-in for the Python package's model resolver (NEMO_SPEECH_MODEL_RESOLVER, documented in
# app/model_download.h): it logs its arguments, fetches from the test endpoint and resolves one
# reference outside the index.
FAKE_RESOLVER = r"""
import json, os, pathlib, sys, urllib.error, urllib.request

log, operation, *rest = sys.argv[1:]
options, ranges, flags = {}, [], []
while rest:
    name = rest.pop(0)
    if name in ("--progress", "--no-encoder"):
        flags.append(name)
    elif name.startswith("--reference="):
        options["--reference"] = name.split("=", 1)[1]
    elif name == "--range":
        ranges.append(rest.pop(0))
    else:
        options[name] = rest.pop(0)
with open(log, "a", encoding="utf-8") as stream:
    stream.write(json.dumps([operation, options, ranges, flags]) + "\n")
result = pathlib.Path(options["--result"])
if operation == "fetch":
    url = "/".join(
        [os.environ["NEMO_SPEECH_HF_BASE_URL"], options["--repo"], "resolve",
         options["--revision"], options["--filename"]])
    data = b""
    try:
        for part in ranges or [None]:
            request = urllib.request.Request(url, headers={"Range": f"bytes={part}"} if part else {})
            with urllib.request.urlopen(request) as response:
                data += response.read()
    except urllib.error.HTTPError as error:
        result.write_text(f"cannot fetch {options['--filename']}: HTTP {error.code}")
        sys.exit(3)
    pathlib.Path(options["--output"]).write_bytes(data)
    result.write_text("")
elif options["--reference"] == "acme/elsewhere:q8_0":
    result.write_text(str(pathlib.Path(log).with_name("elsewhere.gguf")))
else:
    result.write_text("no such model: " + options["--reference"])
    sys.exit(3)
"""


def check_model_resolver(
    binary: str, environment: dict[str, str], root: pathlib.Path, hub: FakeHub
) -> None:
    """NEMO_SPEECH_MODEL_RESOLVER downloads instead of curl, and resolves what is neither local
    nor indexed; its missing-model errors are the CLI's."""
    script = root / "resolver.py"
    script.write_text(FAKE_RESOLVER, encoding="utf-8")
    log = root / "resolver.log"
    (root / "elsewhere.gguf").write_bytes(gguf(**{"general.architecture": "magpietts"}))
    resolver_environment = {
        **environment,
        "NEMO_SPEECH_MODEL_RESOLVER": json.dumps([sys.executable, str(script), str(log)]),
        "NEMO_SPEECH_MODEL_DIR": str(root / "resolver-cache"),
        "PATH": str(root / "empty-path"),  # no curl
    }

    def calls() -> list:
        lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
        log.unlink(missing_ok=True)
        return [json.loads(line) for line in lines]

    pulled = run(binary, resolver_environment, "--json", "pull", "tiny-tts")
    assert pulled.returncode == 0, pulled.stderr
    artifacts = json.loads(pulled.stdout)["artifacts"]
    assert [item["cached"] for item in artifacts] == [False, False, False]
    assert (pathlib.Path(artifacts[1]["path"]) / "tokenizer.txt").read_bytes() == TOKENIZER_PAYLOAD
    fetches = calls()
    assert [(call[0], call[1]["--filename"]) for call in fetches] == [
        ("fetch", "tiny-tts.gguf"),
        ("fetch", "tiny-tts.nemo"),
        ("fetch", "tiny-codec.gguf"),
    ]
    tokenizer = fetches[1]
    assert tokenizer[1]["--repo"] == "acme/tiny-tts"
    assert tokenizer[1]["--revision"] == TOKENIZER_REVISION
    assert tokenizer[1]["--size"] == str(len(TOKENIZER_ARCHIVE))
    assert tokenizer[2] == [f"0-{len(TOKENIZER_ARCHIVE) - 1}"]
    assert fetches[0][2] == [] and fetches[0][3] == []  # a whole file; no progress off a TTY
    cached = run(binary, resolver_environment, "--json", "pull", "tiny-tts")
    assert all(item["cached"] for item in json.loads(cached.stdout)["artifacts"])
    assert calls() == []

    # Not local and not in the index: the resolver's path, or its missing-model error.
    info = run(binary, resolver_environment, "--json", "model", "info", "acme/elsewhere:q8_0")
    assert json.loads(info.stdout)["path"] == str(root / "elsewhere.gguf"), info.stderr
    assert [(call[0], call[1]["--role"], call[1]["--reference"]) for call in calls()] == [
        ("resolve", "file", "acme/elsewhere:q8_0")
    ]
    audio = pathlib.Path(__file__).resolve().parents[2] / "test_files/asr/wav/test/jfk.wav"
    diarized = run(
        binary, resolver_environment, "--json", "diarize", str(audio), "--model", "acme/nope"
    )
    if "unknown command" not in diarized.stderr:
        assert expect_json_error(diarized, 3)["message"] == "no such model: acme/nope"
        assert [(call[0], call[1]["--role"]) for call in calls()] == [("resolve", "diarization")]
    hub.files.pop(("acme/tiny-codec", CODEC_REVISION, "tiny-codec.gguf"))
    unfetched = expect_json_error(
        run(
            binary,
            {**resolver_environment, "NEMO_SPEECH_MODEL_DIR": str(root / "resolver-cache-2")},
            "--json",
            "pull",
            "tiny-codec",
        ),
        3,
    )
    assert unfetched["message"] == "cannot fetch tiny-codec.gguf: HTTP 404"
    hub.add("acme/tiny-codec", CODEC_REVISION, "tiny-codec.gguf", CODEC_PAYLOAD)
    if os.name != "nt":
        check_private_resolver_results(binary, resolver_environment, root)


def check_private_resolver_results(
    binary: str, resolver_environment: dict[str, str], root: pathlib.Path
) -> None:
    """The resolver's result file is private to the call: what another user plants in the
    shared temporary directory, under the name a result file could have, is neither written
    through (a link to the victim's file) nor read (when the resolver does not start)."""
    temporary = root / "shared-tmp"
    temporary.mkdir()
    victim = root / "victim.txt"
    victim.write_text("unchanged", encoding="utf-8")
    # The CLI's first result file was $TMPDIR/nemo-speech-model-resolver-<pid>-0.txt: plant it
    # from a shell that then becomes the CLI (exec keeps the process ID).
    plant = 'ln -s "$1" "$TMPDIR/nemo-speech-model-resolver-$$-0.txt"; shift; exec "$@"'
    # The shell needs PATH (ln); the resolver, not curl, downloads.
    environment = {**resolver_environment, "TMPDIR": str(temporary), "PATH": os.environ["PATH"]}
    info = subprocess.run(
        [
            "sh",
            "-c",
            plant,
            "sh",
            str(victim),
            binary,
            "--json",
            "model",
            "info",
            "acme/elsewhere:q8_0",
        ],
        env=environment,
        check=False,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert info.returncode == 0, info.stderr
    assert json.loads(info.stdout)["path"] == str(root / "elsewhere.gguf")
    assert victim.read_text(encoding="utf-8") == "unchanged"
    planted = [path.name for path in temporary.iterdir()]
    assert len(planted) == 1, planted  # the call removed its own files

    planted_link = temporary / planted[0]
    planted_link.unlink()
    plant = 'echo "planted answer" > "$TMPDIR/nemo-speech-model-resolver-$$-0.txt"; exec "$@"'
    missing = {
        **environment,
        "NEMO_SPEECH_MODEL_RESOLVER": json.dumps([str(root / "no-such-resolver")]),
    }
    failed = subprocess.run(
        ["sh", "-c", plant, "sh", binary, "--json", "model", "info", "acme/elsewhere:q8_0"],
        env=missing,
        check=False,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    message = expect_json_error(failed, 1)["message"]
    assert "planted" not in message and "no-such-resolver" in message, message
    assert len(list(temporary.iterdir())) == 1


def expect_json_error(result: subprocess.CompletedProcess, code: int) -> dict:
    assert result.returncode == code, result.stdout + result.stderr
    assert result.stdout == ""
    value = json.loads(result.stderr)
    assert value["error"]["exit_code"] == code
    return value["error"]


def main() -> None:
    binary = sys.argv[1]
    with tempfile.TemporaryDirectory(prefix="nemo-speech-model-store-") as temporary:
        root = pathlib.Path(temporary)
        index = root / "indéx.json"
        cache = root / "caché"
        write_index(index)
        hub = FakeHub()
        serve_models(hub)
        environment = os.environ.copy()
        environment.pop("NEMO_SPEECH_MODEL_RESOLVER", None)
        environment.update(
            {
                "NEMO_SPEECH_MODEL_INDEX": str(index),
                "NEMO_SPEECH_MODEL_DIR": str(cache),
                "NEMO_SPEECH_HF_BASE_URL": hub.url,
            }
        )
        try:
            plain_listing = run(binary, environment, "model", "list")
            assert plain_listing.returncode == 0, plain_listing.stderr
            assert "ASR — transcribe, bench, serve" in plain_listing.stdout
            assert "Diarization — diarize, transcribe --diarize, serve" in plain_listing.stdout
            assert "TTS — synthesize, serve" in plain_listing.stdout
            assert "* tiny-asr" in plain_listing.stdout
            assert "repo: acme/tiny-asr" in plain_listing.stdout
            assert "tiny-salm (decoder + encoder)" in plain_listing.stdout
            assert "tiny-salm-small (decoder + encoder)" in plain_listing.stdout
            assert "Speech-LLM draft models — --asr.salm.dflash_path" in plain_listing.stdout

            listed = run(binary, environment, "--json", "model", "list")
            assert listed.returncode == 0, listed.stderr
            listing = json.loads(listed.stdout)
            assert listing["defaults"]["asr"] == "acme/tiny-asr"
            assert listing["models"][0]["aliases"] == ["tiny-asr"]
            assert listing["models"][0]["commands"] == ["transcribe", "bench", "serve"]
            assert listing["models"][0]["default_for"] == ["asr"]
            assert listing["models"][1]["commands"] == ["synthesize", "serve"]
            assert listing["models"][1]["default_for"] == ["tokenizer", "tts"]
            assert listing["models"][3]["roles"] == ["asr", "asr_encoder"]
            assert listing["models"][3]["commands"] == ["transcribe", "bench", "serve"]
            assert listing["models"][5]["commands"] == [
                "transcribe --asr.salm.dflash_path",
                "bench --asr.salm.dflash_path",
                "serve --asr.salm.dflash_path",
            ]

            # A default that names a repository of several entries is the first of them only.
            shared_default = json.loads(index.read_text(encoding="utf-8"))
            shared_default["defaults"]["asr"] = "acme/tiny-salm"
            shared_default_index = root / "shared-default.json"
            shared_default_index.write_text(json.dumps(shared_default), encoding="utf-8")
            shared_default_environment = {
                **environment,
                "NEMO_SPEECH_MODEL_INDEX": str(shared_default_index),
            }
            shared_listing = run(binary, shared_default_environment, "--json", "model", "list")
            assert shared_listing.returncode == 0, shared_listing.stderr
            assert [
                model["default_for"] for model in json.loads(shared_listing.stdout)["models"][3:6]
            ] == [["asr"], [], []]
            shared_text = run(binary, shared_default_environment, "model", "list")
            assert shared_text.returncode == 0, shared_text.stderr
            assert "* tiny-salm (" in shared_text.stdout, shared_text.stdout
            assert "* tiny-salm-small" not in shared_text.stdout, shared_text.stdout
            assert "* tiny-salm-draft" not in shared_text.stdout, shared_text.stdout

            pulled = run(binary, environment, "--json", "pull", "tiny-asr")
            assert pulled.returncode == 0, pulled.stderr
            artifact = json.loads(pulled.stdout)["artifacts"][0]
            destination = pathlib.Path(artifact["path"])
            assert artifact["repo"] == "acme/tiny-asr"
            assert artifact["cached"] is False
            assert destination.read_bytes() == PAYLOAD
            marker = pathlib.Path(f"{destination}.verified")
            marker_lines = marker.read_text(encoding="utf-8").splitlines()
            assert marker_lines[0] == f"sha256={hashlib.sha256(PAYLOAD).hexdigest()}"
            assert marker_lines[1] == f"size={len(PAYLOAD)}"
            assert marker_lines[2].startswith("mtime=")
            requests_after_pull = len(hub.gets())

            cached = run(binary, environment, "--json", "model", "pull", "acme/tiny-asr")
            assert cached.returncode == 0, cached.stderr
            assert json.loads(cached.stdout)["artifacts"][0]["cached"] is True
            assert len(hub.gets()) == requests_after_pull

            marker.write_text("invalid\n", encoding="utf-8")
            refreshed = run(binary, environment, "--json", "pull", "tiny-asr")
            assert refreshed.returncode == 0, refreshed.stderr
            assert json.loads(refreshed.stdout)["artifacts"][0]["cached"] is True
            assert len(hub.gets()) == requests_after_pull
            assert marker.read_text(encoding="utf-8").splitlines() == marker_lines

            tts = run(binary, environment, "--json", "pull", "tiny-tts")
            assert tts.returncode == 0, tts.stderr
            tts_artifacts = json.loads(tts.stdout)["artifacts"]
            assert [(item["repo"], item["role"]) for item in tts_artifacts] == [
                ("acme/tiny-tts", "tts"),
                ("acme/tiny-tts", "tokenizer"),
                ("acme/tiny-codec", "codec"),
            ]
            tokenizer = pathlib.Path(tts_artifacts[1]["path"])
            assert (tokenizer / "tokenizer.txt").read_bytes() == TOKENIZER_PAYLOAD
            assert not (tokenizer / "model_weights.ckpt").exists()
            assert hub.count("tiny-tts.gguf") == 1
            assert hub.count("tiny-tts.nemo") == 1
            assert hub.count("tiny-codec.gguf") == 1
            assert f"/acme/tiny-tts/resolve/{TTS_REVISION}/tiny-tts.gguf" in [
                path for path, _ in hub.gets()
            ]
            assert f"/acme/tiny-tts/resolve/{TOKENIZER_REVISION}/tiny-tts.nemo" in [
                path for path, _ in hub.gets()
            ]
            assert f"/acme/tiny-codec/resolve/{CODEC_REVISION}/tiny-codec.gguf" in [
                path for path, _ in hub.gets()
            ]

            cached_tts = run(binary, environment, "--json", "model", "pull", "acme/tiny-tts")
            assert cached_tts.returncode == 0, cached_tts.stderr
            assert all(item["cached"] for item in json.loads(cached_tts.stdout)["artifacts"])
            assert hub.count("tiny-tts.gguf") == 1
            assert hub.count("tiny-tts.nemo") == 1
            assert hub.count("tiny-codec.gguf") == 1

            (tokenizer / "tokenizer.txt").write_bytes(b"x" * len(TOKENIZER_PAYLOAD))
            refreshed_tts = run(binary, environment, "--json", "pull", "tiny-tts")
            assert refreshed_tts.returncode == 0, refreshed_tts.stderr
            refreshed_artifacts = json.loads(refreshed_tts.stdout)["artifacts"]
            assert [item["cached"] for item in refreshed_artifacts] == [True, False, True]
            assert (tokenizer / "tokenizer.txt").read_bytes() == TOKENIZER_PAYLOAD
            assert hub.count("tiny-tts.gguf") == 1
            assert hub.count("tiny-tts.nemo") == 2
            assert hub.count("tiny-codec.gguf") == 1

            def salm_pull(name: str) -> list[tuple[str, str, bool]]:
                result = run(binary, environment, "--json", "pull", name)
                assert result.returncode == 0, result.stderr
                return [
                    (item["role"], pathlib.Path(item["path"]).name, item["cached"])
                    for item in json.loads(result.stdout)["artifacts"]
                ]

            # Each alias selects its own decoder; the encoder file they share downloads once, into
            # the repository's directory, and the repository ID selects the first entry.
            assert salm_pull("tiny-salm-small") == [
                ("asr", "tiny-salm-small.gguf", False),
                ("asr_encoder", "tiny-salm-encoder.gguf", False),
            ]
            assert salm_pull("acme/tiny-salm") == [
                ("asr", "tiny-salm.gguf", False),
                ("asr_encoder", "tiny-salm-encoder.gguf", True),
            ]
            assert salm_pull("tiny-salm-draft") == [("draft", "tiny-salm-draft.gguf", False)]
            assert hub.count("tiny-salm-encoder.gguf") == 1
            salm_directory = cache / "acme" / "tiny-salm" / SALM_REVISION
            assert (salm_directory / "tiny-salm-small.gguf").read_bytes() == SALM_SMALL_PAYLOAD

            # Resolving the decoder for a command also brings its encoder file.
            audio = pathlib.Path(__file__).resolve().parents[2] / "test_files/asr/wav/test/jfk.wav"
            resolve_cache = root / "resolve-cache"
            resolved = run(
                binary,
                {**environment, "NEMO_SPEECH_MODEL_DIR": str(resolve_cache)},
                "transcribe",
                str(audio),
                "--model",
                "tiny-salm",
            )
            if "unknown command" not in resolved.stderr:
                resolved_directory = resolve_cache / "acme" / "tiny-salm" / SALM_REVISION
                assert (resolved_directory / "tiny-salm.gguf").read_bytes() == SALM_PAYLOAD
                assert (
                    resolved_directory / "tiny-salm-encoder.gguf"
                ).read_bytes() == SALM_ENCODER_PAYLOAD

            # An encoder set on the command line replaces the indexed one: the decoder alone is
            # fetched.
            if "unknown command" not in resolved.stderr:
                own_cache = root / "own-encoder-cache"
                own_encoder = root / "own-encoder.gguf"
                own_encoder.write_bytes(SALM_ENCODER_PAYLOAD)
                encoders_before = hub.count("tiny-salm-encoder.gguf")
                run(
                    binary,
                    {**environment, "NEMO_SPEECH_MODEL_DIR": str(own_cache)},
                    "transcribe",
                    str(audio),
                    "--model",
                    "tiny-salm",
                    "--salm-encoder",
                    str(own_encoder),
                )
                own_directory = own_cache / "acme" / "tiny-salm" / SALM_REVISION
                assert (own_directory / "tiny-salm.gguf").read_bytes() == SALM_PAYLOAD
                assert not (own_directory / "tiny-salm-encoder.gguf").exists()
                assert hub.count("tiny-salm-encoder.gguf") == encoders_before

            # The apps leave the draft model to the engine, which resolves it only when it drafts:
            # no command here downloads one before the engine is up (the fixture encoder is not a
            # GGUF, so no engine loads). pull covers the download.
            if "unknown command" not in resolved.stderr:
                draft_cache = root / "draft-cache"
                draft_environment = {**environment, "NEMO_SPEECH_MODEL_DIR": str(draft_cache)}
                drafts_before = hub.count("tiny-salm-draft.gguf")
                for extra in (["--stream"], ["--asr.salm.mtp_draft", "0"], []):
                    drafted = run(
                        binary,
                        draft_environment,
                        "transcribe",
                        str(audio),
                        "--model",
                        "tiny-salm",
                        "--asr.salm.dflash_path",
                        "tiny-salm-draft",
                        *extra,
                    )
                    assert drafted.returncode != 0, extra
                    if extra == ["--stream"]:
                        assert "SALM supports complete audio only" in drafted.stderr, drafted.stderr
                    assert "DFlash2 draft model" not in drafted.stderr, drafted.stderr
                assert hub.count("tiny-salm-draft.gguf") == drafts_before
                assert not list(draft_cache.rglob("tiny-salm-draft.gguf"))

            # A later entry of a repository needs an alias.
            shared_index = json.loads(index.read_text(encoding="utf-8"))
            del shared_index["models"][4]["aliases"]
            index.write_text(json.dumps(shared_index), encoding="utf-8")
            shared = expect_json_error(run(binary, environment, "--json", "model", "list"), 1)
            assert "duplicate repository in model index: acme/tiny-salm" in shared["message"]
            write_index(index)

            ranged_archive, ranges, selected = nemo_archive(
                {"tokenizer.txt": TOKENIZER_PAYLOAD}, {"tokenizer.txt": UPDATED_TOKENIZER_PAYLOAD}
            )
            ranged_index = json.loads(index.read_text(encoding="utf-8"))
            ranged_index["models"][1]["artifacts"][1] = ranges_artifact(
                "tiny-tts.nemo", ranges, selected, {"tokenizer.txt": UPDATED_TOKENIZER_PAYLOAD}
            )
            index.write_text(json.dumps(ranged_index), encoding="utf-8")
            hub.add("acme/tiny-tts", TTS_REVISION, "tiny-tts.nemo", ranged_archive)
            ranged_cache = root / "ranged-cache"
            ranged_environment = {
                **environment,
                "NEMO_SPEECH_MODEL_DIR": str(ranged_cache),
            }
            requests_before_ranges = len(hub.gets())
            ranged_pull = run(binary, ranged_environment, "--json", "pull", "tiny-tts")
            assert ranged_pull.returncode == 0, ranged_pull.stderr
            ranged_tokenizer = pathlib.Path(json.loads(ranged_pull.stdout)["artifacts"][1]["path"])
            assert (ranged_tokenizer / "tokenizer.txt").read_bytes() == UPDATED_TOKENIZER_PAYLOAD
            assert not (ranged_tokenizer / "model_weights.ckpt").exists()
            expected_ranges = [f'bytes={item["start"]}-{item["end"]}' for item in ranges]
            actual_ranges = [
                value for _, value in hub.gets()[requests_before_ranges:] if value is not None
            ]
            assert actual_ranges == expected_ranges
            assert not list(ranged_cache.rglob("*.range-*"))
            write_index(index)

            previous_mtime = destination.stat().st_mtime_ns
            destination.write_bytes(b"x" * len(PAYLOAD))
            os.utime(destination, ns=(previous_mtime + 2_000_000_000,) * 2)
            repaired = run(binary, environment, "--json", "pull", "tiny-asr")
            assert repaired.returncode == 0, repaired.stderr
            assert json.loads(repaired.stdout)["artifacts"][0]["cached"] is False
            assert destination.read_bytes() == PAYLOAD
            assert marker.read_text(encoding="utf-8").splitlines() != marker_lines

            revision_index = json.loads(index.read_text(encoding="utf-8"))
            assert revision_index["models"][0]["revision"] == "0" * 40
            revision_index["models"][0]["artifacts"][0]["revision"] = ASR_ARTIFACT_REVISION
            index.write_text(json.dumps(revision_index), encoding="utf-8")
            hub.add("acme/tiny-asr", ASR_ARTIFACT_REVISION, "tiny.gguf", PAYLOAD)
            revision_cache = root / "revision-cache"
            revision_partial = (
                revision_cache / "acme" / "tiny-asr" / ("0" * 40) / "tiny.gguf.partial"
            )
            revision_partial.parent.mkdir(parents=True)
            revision_partial.write_bytes(b"x" * 5)
            pathlib.Path(f"{revision_partial}.revision").write_text(
                f"{STALE_ASR_ARTIFACT_REVISION}\n", encoding="utf-8", newline="\n"
            )
            revision_environment = {
                **environment,
                "NEMO_SPEECH_MODEL_DIR": str(revision_cache),
            }
            revision_pull = run(binary, revision_environment, "--json", "pull", "tiny-asr")
            assert revision_pull.returncode == 0, revision_pull.stderr
            revision_artifact = json.loads(revision_pull.stdout)["artifacts"][0]
            assert pathlib.Path(revision_artifact["path"]).read_bytes() == PAYLOAD
            assert f"/acme/tiny-asr/resolve/{ASR_ARTIFACT_REVISION}/tiny.gguf" in [
                path for path, _ in hub.gets()
            ]
            assert not revision_partial.exists()
            assert not pathlib.Path(f"{revision_partial}.revision").exists()
            write_index(index)

            unstable_payload = b"x" * (16 * 1024 * 1024)
            write_index(index, asr_payload=unstable_payload)
            unstable_cache = root / "unstable-cache"
            unstable_partial = (
                unstable_cache / "acme" / "tiny-asr" / ("0" * 40) / "tiny.gguf.partial"
            )
            unstable_partial.parent.mkdir(parents=True)
            unstable_partial.write_bytes(unstable_payload)
            pathlib.Path(f"{unstable_partial}.revision").write_text(
                f"{'0' * 40}\n", encoding="utf-8", newline="\n"
            )
            unstable_environment = {
                **environment,
                "NEMO_SPEECH_MODEL_DIR": str(unstable_cache),
            }
            requests_before_unstable_pull = len(hub.gets())

            def change_partial_mtime() -> None:
                deadline = time.monotonic() + 0.2
                while time.monotonic() < deadline:
                    try:
                        os.utime(unstable_partial, None)
                    except FileNotFoundError:
                        return
                    time.sleep(0.001)

            mtime_thread = threading.Thread(target=change_partial_mtime)
            mtime_thread.start()
            unstable_pull = run(binary, unstable_environment, "--json", "pull", "tiny-asr")
            mtime_thread.join(timeout=5)
            assert unstable_pull.returncode == 0, unstable_pull.stderr
            unstable_artifact = json.loads(unstable_pull.stdout)["artifacts"][0]
            assert pathlib.Path(unstable_artifact["path"]).read_bytes() == unstable_payload
            assert len(hub.gets()) == requests_before_unstable_pull
            write_index(index)

            unknown = expect_json_error(
                run(binary, environment, "--json", "pull", "unknown/repository"), 3
            )
            assert unknown["type"] == "missing_model"

            write_index(index, "0" * 64)
            bad_cache = root / "bad-cache"
            bad_environment = {**environment, "NEMO_SPEECH_MODEL_DIR": str(bad_cache)}
            invalid = expect_json_error(
                run(binary, bad_environment, "--json", "pull", "tiny-asr"), 1
            )
            assert "SHA-256 verification" in invalid["message"]
            assert f"revision {'0' * 40}" in invalid["message"]
            assert f"expected size {len(PAYLOAD)}" in invalid["message"]
            assert f"actual size {len(PAYLOAD)}" in invalid["message"]
            assert f"expected SHA-256 {'0' * 64}" in invalid["message"]
            assert f"actual SHA-256 {hashlib.sha256(PAYLOAD).hexdigest()}" in invalid["message"]
            assert not list(bad_cache.rglob("tiny.gguf"))
            assert not list(bad_cache.rglob("tiny.gguf.partial"))
            assert not list(bad_cache.rglob("tiny.gguf.partial.revision"))

            write_index(index)
            oversized_payload = PAYLOAD + b"x"
            hub.add("acme/tiny-asr", ASR_REVISION, "tiny.gguf", oversized_payload)
            oversized_cache = root / "oversized-cache"
            oversized_environment = {
                **environment,
                "NEMO_SPEECH_MODEL_DIR": str(oversized_cache),
            }
            oversized = expect_json_error(
                run(binary, oversized_environment, "--json", "pull", "tiny-asr"), 1
            )
            assert f"expected size {len(PAYLOAD)}" in oversized["message"]
            assert f"actual size {len(oversized_payload)}" in oversized["message"]
            assert f"expected SHA-256 {hashlib.sha256(PAYLOAD).hexdigest()}" in oversized["message"]
            assert (
                f"actual SHA-256 {hashlib.sha256(oversized_payload).hexdigest()}"
                in oversized["message"]
            )
            assert not list(oversized_cache.rglob("tiny.gguf"))
            assert not list(oversized_cache.rglob("tiny.gguf.partial"))
            assert not list(oversized_cache.rglob("tiny.gguf.partial.revision"))
            hub.add("acme/tiny-asr", ASR_REVISION, "tiny.gguf", PAYLOAD)

            invalid_revision_index = json.loads(index.read_text(encoding="utf-8"))
            invalid_revision_index["models"][1]["artifacts"][1]["revision"] = "invalid"
            index.write_text(json.dumps(invalid_revision_index), encoding="utf-8")
            invalid_revision = expect_json_error(
                run(binary, environment, "--json", "pull", "tiny-tts"), 1
            )
            assert "revision must be a full commit SHA" in invalid_revision["message"]
            assert "acme/tiny-tts/tokenizer" in invalid_revision["message"]
            write_index(index)

            if os.name != "nt":
                # On Windows the CLI resolves curl.exe with SearchPathW, which
                # searches System32 before PATH, so an empty PATH cannot hide it.
                missing_environment = {
                    **environment,
                    "PATH": str(root / "empty-path"),
                    "NEMO_SPEECH_MODEL_DIR": str(root / "missing-curl-cache"),
                }
                missing = expect_json_error(
                    run(binary, missing_environment, "--json", "pull", "tiny-asr"), 1
                )
                assert "curl executable" in missing["message"]
                assert "Local model paths" in missing["message"]

            unsafe_environment = {
                **environment,
                "NEMO_SPEECH_HF_BASE_URL": "http://localhost.example.invalid",
                "NEMO_SPEECH_MODEL_DIR": str(root / "unsafe-url-cache"),
            }
            unsafe = expect_json_error(
                run(binary, unsafe_environment, "--json", "pull", "tiny-asr"), 1
            )
            assert "must use HTTPS" in unsafe["message"]

            check_model_resolver(binary, environment, root, hub)
        finally:
            hub.close()


if __name__ == "__main__":
    main()
