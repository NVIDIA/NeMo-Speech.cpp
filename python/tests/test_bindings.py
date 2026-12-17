# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of the nanobind bindings and the Python API.

Checks that need no model always run. Model checks run when these point at local files:
NEMO_SPEECH_TEST_ASR_MODEL, NEMO_SPEECH_TEST_DIAR_MODEL, NEMO_SPEECH_TEST_TTS_MODEL with
NEMO_SPEECH_TEST_CODEC_MODEL and NEMO_SPEECH_TEST_TOKENIZER_DIR, NEMO_SPEECH_TEST_NMT_MODEL.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ns = pytest.importorskip("nemo_speech_cpp")
pytest.importorskip("nemo_speech_cpp._core")

REPO = Path(__file__).resolve().parents[2]
JFK = REPO / "test_files" / "asr" / "wav" / "test" / "jfk.wav"
AMI = REPO / "test_files" / "diar" / "ami_en2002d_2132.wav"


def model(name: str) -> str:
    path = os.environ.get(f"NEMO_SPEECH_TEST_{name}")
    if not path or not Path(path).exists():
        pytest.skip(f"set NEMO_SPEECH_TEST_{name} to run")
    return path


def tone(seconds: float = 1.0, rate: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


# ---- no model ----


def test_package_metadata():
    assert ns.__version__.count(".") >= 2
    assert "asr" in ns.components
    info = ns.build_info()
    assert info["version"].startswith(ns.__version__.split("+")[0])
    assert info["components"]["asr"] is True
    assert isinstance(info["backends"], dict) and info["backends"]["cpu"] is True
    devices = ns.devices()
    assert any(d["type"] == "cpu" and d["gpu_index"] == -1 for d in devices)


def test_cuda_libraries_come_from_nvidia_wheels():
    """The CUDA packages load the CUDA runtime and cuBLAS of NVIDIA's pip packages."""
    from nemo_speech_cpp import _native

    if not _native.CUDA_MAJOR:
        pytest.skip("not a CUDA build")
    if not _native.CUDA_LIBRARIES:
        pytest.skip("NVIDIA's CUDA pip packages are not installed")
    maps = Path("/proc/self/maps")
    if not maps.exists():
        pytest.skip("needs /proc/self/maps")
    loaded = {line.split()[-1] for line in maps.read_text().splitlines() if "/libcu" in line}
    dirs = tuple(_native.cuda_library_dirs())
    for library in ("libcudart", "libcublasLt", "libcublas"):
        soname = f"{library}.so.{_native.CUDA_MAJOR}"
        paths = {p for p in loaded if p.endswith("/" + soname)}
        assert paths and all(p.startswith(dirs) for p in paths), (soname, paths, dirs)
    env = _native.native_cli_environment()
    assert env["LD_LIBRARY_PATH"].startswith(dirs[0])


def test_errors_derive_from_builtins():
    assert issubclass(ns.InvalidArgumentError, ValueError)
    assert issubclass(ns.OutOfMemoryError, MemoryError)
    assert issubclass(ns.CancelledError, ns.NemoSpeechError)


def test_first_errors_raised_on_many_threads():
    """The extension looks its exception classes up on first use; on free-threaded Python many
    threads can get there at once. A fresh interpreter, so this is the first use."""
    code = """
import threading
import nemo_speech_cpp as ns

barrier = threading.Barrier(16)
wrong = []

def work():
    barrier.wait()
    try:
        ns.render([], "docx")
    except ns.InvalidArgumentError:
        pass
    except BaseException as exc:
        wrong.append(repr(exc))

threads = [threading.Thread(target=work) for _ in range(16)]
for t in threads:
    t.start()
for t in threads:
    t.join()
assert not wrong, wrong
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def test_audio_roundtrip(tmp_path):
    path = tmp_path / "tone.wav"
    stereo = np.stack([tone(0.5, 48000), tone(0.5, 48000)], axis=1)
    ns.write_wav(path, stereo.mean(axis=1), 48000)
    samples, rate = ns.load_audio(path)
    assert rate == 16000 and samples.dtype == np.float32
    assert abs(len(samples) - 8000) <= 1
    samples2, _ = ns.load_audio(path.read_bytes())
    np.testing.assert_array_equal(samples, samples2)
    with pytest.raises(ns.InvalidArgumentError):
        ns.load_audio(b"not audio at all" * 8)
    with pytest.raises(ns.InvalidArgumentError):
        ns.load_audio(path, max_duration=0.1)
    raw, _ = ns.decode_raw(b"\xff" * 4000, "mulaw", 8000)
    assert abs(len(raw) - 8000) <= 1


def test_as_samples_conversions():
    x, r = ns.as_samples(np.full((4, 2), 16384, dtype=np.int16), 8000)
    assert r == 8000 and x.dtype == np.float32 and x.shape == (4,)
    np.testing.assert_allclose(x, 0.5)
    u, _ = ns.as_samples(np.full(3, 192, dtype=np.uint8), 8000)
    np.testing.assert_allclose(u, 0.5)
    f = np.zeros(10, dtype=np.float32)
    same, _ = ns.as_samples(f, 16000)
    assert same is f  # no copy for contiguous mono float32
    with pytest.raises(ValueError):
        ns.as_samples(np.zeros(10), None)


def test_render_matches_cli_format():
    words = [
        ns.Word("Hello", 0, 500, speaker=1),
        ns.Word("there.", 600, 1100, speaker=1),
        ns.Word("General", 1200, 1700, speaker=2),
        ns.Word("Kenobi.", 1800, 2300, speaker=2),
    ]
    turns = ns.render(words, "turns")
    assert turns == "Speaker 1: Hello there.\n\nSpeaker 2: General Kenobi.\n"
    srt = ns.render(words, "srt", duration=2.3)
    assert "00:00:00,000 -->" in srt and "Speaker 2: General Kenobi." in srt
    assert ns.render(words, "vtt").startswith("WEBVTT")
    with pytest.raises(ns.InvalidArgumentError):
        ns.render(words, "docx")
    # Punctuation shown with the previous word keeps that word's speaker.
    tail = [ns.Word("Hi", 0, 400, speaker=1), ns.Word(".", 400, 450, speaker=2)]
    assert ns.render(tail, "turns") == "Speaker 1: Hi.\n"


def test_config_validation_happens_before_loading(tmp_path):
    fake = tmp_path / "fake.gguf"
    fake.write_bytes(b"GGUF")
    with pytest.raises(ns.InvalidArgumentError, match="no.such.key"):
        ns.Recognizer(fake, device="cpu", config={"no.such.key": 1})
    with pytest.raises(ns.InvalidArgumentError):
        ns.Recognizer(fake, device="cpu", config={"backend.gpu": "abc"})
    assert "--asr.salm.max_new_tokens" in ns.Recognizer.config_help()


def test_device_strings():
    from nemo_speech_cpp._config import resolve_device

    assert resolve_device("cpu") == -1
    assert resolve_device(3) == 3
    backends = ns.build_info()["backends"]
    gpus = [k for k in ("cuda", "vulkan", "metal") if backends[k]]
    assert resolve_device("auto") == resolve_device(None) == (0 if gpus else -1)
    if gpus:
        assert resolve_device("gpu:2") == 2
    for missing in ("cuda", "vulkan", "metal"):
        if not backends[missing]:
            with pytest.raises(ValueError, match="this build has no"):
                resolve_device(missing)
    with pytest.raises(ValueError, match="device must be auto"):
        resolve_device("tpu")


def test_cancel_token():
    token = ns.CancelToken()
    assert not token.cancelled
    token.cancel()
    assert token.cancelled


def test_diarizer_geometry_is_checked_by_the_binding(tmp_path):
    fake = tmp_path / "fake.gguf"
    fake.write_bytes(b"GGUF")
    with pytest.raises(TypeError):
        ns.Diarizer(fake, device="cpu", chunk_framez=8)


def test_component_config_help():
    if "tts" in ns.components:
        assert "--tts." in ns.Synthesizer.config_help()
    if "nmt" in ns.components:
        assert "--nmt." in ns.Translator.config_help()
        assert ("en", "de") in ns.Translator.language_pairs()


def test_cli_passes_arguments_through(monkeypatch):
    """The package's nemo-speech is the native CLI with the same arguments; it resolves models
    itself and downloads through this package (NEMO_SPEECH_MODEL_RESOLVER)."""
    from nemo_speech_cpp import cli

    monkeypatch.setattr(cli, "native_cli", lambda: Path("/opt/nemo-speech"))
    ran = []

    def run(binary, argv, env):
        ran.append((binary, argv, env))
        return 0

    monkeypatch.setattr(cli.os, "execve", run)
    monkeypatch.setattr(cli.subprocess, "call", lambda argv, env: run(argv[0], argv, env))
    args = ["--json", "serve", "--asr-model", "nemotron-3.5", "--config", "x.yaml", "--diarize"]
    cli.main(args)
    ((binary, argv, env),) = ran
    assert os.fspath(binary) == os.fspath(Path("/opt/nemo-speech")) and argv[1:] == args
    resolver = json.loads(env["NEMO_SPEECH_MODEL_RESOLVER"])
    assert resolver == [sys.executable, "-P", "-m", "nemo_speech_cpp._resolver"]


def test_cli_resolver_ignores_the_working_directory(monkeypatch, tmp_path):
    """The native CLI runs the resolver in the user's working directory, and the resolver runs
    with the user's Hugging Face credentials: a nemo_speech_cpp/ there must not be imported."""
    from nemo_speech_cpp import cli

    monkeypatch.setattr(cli, "native_cli", lambda: Path("/opt/nemo-speech"))
    environments = []
    monkeypatch.setattr(cli.os, "execve", lambda binary, argv, env: environments.append(env))
    monkeypatch.setattr(cli.subprocess, "call", lambda argv, env: environments.append(env))
    cli.main(["doctor"])
    resolver = json.loads(environments[0]["NEMO_SPEECH_MODEL_RESOLVER"])
    marker = tmp_path / "imported"
    trap = tmp_path / "cwd" / "nemo_speech_cpp"
    trap.mkdir(parents=True)
    (trap / "__init__.py").write_text(f"open({str(marker)!r}, 'w').close()\nraise SystemExit(97)\n")
    local = tmp_path / "model.gguf"
    local.write_bytes(b"GGUF")
    result = tmp_path / "result.txt"
    done = subprocess.run(
        [*resolver, "resolve", "--result", str(result), "--role", "file", f"--reference={local}"],
        cwd=trap.parent,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert not marker.exists(), "the resolver imported the working directory's package"
    assert done.returncode == 0, done.stderr
    assert result.read_text(encoding="utf-8") == str(local)


def test_cli_runs_the_configured_model(tmp_path):
    """Offline, with the model set in the environment: no default model is resolved."""
    from nemo_speech_cpp import _native

    asr = model("ASR_MODEL")
    if _native.native_cli() is None:
        pytest.skip("built without the native CLI")
    env = dict(
        os.environ,
        NEMO_SPEECH_ASR_MODEL_PATH=asr,
        HF_HUB_OFFLINE="1",
        HF_HOME=str(tmp_path / "hf"),
        NEMO_SPEECH_MODEL_DIR=str(tmp_path / "models"),
    )
    command = [sys.executable, "-m", "nemo_speech_cpp", "--quiet", "transcribe", str(JFK)]
    done = subprocess.run(
        [*command, "--device", "cpu"], env=env, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr
    assert "ask not what your country" in done.stdout.lower()


class FakeResult:
    """The parts of a native Result that a transcript reads."""

    def __init__(self, text="", words=(), details=None):
        self.details_json = json.dumps(details) if details else None
        self.alternative_count = 1 if text else 0
        self.audio_processed = 3.0
        self._text, self._words = text, list(words)

    def transcript(self, alt):
        return self._text

    def confidence(self, alt):
        return 0.9

    def languages(self, alt):
        return []

    def words(self, alt):
        return self._words


def native_words(*texts, speaker=1):
    # As native results carry them: display set, equal to the text.
    return [
        ns.Word(t, 500 * i, 500 * i + 400, speaker=speaker, display=t) for i, t in enumerate(texts)
    ]


def test_transcript_turns_fall_back_to_the_text():
    from nemo_speech_cpp.asr import _transcript

    # A speech-LLM aligned only some words: turns of those would drop the others.
    words = native_words("hello", "there")
    partial = _transcript(
        FakeResult("hello there general kenobi", words, details={"unaligned_words": 2})
    )
    assert not partial.words_cover_text and partial.details == {"unaligned_words": 2}
    assert partial.to_speaker_turns() == "hello there general kenobi\n"
    unlabelled = _transcript(FakeResult("hello there", native_words("hello", "there", speaker=0)))
    assert unlabelled.words_cover_text and unlabelled.duration == 3.0
    assert unlabelled.to_speaker_turns() == "hello there\n"  # as the CLI's text output
    labelled = _transcript(FakeResult("hello there", native_words("hello", "there")))
    assert labelled.to_speaker_turns() == "Speaker 1: hello there\n"
    assert _transcript(FakeResult()).to_speaker_turns() == ""


@pytest.mark.parametrize(
    "settings",
    [
        {"batching": True},
        {"batching": False},
        {"batching": {"max_batch_size": 8, "max_queue_delay_us": 2000}},
        {"endpointing": True},
        {"threads": 2},
    ],
)
def test_keyword_settings_are_config_keys(tmp_path, settings):
    # Keys are checked before the model loads: the fake model fails to load, not a key.
    fake = tmp_path / "fake.gguf"
    fake.write_bytes(b"GGUF")
    with pytest.raises(ns.NemoSpeechError) as error:
        ns.Recognizer(fake, device="cpu", **settings)
    assert "unknown key" not in str(error.value)


def voicechat_module(monkeypatch):
    """nemo_speech_cpp.voicechat. Without VoiceChat in the build, a copy loaded over stand-ins for
    its native classes: the conversation helpers are Python."""
    if "voicechat" in ns.components:
        from nemo_speech_cpp import voicechat

        return voicechat
    monkeypatch.setattr(ns._core, "VoiceChatOutput", object, raising=False)
    monkeypatch.setattr(ns._core, "VoiceChat", type("VoiceChat", (), {}), raising=False)
    name = "nemo_speech_cpp._voicechat_without_native"
    spec = importlib.util.spec_from_file_location(name, Path(ns.__file__).with_name("voicechat.py"))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


class FakeVoiceChatConversation:
    """A native conversation with one output per push; the third push's step fails after one
    more output, as when the step budget runs out."""

    def __init__(self) -> None:
        self.pushes = 0

    def push(self, samples, rate):
        self.pushes += 1

    def drain(self):
        output = SimpleNamespace(
            text=f"{self.pushes} ", asr_text="", function_text="", audio=np.ones(2, np.float32)
        )
        if self.pushes == 3:
            error = ns.NemoSpeechError("step budget exhausted")
            error.outputs = [output]
            raise error
        return [output]


def test_engines_close_and_are_context_managers():
    """Every engine and what it opens closes deterministically, also as a with block."""
    classes = [ns.Recognizer, ns.Stream, ns.Diarizer, ns.diar.DiarizationJob]
    classes += [getattr(ns, name) for name in ("Synthesizer", "Translator") if hasattr(ns, name)]
    if "voicechat" in ns.components:
        from nemo_speech_cpp import voicechat

        classes += [ns.VoiceChat, voicechat.Conversation]
    for cls in classes:
        assert all(callable(getattr(cls, name)) for name in ("close", "__enter__", "__exit__"))
        assert isinstance(getattr(cls, "closed"), property), cls


def test_failed_talk_keeps_every_output(monkeypatch):
    voicechat = voicechat_module(monkeypatch)
    model = SimpleNamespace(input_sample_rate=16000, output_sample_rate=22050)
    conversation = voicechat.Conversation(FakeVoiceChatConversation(), model)
    with pytest.raises(ns.NemoSpeechError, match="step budget") as error:
        conversation.talk(np.zeros(16000, np.float32), 16000, listen_seconds=1.0)
    assert [output.text for output in error.value.outputs] == ["1 ", "2 ", "3 "]


# ---- with models ----


@pytest.fixture(scope="module")
def recognizer():
    with ns.Recognizer(model("ASR_MODEL"), device="cpu", threads=4) as recognizer:
        yield recognizer


def test_transcribe_file(recognizer):
    transcript = recognizer.transcribe(JFK)
    assert "ask not what your country" in transcript.text.lower()
    assert transcript.words and transcript.words[0].start_ms >= 0
    assert "-->" in transcript.to_srt()
    assert json.dumps(transcript.to_dict())


def test_inputs_are_equivalent(recognizer):
    samples, rate = ns.load_audio(JFK)
    from_path = recognizer.recognize(JFK).text
    assert recognizer.recognize(samples, rate).text == from_path
    assert recognizer.recognize(JFK.read_bytes()).text == from_path
    as_int16 = (samples * 32768).astype(np.int16)
    assert recognizer.recognize(as_int16, rate).text == from_path


def test_streaming_interims_and_finals(recognizer):
    if not recognizer.supports_streaming:
        pytest.skip("offline-only model")
    results = list(recognizer.stream_file(JFK))
    assert any(not r.is_final for r in results) and results[-1].is_final
    finals_only = list(recognizer.stream_file(JFK, interim_results=False))
    assert all(r.is_final for r in finals_only)


def test_cancellation(recognizer):
    token = ns.CancelToken()
    token.cancel()
    with pytest.raises(ns.CancelledError):
        recognizer.recognize(JFK, cancel=token)


def test_request_options_are_checked(recognizer):
    with pytest.raises(TypeError, match="unexpected option 'no_such'"):
        recognizer.recognize(JFK, no_such=1)
    with pytest.raises(TypeError, match="option 'max_alternatives'"):
        recognizer.recognize(JFK, max_alternatives="two")
    with pytest.raises(ns.InvalidArgumentError, match="task"):
        recognizer.recognize(JFK, task="summarize")
    # None keeps the library default.
    expected = recognizer.recognize(JFK).text
    assert recognizer.recognize(JFK, language=None, seed=None, boost=None).text == expected


def test_stream_keeps_its_options(recognizer):
    """The stream owns its request options (the callback state the C stream points at)."""
    if not recognizer.supports_streaming:
        pytest.skip("offline-only model")
    samples, rate = ns.load_audio(JFK)
    pieces: list[str] = []
    stream = recognizer.stream(on_text=pieces.append, cancel=ns.CancelToken(), boost=["country"])
    results = stream.push(samples, rate) + stream.finish()
    stream.close()
    assert "country" in " ".join(r.text for r in results if r.is_final).lower()
    with pytest.raises(ns.InvalidArgumentError, match="stream is closed"):
        stream.push(samples[:1600], rate)


def test_threads_share_a_recognizer(recognizer):
    samples, rate = ns.load_audio(JFK)
    expected = recognizer.recognize(samples, rate).text
    out: list[str] = []
    threads = [
        threading.Thread(target=lambda: out.append(recognizer.recognize(samples, rate).text))
        for _ in range(3)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert out == [expected] * 3


def test_batching(recognizer):
    samples, rate = ns.load_audio(JFK)
    expected = recognizer.recognize(samples, rate).text
    out: list[str] = []
    with ns.Recognizer(
        model("ASR_MODEL"), device="cpu", threads=4, batching={"max_batch_size": 4}
    ) as batched:
        threads = [
            threading.Thread(target=lambda: out.append(batched.recognize(samples, rate).text))
            for _ in range(2)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert out == [expected] * 2


def test_diarization():
    with ns.Diarizer(model("DIAR_MODEL"), device="cpu") as diarizer:
        segments = diarizer.diarize(AMI)
        assert segments and all(s.end > s.start and s.speaker >= 1 for s in segments)
        probs = diarizer.job(AMI).frame_probabilities()
        assert probs.shape[1] == diarizer.num_speakers


def test_diarized_transcript():
    with ns.Recognizer(
        model("ASR_MODEL"), device="cpu", diarization_model=model("DIAR_MODEL")
    ) as recognizer:
        transcript = recognizer.transcribe(AMI, diarize=True)
    assert {w.speaker for w in transcript.words} - {0}
    assert transcript.to_speaker_turns().startswith("Speaker ")


def tts_synthesizer(device: str = "cpu") -> ns.Synthesizer:
    return ns.Synthesizer(
        model("TTS_MODEL"),
        codec_model=model("CODEC_MODEL"),
        tokenizer_dir=model("TOKENIZER_DIR"),
        device=device,
    )


@pytest.fixture(scope="module")
def synthesizer():
    with tts_synthesizer() as synthesizer:
        yield synthesizer


def test_synthesis(synthesizer):
    tts = synthesizer
    audio = tts.synthesize("Hello there.", seed=1)
    assert audio.samples.dtype == np.int16 and audio.duration > 0.3
    prepared = tts.prepare("Hello there.", seed=1)
    assert prepared.tokens.size > 0
    np.testing.assert_array_equal(
        tts.synthesize_prepared(prepared).samples, tts.synthesize_prepared(prepared).samples
    )
    chunks = list(tts.stream("Hello there.", seed=1))
    assert sum(len(c) for c in chunks) > 0
    stream = tts.stream("A longer sentence so that more than one chunk is produced here.")
    next(stream)
    stream.close()  # cancels without an error


def test_synthesis_rejects_out_of_vocabulary_tokens(synthesizer):
    # On the CPU backend these would abort the interpreter in the embedding lookup.
    for tokens in ([-1], [10, 2**31 - 1]):
        with pytest.raises(ns.InvalidArgumentError, match="text vocabulary"):
            synthesizer.synthesize_tokens(tokens)
    assert synthesizer.synthesize("Hi.", seed=1, steps=8).duration > 0


def test_synthesis_callback_cancels(synthesizer):
    core = ns._core.Synthesizer
    prepared = synthesizer.prepare("Hello there.", seed=1)
    calls: list[int] = []

    def stop(pcm: bytes) -> bool:
        calls.append(len(pcm))
        return False

    for run in (
        lambda: core.synthesize(synthesizer, "Hello there.", stop, seed=1),
        lambda: core.synthesize_prepared(synthesizer, prepared, stop),
        lambda: core.synthesize_tokens(synthesizer, prepared.tokens.tolist(), stop),
    ):
        calls.clear()
        with pytest.raises(ns.CancelledError):
            run()
        assert len(calls) == 1


def test_synthesize_tokens_voice(synthesizer):
    tokens = synthesizer.prepare("Hello there.").tokens
    assert synthesizer.default_speaker != 1
    by_name = synthesizer.synthesize_tokens(tokens, voice=synthesizer.speakers[1], seed=1)
    by_index = synthesizer.synthesize_tokens(tokens, voice=1, seed=1)
    default = synthesizer.synthesize_tokens(tokens, seed=1)
    np.testing.assert_array_equal(by_name.samples, by_index.samples)
    assert not np.array_equal(by_name.samples, default.samples)
    with pytest.raises(ns.InvalidArgumentError, match="unknown voice_name"):
        synthesizer.synthesize_tokens(tokens, voice="no-such-voice")
    with pytest.raises(TypeError, match="language"):
        synthesizer.synthesize_tokens(tokens, language="de-DE")
    with pytest.raises(TypeError, match="unexpected option 'speed'"):
        synthesizer.synthesize("Hi.", speed=2)


def test_synthesizer_devices(synthesizer):
    with pytest.raises(ValueError, match="first GPU or the CPU"):
        ns.Synthesizer(
            model("TTS_MODEL"),
            codec_model=model("CODEC_MODEL"),
            tokenizer_dir=model("TOKENIZER_DIR"),
            device=1,
        )


def test_prepared_belongs_to_its_synthesizer(synthesizer):
    other = tts_synthesizer()
    prepared = other.prepare("Hello there.")
    del other  # the prepared request outlives its synthesizer
    replacement = tts_synthesizer()  # may get the freed native handle's address
    for tts in (replacement, synthesizer):
        with pytest.raises(ns.InvalidArgumentError, match="different synthesizer"):
            tts.synthesize_prepared(prepared)
    assert prepared.text == "Hello there."


def test_translator_rejects_bad_settings_before_loading(tmp_path):
    if "nmt" not in ns.components:
        pytest.skip("built without NMT")
    path = tmp_path / "not-loaded.gguf"
    path.write_bytes(b"")
    # one device or the CPU: not a model spread over the GPUs the process does have
    with pytest.raises(ns.InvalidArgumentError, match="no GPU 99"):
        ns.Translator(path, device=99)
    with pytest.raises(ns.InvalidArgumentError, match="must be -1"):
        ns.Translator(path, device=-2)
    with pytest.raises(ns.InvalidArgumentError, match="n_ctx must be at least 1"):
        ns.Translator(path, device="cpu", context_length=-1)
    with pytest.raises(ns.InvalidArgumentError, match="n_ctx must be at least 1"):
        ns.Translator(path, device="cpu", config={"model.n_ctx": 0})


def test_translation():
    with ns.Translator(model("NMT_MODEL"), device="cpu") as translator:
        assert translator.translate("Good morning", "en", "de")
        assert len(translator.translate(["One.", "Two."], "en", "fr")) == 2


# ---- closing engines ----

MiB = 1 << 20
LONG_TEXT = (
    "A longer sentence so that more than one chunk is produced here, and then some more words "
    "to make the synthesis take a while."
)


def gpu_free() -> int:
    """Free memory of GPU 0 (all processes); skips without a GPU."""
    for device in ns.devices():
        if device["type"] == "gpu" and device["gpu_index"] == 0:
            return device["memory_free"]
    pytest.skip("needs a GPU")


def engine(kind: str, device: str = "cpu"):
    """A new engine of `kind`; skips when its model is not set."""
    if kind == "asr":
        return ns.Recognizer(model("ASR_MODEL"), device=device, threads=4)
    if kind == "diarization":
        return ns.Diarizer(model("DIAR_MODEL"), device=device)
    if kind == "tts":
        if "tts" not in ns.components:
            pytest.skip("built without TTS")
        return tts_synthesizer(device)
    if "nmt" not in ns.components:
        pytest.skip("built without NMT")
    return ns.Translator(model("NMT_MODEL"), device=device)


def use(kind: str, engine) -> None:
    """A call that allocates the engine's compute buffers."""
    if kind == "asr":
        assert "country" in engine.recognize(JFK).text
    elif kind == "diarization":
        assert engine.diarize(AMI)
    elif kind == "tts":
        assert engine.synthesize("Hello there.", seed=1).duration > 0.3
    else:
        assert engine.translate("Good morning", "en", "de")


def fail(kind: str, engine) -> None:
    """A call that the engine rejects."""
    if kind == "asr":
        engine.recognize(JFK, task="summarize")
    elif kind == "diarization":
        engine.diarize(tone(0.1), sample_rate=1)
    elif kind == "tts":
        engine.synthesize_tokens([-1])
    else:
        engine.translate("Good morning", "en", "xx")


ENGINES = ["asr", "diarization", "tts", "nmt"]


@pytest.mark.parametrize("kind", ENGINES)
def test_close_frees_gpu_memory(kind):
    """close() frees the model's GPU memory at once, although a variable and a kept error (its
    traceback holds this frame) still reference the engine; so does the end of a with block."""
    before = gpu_free()
    first = engine(kind, "cuda:0")
    use(kind, first)
    with pytest.raises(ns.NemoSpeechError) as error:
        fail(kind, first)
    loaded = gpu_free()
    first.close()
    closed = gpu_free()
    assert first.closed and error.value.__traceback__.tb_frame.f_locals["first"] is first
    with engine(kind, "cuda:0") as second:
        use(kind, second)
        loaded_again = gpu_free()
    closed_again = gpu_free()
    print(
        f"{kind}: GPU free MiB before {before // MiB}, loaded {loaded // MiB}, closed "
        f"{closed // MiB}; with block: inside {loaded_again // MiB}, after {closed_again // MiB}"
    )
    held = before - loaded
    assert held > 64 * MiB, "the model should take GPU memory"
    # Back to the baseline, but for the CUDA kernels that the process loaded on first use.
    assert closed >= before - max(held // 10, 64 * MiB)
    assert loaded_again < closed - held // 2
    assert closed_again >= closed - 16 * MiB


def assert_closed(calls: dict, cls: type, what: str, exempt: set[str] = frozenset()) -> None:
    """Each of `calls` raises the closed error, and they cover every public member of `cls`."""
    public = {name for name in dir(cls) if not name.startswith("_")}
    assert set(calls) == public - {"close", "closed"} - exempt, "a public member is untested"
    for name, call in calls.items():
        with pytest.raises(ns.InvalidArgumentError, match=f"^{what} is closed$"):
            call()


def test_closed_recognizer_and_streams_raise():
    asr = engine("asr")
    result = asr.recognize(JFK)
    stream = asr.stream()
    stream.push(tone(), 16000)
    early = asr.stream()
    early.close()  # closed before its recognizer: unaffected
    gone = asr.stream()
    del gone  # garbage collected before its recognizer
    gc.collect()
    assert not asr.closed and not stream.closed
    asr.close()
    asr.close()  # a no-op
    assert asr.closed and stream.closed and early.closed
    assert result.text  # results are plain data
    assert_closed(
        {
            "model_name": lambda: asr.model_name,
            "sample_rate": lambda: asr.sample_rate,
            "supports_streaming": lambda: asr.supports_streaming,
            "supports_word_timestamps": lambda: asr.supports_word_timestamps,
            "supports_diarization": lambda: asr.supports_diarization,
            "supports_translation": lambda: asr.supports_translation,
            "supports_instructions": lambda: asr.supports_instructions,
            "languages": lambda: asr.languages,
            "translation_languages": lambda: asr.translation_languages,
            "warmup": asr.warmup,
            "recognize": lambda: asr.recognize(JFK),
            "transcribe": lambda: asr.transcribe(JFK),
            "stream": asr.stream,
            "transcribe_stream": lambda: list(asr.transcribe_stream([tone()], 16000)),
            "stream_file": lambda: list(asr.stream_file(JFK)),
        },
        ns.Recognizer,
        "recognizer",
        exempt={"config_help"},
    )
    assert_closed(
        {
            "push": lambda: stream.push(tone(), 16000),
            "drain": stream.drain,
            "force_endpoint": stream.force_endpoint,
            "finish": stream.finish,
            "stable_speaker_time": lambda: stream.stable_speaker_time,
            "refresh_speakers": lambda: stream.refresh_speakers(result),
        },
        ns.Stream,
        "stream",
    )
    stream.close()


def test_closed_diarizer_and_jobs_raise():
    with engine("diarization") as diarizer:
        live = diarizer.stream()
        live.push(tone(), 16000)
        offline = diarizer.job(AMI)
    assert diarizer.closed and live.closed and offline.closed
    diarizer.close()
    assert_closed(
        {
            "num_speakers": lambda: diarizer.num_speakers,
            "seconds_per_frame": lambda: diarizer.seconds_per_frame,
            "stream": diarizer.stream,
            "diarize": lambda: diarizer.diarize(AMI),
            "job": lambda: diarizer.job(AMI, streaming=True),
        },
        ns.Diarizer,
        "diarizer",
    )
    for job in (live, offline):  # an offline job closes with its diarizer as a live one
        assert_closed(
            {
                "push": lambda: job.push(tone(), 16000),
                "finish": job.finish,
                "segments": job.segments,
                "frame_count": lambda: job.frame_count,
                "frame_probs_start": lambda: job.frame_probs_start,
                "frame_probabilities": job.frame_probabilities,
            },
            ns.diar.DiarizationJob,
            "diarization job",
        )


def test_closed_synthesizer_raises(tmp_path):
    with engine("tts") as tts:
        prepared = tts.prepare("Hello there.")
    tts.close()
    assert tts.closed
    assert prepared.text == "Hello there." and prepared.tokens.size  # plain data
    assert_closed(
        {
            "sample_rate": lambda: tts.sample_rate,
            "speakers": lambda: tts.speakers,
            "languages": lambda: tts.languages,
            "model_name": lambda: tts.model_name,
            "default_language": lambda: tts.default_language,
            "default_speaker": lambda: tts.default_speaker,
            "text_normalization": lambda: tts.text_normalization,
            "warmup": tts.warmup,
            "prepare": lambda: tts.prepare("Hi."),
            "synthesize": lambda: tts.synthesize("Hi."),
            "synthesize_prepared": lambda: tts.synthesize_prepared(prepared),
            "synthesize_tokens": lambda: tts.synthesize_tokens(prepared.tokens),
            "stream": lambda: list(tts.stream("Hi.")),
            "save": lambda: tts.save("Hi.", tmp_path / "hi.wav"),
        },
        ns.Synthesizer,
        "synthesizer",
        exempt={"config_help"},
    )


def test_closed_translator_raises():
    with engine("nmt") as nmt:
        pass
    nmt.close()
    assert_closed(
        {
            "model_name": lambda: nmt.model_name,
            "translate": lambda: nmt.translate("Good morning", "en", "de"),
        },
        ns.Translator,
        "translator",
        exempt={"config_help", "language_pairs"},
    )
    assert ("en", "de") in ns.Translator.language_pairs()  # needs no model


def test_close_waits_for_the_call_in_flight():
    """close() waits for a running synthesis, whose callback still runs; calls that start
    meanwhile are refused at once."""
    tts = engine("tts")
    started, release = threading.Event(), threading.Event()
    outcome: list[object] = []

    def on_pcm(pcm: bytes) -> bool:
        started.set()
        release.wait()  # holds the synthesis in flight
        return True

    def synthesize() -> None:
        try:
            outcome.append(ns._core.Synthesizer.synthesize(tts, "Hello there.", on_pcm, seed=1))
        except BaseException as exc:  # noqa: BLE001 - checked below
            outcome.append(exc)

    worker = threading.Thread(target=synthesize)
    worker.start()
    assert started.wait(120)
    closer = threading.Thread(target=tts.close)
    closer.start()
    deadline = time.monotonic() + 30
    while not tts.closed and time.monotonic() < deadline:
        time.sleep(0.01)
    assert tts.closed  # close() has begun...
    closer.join(0.5)
    assert closer.is_alive()  # ...and waits for the synthesis
    with pytest.raises(ns.InvalidArgumentError, match="synthesizer is closed"):
        tts.synthesize("Hi.", seed=1)
    release.set()
    worker.join(120)
    closer.join(120)
    assert not worker.is_alive() and not closer.is_alive()
    assert len(outcome) == 1 and isinstance(outcome[0], tuple), outcome


def test_close_while_a_stream_is_suspended():
    """Closing a synthesizer whose stream() the caller stopped reading waits for that synthesis;
    the stream then yields what was synthesized."""
    tts = engine("tts")
    chunks = tts.stream(LONG_TEXT, seed=1)
    first = next(chunks)
    tts.close()
    rest = list(chunks)
    assert len(first) and sum(len(c) for c in rest) > 0


def test_callback_cannot_close_its_engine():
    """A PCM callback's call waits for the callback: closing the synthesizer there raises,
    instead of waiting for itself, and the synthesizer stays usable."""
    tts = engine("tts")
    core = ns._core.Synthesizer
    prepared = tts.prepare("Hello there.", seed=1)

    def close_it(pcm: bytes) -> bool:
        tts.close()
        return True

    for call in (
        lambda: core.synthesize(tts, "Hello there.", close_it, seed=1),
        lambda: core.synthesize_prepared(tts, prepared, close_it),
        lambda: core.synthesize_tokens(tts, prepared.tokens.tolist(), close_it),
    ):
        with pytest.raises(ns.NemoSpeechError, match="in a callback of its own call"):
            call()
        assert not tts.closed
    assert tts.synthesize("Hi.", seed=1, steps=8).duration > 0
    tts.close()
    assert tts.closed


def workload(kind: str, eng, device: str) -> dict:
    """Two calls for two threads: an offline request and a stream (an ASR stream's calls, and
    the PCM callback of a TTS stream on its synthesis thread). Shorter on the CPU."""
    samples, rate = ns.load_audio(JFK)
    text = LONG_TEXT
    if device == "cpu":
        samples, text = samples[: 4 * rate], "Hello there."

    def offline() -> str | float:
        if kind == "asr":
            return eng.recognize(samples, rate).text
        return eng.synthesize(text, seed=1).duration

    def streaming() -> str | float:
        if kind == "tts":
            output_rate = eng.sample_rate
            return sum(len(c) for c in eng.stream(text, seed=1)) / output_rate
        with eng.stream() as stream:
            results = []
            for i in range(0, len(samples), 2560):
                results += stream.push(samples[i : i + 2560], rate)
            return " ".join(r.text for r in results + stream.finish() if r.is_final)

    return {"offline": offline, "streaming": streaming}


def race(kind: str, device: str, rng: random.Random, span: float) -> dict:
    """Two threads start calls on a new engine, which is closed meanwhile, all at random times
    within `span` seconds; the calls' outcomes."""
    eng = engine(kind, device)
    outcomes: dict[str, object] = {}

    def run(name: str, work, delay: float) -> None:
        time.sleep(delay)
        try:
            outcomes[name] = work()
        except BaseException as exc:  # noqa: BLE001 - checked by the caller
            outcomes[name] = exc

    threads = [
        threading.Thread(target=run, args=(name, work, rng.uniform(0, span / 2)))
        for name, work in workload(kind, eng, device).items()
    ]
    for t in threads:
        t.start()
    time.sleep(rng.uniform(0, span))
    eng.close()
    assert eng.closed
    for t in threads:
        t.join(300)
        assert not t.is_alive()
    return outcomes


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("kind", ["asr", "tts"])
def test_close_races_calls_in_flight(kind, device):
    """Closing while two threads use the engine, 20 times at random points: each call completes,
    or raises the closed error when it started after close() began."""
    if device != "cpu":
        gpu_free()
    with engine(kind, device) as eng:  # also loads the model files into the page cache
        started = time.monotonic()
        for work in workload(kind, eng, device).values():
            work()
        span = time.monotonic() - started
    rng = random.Random(0)
    counts = {(name, done): 0 for name in ("offline", "streaming") for done in (True, False)}
    for _ in range(20):
        for name, outcome in race(kind, device, rng, 1.5 * span).items():
            if isinstance(outcome, ns.InvalidArgumentError) and str(outcome).endswith("closed"):
                counts[name, False] += 1
            elif isinstance(outcome, BaseException):
                raise outcome
            else:
                counts[name, True] += 1
                assert outcome if kind == "asr" else outcome > 0.3  # text, or seconds of audio
    print(
        f"{kind} on {device}: "
        + ", ".join(f"{n} {'completed' if d else 'refused'} {c}" for (n, d), c in counts.items())
    )
    assert counts["offline", True] and counts["offline", False], "close() should race the calls"


# ---- speech-LLM (SALM) and VoiceChat ----


def test_voicechat_config_and_cpu_refusal(tmp_path):
    if "voicechat" not in ns.components:
        pytest.skip("built without VoiceChat (NEMO_SPEECH_BUILD_S2S)")
    assert "--s2s.temperature" in ns.VoiceChat.config_help()
    with pytest.raises(ns.InvalidArgumentError, match="NVIDIA GPU"):
        ns.VoiceChat(tmp_path, device="cpu")
    with pytest.raises(ns.InvalidArgumentError, match="no.such"):
        ns.VoiceChat(tmp_path, config={"no.such": 1})
    # A step window past the longest perception input (70 x 1280 samples), before any device use.
    with pytest.raises(ns.InvalidArgumentError, match="max_chunks_for_inference"):
        ns.VoiceChat(tmp_path, device="cpu", config={"max_chunks_for_inference": 72})
    # More conversations than the llama.cpp contexts hold sequences for (127), before any load.
    with pytest.raises(ns.InvalidArgumentError, match="max_streams"):
        ns.VoiceChat(tmp_path, device="cpu", max_streams=200)
    with pytest.raises(ns.InvalidArgumentError, match="max_streams"):
        ns.VoiceChat(tmp_path, device="cpu", config={"max_streams": 200})
    with pytest.raises(ns.InvalidArgumentError, match="no GPU 99"):
        ns.VoiceChat(tmp_path, device=99)


def test_voicechat_conversation():
    if "voicechat" not in ns.components:
        pytest.skip("built without VoiceChat (NEMO_SPEECH_BUILD_S2S)")
    clip = os.environ.get("NEMO_SPEECH_TEST_VOICECHAT_CLIP")
    with ns.VoiceChat(model("VOICECHAT_DIR"), device="cuda:0", max_streams=2) as vc:
        if not clip:
            pytest.skip("set NEMO_SPEECH_TEST_VOICECHAT_CLIP to a short spoken question")
        with vc.conversation("You are a helpful assistant.") as conv:
            turn = conv.talk(clip, listen_seconds=6.0)
        assert turn.user_text.strip()
        assert turn.agent_text.strip() and len(turn.audio) > vc.output_sample_rate
        with vc.conversation() as a, vc.conversation() as b:  # max_streams=2
            with pytest.raises(ns.ResourceExhaustedError):
                vc.conversation()
            a.push(np.zeros(2560, dtype=np.float32), 16000)
            b.finish()


def test_voicechat_failures_release_resources():
    """A failed open and a failed step release what they hold. The end of the with block frees
    the model's GPU memory at once, although the errors kept here reference this frame and with
    it `vc`, and closes the conversation left open."""
    if "voicechat" not in ns.components:
        pytest.skip("built without VoiceChat (NEMO_SPEECH_BUILD_S2S)")
    from nemo_speech_cpp import voicechat

    before = gpu_free()
    with ns.VoiceChat(
        model("VOICECHAT_DIR"), device="cuda:0", max_streams=1, config={"max_steps": 6}
    ) as vc:
        vc.warmup()  # stops at the step budget and releases its conversation
        with pytest.raises(ns.NemoSpeechError, match="prefill"):
            vc.conversation("word " * 6000)  # longer than the LLM context
        with vc.conversation() as conv:  # the failed open released the only slot
            # Three outputs use the 6 steps; the fourth fails, and the error carries the three.
            with pytest.raises(ns.NemoSpeechError, match="step budget") as error:
                conv.push(np.zeros(4 * vc.samples_per_step, dtype=np.float32), vc.input_sample_rate)
            assert len(error.value.outputs) == 3
            assert all(len(o.audio) for o in error.value.outputs)
        with vc.conversation() as conv:
            # talk() pushes 80 ms chunks, so each output comes from another push than the failure.
            samples = np.zeros(vc.input_sample_rate, dtype=np.float32)
            with pytest.raises(ns.NemoSpeechError, match="step budget") as talk_error:
                conv.talk(samples, vc.input_sample_rate, listen_seconds=1.0)
            assert len(talk_error.value.outputs) == 3
        left_open = vc.conversation()
        loaded = gpu_free()
    closed = gpu_free()
    print(
        f"VoiceChat: GPU free MiB before {before // MiB}, loaded {loaded // MiB}, after the with "
        f"block {closed // MiB}"
    )
    assert error.value.__traceback__.tb_frame.f_locals["vc"] is vc
    assert loaded < before - 4096 * MiB and closed >= before - 512 * MiB
    assert vc.closed and left_open.closed
    assert_closed(
        {
            "output_sample_rate": lambda: vc.output_sample_rate,
            "input_sample_rate": lambda: vc.input_sample_rate,
            "samples_per_step": lambda: vc.samples_per_step,
            "warmup": vc.warmup,
            "conversation": vc.conversation,
        },
        ns.VoiceChat,
        "VoiceChat",
        exempt={"config_help"},
    )
    silence = np.zeros(2560, dtype=np.float32)
    assert_closed(
        {
            "push": lambda: left_open.push(silence, 16000),
            "respond": lambda: left_open.respond({"result": 1}),
            "finish": left_open.finish,
            "stream": lambda: list(left_open.stream([silence], 16000)),
            "talk": lambda: left_open.talk(silence, 16000, listen_seconds=0.1),
        },
        voicechat.Conversation,
        "conversation",
        exempt={"output_sample_rate"},  # a constant, kept by the conversation
    )


def test_speech_llm():
    with ns.Recognizer(
        model("SALM_MODEL"),
        device=os.environ.get("NEMO_SPEECH_TEST_SALM_DEVICE", "auto"),
        config={"salm.max_sequences": 2},
    ) as recognizer:
        assert recognizer.supports_instructions and not recognizer.supports_streaming
        pieces: list[str] = []
        result = recognizer.recognize(JFK, on_text=pieces.append, word_timestamps=True)
        assert "ask not what your country" in result.text.lower()
        usage = json.loads(result.details_json)["usage"]
        assert "".join(pieces).strip() and usage["completion_tokens"]

        def fail(_text: str) -> None:
            raise ZeroDivisionError("from on_text")

        with pytest.raises(ZeroDivisionError):  # re-raised; the native result is still released
            recognizer.recognize(JFK, on_text=fail)

        def close_it(_text: str) -> None:  # on a decoder thread, while recognize() waits
            recognizer.close()

        with pytest.raises(ns.NemoSpeechError, match="in a callback of its own call"):
            recognizer.recognize(JFK, on_text=close_it)
        assert not recognizer.closed
        if recognizer.supports_translation:
            german = recognizer.recognize(JFK, task="translate", target_language="de").text
            assert german and german != result.text
        with pytest.raises(ns.InvalidArgumentError):
            recognizer.stream()
    assert recognizer.closed
