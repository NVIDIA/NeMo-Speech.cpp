#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contract tests for the Phonon (gradium/phonon-*) GGUF converter.

The real-checkpoint conversion runs only when NEMO_SPEECH_TEST_PHONON_DIR names a local
gradium/phonon-* checkpoint directory (config.json, model.safetensors, tokenizer.json); voices come
from NEMO_SPEECH_TEST_PHONON_VOICES, by default a phonon-voices directory beside the checkpoint.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from conversion import phonon  # noqa: E402
from conversion.registry import (  # noqa: E402
    ConversionRequest,
    _normalized_outtype,
    convert_model,
    detect_architecture,
)

MODEL_DIR = Path(os.environ.get("NEMO_SPEECH_TEST_PHONON_DIR", "")).expanduser()
VOICES_DIR = Path(
    os.environ.get("NEMO_SPEECH_TEST_PHONON_VOICES", str(MODEL_DIR.parent / "phonon-voices"))
).expanduser()


def _minimal_config() -> dict:
    return {
        "flow_lm": {"d_model": 8, "num_heads": 2, "num_layers": 1},
        "mimi": {"n_residual_layers": 1, "channels": 1},
        "eos_threshold": 4.0,
    }


class PhononDetectionTest(unittest.TestCase):
    def test_flow_lm_and_mimi_config_is_phonon(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(_minimal_config()))
            self.assertTrue(phonon.is_phonon_dir(root))
            architecture, resolved = detect_architecture(ConversionRequest(str(root), root / "x"))
            self.assertEqual(architecture, "phonon")
            self.assertEqual(resolved, root.resolve())

    def test_explicit_architecture_resolves_the_local_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(_minimal_config()))
            request = ConversionRequest(str(root), root / "x", architecture="phonon")
            self.assertEqual(detect_architecture(request), ("phonon", root.resolve()))

    def test_hub_repository_is_detected_and_fetches_the_tokenizer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp)
            (snapshot / "config.json").write_text(json.dumps(_minimal_config()))
            files = ["config.json", "model.safetensors", "tokenizer.json"]
            with (
                mock.patch("conversion.registry.list_hugging_face_files", return_value=files),
                mock.patch(
                    "huggingface_hub.hf_hub_download", return_value=str(snapshot / "config.json")
                ),
                mock.patch(
                    "huggingface_hub.snapshot_download", return_value=str(snapshot)
                ) as download,
            ):
                request = ConversionRequest("gradium/phonon-x", snapshot / "x")
                self.assertEqual(detect_architecture(request), ("phonon", snapshot))
                request = ConversionRequest(
                    "gradium/phonon-x", snapshot / "x", architecture="phonon"
                )
                self.assertEqual(detect_architecture(request), ("phonon", snapshot))
            for call in download.call_args_list:
                self.assertIn("tokenizer.json", call.kwargs["allow_patterns"])

    def test_other_directories_are_not_phonon(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertFalse(phonon.is_phonon_dir(root))  # no config.json
            (root / "config.json").write_text("{not json")
            self.assertFalse(phonon.is_phonon_dir(root))
            (root / "config.json").write_text(json.dumps({"flow_lm": {}}))
            self.assertFalse(phonon.is_phonon_dir(root))
            (root / "config.json").write_text(json.dumps([1, 2]))
            self.assertFalse(phonon.is_phonon_dir(root))


class PhononOuttypeTest(unittest.TestCase):
    def test_default_and_allowed_outtypes(self) -> None:
        self.assertEqual(_normalized_outtype("phonon", "auto"), "q8_0")
        self.assertEqual(_normalized_outtype("phonon", "F32"), "f32")
        self.assertEqual(_normalized_outtype("phonon", "fp16"), "f16")
        self.assertEqual(_normalized_outtype("phonon", "q8_0"), "q8_0")
        for bad in ("bf16", "q4_k", "nvfp4"):
            with self.assertRaisesRegex(ValueError, "phonon does not support"):
                _normalized_outtype("phonon", bad)
        self.assertEqual(set(phonon.LINEAR_TYPES), {"f32", "f16", "q8_0"})


class PhononConfigTest(unittest.TestCase):
    def _config(self, **overrides) -> dict:
        cfg = {
            "flow_lm": {"gelu": "erf"},
            "mimi": {"gelu": "erf", "n_residual_layers": 1, "channels": 1},
            "conditioners": [{"name": "num_speakers", "type": "lut"}],
            "fuser": {"sum": ["num_speakers"]},
        }
        cfg.update(overrides)
        return cfg

    def test_supported_config_validates(self) -> None:
        phonon.validate_config(self._config())

    def test_unsupported_configs_are_rejected(self) -> None:
        cases = {
            "lsd_decode_steps": self._config(lsd_decode_steps=2),
            "prefix_sinks": self._config(prefix_sinks={"speaker_wavs": {}}),
            "voices": self._config(voices={"a": "b"}),
            "GELU": self._config(flow_lm={"gelu": "tanh"}),
            "not summed": self._config(fuser={"sum": []}),
            "conditioner type": self._config(
                conditioners=[{"name": "num_speakers", "type": "text"}], fuser={}
            ),
            "mono": self._config(mimi={"n_residual_layers": 1, "channels": 2}),
        }
        for message, cfg in cases.items():
            with self.subTest(message), self.assertRaises(ValueError):
                phonon.validate_config(cfg)

    def test_missing_voice_catalog_fails_before_loading_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps(self._config()))
            with (
                mock.patch.object(phonon, "load_safetensors") as load,
                self.assertRaisesRegex(FileNotFoundError, "voices.jsonl"),
            ):
                phonon.convert(root, root / "out.gguf", voices_dir=root / "missing")
            load.assert_not_called()
            with (
                mock.patch.object(phonon, "load_safetensors") as load,
                self.assertRaisesRegex(ValueError, "no voices"),
            ):
                phonon.convert(root, root / "out.gguf")
            load.assert_not_called()
            voices = root / "voices"
            voices.mkdir()
            entry = {"filename": "gone.safetensors", "name": "A", "language": "en"}
            (voices / "voices.jsonl").write_text(json.dumps(entry) + "\n")
            with (
                mock.patch.object(phonon, "load_safetensors") as load,
                self.assertRaisesRegex(FileNotFoundError, "gone.safetensors"),
            ):
                phonon.convert(root, root / "out.gguf", voices_dir=voices)
            load.assert_not_called()


class PhononLayoutTest(unittest.TestCase):
    def test_conv_weight_is_one_gemm_per_tap(self) -> None:
        torch.manual_seed(0)
        cin, cout, k, frames = 3, 5, 4, 9
        w = torch.randn(cout, cin, k)
        b = torch.randn(cout)
        x = torch.randn(cin, frames)
        laid = phonon.conv_weight(w)
        self.assertEqual(tuple(laid.shape), (k, cout, cin))
        self.assertTrue(laid.is_contiguous())
        # Causal conv: left-pad k-1 frames; tap j reads frame t + j of the padded input.
        padded = torch.cat([torch.zeros(cin, k - 1), x], dim=1)
        y = b[:, None].repeat(1, frames)
        for j in range(k):
            y = y + laid[j] @ padded[:, j : j + frames]
        ref = torch.nn.functional.conv1d(padded[None], w, b)[0]
        torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-5)

    def test_convtr_weight_gives_every_tap_in_one_gemm(self) -> None:
        torch.manual_seed(1)
        cin, cout, stride, frames = 4, 3, 2, 6
        k = 2 * stride
        w = torch.randn(cin, cout, k)
        x = torch.randn(cin, frames)
        laid = phonon.convtr_weight(w)
        self.assertEqual(tuple(laid.shape), (k * cout, cin))
        self.assertTrue(laid.is_contiguous())
        taps = (laid @ x).reshape(k, cout, frames)  # row k*Cout + co
        y = torch.zeros(cout, (frames - 1) * stride + k)
        for t in range(frames):
            for j in range(k):
                y[:, t * stride + j] += taps[j, :, t]
        ref = torch.nn.functional.conv_transpose1d(x[None], w, stride=stride)[0]
        torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-5)

    def test_sin_embedding(self) -> None:
        dim, max_period = 8, 10000.0
        half = dim // 2
        for position in (0.0, 1.0, 3.5, 100.0):
            got = phonon.sin_embedding(position, dim, max_period).numpy()
            i = np.arange(half, dtype=np.float64)
            phases = position / max_period ** (i / (half - 1))
            want = np.concatenate([np.cos(phases), np.sin(phases)])
            self.assertEqual(got.shape, (dim,))
            np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
        zero = phonon.sin_embedding(0.0, dim, max_period).numpy()
        np.testing.assert_array_equal(zero, [1, 1, 1, 1, 0, 0, 0, 0])
        # The first frequency is 1 and the last 1 / max_period.
        one = phonon.sin_embedding(1.0, dim, max_period).numpy()
        self.assertAlmostEqual(float(one[0]), float(np.cos(1.0)), places=6)
        self.assertAlmostEqual(float(one[2 * half - 1]), float(np.sin(1e-4)), places=9)


class PhononVoicesTest(unittest.TestCase):
    def test_voice_catalog_names_and_language_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, voices = root / "model", root / "voices"
            source.mkdir()
            voices.mkdir()
            (source / "default-voice.safetensors").write_bytes(b"")
            entries = [
                {
                    "filename": "voices/a.safetensors",
                    "name": "Easton",
                    "language": "en",
                    "locale": "en-us",
                },
                {
                    "filename": "voices/b.safetensors",
                    "name": "Maeve",
                    "language": "en",
                    "locale": "en-gb",
                },
                {"filename": "voices/c.safetensors", "name": "Jean", "language": "fr"},
            ]
            (voices / "voices.jsonl").write_text("\n".join(json.dumps(e) for e in entries) + "\n\n")
            found = phonon.find_voices(source, voices, ["en"])
            self.assertEqual([n for n, _ in found], ["default", "en_us_Easton", "en_gb_Maeve"])
            self.assertEqual(found[1][1], voices / "voices/a.safetensors")
            everything = phonon.find_voices(source, voices, [])
            self.assertEqual(everything[-1][0], "fr_Jean")

            (voices / "voices.jsonl").write_text(
                json.dumps(entries[0]) + "\n" + json.dumps(entries[0]) + "\n"
            )
            with self.assertRaisesRegex(ValueError, "duplicate"):
                phonon.find_voices(source, voices, ["en"])
            with self.assertRaises(FileNotFoundError):
                phonon.find_voices(source, root / "missing", ["en"])


@unittest.skipUnless(
    os.environ.get("NEMO_SPEECH_TEST_PHONON_DIR")
    and (MODEL_DIR / "config.json").is_file()
    and (MODEL_DIR / "model.safetensors").is_file(),
    "set NEMO_SPEECH_TEST_PHONON_DIR to a gradium/phonon-* checkpoint directory",
)
class PhononRealConversionTest(unittest.TestCase):
    def test_f32_conversion(self) -> None:
        import gguf

        voices_dir = VOICES_DIR if (VOICES_DIR / "voices.jsonl").is_file() else None
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "phonon.f32.gguf"
            meta = Path(tmp) / "meta.json"
            request = ConversionRequest(
                str(MODEL_DIR), out, outtype="f32", voices_dir=voices_dir, metadata_json=meta
            )
            self.assertEqual(convert_model(request), "phonon")
            info = json.loads(meta.read_text())
            reader = gguf.GGUFReader(str(out))

            self.assertEqual(info["architecture"], "phonon")
            self.assertEqual(info["outtype"], "f32")
            self.assertEqual(info["mimi_outtype"], "f32")
            self.assertEqual(len(reader.tensors), info["tensors"])

            names = [t.name for t in reader.tensors]
            self.assertEqual(len(names), len(set(names)))
            self.assertTrue(all(len(n) <= phonon.GGML_MAX_NAME for n in names))
            for t in reader.tensors:
                self.assertEqual(t.tensor_type, gguf.GGMLQuantizationType.F32, t.name)

            fields = reader.fields
            self.assertEqual(bytes(fields["general.architecture"].parts[-1]).decode(), "phonon")
            for key in (
                "phonon.flow_lm.num_layers",
                "phonon.flow_lm.d_model",
                "phonon.mimi.ratios",
                "phonon.voice_names",
                "phonon.languages",
                "phonon.tokenizer.pieces",
                "phonon.tokenizer.scores",
                "phonon.tokenizer.unk_id",
                "phonon.tokenizer.byte_fallback",
                "phonon.conditions",
            ):
                self.assertIn(key, fields)

            def strings(key: str) -> list[str]:
                f = fields[key]
                return [bytes(f.parts[i]).decode() for i in f.data]

            cfg = json.loads((MODEL_DIR / "config.json").read_text())
            num_layers = int(fields["phonon.flow_lm.num_layers"].parts[-1][0])
            self.assertEqual(num_layers, cfg["flow_lm"]["num_layers"])
            tok = json.loads((MODEL_DIR / "tokenizer.json").read_text())["model"]
            pieces = strings("phonon.tokenizer.pieces")
            self.assertEqual(pieces, [p for p, _ in tok["vocab"]])
            self.assertEqual(len(fields["phonon.tokenizer.scores"].data), len(pieces))

            voice_names = strings("phonon.voice_names")
            self.assertEqual(voice_names, info["voices"])
            voice_tensors = sorted(n for n in names if n.startswith("voice."))
            self.assertEqual(len(voice_tensors), len(voice_names))
            conditions = bytes(fields["phonon.conditions"].parts[-1]).decode()
            self.assertEqual(json.loads(conditions), info["conditions"])

            # One tensor set per flow-LM layer, flow-head block and Mimi stage, plus voices.
            core = len(names) - len(voice_names)
            self.assertEqual(sum(n.startswith("lm.blk.") for n in names), 8 * num_layers)
            if MODEL_DIR.name == "phonon-31m-en":
                self.assertEqual(core, 146)
                if voices_dir is not None:
                    self.assertEqual(len(names), 184)  # 146 + default + 37 catalog voices


if __name__ == "__main__":
    unittest.main()
