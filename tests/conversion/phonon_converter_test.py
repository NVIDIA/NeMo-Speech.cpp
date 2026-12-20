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
                # Each path downloads the snapshot itself (with the tokenizer), not only the
                # config: automatic detection first, then an explicit architecture.
                request = ConversionRequest("gradium/phonon-x", snapshot / "x")
                self.assertEqual(detect_architecture(request), ("phonon", snapshot))
                download.assert_called_once()
                self.assertIn("tokenizer.json", download.call_args.kwargs["allow_patterns"])
                download.reset_mock()
                request = ConversionRequest(
                    "gradium/phonon-x", snapshot / "x", architecture="phonon"
                )
                self.assertEqual(detect_architecture(request), ("phonon", snapshot))
                download.assert_called_once()
                self.assertIn("tokenizer.json", download.call_args.kwargs["allow_patterns"])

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


class PhononSmallModelConfigTest(unittest.TestCase):
    """The formats of phonon-13.3m-en / 6.8m-en (drifting flow head, small Mimi decoder) and
    phonon-4.5m-en-9voices (voice_name table instead of a voice prompt, older config)."""

    def _table(self, default: str | None = "b.x") -> dict:
        lut = {"n_bins": 3, "dim": 4, "tokenizer": "noop", "possible_values": ["a.x", "b.x", "c.x"]}
        if default is not None:
            lut["default_value"] = default
        return {"name": "voice_name", "type": "lut", "lut": lut}

    def _config(self, **overrides) -> dict:
        cfg = {
            "flow_lm": {"gelu": "erf"},
            "mimi": {"gelu": "erf", "n_residual_layers": 1, "channels": 1},
            "conditioners": [{"name": "num_speakers", "type": "lut"}],
            "fuser": {"sum": ["num_speakers"]},
        }
        cfg.update(overrides)
        return cfg

    def test_flow_types(self) -> None:
        for ft in ("lsd", "drifting", "pointwise"):
            cfg = self._config(flow_lm={"gelu": "erf", "flow_type": ft, "flow_decode": "direct"})
            phonon.validate_config(cfg)
            self.assertEqual(phonon.flow_type(cfg), ft)
        self.assertEqual(phonon.flow_type(self._config()), "lsd")
        with self.assertRaisesRegex(ValueError, "flow_type"):
            phonon.validate_config(self._config(flow_lm={"gelu": "erf", "flow_type": "euler"}))
        with self.assertRaisesRegex(ValueError, "z_dim"):
            phonon.validate_config(self._config(flow_lm={"gelu": "erf", "z_dim": 64}))

    def test_voice_prompt_follows_the_fuser(self) -> None:
        self.assertTrue(phonon.takes_voice_prompt(self._config()))  # no prepend: older configs
        fuser = {"sum": [], "prepend": ["transcript_in_segment", "speaker_wavs"]}
        self.assertTrue(phonon.takes_voice_prompt(self._config(fuser=fuser)))
        fuser = {"sum": [], "prepend": ["transcript_in_segment"]}
        self.assertFalse(phonon.takes_voice_prompt(self._config(fuser=fuser)))

    def test_table_voices_put_the_default_first(self) -> None:
        fuser = {"sum": ["voice_name"], "prepend": ["transcript_in_segment"], "trim_prepend": True}
        cfg = self._config(conditioners=[self._table()], fuser=fuser)
        phonon.validate_config(cfg)
        self.assertEqual(phonon.table_voices(cfg), ["b.x", "a.x", "c.x"])
        # No default (or one that is not a value): the listed order.
        cfg = self._config(conditioners=[self._table(None)], fuser=fuser)
        self.assertEqual(phonon.table_voices(cfg), ["a.x", "b.x", "c.x"])
        cfg = self._config(conditioners=[self._table("zz")], fuser=fuser)
        self.assertEqual(phonon.table_voices(cfg), ["a.x", "b.x", "c.x"])
        # A checkpoint with a voice prompt has none, and a table on it is rejected.
        prompted = self._config(conditioners=[self._table()], fuser={"sum": ["voice_name"]})
        self.assertEqual(phonon.table_voices(prompted), [])
        with self.assertRaisesRegex(ValueError, "voice prompt"):
            phonon.validate_config(prompted)

    def test_table_voice_names_come_from_the_catalog(self) -> None:
        self.assertEqual(
            phonon.table_voice_names(["a.x", "b.x"], None), [("a", "a.x"), ("b", "b.x")]
        )
        with tempfile.TemporaryDirectory() as tmp:
            voices = Path(tmp)
            entry = {
                "filename": "v.safetensors",
                "name": "Toby",
                "voice_id": "b",
                "locale": "en-gb",
            }
            (voices / "voices.jsonl").write_text(json.dumps(entry) + "\n")
            self.assertEqual(
                phonon.table_voice_names(["a.x", "b.x"], voices),
                [("a", "a.x"), ("en_gb_Toby", "b.x")],
            )
            with self.assertRaisesRegex(ValueError, "duplicate"):
                phonon.table_voice_names(["a.x", "a.y"], voices)


def _write_tiny_checkpoint(root: Path, *, small: bool) -> dict:
    """A random-weight checkpoint in the published layout. small=False: a 31m-style model (LSD head
    with time embeddings, voice prompt, Mimi transformer as wide as the codec). small=True: the
    newer formats together (drifting head, low-rank text table, voice_name table without a voice
    prompt, Mimi transformer and SEANet narrower than the codec)."""
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(7 if small else 3)
    sd: dict[str, torch.Tensor] = {}

    def t(name: str, *shape: int) -> None:
        sd[name] = torch.randn(*shape, generator=g) * 0.1

    d, heads, ff, ldim, C, depth, vocab = 8, 2, 16, 4, 8, 2, 6
    lut_dim = 4 if small else d
    mimi_dim, tf_dim, dec_dim, nf = 16, (8 if small else 16), (8 if small else 16), 2
    ratios, stride = [2], 2
    fl, mm = "flow_lm.", "mimi."
    cp = fl + "condition_provider.conditioners."
    t(cp + "transcript_in_segment.embed.weight", vocab, lut_dim)
    if small:
        t(cp + "transcript_in_segment.output_proj.weight", d, lut_dim)
        t(cp + "voice_name.embed.weight", 4, 4)
        t(cp + "voice_name.output_proj.weight", d, 4)
    else:
        t(cp + "speaker_wavs.output_proj.weight", d, mimi_dim)
    t(cp + "num_speakers.embed.weight", 32, 16)
    t(cp + "num_speakers.output_proj.weight", d, 16)
    t(cp + "duration_delta.output_proj.weight", d, 128)
    for n, shape in [
        ("input_linear.weight", (d, ldim)),
        ("bos_emb", (ldim,)),
        ("out_norm.weight", (d,)),
        ("out_norm.bias", (d,)),
        ("out_eos.weight", (1, d)),
        ("out_eos.bias", (1,)),
        ("emb_std", (ldim,)),
        ("emb_mean", (ldim,)),
    ]:
        t(fl + n, *shape)
    p = fl + "transformer.layers.0."
    for n, shape in [
        ("norm1.weight", (d,)),
        ("norm1.bias", (d,)),
        ("norm2.weight", (d,)),
        ("norm2.bias", (d,)),
        ("self_attn.in_proj.weight", (3 * d, d)),
        ("self_attn.out_proj.weight", (d, d)),
        ("linear1.weight", (ff, d)),
        ("linear2.weight", (d, ff)),
    ]:
        t(p + n, *shape)
    fp = fl + "flow_net."
    for n, shape in [
        ("input_proj.weight", (C, ldim)),
        ("input_proj.bias", (C,)),
        ("cond_embed.weight", (C, d)),
        ("cond_embed.bias", (C,)),
        ("final_layer.adaLN_modulation.1.weight", (2 * C, C)),
        ("final_layer.adaLN_modulation.1.bias", (2 * C,)),
        ("final_layer.linear.weight", (ldim, C)),
        ("final_layer.linear.bias", (ldim,)),
    ]:
        t(fp + n, *shape)
    for i in range(depth):
        r = f"{fp}res_blocks.{i}."
        for n, shape in [
            ("in_ln.weight", (C,)),
            ("in_ln.bias", (C,)),
            ("mlp.0.weight", (C, C)),
            ("mlp.0.bias", (C,)),
            ("mlp.2.weight", (C, C)),
            ("mlp.2.bias", (C,)),
            ("adaLN_modulation.1.weight", (3 * C, C)),
            ("adaLN_modulation.1.bias", (3 * C,)),
        ]:
            t(r + n, *shape)
    if not small:
        for i in range(2):
            e = f"{fp}time_embed.{i}."
            t(e + "freqs", 128)
            t(e + "mlp.0.weight", C, 256)
            t(e + "mlp.0.bias", C)
            t(e + "mlp.2.weight", C, C)
            t(e + "mlp.2.bias", C)
            t(e + "mlp.3.alpha", C)
    t(mm + "quantizer.output_proj.weight", mimi_dim, ldim, 1)
    t(mm + "upsample.convtr.convtr.weight", mimi_dim, 1, 2 * stride)
    tp = mm + "decoder_transformer."
    if small:
        t(tp + "input_proj.weight", tf_dim, mimi_dim)
    p = tp + "transformer.layers.0."
    for n, shape in [
        ("norm1.weight", (tf_dim,)),
        ("norm1.bias", (tf_dim,)),
        ("norm2.weight", (tf_dim,)),
        ("norm2.bias", (tf_dim,)),
        ("self_attn.in_proj.weight", (3 * tf_dim, tf_dim)),
        ("self_attn.out_proj.weight", (tf_dim, tf_dim)),
        ("linear1.weight", (ff, tf_dim)),
        ("linear2.weight", (tf_dim, ff)),
        ("layer_scale_1.scale", (tf_dim,)),
        ("layer_scale_2.scale", (tf_dim,)),
    ]:
        t(p + n, *shape)
    dp = mm + "decoder.model."
    c0 = nf * 2
    t(dp + "0.conv.weight", c0, dec_dim, 3)
    t(dp + "0.conv.bias", c0)
    t(dp + "2.convtr.weight", c0, nf, 2 * ratios[0])
    t(dp + "2.convtr.bias", nf)
    t(dp + "3.block.1.conv.weight", nf // 2, nf, 3)
    t(dp + "3.block.1.conv.bias", nf // 2)
    t(dp + "3.block.3.conv.weight", nf, nf // 2, 1)
    t(dp + "3.block.3.conv.bias", nf)
    t(dp + "5.conv.weight", 1, nf, 3)
    t(dp + "5.conv.bias", 1)
    save_file({k: v.contiguous() for k, v in sd.items()}, str(root / "model.safetensors"))

    mimi = {
        "channels": 1,
        "sample_rate": 100,
        "frame_rate": 25.0,
        "dimension": mimi_dim,
        "n_filters": nf,
        "n_residual_layers": 1,
        "ratios": ratios,
        "kernel_size": 3,
        "last_kernel_size": 3,
        "residual_kernel_size": 3,
        "compress": 2,
        "transformer_d_model": tf_dim,
        "transformer_num_heads": 2,
        "transformer_num_layers": 1,
        "transformer_context": 10,
        "transformer_max_period": 10000.0,
        "transformer_dim_feedforward": ff,
    }
    if small:
        mimi["decoder_dimension"] = dec_dim
    flow = {
        "d_model": d,
        "num_heads": heads,
        "num_layers": 1,
        "dim_feedforward": ff,
        "max_period": 10000.0,
        "lut_dim": lut_dim,
        "flow_dim": C,
        "flow_depth": depth,
        "ldim": ldim,
        "time_rms_norm": "rms",
    }
    conditioners = [
        {
            "type": "lut",
            "name": "num_speakers",
            "lut": {"n_bins": 31, "dim": 16, "tokenizer": "noop", "possible_values": ["0", "1"]},
        },
        {
            "type": "continuous",
            "name": "duration_delta",
            "continuous": {"scale_factor": 1000.0, "dim": 128, "max_period": 10000.0},
        },
    ]
    fuser = {"sum": ["num_speakers", "duration_delta"]}
    if small:
        flow.update(flow_type="drifting", flow_decode="direct")
        conditioners.append(
            {
                "type": "lut",
                "name": "voice_name",
                "lut": {
                    "n_bins": 3,
                    "dim": 4,
                    "tokenizer": "noop",
                    "default_value": "vB.e@1",
                    "possible_values": ["vA.e@1", "vB.e@1", "vC.e@1"],
                },
            }
        )
        fuser = {
            "sum": ["num_speakers", "voice_name", "duration_delta"],
            "prepend": ["transcript_in_segment"],
            "trim_prepend": True,
        }
    cfg = {
        "languages": ["en"],
        "flow_lm": flow,
        "mimi": mimi,
        "lsd_decode_steps": 1,
        "eos_threshold": 4.0,
        "model_id": {"sig": "tiny", "epoch": 1},
        "conditioners": conditioners,
        "fuser": fuser,
    }
    (root / "config.json").write_text(json.dumps(cfg))
    pieces = [
        ["<unk>", 0.0],
        ["\u2581", -1.0],
        ["a", -2.0],
        ["b", -2.0],
        ["\u2581a", -1.5],
        [".", -3.0],
    ]
    tok = {
        "model": {"type": "Unigram", "unk_id": 0, "vocab": pieces, "byte_fallback": False},
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581", "split": True},
    }
    (root / "tokenizer.json").write_text(json.dumps(tok))
    if not small:
        from safetensors.torch import save_file as save

        save(
            {"speaker_wavs": torch.randn(1, mimi_dim, 3, generator=g)},
            str(root / "default-voice.safetensors"),
        )
    return sd


class PhononSmallModelConversionTest(unittest.TestCase):
    def _convert(self, small: bool, voices: Path | None = None):
        import gguf

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        sd = _write_tiny_checkpoint(root, small=small)
        out = root / "out.gguf"
        phonon.convert(root, out, outtype="f32", voices_dir=voices)
        reader = gguf.GGUFReader(str(out))
        tensors = {t.name: np.array(t.data) for t in reader.tensors}
        return sd, reader.fields, tensors

    @staticmethod
    def _strings(fields, key: str) -> list[str]:
        f = fields[key]
        return [bytes(f.parts[i]).decode() for i in f.data]

    def test_31m_style_checkpoint_writes_no_new_keys(self) -> None:
        sd, fields, tensors = self._convert(small=False)
        for key in (
            "phonon.flow_lm.flow_type",
            "phonon.mimi.tf_d_model",
            "phonon.mimi.decoder_dimension",
            "phonon.voice_prompt",
            "phonon.voice_ids",
        ):
            self.assertNotIn(key, fields)
        for name in ("lm.voice_cond", "mm.tf.in.w", "mm.tf.out.w"):
            self.assertNotIn(name, tensors)
        self.assertIn("lm.spk_proj.w", tensors)
        self.assertEqual(self._strings(fields, "phonon.voice_names"), ["default"])
        # LSD: the step's time embedding is folded into the conditioning bias.
        fp = "flow_lm.flow_net."
        t_const = 0.5 * (
            phonon.time_embedding(sd, 0, 0.0, "rms") + phonon.time_embedding(sd, 1, 1.0, "rms")
        )
        np.testing.assert_allclose(
            tensors["fn.cond.b"],
            (sd[fp + "cond_embed.bias"] + t_const).numpy(),
            rtol=1e-5,
            atol=1e-6,
        )

    def test_small_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            voices = Path(tmp)
            entry = {
                "filename": "x.safetensors",
                "name": "Cleo",
                "voice_id": "vC",
                "locale": "en-us",
            }
            (voices / "voices.jsonl").write_text(json.dumps(entry) + "\n")
            sd, fields, tensors = self._convert(small=True, voices=voices)
        self.assertEqual(bytes(fields["phonon.flow_lm.flow_type"].parts[-1]).decode(), "drifting")
        self.assertEqual(int(fields["phonon.mimi.tf_d_model"].parts[-1][0]), 8)
        self.assertEqual(int(fields["phonon.mimi.decoder_dimension"].parts[-1][0]), 8)
        self.assertFalse(bool(fields["phonon.voice_prompt"].parts[-1][0]))
        # Table voices, the default first, named from the catalog where it knows the id.
        self.assertEqual(self._strings(fields, "phonon.voice_names"), ["vB", "vA", "en_us_Cleo"])
        self.assertEqual(self._strings(fields, "phonon.voice_ids"), ["vB.e@1", "vA.e@1", "vC.e@1"])
        self.assertNotIn("lm.spk_proj.w", tensors)
        self.assertFalse(any(n.startswith("voice.") for n in tensors))
        cfg = json.loads(bytes(fields["phonon.config_json"].parts[-1]).decode())
        want = [
            phonon.summed_conditions(cfg, sd, {"voice_name": v})[0].numpy()
            for v in ("vB.e@1", "vA.e@1", "vC.e@1")
        ]
        np.testing.assert_allclose(tensors["lm.voice_cond"], np.stack(want), rtol=1e-6, atol=1e-7)
        # The default voice's is also the input bias.
        np.testing.assert_allclose(tensors["lm.input.b"], want[0], rtol=1e-6, atol=1e-7)
        self.assertFalse(np.allclose(want[0], want[1]))
        conditions = json.loads(bytes(fields["phonon.conditions"].parts[-1]).decode())
        self.assertEqual(conditions["voice_name"], "vB.e@1")
        # Drifting: no time conditioning folded into the bias.
        np.testing.assert_array_equal(
            tensors["fn.cond.b"], sd["flow_lm.flow_net.cond_embed.bias"].numpy()
        )
        # The low-rank text table is multiplied out to d_model.
        tc = "flow_lm.condition_provider.conditioners.transcript_in_segment."
        np.testing.assert_allclose(
            tensors["lm.text_embd"],
            (sd[tc + "embed.weight"] @ sd[tc + "output_proj.weight"].t()).numpy(),
            rtol=1e-6,
            atol=1e-7,
        )
        self.assertEqual(int(fields["phonon.flow_lm.text_vocab"].parts[-1][0]), 6)
        np.testing.assert_array_equal(
            tensors["mm.tf.in.w"], sd["mimi.decoder_transformer.input_proj.weight"].numpy()
        )
        self.assertNotIn("mm.tf.out.w", tensors)  # decoder_dimension == transformer_d_model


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
            prompted = phonon.takes_voice_prompt(
                json.loads((MODEL_DIR / "config.json").read_text())
            )
            # A voice-table checkpoint (phonon-4.5m-en-9voices) keeps its voices in lm.voice_cond.
            self.assertEqual(len(voice_tensors), len(voice_names) if prompted else 0)
            conditions = bytes(fields["phonon.conditions"].parts[-1]).decode()
            self.assertEqual(json.loads(conditions), info["conditions"])

            # One tensor set per flow-LM layer, flow-head block and Mimi stage, plus voices.
            core = len(names) - len(voice_tensors)
            self.assertEqual(sum(n.startswith("lm.blk.") for n in names), 8 * num_layers)
            if MODEL_DIR.name == "phonon-31m-en":
                self.assertEqual(core, 146)
                if voices_dir is not None:
                    self.assertEqual(len(names), 184)  # 146 + default + 37 catalog voices


if __name__ == "__main__":
    unittest.main()
