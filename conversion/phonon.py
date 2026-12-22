# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Convert a Phonon TTS checkpoint (gradium/phonon-*) to GGUF.

Phonon is a Pocket-TTS style model: a causal transformer "flow LM" that emits one 32-d latent per
80 ms frame through a one-step flow-matching MLP head, and a streaming Mimi decoder (upsample,
windowed transformer, SEANet) that turns latents into 24 kHz audio.

The source is a checkpoint directory as published on Hugging Face (config.json,
model.safetensors, tokenizer.json). Voices (speaker_wavs latents) are embedded from a
phonon-voices directory and/or the checkpoint's default-voice.safetensors.

Constant subgraphs are folded here so the runtime does less per frame:
  * the summed conditioners (num_speakers="1", duration_delta=0.0) become the bias of
    flow_lm.input_linear, which only the sampling step uses;
  * the flow head's averaged time embedding (s=0, t=1; one LSD step) is added to the bias of
    cond_embed (drifting and pointwise heads have no time conditioning);
  * a low-rank text embedding (lut_dim < d_model) is multiplied out by its output_proj;
  * the six ResBlock and the FinalLayer adaLN projections, which all read silu(y), are
    concatenated into one matrix;
  * Mimi's latent de-normalization (x * emb_std + emb_mean) is folded into the 1x1 output_proj.
Checkpoints that take no voice prompt and are conditioned on a `voice_name` table instead (the
reference's VOICE_CONDITIONER) get one voice per table value, each a summed-conditioner vector
(`lm.voice_cond`) rather than speaker latents.
Activations are channel-major (each frame a contiguous channel vector); conv weights are re-laid
out for that, see `conv_weight` and `convtr_weight`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import torch

ARCH = "phonon"
GGML_MAX_NAME = 63
# Linear-layer classes whose dtype follows the requested outtype.
LINEAR_TYPES = {
    "f32": gguf.GGMLQuantizationType.F32,
    "f16": gguf.GGMLQuantizationType.F16,
    "q8_0": gguf.GGMLQuantizationType.Q8_0,
}
DEFAULT_CONDITIONS = {"num_speakers": "1", "duration_delta": "0.0", "padding_bonus": "0.0"}
SUPPORTED_LANGS = ("en", "fr", "de", "es", "pt")
# The conditioner whose values name the voices of a checkpoint without a voice prompt.
VOICE_CONDITIONER = "voice_name"
# The flow head's sampler (ptts FlowType): lsd (one solver step, conditioned on two times),
# drifting (one time-free evaluation whose output is the latent) or pointwise (one time-free
# evaluation whose output is added to the noise).
FLOW_TYPES = ("lsd", "drifting", "pointwise")


def is_phonon_dir(path: Path) -> bool:
    cfg = path / "config.json"
    if not cfg.is_file():
        return False
    try:
        data = json.loads(cfg.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and "flow_lm" in data and "mimi" in data


def load_safetensors(path: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    return {k: v.float() for k, v in load_file(str(path)).items()}


def flow_type(cfg: dict[str, Any]) -> str:
    return cfg["flow_lm"].get("flow_type", "lsd")


def takes_voice_prompt(cfg: dict[str, Any]) -> bool:
    """As ptts TTSConfig::takes_voice_prompt: a fuser that does not list what it prepends is taken
    to prepend the `speaker_wavs` voice prompt, as every older config does."""
    prepend = (cfg.get("fuser") or {}).get("prepend")
    return prepend is None or "speaker_wavs" in prepend


def voice_table(cfg: dict[str, Any]) -> dict[str, Any] | None:
    for c in cfg.get("conditioners", []):
        if c["name"] == VOICE_CONDITIONER and c["type"] == "lut":
            return c["lut"]
    return None


def table_voices(cfg: dict[str, Any]) -> list[str]:
    """As ptts TTSConfig::table_voices: the `voice_name` table's values, the default first (its
    `default_value` when that is one of them, else the first listed). Empty for a checkpoint that
    takes a voice prompt or has no table."""
    lut = voice_table(cfg)
    if takes_voice_prompt(cfg) or lut is None:
        return []
    values = list(lut.get("possible_values") or [])
    default = lut.get("default_value")
    if default in values:
        values.remove(default)
        values.insert(0, default)
    return values


def validate_config(cfg: dict[str, Any]) -> None:
    if cfg.get("lsd_decode_steps", 1) != 1:
        raise ValueError(f"only lsd_decode_steps == 1 is supported, got {cfg['lsd_decode_steps']}")
    if cfg.get("prefix_sinks"):
        raise ValueError("checkpoints with prefix_sinks are not supported")
    if cfg.get("voices"):
        raise ValueError("checkpoints with baked-in voices are not supported")
    flow = cfg["flow_lm"]
    if flow.get("gelu", "erf") != "erf" or cfg["mimi"].get("gelu", "erf") != "erf":
        raise ValueError("only the erf GELU is supported")
    if flow_type(cfg) not in FLOW_TYPES:
        raise ValueError(f"unsupported flow_type {flow_type(cfg)!r}")
    for k in ("z_dim", "attn_dim", "num_kv_heads"):
        if flow.get(k) is not None:
            raise ValueError(f"flow_lm.{k} is not supported")
    # flow_lm.flow_decode (in some exports) is not read by the reference: ignored.
    if voice_table(cfg) is not None and takes_voice_prompt(cfg):
        raise ValueError(
            f"a {VOICE_CONDITIONER!r} table on a checkpoint that takes a voice prompt is not "
            "supported"
        )
    if not takes_voice_prompt(cfg) and voice_table(cfg) is not None and not table_voices(cfg):
        raise ValueError(f"the {VOICE_CONDITIONER!r} table lists no values")
    fuser = cfg.get("fuser") or {}
    for c in cfg.get("conditioners", []):
        if fuser and c["name"] not in fuser.get("sum", []):
            raise ValueError(f"conditioner {c['name']!r} is not summed; unsupported fusion")
        if c["type"] not in ("lut", "continuous"):
            raise ValueError(f"unsupported conditioner type {c['type']!r}")
    mimi = cfg["mimi"]
    if mimi["n_residual_layers"] != 1 or mimi["channels"] != 1:
        raise ValueError("only single-residual, mono Mimi decoders are supported")


def sin_embedding(position: float, dim: int, max_period: float) -> torch.Tensor:
    half = dim // 2
    i = torch.arange(half, dtype=torch.float32)
    phases = position / (max_period ** (i / (half - 1)))
    return torch.cat([phases.cos(), phases.sin()])


def summed_conditions(
    cfg: dict[str, Any], sd: dict[str, torch.Tensor], values: dict[str, str] | None = None
) -> tuple[torch.Tensor, dict]:
    """The summed conditioner vector (as ptts Conditioners::sum): each conditioner at its value in
    `values`, else its default."""
    d_model = cfg["flow_lm"]["d_model"]
    total = torch.zeros(d_model)
    used = {}
    for c in cfg.get("conditioners", []):
        name = c["name"]
        prefix = f"flow_lm.condition_provider.conditioners.{name}."
        value = (values or {}).get(name, DEFAULT_CONDITIONS.get(name))
        if value is None:
            raise ValueError(f"conditioner {name!r} has no default value")
        used[name] = value
        if c["type"] == "lut":
            lut = c["lut"]
            if lut.get("tokenizer", "noop") != "noop":
                raise ValueError(f"unsupported lut tokenizer for {name!r}")
            row = lut["possible_values"].index(value)
            emb = sd[prefix + "embed.weight"][row]
            proj = sd.get(prefix + "output_proj.weight")
            vec = proj @ emb if proj is not None else emb
        else:
            cont = c["continuous"]
            emb = sin_embedding(
                cont["scale_factor"] * float(value), cont["dim"], cont.get("max_period", 10000.0)
            )
            proj = sd.get(prefix + "output_proj.weight")
            vec = proj @ emb if proj is not None else emb
        total = total + vec
    return total, used


def time_embedding(sd: dict[str, torch.Tensor], index: int, t: float, norm: str) -> torch.Tensor:
    p = f"flow_lm.flow_net.time_embed.{index}."
    args = t * sd[p + "freqs"]
    x = torch.cat([args.cos(), args.sin()])
    x = sd[p + "mlp.0.weight"] @ x + sd[p + "mlp.0.bias"]
    x = torch.nn.functional.silu(x)
    x = sd[p + "mlp.2.weight"] @ x + sd[p + "mlp.2.bias"]
    n = x.numel()
    if norm == "rms":
        inv = torch.rsqrt(x.square().sum() / n + 1e-5)
    else:  # rms_var: centred, unbiased variance
        inv = torch.rsqrt((x - x.mean()).square().sum() / (n - 1) + 1e-5)
    return x * inv * sd[p + "mlp.3.alpha"]


def conv_weight(w: torch.Tensor) -> torch.Tensor:
    """torch Conv1d [Cout, Cin, K] -> [K, Cout, Cin]: one [Cin -> Cout] matrix per tap, so a
    causal conv over channel-major frames is a sum of K GEMMs over shifted frame windows."""
    return w.permute(2, 0, 1).contiguous()


def convtr_weight(w: torch.Tensor) -> torch.Tensor:
    """torch ConvTranspose1d [Cin, Cout, K] (groups 1) -> [K*Cout, Cin]: one GEMM gives every
    tap's contribution of each input frame, row k*Cout + co."""
    cin, cout, k = w.shape
    return w.permute(2, 1, 0).reshape(k * cout, cin).contiguous()


class Writer:
    def __init__(self, path: Path, linear_type: str, mimi_type: str, head_type: str):
        self.w = gguf.GGUFWriter(str(path), ARCH)
        self.linear_type = linear_type
        self.mimi_type = mimi_type
        self.head_type = head_type
        self.count = 0

    def add(self, name: str, t: torch.Tensor, kind: str = "f32") -> None:
        if len(name) > GGML_MAX_NAME:
            raise ValueError(f"tensor name too long: {name}")
        arr = t.detach().cpu().float().contiguous().numpy()
        qtype = {
            "f32": "f32",
            "linear": self.linear_type,
            "head": self.head_type,
            "mimi": self.mimi_type,
            "f16": "f16",
        }[kind]
        if qtype == "q8_0" and (arr.ndim != 2 or arr.shape[-1] % 32 != 0):
            qtype = "f16"
        if qtype == "f32":
            self.w.add_tensor(name, arr.astype(np.float32))
        elif qtype == "f16":
            self.w.add_tensor(name, arr.astype(np.float16))
        else:
            data = gguf.quants.quantize(arr.astype(np.float32), LINEAR_TYPES[qtype])
            self.w.add_tensor(name, data, raw_dtype=LINEAR_TYPES[qtype])
        self.count += 1


def find_voices(
    source: Path, voices_dir: Path | None, languages: list[str]
) -> list[tuple[str, Path]]:
    voices: list[tuple[str, Path]] = []
    default = source / "default-voice.safetensors"
    if default.is_file():
        voices.append(("default", default))
    if voices_dir is not None:
        catalog = voices_dir / "voices.jsonl"
        if not catalog.is_file():
            raise FileNotFoundError(f"no voices.jsonl in {voices_dir}")
        for line in catalog.read_text().splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            if languages and entry.get("language") not in languages:
                continue
            locale = entry.get("locale", entry.get("language", "xx")).replace("-", "_")
            voices.append((f"{locale}_{entry['name']}", voices_dir / entry["filename"]))
    names = [n for n, _ in voices]
    if len(set(names)) != len(names):
        raise ValueError("duplicate voice names")
    return voices


def table_voice_names(values: list[str], voices_dir: Path | None) -> list[tuple[str, str]]:
    """(name, table value) for each `voice_name` table value. A value is `<voice_id>.<ext>`; it is
    named `<locale>_<name>` when the phonon-voices catalog lists that voice id, else by the id."""
    catalog: dict[str, str] = {}
    if voices_dir is not None:
        path = voices_dir / "voices.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"no voices.jsonl in {voices_dir}")
        for line in path.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                if "voice_id" in e:
                    locale = e.get("locale", e.get("language", "xx")).replace("-", "_")
                    catalog[e["voice_id"]] = f"{locale}_{e['name']}"
    out = []
    for value in values:
        vid = value.split(".", 1)[0]
        out.append((catalog.get(vid, vid), value))
    names = [n for n, _ in out]
    if len(set(names)) != len(names):
        raise ValueError("duplicate voice names")
    return out


def load_voice(path: Path, embeddings_ext: list[str] | None) -> torch.Tensor:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
        if embeddings_ext and "sig" in meta:
            ext = f"{meta['sig']}@{meta.get('epoch', '')}"
            if ext not in embeddings_ext:
                raise ValueError(f"voice {path} was made for {ext}, model expects {embeddings_ext}")
        if "speaker_wavs" not in f.keys():
            raise ValueError(f"voice {path} has no speaker_wavs tensor")
        wavs = f.get_tensor("speaker_wavs").float()
    if wavs.ndim == 3:
        wavs = wavs[0]
    return wavs.t().contiguous()  # [frames, mimi_dim]


def convert(
    source: Path,
    outfile: Path,
    outtype: str = "q8_0",
    voices_dir: Path | None = None,
    mimi_outtype: str | None = None,
    head_outtype: str | None = None,
    metadata_json: Path | None = None,
) -> None:
    source = Path(source)
    cfg = json.loads((source / "config.json").read_text())
    validate_config(cfg)
    prompted = takes_voice_prompt(cfg)
    # Resolve the voice catalog before the (slow) weight load so a bad --voices-dir fails fast.
    voices: list[tuple[str, Path]] = []
    table: list[tuple[str, str]] = []
    if prompted:
        voices = find_voices(source, voices_dir, cfg.get("languages", []))
        if not voices:
            raise ValueError(
                "no voices: pass --voices-dir or keep default-voice.safetensors beside the model"
            )
        for _, path in voices:
            if not path.is_file():
                raise FileNotFoundError(f"voice file not found: {path}")
    else:
        # No voice prompt: the voices are the voice_name table's values (or one unconditioned
        # voice); a catalog only names them.
        values = table_voices(cfg)
        table = table_voice_names(values, voices_dir) if values else [("default", "")]
    weights = source / cfg.get("weights_name", "model.safetensors")
    if weights.suffix != ".safetensors":
        weights = source / "model.safetensors"
    sd = load_safetensors(weights)
    if outtype not in LINEAR_TYPES:
        raise ValueError(f"unsupported outtype {outtype}")
    # Mimi stays f32 (as in the checkpoint) unless the whole file is f16: on CPU f32 is also the
    # faster GEMM path for its activation-heavy convolutions.
    mimi_type = mimi_outtype or ("f16" if outtype == "f16" else "f32")
    head_type = head_outtype or outtype
    flow, mimi = cfg["flow_lm"], cfg["mimi"]
    d = flow["d_model"]
    ftype = flow_type(cfg)
    mimi_dim = mimi["dimension"]
    tf_dim = mimi["transformer_d_model"]
    dec_dim = mimi.get("decoder_dimension") or mimi_dim
    tp = "mimi.decoder_transformer."
    if (tp + "input_proj.weight" in sd) != (tf_dim != mimi_dim):
        raise ValueError("Mimi transformer input_proj does not match transformer_d_model")
    if (tp + "output_proj.0.weight" in sd) != (dec_dim != tf_dim):
        raise ValueError("Mimi transformer output_proj does not match decoder_dimension")

    w = Writer(outfile, outtype, mimi_type, head_type)
    g = w.w
    g.add_name(f"phonon-{cfg.get('model_id', {}).get('sig', 'model')}")
    g.add_file_type({"f32": 0, "f16": 1, "q8_0": 7}[outtype])
    u32 = lambda k, v: g.add_uint32(f"{ARCH}.{k}", int(v))  # noqa: E731
    f32 = lambda k, v: g.add_float32(f"{ARCH}.{k}", float(v))  # noqa: E731
    u32("flow_lm.d_model", d)
    u32("flow_lm.num_heads", flow["num_heads"])
    u32("flow_lm.num_layers", flow["num_layers"])
    u32("flow_lm.dim_feedforward", flow["dim_feedforward"])
    f32("flow_lm.max_period", flow["max_period"])
    u32("flow_lm.ldim", flow["ldim"])
    u32("flow_lm.flow_dim", flow["flow_dim"])
    u32("flow_lm.flow_depth", flow["flow_depth"])
    if ftype != "lsd":
        g.add_string(f"{ARCH}.flow_lm.flow_type", ftype)
    tc = "flow_lm.condition_provider.conditioners.transcript_in_segment."
    text_embd = sd[tc + "embed.weight"]
    if tc + "output_proj.weight" in sd:  # low-rank table: [vocab, lut_dim] -> [vocab, d_model]
        text_embd = text_embd @ sd[tc + "output_proj.weight"].t()
    if text_embd.shape[1] != d:
        raise ValueError(f"text embedding width {text_embd.shape[1]} is not d_model {d}")
    u32("flow_lm.text_vocab", text_embd.shape[0])
    u32("mimi.sample_rate", mimi["sample_rate"])
    f32("mimi.frame_rate", mimi["frame_rate"])
    u32("mimi.dimension", mimi["dimension"])
    u32("mimi.n_filters", mimi["n_filters"])
    g.add_array(f"{ARCH}.mimi.ratios", [int(r) for r in mimi["ratios"]])
    u32("mimi.kernel_size", mimi["kernel_size"])
    u32("mimi.last_kernel_size", mimi["last_kernel_size"])
    u32("mimi.residual_kernel_size", mimi["residual_kernel_size"])
    u32("mimi.compress", mimi["compress"])
    u32("mimi.tf_num_heads", mimi["transformer_num_heads"])
    u32("mimi.tf_num_layers", mimi["transformer_num_layers"])
    u32("mimi.tf_context", mimi["transformer_context"])
    f32("mimi.tf_max_period", mimi["transformer_max_period"])
    u32("mimi.tf_dim_feedforward", mimi["transformer_dim_feedforward"])
    # Written only when they differ from mimi.dimension, so older conversions stay byte-identical.
    if tf_dim != mimi_dim:
        u32("mimi.tf_d_model", tf_dim)
    if dec_dim != mimi_dim:
        u32("mimi.decoder_dimension", dec_dim)
    hop = int(np.prod(mimi["ratios"]))
    upsample = int(round(mimi["sample_rate"] / hop / mimi["frame_rate"]))
    u32("mimi.upsample_stride", upsample)
    f32("eos_threshold", cfg["eos_threshold"])
    f32("default_temperature", 0.3)  # the runtime default; config "temp" is a training value
    g.add_array(f"{ARCH}.languages", [str(x) for x in cfg.get("languages", ["en"])])
    g.add_string(f"{ARCH}.config_json", json.dumps(cfg))

    # Tokenizer: the Unigram vocabulary of tokenizer.json, which the reference tokenizes with
    # (Prepend + Metaspace split pre-tokenizer, byte fallback, no normalizer).
    tok = json.loads((source / "tokenizer.json").read_text())
    model = tok["model"]
    if model.get("type") != "Unigram":
        raise ValueError(f"unsupported tokenizer model {model.get('type')!r}")
    pre = tok.get("pre_tokenizer") or {}
    if pre.get("type") != "Metaspace" or not pre.get("split", True):
        raise ValueError(f"unsupported pre-tokenizer {pre}")
    g.add_array(f"{ARCH}.tokenizer.pieces", [p for p, _ in model["vocab"]])
    g.add_array(f"{ARCH}.tokenizer.scores", [float(sc) for _, sc in model["vocab"]])
    g.add_uint32(f"{ARCH}.tokenizer.unk_id", int(model.get("unk_id") or 0))
    g.add_bool(f"{ARCH}.tokenizer.byte_fallback", bool(model.get("byte_fallback", False)))

    # ---- flow LM ----
    voice_conds: list[torch.Tensor] = []
    if table:
        # One summed-conditioner vector per table voice; the default voice's is the bias.
        for _, value in table:
            values = {VOICE_CONDITIONER: value} if value else {}
            voice_conds.append(summed_conditions(cfg, sd, values)[0])
        cond, used = summed_conditions(
            cfg, sd, {VOICE_CONDITIONER: table[0][1]} if table[0][1] else {}
        )
    else:
        cond, used = summed_conditions(cfg, sd)
    g.add_string(f"{ARCH}.conditions", json.dumps(used))
    w.add("lm.text_embd", text_embd, "f16" if outtype != "f32" else "f32")
    w.add("lm.input.w", sd["flow_lm.input_linear.weight"])
    w.add("lm.input.b", cond)
    w.add("lm.bos", sd["flow_lm.bos_emb"])
    w.add("lm.out_norm.w", sd["flow_lm.out_norm.weight"])
    w.add("lm.out_norm.b", sd["flow_lm.out_norm.bias"])
    w.add("lm.eos.w", sd["flow_lm.out_eos.weight"])
    w.add("lm.eos.b", sd["flow_lm.out_eos.bias"])
    if prompted:
        w.add(
            "lm.spk_proj.w",
            sd["flow_lm.condition_provider.conditioners.speaker_wavs.output_proj.weight"],
        )
    else:
        w.add("lm.voice_cond", torch.stack(voice_conds))  # [n_voices, d]
    for i in range(flow["num_layers"]):
        p, q = f"flow_lm.transformer.layers.{i}.", f"lm.blk.{i}."
        w.add(q + "ln1.w", sd[p + "norm1.weight"])
        w.add(q + "ln1.b", sd[p + "norm1.bias"])
        w.add(q + "qkv.w", sd[p + "self_attn.in_proj.weight"], "linear")
        w.add(q + "out.w", sd[p + "self_attn.out_proj.weight"], "linear")
        w.add(q + "ln2.w", sd[p + "norm2.weight"])
        w.add(q + "ln2.b", sd[p + "norm2.bias"])
        w.add(q + "ff1.w", sd[p + "linear1.weight"], "linear")
        w.add(q + "ff2.w", sd[p + "linear2.weight"], "linear")

    # ---- flow head ----
    fp = "flow_lm.flow_net."
    w.add("fn.in.w", sd[fp + "input_proj.weight"], "head")
    w.add("fn.in.b", sd[fp + "input_proj.bias"])
    w.add("fn.cond.w", sd[fp + "cond_embed.weight"], "head")
    if ftype == "lsd":
        norm = flow.get("time_rms_norm", "rms_var")
        t_const = 0.5 * (time_embedding(sd, 0, 0.0, norm) + time_embedding(sd, 1, 1.0, norm))
        w.add("fn.cond.b", sd[fp + "cond_embed.bias"] + t_const)
    else:  # drifting / pointwise: conditioned on the backbone output alone
        if any(k.startswith(fp + "time_embed.") for k in sd):
            raise ValueError(f"a {ftype} flow head with time embeddings is not supported")
        w.add("fn.cond.b", sd[fp + "cond_embed.bias"])
    depth = flow["flow_depth"]
    ada_w = [sd[f"{fp}res_blocks.{i}.adaLN_modulation.1.weight"] for i in range(depth)]
    ada_b = [sd[f"{fp}res_blocks.{i}.adaLN_modulation.1.bias"] for i in range(depth)]
    ada_w.append(sd[fp + "final_layer.adaLN_modulation.1.weight"])
    ada_b.append(sd[fp + "final_layer.adaLN_modulation.1.bias"])
    w.add("fn.ada.w", torch.cat(ada_w, 0), "head")
    w.add("fn.ada.b", torch.cat(ada_b, 0))
    for i in range(depth):
        p, q = f"{fp}res_blocks.{i}.", f"fn.res.{i}."
        w.add(q + "ln.w", sd[p + "in_ln.weight"])
        w.add(q + "ln.b", sd[p + "in_ln.bias"])
        w.add(q + "mlp0.w", sd[p + "mlp.0.weight"], "head")
        w.add(q + "mlp0.b", sd[p + "mlp.0.bias"])
        w.add(q + "mlp2.w", sd[p + "mlp.2.weight"], "head")
        w.add(q + "mlp2.b", sd[p + "mlp.2.bias"])
    w.add("fn.final.w", sd[fp + "final_layer.linear.weight"], "head")
    w.add("fn.final.b", sd[fp + "final_layer.linear.bias"])

    # ---- Mimi decoder ----
    qw = sd["mimi.quantizer.output_proj.weight"][:, :, 0]  # [512, ldim]
    std, mean = sd["flow_lm.emb_std"], sd["flow_lm.emb_mean"]
    w.add("mm.qproj.w", qw * std[None, :])
    qb = qw @ mean
    if "mimi.quantizer.output_proj.bias" in sd:
        qb = qb + sd["mimi.quantizer.output_proj.bias"]
    w.add("mm.qproj.b", qb)
    up = sd["mimi.upsample.convtr.convtr.weight"]  # [C, 1, 2*stride]
    if up.shape[1] != 1 or up.shape[2] != 2 * upsample:
        raise ValueError(f"unexpected Mimi upsample weight {tuple(up.shape)}")
    w.add("mm.up.w", up[:, 0, :].t().contiguous())  # [K, C]: channel-fastest per tap
    if tf_dim != mimi_dim:  # ProjectedTransformer: dimension -> transformer_d_model
        w.add("mm.tf.in.w", sd[tp + "input_proj.weight"], "mimi")
    if dec_dim != tf_dim:  # ... and transformer_d_model -> decoder_dimension
        w.add("mm.tf.out.w", sd[tp + "output_proj.0.weight"], "mimi")
    for i in range(mimi["transformer_num_layers"]):
        p, q = f"mimi.decoder_transformer.transformer.layers.{i}.", f"mm.tf.{i}."
        w.add(q + "ln1.w", sd[p + "norm1.weight"])
        w.add(q + "ln1.b", sd[p + "norm1.bias"])
        w.add(q + "qkv.w", sd[p + "self_attn.in_proj.weight"], "mimi")
        w.add(q + "out.w", sd[p + "self_attn.out_proj.weight"], "mimi")
        w.add(q + "ln2.w", sd[p + "norm2.weight"])
        w.add(q + "ln2.b", sd[p + "norm2.bias"])
        w.add(q + "ff1.w", sd[p + "linear1.weight"], "mimi")
        w.add(q + "ff2.w", sd[p + "linear2.weight"], "mimi")
        w.add(q + "ls1", sd[p + "layer_scale_1.scale"])
        w.add(q + "ls2", sd[p + "layer_scale_2.scale"])
    dp = "mimi.decoder.model."
    n_up = len(mimi["ratios"])
    w.add("mm.dec.init.w", conv_weight(sd[dp + "0.conv.weight"]), "mimi")
    w.add("mm.dec.init.b", sd[dp + "0.conv.bias"])
    idx = 1
    for s in range(n_up):
        conv = sd[f"{dp}{idx + 1}.convtr.weight"]
        w.add(f"mm.dec.{s}.up.w", convtr_weight(conv), "mimi")
        w.add(f"mm.dec.{s}.up.b", sd[f"{dp}{idx + 1}.convtr.bias"])
        res = idx + 2
        w.add(f"mm.dec.{s}.r1.w", conv_weight(sd[f"{dp}{res}.block.1.conv.weight"]), "mimi")
        w.add(f"mm.dec.{s}.r1.b", sd[f"{dp}{res}.block.1.conv.bias"])
        w.add(f"mm.dec.{s}.r2.w", conv_weight(sd[f"{dp}{res}.block.3.conv.weight"]), "mimi")
        w.add(f"mm.dec.{s}.r2.b", sd[f"{dp}{res}.block.3.conv.bias"])
        idx += 3
    # One output channel: tiny, kept f32 (the runtime computes it with frames as GEMM rows).
    w.add("mm.dec.final.w", conv_weight(sd[f"{dp}{idx + 1}.conv.weight"]))
    w.add("mm.dec.final.b", sd[f"{dp}{idx + 1}.conv.bias"])

    # ---- voices ----
    for i, (name, path) in enumerate(voices):
        w.add(f"voice.{i}", load_voice(path, cfg.get("embeddings_ext")))
    if prompted:
        voice_names = [n for n, _ in voices]
    else:
        voice_names = [n for n, _ in table]
        # Voices are lm.voice_cond rows, not speaker latents; the table values select them too.
        g.add_bool(f"{ARCH}.voice_prompt", False)
        g.add_array(f"{ARCH}.voice_ids", [v for _, v in table])
    g.add_array(f"{ARCH}.voice_names", voice_names)

    g.write_header_to_file()
    g.write_kv_data_to_file()
    g.write_tensors_to_file()
    g.close()
    info = {
        "architecture": ARCH,
        "outtype": outtype,
        "mimi_outtype": mimi_type,
        "head_outtype": head_type,
        "tensors": w.count,
        "voices": voice_names,
        "conditions": used,
        "source": str(source.resolve()),
    }
    if metadata_json is not None:
        metadata_json.write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":  # pragma: no cover - convenience for local runs
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("outfile", type=Path)
    ap.add_argument("--outtype", default="q8_0", choices=sorted(LINEAR_TYPES))
    ap.add_argument("--voices-dir", type=Path)
    ap.add_argument("--mimi-outtype", choices=sorted(LINEAR_TYPES))
    ap.add_argument("--head-outtype", choices=sorted(LINEAR_TYPES))
    a = ap.parse_args()
    convert(a.source, a.outfile, a.outtype, a.voices_dir, a.mimi_outtype, a.head_outtype)
