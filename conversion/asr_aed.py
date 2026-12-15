# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Canary (EncDecMultiTaskModel: FastConformer encoder + Transformer AED decoder) → GGUF.

Called by conversion/asr.py when the head type is `aed`. Output on top of the shared ASR
encoder/preprocessor metadata (`asr.encoder.*`, `asr.preprocessor.*`, `encoder.*` tensors):

    asr.head_type = "aed"
    asr.aed.prompt_format        "canary" (canary-1b) | "canary2" (canary-1b-flash)
    asr.aed.{bos,eos,pad,nospeech}_id, asr.aed.vocab_size, asr.aed.max_generation_delta
    asr.aed.proj                 "identity" | "linear" (encoder_decoder_proj)
    asr.aed.languages            prompt languages (["en", "de", "es", "fr"])
    asr.decoder.{n_layers,hidden,inner,n_heads,max_seq,pre_ln,activation}
    asr.tokenizer.type = "aggregate", .vocab (every sub-tokenizer's pieces, concatenated),
    .langs and .lang_offsets (sub-tokenizer order and first id)

Tensors: `transf_decoder.embedding.{token_embedding.weight,position_embedding.pos_enc,layer_norm.*}`,
`transf_decoder.layers.N.*` (NeMo names), `transf_decoder.final_layer_norm.*`,
`log_softmax.mlp.layer0.*` and `encoder_decoder_proj.*` when it is a Linear.
"""

from __future__ import annotations

import re
from pathlib import Path

from gguf import GGMLQuantizationType, GGUFWriter

from . import asr

_DEC_LINEAR = re.compile(
    r"^(transf_decoder\.layers\.\d+\.(first|second)_sub_layer\.(query_net|key_net|value_net|out_projection)"
    r"|transf_decoder\.layers\.\d+\.third_sub_layer\.dense_(in|out)"
    r"|log_softmax\.mlp\.layer0|encoder_decoder_proj)\.weight$"
)
_DEC_EMBED = "transf_decoder.embedding.token_embedding.weight"
_SKIP = (
    "preprocessor.",
    "spec_augmentation.",
    "loss.",
    "transf_encoder.",
    "wer.",
    "bleu.",
    "val_loss",
)


def remap(name: str) -> str | None:
    if name.startswith("encoder."):
        return asr.remap_for_ctc(name)
    if name.startswith(_SKIP) or name.endswith(".num_batches_tracked"):
        return None
    if name.startswith("transf_decoder._embedding."):
        return "transf_decoder.embedding." + name[len("transf_decoder._embedding.") :]
    if name.startswith("transf_decoder._decoder."):
        return "transf_decoder." + name[len("transf_decoder._decoder.") :]
    if name.startswith(("log_softmax.", "encoder_decoder_proj.")):
        return name
    return None


def _pick(name, shape, linear_qtype, default_qtype):
    if linear_qtype == GGMLQuantizationType.F32:
        return GGMLQuantizationType.F32, None
    if _DEC_LINEAR.match(name):
        return asr._pick_dtype("encoder.pre_encode.out.weight", shape, linear_qtype, default_qtype)
    if name == _DEC_EMBED:
        return GGMLQuantizationType.F16, None
    if name.startswith("encoder."):
        return asr._pick_dtype(name, shape, linear_qtype, default_qtype)
    return default_qtype, None


def _tokenizer(root: Path, cfg: dict):
    """(langs, offsets, pieces) of the aggregate tokenizer, in NeMo's sub-tokenizer order."""
    import sentencepiece as spm

    tok_cfg = cfg.get("tokenizer", {}) or {}
    if tok_cfg.get("type") != "agg":
        raise RuntimeError(
            f"Canary conversion expects an aggregate tokenizer, got {tok_cfg.get('type')!r}"
        )
    root = root.resolve()
    by_name: dict[str, list[Path]] = {}
    for candidate in root.rglob("*.model"):
        if candidate.resolve().is_relative_to(root):
            by_name.setdefault(candidate.name, []).append(candidate)
    langs, offsets, pieces = [], [], []
    for lang, sub in tok_cfg["langs"].items():
        model = str(sub["model_path"]).split("nemo:", 1)[-1]
        path = (root / model).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            matches = by_name.get(Path(model).name, [])
            if len(matches) != 1:
                reason = "not found" if not matches else "ambiguous"
                raise RuntimeError(
                    f"tokenizer model {model} for {lang!r} is {reason} in the checkpoint"
                )
            path = matches[0]
        sp = spm.SentencePieceProcessor()
        sp.Load(str(path))
        langs.append(lang)
        offsets.append(len(pieces))
        pieces.extend(sp.IdToPiece(i) for i in range(sp.GetPieceSize()))
    return langs, offsets, pieces


def convert_aed(
    root: Path,
    files: dict,
    cfg: dict,
    sd: dict,
    out_path: Path,
    weight_type: str,
    q8_layout: str,
    enc: dict,
) -> None:
    linear_qtype, default_qtype, file_type_value = asr.WEIGHT_TYPES[weight_type]
    pp_cfg = cfg.get("preprocessor", {}) or {}
    dec_cfg = (cfg.get("transf_decoder", {}) or {}).get("config_dict", {}) or {}
    head_cfg = cfg.get("head", {}) or {}
    decoding = (cfg.get("decoding", {}) or {}).get("beam", {}) or {}
    prompt_format = str(cfg.get("prompt_format", "canary"))

    tensor_names = {remap(name) for name in sd}
    for required in (
        _DEC_EMBED,
        "transf_decoder.embedding.position_embedding.pos_enc",
        "transf_decoder.final_layer_norm.weight",
        "log_softmax.mlp.layer0.weight",
    ):
        if required not in tensor_names:
            raise RuntimeError(f"missing {required}")

    langs, offsets, pieces = _tokenizer(root, cfg)
    spl = pieces[offsets[0] : offsets[1]] if len(offsets) > 1 else pieces
    special = {p: i for i, p in enumerate(spl)}
    vocab_size = int(head_cfg.get("num_classes", len(pieces)))
    if vocab_size != len(pieces):
        raise RuntimeError(
            f"head has {vocab_size} classes but the tokenizer has {len(pieces)} pieces"
        )
    languages = [lang for lang in langs[1:] if f"<|{lang}|>" in special]

    n_layers = int(dec_cfg["num_layers"])
    hidden = int(dec_cfg["hidden_size"])
    has_proj = any(k.startswith("encoder_decoder_proj.") for k in sd)
    print(
        f"[convert] AED decoder: {n_layers} layers, hidden {hidden}, prompt {prompt_format}, "
        f"vocab {vocab_size}, languages {languages}, proj {'linear' if has_proj else 'identity'}"
    )

    gw = GGUFWriter(str(out_path), arch=asr.ARCH)
    gw.add_architecture()
    gw.add_string(asr.KEY_NAME, cfg.get("name", out_path.stem))
    gw.add_string(asr.KEY_HEAD_TYPE, "aed")
    gw.add_uint32("general.file_type", file_type_value)
    asr.write_encoder_frontend_kv(gw, enc, pp_cfg, q8_layout)
    # NeMo's get_seq_len counts the final centered STFT frame: it is normalized and kept.
    gw.add_bool("asr.preprocessor.count_final_frame", True)
    # NeMo 2.x pads the centered STFT by reflection (torch.stft's default pad_mode).
    gw.add_bool("asr.preprocessor.stft_pad_reflect", True)
    # Double-precision CPU frontend: Canary runs its frontend on the CPU for parity.
    gw.add_bool("asr.preprocessor.fft_double", True)

    gw.add_string("asr.aed.prompt_format", prompt_format)
    gw.add_uint32("asr.aed.vocab_size", vocab_size)
    gw.add_uint32("asr.aed.bos_id", special["<|startoftranscript|>"])
    gw.add_uint32("asr.aed.eos_id", special["<|endoftext|>"])
    gw.add_uint32("asr.aed.pad_id", special["<pad>"])
    gw.add_uint32("asr.aed.nospeech_id", special["<|nospeech|>"])
    gw.add_int32("asr.aed.max_generation_delta", int(decoding.get("max_generation_delta", 50)))
    gw.add_string("asr.aed.proj", "linear" if has_proj else "identity")
    gw.add_array("asr.aed.languages", languages)

    gw.add_uint32("asr.decoder.n_layers", n_layers)
    gw.add_uint32("asr.decoder.hidden", hidden)
    gw.add_uint32("asr.decoder.inner", int(dec_cfg["inner_size"]))
    gw.add_uint32("asr.decoder.n_heads", int(dec_cfg["num_attention_heads"]))
    gw.add_uint32("asr.decoder.max_seq", int(dec_cfg["max_sequence_length"]))
    gw.add_bool("asr.decoder.pre_ln", bool(dec_cfg.get("pre_ln", True)))
    gw.add_string("asr.decoder.activation", str(dec_cfg.get("hidden_act", "relu")))

    gw.add_string(asr.KEY_TOK_TYPE, "aggregate")
    gw.add_array(asr.KEY_TOK_VOCAB, pieces)
    gw.add_array("asr.tokenizer.langs", langs)
    gw.add_array("asr.tokenizer.lang_offsets", [int(o) for o in offsets])

    asr.add_pe_and_filterbank(gw, enc, pp_cfg)

    emitted, skipped, counts = 0, [], {}
    for src_name, tensor in sd.items():
        dst = remap(src_name)
        if dst is None:
            skipped.append(src_name)
            continue
        arr = tensor.detach().cpu().float().numpy()
        arr = asr.reshape_for_emission(dst, arr)
        asr.emit_tensor(gw, dst, arr, linear_qtype, default_qtype, q8_layout, counts, pick=_pick)
        emitted += 1
    print(f"[convert] emitted {emitted} tensors, skipped {len(skipped)}")
    print("[convert] dtype tally: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if skipped:
        print(f"[convert] skipped (first 10): {skipped[:10]}")
    gw.write_header_to_file()
    gw.write_kv_data_to_file()
    gw.write_tensors_to_file()
    gw.close()
    print(f"[convert] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
