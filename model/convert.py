#
# This file is part of TriXium.
#
# Copyright (c) 2026 Enjoy-Digital <enjoy-digital.fr>
# SPDX-License-Identifier: BSD-2-Clause

"""trixium_convert: GGUF (PrismML PQ2_0 / legacy Q2_0 g128 / PTQ1_0, Loyal TQ1_0) -> BONS hardware weight image.

Subcommands:
  inspect  <gguf>                    - dump metadata + tensor table.
  convert  --gguf F --channels N --out IMG [--manifest J] [--tokenizer T] [--layers K] [--check]
  verify   --image IMG               - re-CRC all tensor payloads.

Vocab-sharded tensors (embeddings/LM head) are row-padded to divide the channel count with
zero-weight rows (code 1 -> w = 0, scale 0); the firmware never picks a row >= vocab."""

import sys
import time
import zlib
import hashlib
import argparse
from types import SimpleNamespace

import numpy as np

from model import layout
from model.layout import (
    KIND_TERNARY, KIND_Q8, KIND_F32, KIND_Q2K, FLAG_REPLICATED,
    ROLE_TOK_EMB, ROLE_OUT_NORM, ROLE_LM_HEAD,
    ROLE_ATTN_NORM, ROLE_ATTN_Q, ROLE_ATTN_K, ROLE_ATTN_V, ROLE_ATTN_OUT,
    ROLE_ATTN_Q_NORM, ROLE_ATTN_K_NORM,
    ROLE_FFN_NORM, ROLE_FFN_GATE, ROLE_FFN_UP, ROLE_FFN_DOWN,
    ROLE_ATTN_QKV, ROLE_ATTN_ZGATE, ROLE_SSM_OUT, ROLE_SSM_BETA, ROLE_SSM_ALPHA,
    ROLE_SSM_CONV, ROLE_SSM_A, ROLE_SSM_DT, ROLE_SSM_NORM, ROLE_HADAMARD,
    HBM_CHAN_STRIDE, HBM_WEIGHT_BASE,
)
from model import qformats
from model import bitexact as bx
from model.bons import TensorSpec, BONSReader, write_image, split_wide, _tensor_beats
from model.golden import config_from_gguf, check_engine_support, hadamard_matrix
from model.golden import hadamard_image_scales
from model.gguf_reader import GGUFReader, inspect as gguf_inspect

# GGUF name -> (role, replicated) ------------------------------------------------------------------

_GLOBAL_ROLES = {
    "token_embd.weight"  : (ROLE_TOK_EMB,  False),
    "output_norm.weight" : (ROLE_OUT_NORM, True),
    "output.weight"      : (ROLE_LM_HEAD,  False),
}
_BLK_ROLES = {
    "attn_norm"           : (ROLE_ATTN_NORM,   True),
    "attn_q"              : (ROLE_ATTN_Q,      False),
    "attn_k"              : (ROLE_ATTN_K,      False),
    "attn_v"              : (ROLE_ATTN_V,      False),
    "attn_q_norm"         : (ROLE_ATTN_Q_NORM, True),
    "attn_k_norm"         : (ROLE_ATTN_K_NORM, True),
    "attn_output"         : (ROLE_ATTN_OUT,    False),
    "ffn_norm"            : (ROLE_FFN_NORM,    True),
    "ffn_gate"            : (ROLE_FFN_GATE,    False),
    "ffn_up"              : (ROLE_FFN_UP,      False),
    "ffn_down"            : (ROLE_FFN_DOWN,    False),
    # The 27B's hybrid layers (Qwen3.5 names in the GGUF).
    "post_attention_norm" : (ROLE_FFN_NORM,    True), # The FFN's input norm, renamed.
    "attn_qkv"            : (ROLE_ATTN_QKV,    False),
    "attn_gate"           : (ROLE_ATTN_ZGATE,  False),
    "ssm_out"             : (ROLE_SSM_OUT,     False),
    "ssm_beta"            : (ROLE_SSM_BETA,    False),
    "ssm_alpha"           : (ROLE_SSM_ALPHA,   False),
    "ssm_conv1d"          : (ROLE_SSM_CONV,    True),
    "ssm_a"               : (ROLE_SSM_A,       True),
    "ssm_dt"              : (ROLE_SSM_DT,      True),
    "ssm_norm"            : (ROLE_SSM_NORM,    True),
}

# Per-layer tensor order: Qwen3 attention, Qwen3.5 attention and Qwen3.5 Gated DeltaNet layers.
_ATTN_LAYER_TENSORS = ("attn_norm", "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm",
                       "attn_output", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down")
_ATTN_LAYER_TENSORS_Q35 = ("attn_norm", "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm",
                           "attn_output", "post_attention_norm", "ffn_gate", "ffn_up", "ffn_down")
_DN_LAYER_TENSORS = ("attn_norm", "attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha", "ssm_conv1d",
                     "ssm_a", "ssm_dt", "ssm_norm", "ssm_out", "post_attention_norm",
                     "ffn_gate", "ffn_up", "ffn_down")

def _name_role(name):
    if name in _GLOBAL_ROLES:
        return 0, *_GLOBAL_ROLES[name]
    if name.startswith("blk."):
        _, l, base = name.split(".", 2)
        base = base.removesuffix(".weight").removesuffix(".bias")
        role, repl = _BLK_ROLES[base]
        return int(l), role, repl
    raise KeyError(name)

# Conversion ---------------------------------------------------------------------------------------

def _mb(nbytes):
    return f"{nbytes/1e6:.0f} MB"

def _hadamard_specs(cfg):
    """PrismML's rotation as ternary tensors, one per (input width, block): rows = cols =
    block, row i = R[i] * s[b*block + i], scale golden.hadamard_image_scales: 1/sqrt(block) for
    an even power of two, 2**-floor(log2(block)/2) for an odd one (exact in fp16 either way). The runtime computes x' blockwise: block b of x' = tensor (w, b) against
    x[b*block : (b+1)*block] - one engine matvec per block with the x slice as its input,
    the tensor sharded over the channels like any other. Entry layer = width index * 256 +
    block index (layout.hadamard_layer); the widths are listed in the header.
    cfg.hadamard_post (x' = s*(H x)): row i = s[b*block + i]*R[i] instead."""
    block = cfg.hadamard_block
    R     = hadamard_matrix(block)*np.sqrt(float(block)) # +-1.
    specs = []
    for wi, width in enumerate(sorted(cfg.hadamard_signs)):
        s = np.asarray(cfg.hadamard_signs[width], dtype=np.float32)
        for b in range(width//block):
            sb     = s[b*block:(b + 1)*block]
            codes  = (R*(sb[:, None] if cfg.hadamard_post else sb[None, :]) + 1).astype(np.uint8)
            scales = np.full((block, block//layout.GROUP_TERNARY),
                             hadamard_image_scales(block)[0], np.float16)
            specs.append(TensorSpec(f"had.{width}.{b}", ROLE_HADAMARD, layout.hadamard_layer(wi, b),
                                    KIND_TERNARY, block, block, scales=scales, values=codes,
                                    flags=0))
    return specs

def _spec_from_gguf(reader, name, n_channels, vocab_pad):
    t     = reader.tensors[name]
    layer, role, repl = _name_role(name)
    flags = FLAG_REPLICATED if repl else 0

    if t.type_id in (qformats.GGML_Q2_0, qformats.GGML_PQ2_0, qformats.GGML_PTQ1_0,
                     qformats.GGML_Q1_0, qformats.GGML_TQ1_0):
        rows, cols = t.shape
        raw = reader.tensor_bytes(name)
        # Scales now (bias/rshift need them: a few MB for the whole model); the codes
        # through a loader when the writer gets to this tensor, one tensor in memory at
        # a time.
        if t.type_id == qformats.GGML_Q2_0 and qformats.q2_0_group(raw, rows*cols) != 128:
            # Type 42 is now upstream's group-64 Q2_0 (the *_Q2_0_g64 files); two scales per
            # 128 weights do not fit the engine's g128 rows.
            raise NotImplementedError(f"{name}: group-64 Q2_0 - convert the PQ2_0 (g128) "
                                      "file of the same model instead")
        if t.type_id in (qformats.GGML_Q2_0, qformats.GGML_PQ2_0):
            scales = qformats.q2_0_scales(raw)
            unpack = lambda: qformats.q2_0_unpack(raw)[1]
        elif t.type_id == qformats.GGML_PTQ1_0:
            # Dense trits (5 per byte): same weights as PQ2_0, decoded to the same codes.
            scales = qformats.ptq1_0_scales(raw)
            unpack = lambda: qformats.ptq1_0_unpack(raw)[1]
        elif t.type_id == qformats.GGML_TQ1_0:
            # One scale per 256 weights: repeated for the engine's two 128-groups.
            scales = qformats.tq1_0_scales(raw)
            unpack = lambda: qformats.tq1_0_unpack(raw)[1]
        else:
            # 1-bit builds ("Bonsai" as opposed to "Ternary-Bonsai"): run on the ternary
            # engine via code expansion (see qformats.q1_0_to_ternary_codes).
            scales = qformats.q1_0_to_ternary_codes(raw)[0]
            unpack = lambda: qformats.q1_0_to_ternary_codes(raw)[1]
        scales = scales.reshape(rows, cols//layout.GROUP_TERNARY)
        pad = 0
        if not repl and rows % n_channels != 0:
            assert role in (ROLE_TOK_EMB, ROLE_LM_HEAD), name
            pad    = vocab_pad - rows
            scales = np.concatenate([scales, np.zeros((pad, scales.shape[1]), np.float16)])
        def load(unpack=unpack, rows=rows, cols=cols, pad=pad):
            codes = unpack().reshape(rows, cols)
            if pad:
                codes = np.concatenate([codes, np.ones((pad, cols), np.uint8)]) # Code 1 -> w = 0.
            return codes
        return TensorSpec(name, role, layer, KIND_TERNARY, rows + pad, cols,
                          scales=scales, loader=load, flags=flags)

    if t.type_name == "F32" and role in (ROLE_SSM_BETA, ROLE_SSM_ALPHA):
        # Ternary-Bonsai-2 2B/4B/9B keep the head projections in F32 (the 27B in BF16): Q8
        # rows for the engine all the same (the resident DeltaNet layer streams them).
        w = qformats.f32_dequant(reader.tensor_bytes(name)).reshape(t.shape).astype(np.float32)
        return _q8_head_projection(name, role, layer, w)

    if t.type_name == "F32":
        values = qformats.f32_dequant(reader.tensor_bytes(name)).reshape(t.shape)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if role == ROLE_SSM_CONV:
            # (channels, taps): stored as rows of 1024 floats, tap i of channel c at flat
            # index c*taps + i, so the firmware indexes a beat-aligned table.
            values = values.reshape(-1, 1024)
        rows, cols = values.shape
        return TensorSpec(name, role, layer, KIND_F32, rows, cols, values=values,
                          flags=FLAG_REPLICATED)

    if t.type_name == "Q8_0":
        # Q8_0 is the engine's Q8 row format as it is: one fp16 scale per 32 int8 weights.
        rows, cols = t.shape
        raw = np.frombuffer(reader.tensor_bytes(name), dtype=np.uint8).reshape(rows, cols//32, 34)
        scales = np.ascontiguousarray(raw[:, :, :2]).view(np.float16).reshape(rows, cols//32)
        values = np.ascontiguousarray(raw[:, :, 2:]).view(np.int8).reshape(rows, cols)
        return TensorSpec(name, role, layer, KIND_Q8, rows, cols, scales=scales.copy(),
                          values=values.copy(), flags=flags)

    if t.type_id == qformats.GGML_Q3_K:
        # The Loyal LM head: Q8 rows for the engine, the same weights exactly (q3_k_to_q8).
        assert role == ROLE_LM_HEAD, name
        rows, cols = t.shape
        scales, values = qformats.q3_k_to_q8(reader.tensor_bytes(name))
        scales = scales.reshape(rows, cols//layout.GROUP_Q8)
        scales, values = share_wrapped_scales(name, scales, values.reshape(rows, cols))
        pad = vocab_pad - rows
        if pad:
            scales = np.concatenate([scales, np.zeros((pad, scales.shape[1]), np.float16)])
            values = np.concatenate([values, np.zeros((pad, cols), np.int8)])
        spec = TensorSpec(name, role, layer, KIND_Q8, rows + pad, cols, scales=scales,
                          values=values, flags=flags, gs_max=bx.GS_MAX_Q8_FULL)
        check_q8_accumulator(name, scales, values, spec.bias)
        return spec

    if t.type_id == qformats.GGML_Q2_K:
        # The Loyal token embedding: the file's rows as they are, the firmware decodes the one
        # it looks up (infer_bfp.c embed_row_q2k). Pad rows are never looked up.
        assert role == ROLE_TOK_EMB, name
        rows, cols = t.shape
        values = np.asarray(reader.tensor_bytes(name))[:rows*(cols//256)*qformats.BLOCK_Q2_K]
        values = values.reshape(rows, -1)
        if vocab_pad != rows:
            values = np.concatenate([values, np.zeros((vocab_pad - rows, values.shape[1]), np.uint8)])
        return TensorSpec(name, role, layer, KIND_Q2K, vocab_pad, cols, values=values, flags=flags)

    if t.type_name == "F16":
        # The Loyal 27B's DeltaNet head projections.
        assert role in (ROLE_SSM_BETA, ROLE_SSM_ALPHA), name
        w = qformats.f16_dequant(reader.tensor_bytes(name)).reshape(t.shape)
        return _q8_head_projection(name, role, layer, w)

    if t.type_name == "BF16":
        # The DeltaNet head projections (beta/alpha: value heads x n_embd): Q8 rows for the
        # engine, one fp16 scale per 32 weights, rounded to nearest.
        assert role in (ROLE_SSM_BETA, ROLE_SSM_ALPHA), name
        rows, cols = t.shape
        raw    = np.frombuffer(reader.tensor_bytes(name), dtype=np.uint16).astype(np.uint32) << 16
        return _q8_head_projection(name, role, layer, raw.view(np.float32).reshape(rows, cols))

    raise NotImplementedError(f"{name}: unsupported tensor type {t.type_name}")

def share_wrapped_scales(name, scales, values):
    """Q8 rows of more than SCALES_PER_ROW groups (4,096 columns): the engine reads group g's scale
    where group g + 128's was written last, so each such pair gets one common scale (the smallest
    that holds both) and its weights are rounded to it. The other groups are unchanged."""
    n = scales.shape[1] - layout.SCALES_PER_ROW
    if n <= 0:
        return scales, values
    assert n <= layout.SCALES_PER_ROW, name
    rows, G = len(values), layout.GROUP_Q8
    scales, values = scales.copy(), values.copy()
    err = ref = 0.0
    for r0 in range(0, rows, 8192):
        sl = slice(r0, r0 + 8192)
        s  = scales[sl].astype(np.float32)
        lo, hi = slice(0, n), slice(layout.SCALES_PER_ROW, None)
        v  = values[sl].reshape(len(s), -1, G)
        w  = np.stack([v[:, k].astype(np.float32)*s[:, k, None] for k in (lo, hi)])
        peak = np.abs(w).max(axis=(0, 3))
        c  = (peak/127).astype(np.float16)
        c  = np.where(c.astype(np.float32)*127 < peak, np.nextafter(c, np.float16(np.inf)), c)
        cf = c.astype(np.float32)[None, :, :, None]
        q  = np.where(cf > 0, np.rint(w/np.where(cf > 0, cf, 1)), 0).clip(-127, 127)
        err += float(((q*cf - w)**2).sum()); ref += float((w**2).sum())
        for i, k in enumerate((lo, hi)):
            v[:, k] = q[i].astype(np.int8)
            scales[sl, k] = c
        values[sl] = v.reshape(len(s), -1)
    if rows > 4096:
        print(f"  {name}: {2*n} of {scales.shape[1]} scale groups per row share a scale "
              f"(relative rounding error there {np.sqrt(err/max(ref, 1e-30)):.2e})")
    return scales, values

def check_q8_accumulator(name, scales, values, bias, block=8192):
    """Refuses Q8 rows some int8 input could overflow the engine's int48 accumulator with: the
    exact bound, 127*sum(|w8|*|m11| << (e16 + B)) per row. The format's own worst case (5,120
    full-scale weights) exceeds it, the Loyal head is a factor of 5 below. Returns the bound."""
    worst = 0.0
    for r0 in range(0, len(values), block):
        v = np.abs(values[r0:r0 + block].astype(np.int16)).reshape(-1, scales.shape[1], layout.GROUP_Q8)
        m11, e16 = bx.fp16_decompose(scales[r0:r0 + block])
        row = (v.sum(axis=2)*np.abs(m11).astype(np.float64)*np.exp2((e16 + bias).astype(np.float64))).sum(axis=1)
        worst = max(worst, 127*float(row.max()))
    if worst >= 2.0**(bx.ACC_BITS - 1):
        raise ValueError(f"{name}: Q8 rows can overflow the engine's accumulator "
                         f"(2^{np.log2(worst):.1f} >= 2^{bx.ACC_BITS - 1})")
    return worst

def _q8_head_projection(name, role, layer, w):
    """A DeltaNet head projection (beta/alpha: value heads x n_embd) as Q8 rows for the engine:
    one fp16 scale per 32 weights, rounded to nearest."""
    rows, cols = w.shape
    g      = w.reshape(rows, cols//layout.GROUP_Q8, layout.GROUP_Q8)
    amax   = np.abs(g).max(axis=2)
    scales = (amax/127.0).astype(np.float16)
    sc     = scales.astype(np.float32)[:, :, None]
    q      = np.where(sc > 0, np.round(g/np.where(sc > 0, sc, 1.0)), 0).clip(-127, 127)
    scales, values = share_wrapped_scales(name, scales, q.reshape(rows, cols).astype(np.int8))
    return TensorSpec(name, role, layer, KIND_Q8, rows, cols, scales=scales, values=values, flags=0)

def stream_layout_ctx(cfg, n_channels, weights, window, min_ctx=256):
    """The context (max_ctx, halved as needed) at which everything the firmware's hybrid_init
    places in a channel window fits: weights (bytes, the derived int16 norms included), the KV
    reserve, the two DeltaNet state sets and the attention stream's K/V rows. Past the window the
    firmware drops the attention stream (CPU attention: slower, other rounding)."""
    ctx = cfg.max_ctx
    while True:
        slots = (ctx + n_channels - 1)//n_channels
        total = (weights + cfg.n_layer*cfg.n_kv_head*2*slots*(1 + cfg.head_dim//32)*32
                 + 2*layout.deltanet_state_bytes_per_channel(cfg, n_channels)
                 + (cfg.n_layer - cfg.n_dn_layers)*2*slots*(cfg.n_kv_head*cfg.head_dim//8)*32 + 3*4096)
        if total <= window:
            break
        if ctx//2 < min_ctx:
            print(f"  NOTE: the attention stream does not fit the {_mb(window)} window, even at {ctx} positions")
            return cfg.max_ctx
        ctx //= 2
    if ctx != cfg.max_ctx:
        print(f"  context {cfg.max_ctx} -> {ctx}: state sets and attention K/V fit the {_mb(window)} window")
    return ctx

def convert(gguf_path, n_channels, out_path, manifest_path=None, tokenizer_path=None,
            max_layers=None, check=False, emb16=True, chan_stride=None, weight_base=None,
            window=None, window_reserve=0, kseg_max=layout.KSEG_MAX, trit5=False,
            stream_layout=False, title=""):
    reader = GGUFReader(gguf_path)
    cfg    = config_from_gguf(reader)
    try:
        check_engine_support(cfg)
    except SystemExit as e:
        # The image is still built: the firmware refuses at boot what it cannot run, and
        # the tools (the mirrors, the golden) read the image meanwhile.
        print(f"  NOTE: {e}")
    if max_layers is not None:
        cfg.n_layer = min(cfg.n_layer, max_layers)
        cfg.name    = f"{cfg.name}-l{cfg.n_layer}"
    vocab_pad = cfg.vocab_padded(n_channels)

    # Canonical tensor order: embeddings, per-layer blocks, final norm, head.
    names = ["token_embd.weight"]
    for l in range(cfg.n_layer):
        if cfg.layer_type(l) == "deltanet":
            bases = _DN_LAYER_TENSORS
        elif f"blk.{l}.post_attention_norm.weight" in reader.tensors:
            bases = _ATTN_LAYER_TENSORS_Q35
        else:
            bases = _ATTN_LAYER_TENSORS
        for base in bases:
            suffix = ".bias" if base == "ssm_dt" else ("" if base == "ssm_a" else ".weight")
            names.append(f"blk.{l}.{base}{suffix}")
    names.append("output_norm.weight")
    if "output.weight" in reader.tensors:
        names.append("output.weight")

    specs = [_spec_from_gguf(reader, name, n_channels, vocab_pad) for name in names]
    if any(spec.kind == KIND_Q2K for spec in specs):
        emb16 = False # The firmware decodes the Q2_K rows.
    elif cfg.hadamard_block and not cfg.emb_rotated:
        raise NotImplementedError("a plain token embedding next to rotated weights: Q2_K only")
    if cfg.hadamard_block:
        # An odd power-of-two block (the 2B/4B's 512): the rotation tensors carry 2**-4, not
        # 2**-4.5, so every rotated ternary tensor - each projection, the LM head and the
        # token table (its rows are restored through the same rotation) - takes the 2**-0.5.
        fold = hadamard_image_scales(cfg.hadamard_block)[1]
        if fold != 1.0:
            if not (cfg.head_rotated and cfg.emb_rotated):
                raise NotImplementedError("an odd Hadamard block with a plain LM head or embedding")
            for spec in specs:
                if spec.kind == KIND_TERNARY:
                    spec.scales = (spec.scales.astype(np.float32)*np.float32(fold)).astype(np.float16)
            print(f"  hadamard block {cfg.hadamard_block}: rotation 2**-{(cfg.hadamard_block.bit_length() - 1)//2}, "
                  f"weights x 2**-0.5")
        specs += _hadamard_specs(cfg)
    # Matvecs wider than one engine op (the 27B's FFN down projection, K = 17408) become
    # K-segments the firmware sums (layout.FLAG_KSEG).
    specs = [seg for spec in specs for seg in split_wide(spec, kseg_max)]
    nseg = sum(1 for sp in specs if sp.flags & layout.FLAG_KSEG)
    if nseg:
        print(f"  {nseg} K-segments (matvecs wider than {kseg_max})")

    # Does it fit the card? Each engine channel owns HBM_CHAN_STRIDE (256 MB) from
    # HBM_WEIGHT_BASE's offset into its pseudo-channel (64 MB), and the KV cache sits above
    # the weights (kv rows of 1 + head_dim/32 beats, max_ctx/n_channels per (layer, kv
    # head, K|V)). The 8B (136 MB/channel of ternary) fits; its int16 embedding table
    # (1.2 GB) does not, so that is dropped with a note rather than refused; a model whose
    # weights alone overflow is refused here instead of by the loader.
    # The window is a property of the board target (chan_stride / weight_base are what its
    # SoC exports as TRIXIUM_CHAN_STRIDE / TRIXIUM_CHAN_WEIGHT_BASE); the FK33's constants are
    # the default and the XCU1525 uses the same ones per controller, so the images are
    # shared. A target with a bigger stride passes it (--chan-stride / --weight-base).
    # The last 4 KB of the window are left out: the firmware's DDR round-trip test (ddr.c)
    # writes them on boards with several controllers.
    if chan_stride is None:
        chan_stride = HBM_CHAN_STRIDE
    if weight_base is None:
        weight_base = HBM_WEIGHT_BASE
    # window: a channel's room from its base (TRIXIUM_CHAN_WINDOW); by default up to the next
    # stride boundary (the HBM layout). A DDR controller split evenly passes its stride.
    if window is None:
        window = chan_stride - (weight_base % chan_stride)
    window   = window - 0x1000 - window_reserve
    kv_rb    = 1 + cfg.head_dim//32
    dn_bytes = layout.deltanet_state_bytes_per_channel(cfg, n_channels)
    def _beats(t): # As stored: write_image packs the streamed ternary roles with trit5 (and
                   # the embedding when the int16 table stays: not counted, conservative).
        kind = layout.KIND_TERNARY5 if (trit5 and t.kind == layout.KIND_TERNARY
                                        and t.role in layout.TRIT5_ROLES) else t.kind
        return _tensor_beats(SimpleNamespace(rows=t.rows, cols=t.cols, flags=t.flags, kind=kind),
                             n_channels)
    weights  = sum(_beats(t) for t in specs)*32
    if stream_layout:
        cfg.max_ctx = stream_layout_ctx(cfg, n_channels, weights + sum(_beats(t) for t in specs if t.kind == KIND_F32)*32,
                                        window)
    kv_bytes = cfg.n_layer*cfg.n_kv_head*2*((cfg.max_ctx + n_channels - 1)//n_channels)*kv_rb*32
    emb16_b  = 0
    if emb16:
        erows   = (vocab_pad + 15)//16
        emb16_b = (vocab_pad*cfg.n_embd*2 + erows*32)//n_channels # int16 rows + exponents.
    reserved = weights + kv_bytes + dn_bytes
    if reserved > window:
        raise SystemExit(f"{cfg.name}: {_mb(weights)} of weights + {_mb(kv_bytes)} of KV"
                         f"{' + ' + _mb(dn_bytes) + ' of DeltaNet state' if dn_bytes else ''} per "
                         f"channel exceed the {_mb(window)} channel window at {n_channels} "
                         f"channels - this model does not fit the card")
    if emb16 and reserved + emb16_b > window:
        print(f"  int16 embedding table ({_mb(emb16_b)}/channel) would overflow the channel "
              f"window ({_mb(reserved)} used of {_mb(window)}): left out, the firmware "
              f"decodes the ternary embedding rows itself (~2.6% per token)")
        emb16 = False
    print(f"  per channel: weights {_mb(weights)} + KV {_mb(kv_bytes)}"
          f"{' + DeltaNet state ' + _mb(dn_bytes) if dn_bytes else ''}"
          f"{' + emb16 ' + _mb(emb16_b) if emb16 else ''} of {_mb(window)}")

    sha = b""
    if tokenizer_path:
        with open(tokenizer_path, "rb") as f:
            sha = hashlib.sha256(f.read()).digest()

    t0 = time.time()
    manifest = write_image(cfg, specs, n_channels, out_path,
                           tokenizer_sha256=sha, manifest_path=manifest_path, emb16=emb16,
                           trit5=trit5, title=title,
                           progress=lambda name: print(f"  {name}...", flush=True))
    print(f"  {time.time() - t0:.1f} s")
    print(f"image: {out_path} payload {manifest['payload_bytes_per_channel']/1e6:.1f} MB/channel"
          f" x {n_channels} channels")

    if check:
        img = BONSReader(out_path)
        # Layer 0's first projection (attn_q on the Qwen3 models, the DeltaNet attn_qkv on the
        # hybrids) and its FFN gate.
        first = next(n for n in ("blk.0.attn_q.weight", "blk.0.attn_qkv.weight")
                     if any(spec.name == n for spec in specs))
        for name in (first, "blk.0.ffn_gate.weight"):
            s_img, v_img = img.tensor(name)
            # The streaming writer leaves the codes to the spec's loader.
            spec  = next(spec for spec in specs if spec.name == name)
            s_ref = spec.scales
            v_ref = spec.values if spec.values is not None else spec.loader()
            assert np.array_equal(v_img, v_ref), name
            assert np.array_equal(s_img, s_ref.astype(np.float16)), name
            print(f"  check {name}: OK")
    return manifest

def verify(image_path):
    img = BONSReader(image_path)
    h   = img.header
    if h["title"]:
        print(h["title"])
    print(f"BONS v{h['version']}: {h['n_tensors']} tensors, {h['n_channels']} channels, "
          f"{h['payload_beats']*32/1e6:.1f} MB/channel")
    bad = 0
    for e in img.entries:
        crc = 0
        for c in range(h["n_channels"]):
            data = img.entry_channel_bytes(e, c)
            crc  = zlib.crc32(bytes(data), crc) & 0xFFFFFFFF
        ok = crc == e["crc32"]
        bad += not ok
        if not ok:
            print(f"  CRC MISMATCH {e['name']}: {crc:#x} != {e['crc32']:#x}")
    print("verify: OK" if bad == 0 else f"verify: {bad} bad tensors")
    return bad == 0

# Run ----------------------------------------------------------------------------------------------

def _int(x):
    return int(x, 0)

def main():
    parser = argparse.ArgumentParser(description="GGUF -> BONS converter.")
    sub    = parser.add_subparsers(dest="cmd", required=True)

    # Inspect.
    p = sub.add_parser("inspect", help="Dump GGUF metadata and tensor table.")
    p.add_argument("gguf", help="GGUF file.")

    # Convert.
    p = sub.add_parser("convert", help="Convert a GGUF file to a BONS image.")
    p.add_argument("--gguf",           required=True,                     help="GGUF file.")
    p.add_argument("--channels",       required=True, type=int,           help="Engine channel count.")
    p.add_argument("--out",            required=True,                     help="Output BONS image.")
    p.add_argument("--manifest",       default=None,                      help="Output JSON manifest (default: <out>.json).")
    p.add_argument("--tokenizer",      default=None,                      help="tokenizer.json (sha256 stored in the header).")
    p.add_argument("--layers",         default=None, type=int,            help="Truncate to the first K layers.")
    p.add_argument("--check",          action="store_true",               help="Read two tensors back and compare.")
    p.add_argument("--no-emb16",       action="store_true",               help="Leave out the int16 embedding table (~2.6%% slower).")
    p.add_argument("--chan-stride",    default=None, type=_int,           help="Per-channel stride (TRIXIUM_CHAN_STRIDE, default: FK33's).")
    p.add_argument("--weight-base",    default=None, type=_int,           help="Weight base (TRIXIUM_CHAN_WEIGHT_BASE, default: FK33's).")
    p.add_argument("--window",         default=None, type=_int,           help="Channel window from its base (TRIXIUM_CHAN_WINDOW, default: up to the next stride boundary).")
    p.add_argument("--window-reserve", default=0,    type=_int,           help="Bytes lost to the bank skew ((chan_mod-1)*TRIXIUM_CHAN_SKEW).")
    p.add_argument("--kseg-max",       default=layout.KSEG_MAX, type=int, help="Split matvecs wider than this (K-segments).")
    p.add_argument("--trit5",          action="store_true",               help="Streamed ternary weights 5 trits per byte (with_trit5 engines).")

    # Verify.
    p = sub.add_parser("verify", help="Re-CRC all tensor payloads of a BONS image.")
    p.add_argument("--image", required=True, help="BONS image.")

    args = parser.parse_args()
    if args.cmd == "inspect":
        gguf_inspect(args.gguf)
    elif args.cmd == "convert":
        manifest = args.manifest or args.out.rsplit(".", 1)[0] + ".json"
        convert(args.gguf, args.channels, args.out, manifest, args.tokenizer,
                args.layers, args.check, emb16=not args.no_emb16,
                chan_stride=args.chan_stride, weight_base=args.weight_base,
                window=args.window, window_reserve=args.window_reserve, kseg_max=args.kseg_max, trit5=args.trit5)
    elif args.cmd == "verify":
        sys.exit(0 if verify(args.image) else 1)

if __name__ == "__main__":
    main()
