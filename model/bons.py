#
# This file is part of TriXium.
#
# Copyright (c) 2026 Enjoy-Digital <enjoy-digital.fr>
# SPDX-License-Identifier: BSD-2-Clause

"""BONS weight image writer/reader (format spec in model.layout).

The writer takes decoded tensors (scales/codes/values as numpy arrays), lays every tensor out
as hardware row packets, block-shards it across N channels and emits a single image file +
JSON manifest. The reader parses an image back (used by tests, the golden model and the sim
image builder) - what the reader returns is byte-derived from the exact payload the hardware
streams, so golden results computed from it are bit-faithful to what the engine sees.
"""

import json
import zlib
import struct
from types import SimpleNamespace

import numpy as np

from model import layout
from model.layout import (
    BEAT_BYTES, BONS_NAME_BYTES,
    KIND_TERNARY, KIND_TERNARY5, KIND_Q8, KIND_F16, KIND_F32, KIND_NORM16, KIND_Q2K, KIND_NAMES, ROLE_NAMES,
    FLAG_REPLICATED, ceil_div, scale_beats, code_beats, row_beats, shard_rows,
)
from model import bitexact as bx
from model.golden import hadamard_restore, hadamard_image_gain, hadamard_image_scales, rope_tables

# TensorSpec ---------------------------------------------------------------------------------------

class TensorSpec:
    """One tensor to place in the image.

    - KIND_TERNARY: scales (rows, cols//128) float16, codes (rows, cols) uint8 in {0,1,2}.
    - KIND_Q8:      scales (rows, cols//32)  float16, values (rows, cols) int8.
    - KIND_F16/F32: values (rows, cols).
    - KIND_Q2K:     values (rows, 84*cols//256) uint8, the raw ggml blocks.
    """
    def __init__(self, name, role, layer, kind, rows, cols, scales=None, values=None, flags=0,
                 loader=None, bias=None, kseg=0, fixed_point=None, gs_max=None):
        self.name   = name
        self.role   = role
        self.layer  = layer
        self.kind   = kind
        self.rows   = rows
        self.cols   = cols
        self.scales = scales
        self.values = values
        self.flags  = flags
        self.kseg   = kseg   # K-segment index (with FLAG_KSEG), see layout.FLAG_KSEG.
        # loader: a callable returning `values` on demand, for the streaming writer: holding
        # every tensor's codes plus the image and its temporaries does not scale to the 8B.
        self.loader = loader
        if kind in (KIND_TERNARY, KIND_Q8):
            group = layout.KIND_GROUP[kind]
            assert cols % group == 0
            assert scales.shape == (rows, cols//group), (name, scales.shape)
            # Per-tensor accumulator scale bias / result shift (bitexact contract).
            _, e16      = bx.fp16_decompose(np.asarray(scales, dtype=np.float16))
            if gs_max is None:
                gs_max  = bx.GS_MAX if kind == KIND_TERNARY else bx.GS_MAX_Q8
            self.bias   = bx.choose_scale_bias(e16)
            self.rshift = bx.choose_result_shift(scales, self.bias, gs_max=gs_max)
            if fixed_point is not None: # A K-segment: the whole tensor's contract.
                self.bias, self.rshift = fixed_point
        else:
            # NORM16 norm companions: bias = the tensor's exponent (int8, two's complement).
            self.bias   = (bias & 0xFF) if bias is not None else 0
            self.rshift = 0
        if values is not None:
            assert values.shape == (rows, 84*(cols//256) if kind == KIND_Q2K else cols), (name, values.shape)
        else:
            assert loader is not None, name

    def get_values(self):
        """The (rows, cols) array; loaded through `loader` when the spec is lazy (not cached:
        the caller encodes every channel from one load and drops it)."""
        return self.values if self.values is not None else self.loader()

# Row Packet Encoding ------------------------------------------------------------------------------

def split_wide(spec, kseg_max=layout.KSEG_MAX):
    """A matvec spec wider than kseg_max as K-segments: equal column ranges (a multiple of the
    scale group each), the tensor's own bias/rshift for every segment so their int32 results
    add up, FLAG_KSEG with the segment index. Anything narrower comes back as [spec], and so
    does the token embedding: the lookup and a tied LM head read it whole-row (the firmware
    takes the role's first entry)."""
    if spec.kind == layout.KIND_Q8:
        kseg_max = min(kseg_max, layout.KSEG_MAX_Q8)
    if spec.kind not in (layout.KIND_TERNARY, layout.KIND_Q8) or spec.cols <= kseg_max:
        return [spec]
    if spec.role == layout.ROLE_TOK_EMB:
        return [spec]
    group  = layout.KIND_GROUP[spec.kind]
    if kseg_max < group:
        raise ValueError(f"kseg_max {kseg_max} is narrower than the {group}-weight scale group")
    nseg   = -(-spec.cols // kseg_max)
    ngrp   = spec.cols // group
    bounds = [(ngrp*k // nseg)*group for k in range(nseg + 1)]
    segs   = []
    for k in range(nseg):
        c0, c1 = bounds[k], bounds[k + 1]
        scales = np.ascontiguousarray(spec.scales[:, c0//group:c1//group])
        values = None if spec.values is None else np.ascontiguousarray(spec.values[:, c0:c1])
        loader = None
        if spec.loader is not None:
            loader = (lambda c0=c0, c1=c1, src=spec.loader: np.ascontiguousarray(src()[:, c0:c1]))
        segs.append(TensorSpec(f"{spec.name}.k{k}", spec.role, spec.layer, spec.kind, spec.rows,
                               c1 - c0, scales=scales, values=values, loader=loader,
                               flags=spec.flags | layout.FLAG_KSEG, kseg=k,
                               fixed_point=(spec.bias, spec.rshift)))
    return segs

def trit5_pack_rows(codes):
    """(rows, cols) codes {0,1,2} -> (rows, 26*cols/128) bytes: per 128-group, lane 5i+k is
    base-3 digit k of byte i (gateware/core/trit5.py's order)."""
    rows, cols = codes.shape
    g = codes.astype(np.uint16).reshape(rows, cols//128, 128)
    g = np.concatenate([g, np.zeros((rows, cols//128, 2), np.uint16)], axis=2) # 130 lanes.
    g = g.reshape(rows, cols//128, 26, 5)
    b = (g*np.array([1, 3, 9, 27, 81], np.uint16)).sum(axis=3).astype(np.uint8)
    return b.reshape(rows, -1)

def trit5_unpack_rows(body, cols):
    """Inverse of trit5_pack_rows on each row's code bytes (rows, >= 26*cols/128)."""
    rows = body.shape[0]
    b = body[:, :26*(cols//128)].astype(np.uint16).reshape(rows, cols//128, 26, 1)
    d = (b//np.array([1, 3, 9, 27, 81], np.uint16)) % 3
    return d.reshape(rows, cols//128, 130)[:, :, :128].reshape(rows, cols).astype(np.uint8)

def encode_rows(spec, row0, nrows, values=None):
    """Encode rows [row0, row0+nrows) of a tensor as row-packet bytes -> (nrows*row_beats*32,).
    `values` overrides spec.values (the streaming writer passes one load for all channels)."""
    sb  = scale_beats(spec.cols, spec.kind)
    out = np.zeros((nrows, layout.row_beats(spec.cols, spec.kind)*BEAT_BYTES), dtype=np.uint8)

    if spec.kind in (KIND_TERNARY, KIND_TERNARY5, KIND_Q8):
        scales = np.ascontiguousarray(spec.scales[row0:row0+nrows].astype(np.float16))
        sbytes = scales.view(np.uint8).reshape(nrows, -1)
        out[:, :sbytes.shape[1]] = sbytes

    if values is None:
        values = spec.get_values()
    v = values[row0:row0+nrows]
    if spec.kind == KIND_TERNARY:
        codes  = np.ascontiguousarray(v.astype(np.uint8)).reshape(nrows, spec.cols//4, 4)
        packed = (codes[:, :, 0] | (codes[:, :, 1] << 2) |
                  (codes[:, :, 2] << 4) | (codes[:, :, 3] << 6)).astype(np.uint8)
        out[:, sb*BEAT_BYTES:sb*BEAT_BYTES + packed.shape[1]] = packed
    elif spec.kind == KIND_TERNARY5:
        packed = trit5_pack_rows(v)
        out[:, sb*BEAT_BYTES:sb*BEAT_BYTES + packed.shape[1]] = packed
    elif spec.kind == KIND_Q8:
        vbytes = np.ascontiguousarray(v.astype(np.int8)).view(np.uint8)
        out[:, sb*BEAT_BYTES:sb*BEAT_BYTES + spec.cols] = vbytes
    elif spec.kind == KIND_F16:
        vbytes = np.ascontiguousarray(v.astype(np.float16)).view(np.uint8).reshape(nrows, -1)
        out[:, sb*BEAT_BYTES:sb*BEAT_BYTES + vbytes.shape[1]] = vbytes
    elif spec.kind == KIND_F32:
        vbytes = np.ascontiguousarray(v.astype(np.float32)).view(np.uint8).reshape(nrows, -1)
        out[:, sb*BEAT_BYTES:sb*BEAT_BYTES + vbytes.shape[1]] = vbytes
    elif spec.kind == KIND_Q2K:
        out[:, :v.shape[1]] = v
    elif spec.kind == KIND_NORM16:
        vbytes = np.ascontiguousarray(v.astype("<i2")).view(np.uint8).reshape(nrows, -1)
        out[:, sb*BEAT_BYTES:sb*BEAT_BYTES + vbytes.shape[1]] = vbytes
    else:
        raise ValueError(spec.kind)
    return out.reshape(-1)

def decode_rows(spec_entry, payload):
    """Inverse of encode_rows for one channel's slice: entry dict + bytes -> (scales, values)."""
    kind  = spec_entry["kind"]
    cols  = spec_entry["cols"]
    sb    = scale_beats(cols, kind)
    rb    = layout.row_beats(cols, kind)*BEAT_BYTES
    data  = np.frombuffer(payload, dtype=np.uint8).reshape(-1, rb)
    nrows = data.shape[0]

    scales = None
    if kind in (KIND_TERNARY, KIND_TERNARY5, KIND_Q8):
        group  = layout.KIND_GROUP[kind]
        scales = data[:, :2*(cols//group)].copy().view(np.float16)

    body = data[:, sb*BEAT_BYTES:]
    if kind == KIND_TERNARY:
        qs     = body[:, :cols//4]
        values = np.stack([(qs >> (2*j)) & 3 for j in range(4)], axis=-1).reshape(nrows, cols)
    elif kind == KIND_TERNARY5:
        values = trit5_unpack_rows(body, cols)
    elif kind == KIND_Q8:
        values = body[:, :cols].copy().view(np.int8)
    elif kind == KIND_F16:
        values = body[:, :2*cols].copy().view(np.float16)
    elif kind == KIND_F32:
        values = body[:, :4*cols].copy().view(np.float32)
    elif kind == KIND_Q2K:
        values = body[:, :84*(cols//256)].copy()
    elif kind == KIND_NORM16:
        values = body[:, :2*cols].copy().view(np.int16)
    else:
        raise ValueError(kind)
    return scales, values

# Writer -------------------------------------------------------------------------------------------

def embed_bfp_rows(spec):
    """Every embedding row in the firmware's int16 BFP form: (mantissas int16 (rows, cols),
    exponents int32 (rows,)). Vectorized transcription of embed_row_bfp (firmware/infer_bfp.c)
    and the sim reference embed_bfp_int (model/mirror.py): per group g the fp16 scale
    splits into (m11, e16); every group's (q-1)*m11 is aligned to the row's smallest e16
    (shift capped at 20); the row's absmax over groups with any nonzero code sets
    k2 = bitlen(absmax) - 15 so mantissas land in [2^14, 2^15); net = sh - k2 shifts left
    or arithmetic-right; the result is truncated to int16."""
    m11, e16 = bx.fp16_decompose(spec.scales.astype(np.float16))          # (rows, G)
    m11 = m11.astype(np.int64)
    e16 = e16.astype(np.int64)
    rows, cols = spec.values.shape
    G = cols//layout.GROUP_TERNARY
    q = spec.values.astype(np.int64).reshape(rows, G, layout.GROUP_TERNARY) - 1
    e16min = e16.min(axis=1, keepdims=True)
    sh = np.minimum(e16 - e16min, 20)                                       # (rows, G)
    nonzero = np.any(q != 0, axis=2)                                         # (rows, G)
    gm = np.where(nonzero, np.abs(m11) << sh, 0)
    amax = gm.max(axis=1)                                                    # (rows,)
    bl = np.zeros(rows, dtype=np.int64)
    nz = amax > 0
    bl[nz] = np.floor(np.log2(amax[nz].astype(np.float64))).astype(np.int64) + 1
    # log2 rounding guard: exact bit_length check for the values near a power of two.
    bl[nz] = np.where((1 << bl[nz]) <= amax[nz], bl[nz] + 1, bl[nz])
    bl[nz] = np.where((1 << (bl[nz] - 1)) > amax[nz], bl[nz] - 1, bl[nz])
    k2 = bl - 15
    net = sh - k2[:, None]                                                    # (rows, G)
    v2 = q*m11[:, :, None]                                                   # (rows, G, 128)
    netc = net[:, :, None]
    out = np.where(netc >= 0, v2 << np.maximum(netc, 0), v2 >> np.maximum(-netc, 0))
    mant = out.reshape(rows, cols).astype(np.int16)                         # Truncation, as the firmware.
    exps = (e16min[:, 0] + k2).astype(np.int32)
    return mant, exps

def _tensor_beats(spec, n_channels):
    """Per-channel payload beats of a tensor: every channel carries the same count (the
    sharding divides rows exactly; replicated tensors carry all rows everywhere)."""
    nrows = spec.rows if (spec.flags & FLAG_REPLICATED) else shard_rows(spec.rows, n_channels, 0)[1]
    return nrows*row_beats(spec.cols, spec.kind)

def restored_bfp_rows(scales, codes, signs, hblock):
    """A rotated embedding block (PrismML's basis) dequantized, restored to the plain basis
    (e = s * (R z), golden.hadamard_restore) and quantized to the firmware's int16 BFP rows:
    per row the exponent puts the absmax in [2^14, 2^15), mantissas rounded to nearest."""
    rows, cols = codes.shape
    G = cols//layout.GROUP_TERNARY
    z = (codes.astype(np.float32).reshape(rows, G, layout.GROUP_TERNARY) - 1.0) \
        * scales.astype(np.float32)[:, :, None]
    # The image's gain (sqrt(2) for an odd block, whose rows carry the converter's 2**-0.5).
    e = (hadamard_restore(z.reshape(rows, cols), signs, hblock)
         *np.float32(hadamard_image_gain(hblock))).astype(np.float64)
    amax = np.abs(e).max(axis=1)
    exps = np.where(amax > 0, np.floor(np.log2(np.maximum(amax, 1e-30))).astype(np.int64) - 14, 0)
    # A row's absmax lands in [2^14, 2^15) before rounding; rounding can push it to 2^15
    # exactly (one LSB of 2^15 = 3e-5 relative), which the int16 cannot hold: clip.
    mant = np.clip(np.round(e*2.0**(-exps[:, None])), -32767, 32767)
    return mant.astype(np.int16), exps.astype(np.int32)

def restored_row_exact(scales, codes, signs, hblock):
    """One rotated embedding row restored to the plain basis in integers, the firmware's
    embed_row_restore (images without the int16 table): v = (q-1)*m11 aligned to the row's
    smallest fp16 scale exponent (exact, int64), y = s * (H v) per block with H the +-1
    Sylvester matrix (a fast Walsh-Hadamard transform), and the transform's normalization
    times the image's gain is the power of two hadamard_image_scales(hblock)[0]. Normalized
    like restored_bfp_rows (absmax mantissa in [2^14, 2^15), rounded half to even, clipped)
    but from the exact value: the float32 restore can differ by one LSB. -> (int16 row, exp)."""
    m11, e16 = bx.fp16_decompose(np.asarray(scales).reshape(-1))
    e16min = int(e16.min())
    q  = codes.astype(np.int64).reshape(len(m11), -1) - 1
    v  = (q*(m11.astype(np.int64) << (e16 - e16min).astype(np.int64))[:, None]).reshape(-1, hblock)
    h = 1
    while h < hblock:
        v = v.reshape(v.shape[0], -1, 2, h)
        v = np.stack([v[:, :, 0] + v[:, :, 1], v[:, :, 0] - v[:, :, 1]], axis=2)
        h *= 2
    y = v.reshape(-1)*np.asarray(signs).astype(np.int64)
    fexp = -((hblock.bit_length() - 1)//2)
    assert hadamard_image_scales(hblock)[0] == 2.0**fexp
    amax = int(np.abs(y).max())
    if amax == 0:
        return np.zeros(len(y), dtype=np.int16), 0
    r = amax.bit_length() - 15
    if r > 0:
        half = np.int64(1) << (r - 1)
        mag  = np.abs(y)
        quo  = mag >> r
        rem  = mag & ((np.int64(1) << r) - 1)
        quo  = quo + ((rem > half) | ((rem == half) & (quo & 1 == 1)))
        mant = np.where(y < 0, -quo, quo)
    else:
        mant = y << -r
    return np.clip(mant, -32767, 32767).astype(np.int16), e16min + fexp + r

def _emb16_specs(emb, block=8192, restore=None):
    """The token embedding pre-dequantized to int16 BFP rows (ROLE_TOK_EMB16) plus the per-row
    exponent (ROLE_TOK_EMB16_EXP), bit-exact with the firmware's embed_row_bfp. Computed in
    row blocks when loaded (the int64 intermediates of the whole table do not fit).
    restore = (signs, hadamard_block): the table is in PrismML's rotated basis and the rows
    are restored to the plain one here (restored_bfp_rows) - the firmware cannot decode
    the ternary rows itself for such a model (header flag HYB_EMB16_RESTORED)."""
    rows, cols = emb.rows, emb.cols
    erows = (rows + 15)//16
    state = {}

    def compute():
        if "mant" in state:
            return
        codes = emb.get_values()
        mant  = np.empty((rows, cols), dtype=np.int16)
        exps  = np.empty(rows, dtype=np.int32)
        for r0 in range(0, rows, block):
            r1 = min(rows, r0 + block)
            if restore is not None:
                m, e = restored_bfp_rows(emb.scales[r0:r1], codes[r0:r1], *restore)
            else:
                m, e = embed_bfp_rows(SimpleNamespace(values=codes[r0:r1], scales=emb.scales[r0:r1]))
            mant[r0:r1] = m
            exps[r0:r1] = e
        state["mant"] = mant
        etab = np.zeros((erows, 16), dtype=np.int16)
        etab.reshape(-1)[:rows] = exps.astype(np.int16)
        state["etab"] = etab

    def load_mant():
        compute()
        return state.pop("mant") # Dropped after the writer has encoded it.

    def load_etab():
        compute()
        return state["etab"]

    return [TensorSpec("token_embd.bfp16", layout.ROLE_TOK_EMB16, 0, layout.KIND_NORM16,
                       rows, cols, loader=load_mant, flags=0),
            # 16 exponents per beat; rows padded to a multiple of 16 tokens. Replicated: the
            # firmware fetches one beat from channel 0 per token.
            TensorSpec("token_embd.bfp16_exp", layout.ROLE_TOK_EMB16_EXP, 0, layout.KIND_NORM16,
                       erows, 16, loader=load_etab, flags=FLAG_REPLICATED)]

def write_image(cfg, tensors, n_channels, path, tokenizer_sha256=b"", manifest_path=None,
                emb16=True, progress=None, trit5=False, title=""):
    """Write a BONS image + JSON manifest. Returns the manifest dict.

    Streams: the metadata pass sizes every tensor from rows/cols/kind (the scales are
    already in the specs), which fixes every channel's file offset, so the data pass
    loads one tensor (TensorSpec.loader), encodes it for all channels, writes each chunk
    at its place and drops it. Peak memory is one tensor, not the model.
    emb16=False leaves out the 622 MB int16 embedding table (the firmware decodes the
    ternary row itself then: ~2.6% slower per token, 4.5 s instead of 10 to upload).
    trit5: the streamed ternary roles (layout.TRIT5_ROLES) stored 5 trits per byte
    (KIND_TERNARY5, for engines built with_trit5); the token embedding too when the int16 table
    is in the image (the CPU then never decodes its rows; a tied LM head streams it).
    title: the model's name, in the header (the firmware's `info`, the chat's banner)."""
    tensors = list(tensors)

    # Rope tables baked into the image: one NORM16 row per position, [c14 | s14] Q14
    # halves (Q14 absorbs YaRN's mscale > 1), computed with golden.rope_tables (float64
    # numpy) - the image is the single source of truth, so the firmware and every mirror
    # use bit-identical tables with no libm coupling.
    if getattr(cfg, "max_ctx", 0) and getattr(cfg, "head_dim", 0):
        cos, sin = rope_tables(cfg, np.arange(cfg.max_ctx), dtype=np.float64)
        tab = np.concatenate([cos, sin], axis=1)
        t14 = np.clip(np.round(tab*(1 << 14)), -32767, 32767).astype(np.int16)
        tensors.append(TensorSpec("rope_tab", layout.ROLE_ROPE_TAB, 0,
                                  layout.KIND_NORM16, cfg.max_ctx, tab.shape[1],   # = rope_dims when partial
                                  values=t14, flags=FLAG_REPLICATED))

    # Every F32 tensor (norm weights) gets an int16 companion at its own exponent so the vector
    # unit's rmsnorm can fetch it straight into the scratchpad (same role/layer; ".w16"
    # name - the entry name field is 24 bytes; consumers select by kind).
    for spec in [t for t in tensors if t.kind == KIND_F32]:
        w = spec.get_values().astype(np.float64)
        e = layout.norm16_exp(w)
        q = np.round(w*2.0**(-e))
        assert np.abs(q).max() <= 32767, (spec.name, e)
        n16_name = spec.name.replace(".weight", "") + ".w16"
        tensors.append(TensorSpec(n16_name, spec.role, spec.layer,
                                  layout.KIND_NORM16, spec.rows, spec.cols,
                                  values=q.astype(np.int16), flags=spec.flags, bias=e))

    emb = [t for t in tensors if t.role == layout.ROLE_TOK_EMB and t.kind == KIND_TERNARY]
    if emb16 and emb and not any(t.role == layout.ROLE_TOK_EMB16 for t in tensors):
        restore = None
        if getattr(cfg, "hadamard_block", 0) and cfg.emb_rotated:
            # The rotated table is restored offline: the firmware never sees the rotation.
            restore = (cfg.hadamard_signs[emb[0].cols], cfg.hadamard_block)
        tensors.extend(_emb16_specs(emb[0], restore=restore))

    if trit5:
        has_emb16 = any(t.role == layout.ROLE_TOK_EMB16 for t in tensors)
        for spec in tensors:
            if spec.kind == KIND_TERNARY and (spec.role in layout.TRIT5_ROLES
                                              or (spec.role == layout.ROLE_TOK_EMB and has_emb16)):
                spec.kind = KIND_TERNARY5

    # Metadata pass: offsets from shapes alone.
    bases, base = [], 0
    for spec in tensors:
        n = _tensor_beats(spec, n_channels)
        bases.append((base, n))
        base += n
    payload_beats  = base
    table_bytes    = len(tensors)*layout.BONS_ENTRY_SIZE
    table_padded_n = ceil_div(table_bytes, layout.BONS_HEADER_SIZE)*layout.BONS_HEADER_SIZE
    payload_offset = layout.BONS_HEADER_SIZE + table_padded_n
    chan_bytes     = payload_beats*BEAT_BYTES

    entries, manifest_tensors = [], []
    with open(path, "wb") as f:
        f.truncate(payload_offset + n_channels*chan_bytes)
        for spec, (base_beats, len_beats) in zip(tensors, bases):
            if progress:
                progress(spec.name)
            values = spec.get_values()
            crc    = 0 # CRC over the channel-major concatenation of this tensor's payload.
            for c in range(n_channels):
                if spec.flags & FLAG_REPLICATED:
                    row0, nrows = 0, spec.rows
                else:
                    row0, nrows = shard_rows(spec.rows, n_channels, c)
                chunk = encode_rows(spec, row0, nrows, values=values).tobytes()
                assert len(chunk) == len_beats*BEAT_BYTES, spec.name
                crc = zlib.crc32(chunk, crc) & 0xFFFFFFFF
                f.seek(payload_offset + c*chan_bytes + base_beats*BEAT_BYTES)
                f.write(chunk)
            del values
            entries.append(layout.pack_entry(
                spec.role, spec.kind, spec.flags, spec.layer, spec.rows, spec.cols,
                base_beats, len_beats, crc, spec.bias, spec.rshift, spec.name, kseg=spec.kseg))
            manifest_tensors.append({
                "name": spec.name, "role": ROLE_NAMES[spec.role], "layer": spec.layer,
                "kind": KIND_NAMES[spec.kind], "flags": spec.flags,
                "rows": spec.rows, "cols": spec.cols,
                "chan_base_beats": base_beats, "chan_len_beats": len_beats, "crc32": crc,
                "bias": spec.bias, "rshift": spec.rshift,
            })
        table     = b"".join(entries)
        table_crc = layout.crc32(table)
        header    = layout.pack_header(cfg, n_channels, len(tensors), payload_beats,
                                       table_crc, tokenizer_sha256, title)
        f.seek(0)
        f.write(header)
        f.write(table.ljust(table_padded_n, b"\x00"))

    manifest = {
        "model"                     : cfg.name,
        "title"                     : title,
        "config"                    : cfg.__dict__,
        "n_channels"                : n_channels,
        "payload_beats"             : payload_beats,
        "payload_bytes_per_channel" : payload_beats*BEAT_BYTES,
        "table_crc32"               : table_crc,
        "tokenizer_sha256"          : tokenizer_sha256.hex() if tokenizer_sha256 else "",
        "tensors"                   : manifest_tensors,
    }
    if manifest_path is not None:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
    return manifest

# Reader -------------------------------------------------------------------------------------------

class _TruncTolerantNames(dict):
    """Name -> entry, tolerant of the 24-byte name field.

    Anything longer is stored truncated - "blk.10.attn_q_norm.weight" (25 chars) lands as
    "...weigh" - so a lookup by the real name would miss and the tensor would look absent
    from the image. The firmware indexes by (role, layer) instead.
    """
    def __missing__(self, name):
        e = dict.get(self, name[:BONS_NAME_BYTES])
        if e is None:
            raise KeyError(name)
        return e

class BONSReader:
    def __init__(self, path):
        self.data = np.memmap(path, dtype=np.uint8, mode="r")
        # Explicit even under python -O: never reinterpret the offsets of an image version
        # this reader does not know.
        if len(self.data) < 8 or struct.unpack_from("<I", self.data, 4)[0] not in layout.BONS_VERSIONS_OK:
            raise ValueError("BONSReader accepts BONS v2/v3 images only")
        self.header  = layout.unpack_header(bytes(self.data[:layout.BONS_HEADER_SIZE]))
        self.entries = []
        table_off    = self.header["table_offset"]
        for i in range(self.header["n_tensors"]):
            self.entries.append(layout.unpack_entry(
                bytes(self.data[table_off + i*layout.BONS_ENTRY_SIZE:
                                table_off + (i+1)*layout.BONS_ENTRY_SIZE])))
        self.by_name = _TruncTolerantNames()
        for e in self.entries:
            self.by_name.setdefault(e["name"], e)

    def channel_payload(self, channel):
        """Full payload bytes of one channel (what gets uploaded to that pseudo-channel)."""
        h     = self.header
        start = h["payload_offset"] + channel*h["payload_beats"]*BEAT_BYTES
        return self.data[start:start + h["payload_beats"]*BEAT_BYTES]

    def tensor_channel_bytes(self, name, channel):
        return self.entry_channel_bytes(self._lookup(name), channel)

    def entry_channel_bytes(self, e, channel):
        """By entry, not by name: the 24-byte entry names collide (`post_attention_norm.
        weight` and its `.w16` companion truncate to the same string)."""
        ch = self.channel_payload(channel)
        return ch[e["chan_base_beats"]*BEAT_BYTES:
                  (e["chan_base_beats"] + e["chan_len_beats"])*BEAT_BYTES]

    def _lookup(self, name):
        return self.by_name[name]

    def tensor(self, name):
        """Reassemble a full tensor from its shards -> (scales, values) numpy arrays. `name`: a
        name, or a table entry, the only way to tell the tensors whose names collide once
        truncated to 24 bytes (the K-segments `blk.10.ffn_down.weight.k0`/`.k1` from layer 10)."""
        e = name if isinstance(name, dict) else self._lookup(name)
        h = self.header
        if e["flags"] & FLAG_REPLICATED:
            return decode_rows(e, self.entry_channel_bytes(e, 0))
        parts = [decode_rows(e, self.entry_channel_bytes(e, c))
                 for c in range(h["n_channels"])]
        scales = None
        if parts[0][0] is not None:
            scales = np.concatenate([p[0] for p in parts], axis=0)
        values = np.concatenate([p[1] for p in parts], axis=0)
        return scales, values
