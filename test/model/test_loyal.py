#
# This file is part of TriXium.
#
# Copyright (c) 2026 Enjoy-Digital <enjoy-digital.fr>
# SPDX-License-Identifier: BSD-2-Clause

"""The Loyal models' formats: TQ1_0/Q2_K/Q3_K against scalar transliterations of ggml-quants.c,
the lossless Q3_K -> Q8 LM head, the signs-after-the-transform rotation and the image flags."""

import os

import numpy as np
import pytest

from model import layout, qformats
from model import bitexact as bx
from model.bons import BONSReader
from model.configs import BONSAI_TINY_HYBRID_1K, LOYAL_TINY_HYBRID_1K
from model.convert import _hadamard_specs, check_q8_accumulator, share_wrapped_scales, stream_layout_ctx
from model.golden import hadamard_matrix, hadamard_rotate
from model.tinygen import generate

def _f16(b):
    return np.float32(np.frombuffer(bytes(b), np.float16)[0])

def _tq1_0_scalar(raw):
    out = []
    for blk in raw.reshape(-1, 54):
        d = _f16(blk[52:54])
        t = lambda b, n: np.float32((((int(b)*3**n) & 0xFF)*3 >> 8) - 1)*d
        for j, m in ((0, 32), (32, 16)):
            for n in range(5):
                out += [t(blk[j + k], n) for k in range(m)]
        for n in range(4):
            out += [t(blk[48 + k], n) for k in range(4)]
    return np.array(out, np.float32)

def _q2_k_scalar(raw):
    out = []
    for blk in raw.reshape(-1, 84):
        d, dmin = _f16(blk[80:82]), _f16(blk[82:84])
        for i in range(256):
            q  = (int(blk[16 + (i//128)*32 + i % 32]) >> (2*((i % 128)//32))) & 3
            sc = int(blk[i//16])
            out.append(np.float32(d*np.float32(sc & 15))*np.float32(q) - dmin*np.float32(sc >> 4))
    return np.array(out, np.float32)

def _q3_k_scalar(raw):
    out = []
    for blk in raw.reshape(-1, 110):
        d = _f16(blk[108:110])
        # The C code's scale unpacking, through its three auxiliary words.
        aux = [int.from_bytes(bytes(blk[96 + 4*k:100 + 4*k]), "little") for k in range(3)]
        k1, k2, t = 0x0f0f0f0f, 0x03030303, aux[2]
        words = [(aux[0] & k1)        | (((t >> 0) & k2) << 4),
                 (aux[1] & k1)        | (((t >> 2) & k2) << 4),
                 ((aux[0] >> 4) & k1) | (((t >> 4) & k2) << 4),
                 ((aux[1] >> 4) & k1) | (((t >> 6) & k2) << 4)]
        s = b"".join(w.to_bytes(4, "little") for w in words)
        for i in range(256):
            q  = (int(blk[32 + (i//128)*32 + i % 32]) >> (2*((i % 128)//32))) & 3
            hi = (int(blk[i % 32]) >> (i//32)) & 1
            out.append(np.float32(d*np.float32(s[i//16] - 32))*np.float32(q - (0 if hi else 4)))
    return np.array(out, np.float32)

def _blocks(size, scale_at, nb=6, seed=1):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, (nb, size), dtype=np.uint8)
    for o in scale_at:
        raw[:, o:o + 2] = rng.uniform(0.001, 0.05, (nb, 1)).astype(np.float16).view(np.uint8)
    return raw.reshape(-1)

@pytest.mark.parametrize("size, scale_at, fast, scalar", [
    (54,  (52,),    qformats.tq1_0_dequant, _tq1_0_scalar),
    (84,  (80, 82), qformats.q2_k_dequant,  _q2_k_scalar),
    (110, (108,),   qformats.q3_k_dequant,  _q3_k_scalar),
], ids=["tq1_0", "q2_k", "q3_k"])
def test_dequant_matches_scalar(size, scale_at, fast, scalar):
    raw = _blocks(size, scale_at)
    assert np.array_equal(fast(raw), scalar(raw))

def test_q3_k_to_q8_is_lossless():
    raw = _blocks(110, (108,), nb=400, seed=3)
    scales, values = qformats.q3_k_to_q8(raw, blocks=37) # Several chunks.
    assert (scales < 0).any() and values.min() == -128    # The negated groups are exercised.
    w = values.astype(np.float32)*scales.astype(np.float32)[:, None]
    assert np.array_equal(w.reshape(-1), qformats.q3_k_dequant(raw))

def test_q8_accumulator_check():
    scales = np.full((2, 160), 0.02, np.float16)
    _, e16 = bx.fp16_decompose(scales)
    B = bx.choose_scale_bias(e16)
    R = bx.choose_result_shift(scales, B, gs_max=bx.GS_MAX_Q8_FULL)
    x = np.full(5120, -127, np.int8)
    # Mean |w8| of 32: well inside; the engine spec's own overflow asserts agree.
    q = np.full((2, 5120), -32, np.int8)
    bound = check_q8_accumulator("head", scales, q, B)
    assert bound < 2**47
    bx.matvec_q8(scales, q, x, B, R)
    # Every weight at -128: refused, as the engine spec refuses to compute it.
    q = np.full((2, 5120), -128, np.int8)
    with pytest.raises(ValueError, match="overflow"):
        check_q8_accumulator("head", scales, q, B)
    with pytest.raises(AssertionError):
        bx.matvec_q8(scales, q, x, B, R)

def test_post_rotation_tensors_match_the_float_rotation():
    from dataclasses import replace
    rng = np.random.default_rng(5)
    cfg = replace(LOYAL_TINY_HYBRID_1K, hadamard_signs={2048: tuple(rng.choice([-1, 1], 2048))})
    x   = rng.normal(size=2048).astype(np.float32)
    got = np.concatenate([((sp.values.astype(np.float32) - 1)/32) @ x[b*1024:(b + 1)*1024]
                          for b, sp in enumerate(_hadamard_specs(cfg))])
    s   = np.asarray(cfg.hadamard_signs[2048], np.float32)
    ref = (x.reshape(2, 1024) @ hadamard_matrix(1024)).reshape(-1)*s
    assert np.allclose(got, ref, atol=1e-4)
    assert np.allclose(hadamard_rotate(x, s, 1024, post=True), ref, atol=1e-4)
    assert not np.allclose(hadamard_rotate(x, s, 1024), ref, atol=1e-2)
    # resident_init reads the signs from column 0 of every row.
    assert np.array_equal(_hadamard_specs(cfg)[1].values[:, 0], (s[1024:] + 1).astype(np.uint8))

def test_tiny_image_flags_and_rows(tmp_path):
    img = BONSReader(generate(str(tmp_path), 8, cfg=LOYAL_TINY_HYBRID_1K, trit5=True, emb16=False)[0])
    assert img.header["hyb_flags"] == (layout.HYB_EMB16_RESTORED | layout.HYB_ROT_POST |
                                       layout.HYB_HEAD_PLAIN)
    kinds = {e["name"]: e["kind"] for e in img.entries}
    assert kinds["token_embd.weight"] == layout.KIND_Q2K and kinds["output.weight"] == layout.KIND_Q8
    assert img.tensor("token_embd.weight")[1].shape == (512, 336)
    old = BONSReader(generate(str(tmp_path), 8, cfg=BONSAI_TINY_HYBRID_1K, trit5=True, emb16=False)[0])
    assert old.header["hyb_flags"] == layout.HYB_EMB16_RESTORED

GGUF = "models/loyal-6gb/loyal-6gb.gguf"

@pytest.mark.skipif(not os.path.exists(GGUF), reason="Loyal GGUF not downloaded")
def test_gguf_config():
    from model.gguf_reader import GGUFReader
    from model.golden import config_from_gguf
    if os.path.getsize(GGUF) != 6163839520:
        pytest.skip("download incomplete")
    cfg = config_from_gguf(GGUFReader(GGUF))
    assert cfg.n_layer == 64 and cfg.n_dn_layers == 48
    assert cfg.hadamard_post and not cfg.head_rotated and not cfg.emb_rotated

def test_stream_layout_context():
    """The FK33's 27B: everything hybrid_init places in a 515.9 MB window (the numbers the card
    printed: the attention K/V 8.6 MB past the end at 2,048 positions)."""
    from types import SimpleNamespace
    cfg = SimpleNamespace(max_ctx=2048, n_layer=64, n_dn_layers=48, n_kv_head=4, head_dim=256,
                          dn_num_v_heads=48, dn_v_head_dim=128, dn_k_head_dim=128)
    window = 0x1ec00000 - 0x1000
    assert stream_layout_ctx(cfg, 16, 470_018_048, window) == 1024      # Loyal.
    assert stream_layout_ctx(cfg, 16, 398_507_520, window) == 2048      # Bonsai 2.5: as before.
    assert stream_layout_ctx(cfg, 16, 500_000_000, window) == 2048      # Never fits: left alone.

def test_wide_q8_rows_survive_the_scale_wrap():
    """The pipes keep 128 scales per row (scale_ram): a 5,120-wide Q8 row's groups 128..159
    overwrite 0..31. The converted rows compute the same with and without the wrap."""
    rng    = np.random.default_rng(1)
    scales = (rng.uniform(0.001, 0.03, (32, 160))*rng.choice([-1, 1], (32, 160))).astype(np.float16)
    values = rng.integers(-128, 128, (32, 5120)).astype(np.int8)
    s, v   = share_wrapped_scales("head", scales, values)
    assert np.array_equal(s[:, :32], s[:, 128:])
    assert np.array_equal(s[:, 32:128], scales[:, 32:128]) and np.array_equal(v[:, 1024:4096], values[:, 1024:4096])
    w  = values*np.repeat(scales.astype(np.float32), 32, axis=1)
    w2 = v*np.repeat(s.astype(np.float32), 32, axis=1)
    assert np.all(np.abs(w - w2) <= 0.501*np.repeat(np.abs(s).astype(np.float32), 32, axis=1)*(np.arange(5120)//32 % 128 < 32) + 1e-9)
    narrow = share_wrapped_scales("n", scales[:, :128], values[:, :4096])
    assert narrow[0].base is scales and narrow[1].base is values       # Untouched.

def test_image_title_and_stem():
    """The header carries the model's name; older images (zeros there) read as unnamed."""
    from model.configs import BONSAI_TINY
    from software.cli import image_stem, model_title
    from software.lab.deploy import IMAGE_STEM
    args = dict(n_channels=2, n_tensors=1, payload_beats=1, table_crc32=0)
    hdr  = layout.pack_header(BONSAI_TINY, title="Loyal 6GB", **args)
    assert len(hdr) == layout.BONS_HEADER_SIZE and hdr[164:174] == b"Loyal 6GB\x00"
    assert layout.unpack_header(hdr)["title"] == "Loyal 6GB"
    assert layout.unpack_header(layout.pack_header(BONSAI_TINY, title="x"*99, **args))["title"] == "x"*39
    assert layout.unpack_header(layout.pack_header(BONSAI_TINY, **args))["title"] == ""
    for gguf, stem, title in (("Ternary-Bonsai-1.7B-PQ2_0.gguf",      "bonsai-1p7b",      "Ternary-Bonsai-1.7B"),
                              ("Ternary-Bonsai-8B-PQ2_0.gguf",        "bonsai-8b",        "Ternary-Bonsai-8B"),
                              ("Ternary-Bonsai-2-4B-PTQ1_0.gguf",     "bonsai2-4b",       "Ternary-Bonsai-2-4B"),
                              ("Ternary-Bonsai-2-27B-PTQ1_0.gguf",    "bonsai-27b",       "Ternary-Bonsai-2-27B"),
                              ("Ternary-Bonsai-2.5-27B-PTQ1_0.gguf",  "bonsai2p5-27b",    "Ternary-Bonsai-2.5-27B"),
                              ("loyal-6gb.gguf",                      "loyal-27b",        "Loyal 6GB")):
        assert (image_stem(gguf), model_title(gguf)) == (stem, title)
        assert stem in IMAGE_STEM.values()
    assert image_stem("Other-Trit-3.5-8B-TQ1_0.gguf") == "other-trit-3p5-8b"   # Never another model's name.
