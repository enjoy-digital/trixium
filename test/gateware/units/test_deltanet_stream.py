#
# This file is part of TriXium.
#
# Copyright (c) 2026 Enjoy-Digital <enjoy-digital.fr>
# SPDX-License-Identifier: BSD-2-Clause

"""gateware/units/deltanet_stream.py: DeltaNetStream, compiled, and engine op 5 on the shared cluster."""

import subprocess

import numpy as np
import pytest

from gateware.units.deltanet_stream import DeltaNetStream, lanes_to_state, reference, state_to_lanes
from gateware.units.fp32 import ExactFP32Add3
from gateware.core.core import TriXiumConfig

from common.cluster import SoC, write, IntAdd5, IntMul5
from common.cluster import run as run_cluster
from common.verilator import Simulator, file_key

# DeltaNetStream -----------------------------------------------------------------------------------
# DeltaNetStream against the firmware's recurrence loop, compiled (Verilator).
#
# Every lane's state stream is fed with random gaps, every output stream drained with
# random back-pressure, the scratchpad read and write grants are random: the state, the outputs and the
# cycle count come back from the compiled netlist and must equal the float32 reference bit
# for bit.

f32 = np.float32

_CPP = r'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>
#include "V{top}.h"
static void require(bool ok, const char *what) {{ if (!ok) {{ std::fprintf(stderr, "%s\n", what); std::exit(1); }} }}
static std::vector<uint32_t> load(const char *path) {{
    std::ifstream f(path, std::ios::binary);
    std::vector<char> b((std::istreambuf_iterator<char>(f)), {{}});
    std::vector<uint32_t> w(b.size()/4); std::memcpy(w.data(), b.data(), b.size()); return w;
}}
int main(int argc, char **argv) {{
    require(argc == 10 || argc == 11, "usage: sp lanes sp_out lanes_out heads table in_pct out_pct grant_pct [zero]");
    std::vector<uint32_t> mem = load(argv[1]), in = load(argv[2]);
    const uint32_t heads = std::atoi(argv[5]), table = std::atoi(argv[6]);
    const uint32_t in_pct = std::atoi(argv[7]), out_pct = std::atoi(argv[8]), grant_pct = std::atoi(argv[9]);
    const uint32_t L = {lanes}, per = in.size()/L/8, beats = mem.size()/8;
    V{top} d;
    CData *sv[L] = {{ {sink_valid} }}; CData *sr[L] = {{ {sink_ready} }};
    EData *sd[L] = {{ {sink_data} }};
    CData *ov[L] = {{ {src_valid} }}; CData *orr[L] = {{ {src_ready} }};
    EData *od[L] = {{ {src_data} }};
    std::vector<uint32_t> out(in.size(), 0xDEADBEEFu);
    std::vector<uint32_t> ip(L, 0), op(L, 0), took(L, 0);
    uint32_t state = 12345; auto rnd = [&]() {{ state = state*1664525u + 1013904223u; return state >> 8; }};
    uint32_t pending[8] = {{0}};
    uint64_t cycle = 0;
    auto tick = [&]() {{
        for (uint32_t l = 0; l < L; l++) {{
            if (!*sv[l] && ip[l] < per && (rnd() % 100) < in_pct) *sv[l] = 1;
            if (*sv[l]) for (int w = 0; w < 8; w++) sd[l][w] = in[(size_t)l*per*8 + (size_t)ip[l]*8 + w];
            *orr[l] = (rnd() % 100) < out_pct;
        }}
        d.sp_wr_gnt = (rnd() % 100) < grant_pct;
        d.sp_rd_ok = (rnd() % 100) < grant_pct;
        d.sys_clk = 0; d.eval();
        for (uint32_t l = 0; l < L; l++) {{
            took[l] = *sv[l] && *sr[l];
            if (took[l]) ip[l]++;
            if (*ov[l] && *orr[l]) {{
                require(op[l] < per, "too many state beats");
                for (int w = 0; w < 8; w++) out[(size_t)l*per*8 + (size_t)op[l]*8 + w] = od[l][w];
                op[l]++;
            }}
        }}
        if (d.sp_wr_req && d.sp_wr_gnt) {{
            require(d.sp_wr_adr < beats, "write out of range");
            for (int w = 0; w < 8; w++) if (d.sp_wr_we >> w & 1) mem[8*d.sp_wr_adr + w] = d.sp_wr_dat[w];
        }}
        bool rd = d.sp_rd_req && d.sp_rd_ok;
        if (rd) {{ require(d.sp_rd_adr < beats, "read out of range"); for (int w = 0; w < 8; w++) pending[w] = mem[8*d.sp_rd_adr + w]; }}
        d.sys_clk = 1; d.eval();
        for (uint32_t l = 0; l < L; l++) if (took[l]) *sv[l] = 0;
        for (int w = 0; w < 8; w++) d.sp_rd_dat[w] = rd ? pending[w] : 0xA5A5A5A5u;
        cycle++;
    }};
    d.sys_rst = 1; tick(); tick(); d.sys_rst = 0;
    d.heads = heads; d.table_adr = table; d.zero = argc == 11 && std::atoi(argv[10]);
    d.start = 1; tick(); d.start = 0; d.zero = 0;
    const uint64_t t0 = cycle;
    bool done = false;
    for (uint64_t n = 0; n < 50000000 && !done; n++) {{ tick(); done = d.done; }}
    if (!done) {{ std::fprintf(stderr, "timeout: progress {progress} in %u/%u out %u/%u ready %u valid %u\n", {progress_args}, ip[0], ip[L-1], op[0], op[L-1], *sr[0], *sv[0]); std::exit(1); }}
    tick(); require(!d.busy, "busy after done");
    for (uint32_t l = 0; l < L; l++) require(ip[l] == per && op[l] == per, "stream lengths");
    std::printf("cycles %llu\n", (unsigned long long)(cycle - t0));
    std::ofstream o1(argv[3], std::ios::binary); o1.write(reinterpret_cast<const char *>(mem.data()), 4*mem.size());
    std::ofstream o2(argv[4], std::ios::binary); o2.write(reinterpret_cast<const char *>(out.data()), 4*out.size());
    return 0;
}}
'''


def build(lanes, rows, cols, sublanes=1, add3=False):
    """The compiled unit (cached by key: a hit neither constructs nor converts it). add3: on
    the three-stage adder (ExactFP32Add3)."""
    top = f"dns_{lanes}_{rows}_{cols}" + (f"_s{sublanes}" if sublanes > 1 else "") + ("_a3" if add3 else "")
    return Simulator(lambda: _construct(lanes, rows, cols, sublanes, add3), name=top, key=file_key(__file__, top),
                     driver=lambda built: _driver(top, lanes, built["dut"])).binary


def _construct(lanes, rows, cols, sublanes=1, add3=False):
    extra = dict(add_factory=ExactFP32Add3) if add3 else {}
    dut = DeltaNetStream(lanes=lanes, rows=rows, cols=cols, sublanes=sublanes, **extra)
    sig = {n: getattr(dut, n) for n in ("start", "heads", "table", "zero", "busy", "done", "sp_rd_req",
           "sp_rd_adr", "sp_rd_dat", "sp_wr_req", "sp_wr_adr", "sp_wr_we", "sp_wr_dat", "sp_wr_gnt")}
    for l in range(lanes):
        for kind, ep in (("sink", dut.sinks[l]), ("source", dut.sources[l])):
            for f in ("valid", "ready", "data"):
                sig[f"{kind}{l}_{f}"] = getattr(ep, f)
    for i, s in enumerate(dut.progress):
        sig[f"progress{i}"] = s
    for n, s in sig.items():
        s.name_override = n if n != "table" else "table_adr"
    dut.sp_rd_ok.name_override = "sp_rd_ok"
    sig["sp_rd_ok"] = dut.sp_rd_ok
    return dict(dut=dut, ios=sig)


def _driver(top, lanes, dut):
    j = lambda fmt: ", ".join(fmt.format(l) for l in range(lanes))
    return _CPP.format(top=top, lanes=lanes,
        sink_valid=j("&d.sink{}_valid"), sink_ready=j("&d.sink{}_ready"), sink_data=j("&d.sink{}_data[0]"),
        src_valid=j("&d.source{}_valid"), src_ready=j("&d.source{}_ready"), src_data=j("&d.source{}_data[0]"),
        progress=" ".join(["%u"]*len(dut.progress)),
        progress_args=", ".join(f"(unsigned)d.progress{i}" for i in range(len(dut.progress))))


def scenario(rng, heads, rows, cols, nk, zero=False):
    """A layer's worth of heads: GQA q/k shared by head pairs, a few special values."""
    SP = 256*1024
    mem = rng.integers(0, 1 << 32, SP//4, dtype=np.uint64).astype(np.uint32)
    put = lambda a, v: mem.__setitem__(slice(a//4, a//4 + len(v)), np.asarray(v, f32).view(np.uint32))
    qk_base, v_base, out_base, table = 0x00000, 0x10000, 0x20000, 0x30000
    states = rng.normal(0, 0.5, (heads, rows, cols)).astype(f32)
    states[0, 3, :] = 0                                    # a zero row
    if heads > 1: states[1, 5, :7] = [1e-40, -1e-41, 0, -0.0, 3e-39, 1e30, -1e30]
    q = rng.normal(0, 1, (nk, cols)).astype(f32); q /= np.linalg.norm(q, axis=1, keepdims=True)
    k = rng.normal(0, 1, (nk, cols)).astype(f32); k /= np.linalg.norm(k, axis=1, keepdims=True)
    v = rng.normal(0, 1, (heads, rows)).astype(f32)
    decay = rng.uniform(0.3, 1.0, heads).astype(f32)
    beta = rng.uniform(0.0, 1.0, heads).astype(f32)
    scale = f32(1/np.sqrt(cols))
    for kh in range(nk):
        put(qk_base + 8*cols*kh, q[kh]); put(qk_base + 8*cols*kh + 4*cols, k[kh])
    recs = []
    for h in range(heads):
        kh = h % nk
        put(v_base + 4*rows*h, v[h])
        rec = np.array([qk_base + 8*cols*kh, qk_base + 8*cols*kh + 4*cols, v_base + 4*rows*h,
                        out_base + 4*rows*h, 0, 0, 0, 0], np.uint32)
        rec[4:7] = np.array([decay[h], beta[h], scale], f32).view(np.uint32)
        recs.append(rec)
    mem[table//4:table//4 + 8*heads] = np.concatenate(recs)
    want_mem, want_states = mem.copy(), np.empty_like(states)
    for h in range(heads):
        m, o = reference(np.zeros_like(states[h]) if zero else states[h], q[h % nk], k[h % nk], v[h], decay[h], beta[h], scale)
        want_states[h] = m
        want_mem[(out_base + 4*rows*h)//4:(out_base + 4*rows*(h + 1))//4] = o.view(np.uint32)
    return mem, states, table, want_mem, want_states


def run(binary, tmp_path, mem, states, lanes, heads, table, pcts, zero=False):
    sp, ln, spo, lno = (tmp_path / n for n in ("sp.bin", "lanes.bin", "sp_out.bin", "lanes_out.bin"))
    mem.astype("<u4").tofile(sp)
    state_to_lanes(states, lanes).astype("<u4").tofile(ln)
    r = subprocess.run([str(binary), str(sp), str(ln), str(spo), str(lno), str(heads), str(table//32),
                        *[str(p) for p in pcts], *(["1"] if zero else [])], capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stdout + r.stderr[-4000:]
    cycles = int(r.stdout.split("cycles ")[1].split()[0])
    return np.fromfile(spo, dtype="<u4"), np.fromfile(lno, dtype="<u4"), cycles


def check(got_mem, got_lanes, want_mem, want_states, lanes, rows, cols):
    got_states = lanes_to_state(got_lanes, lanes, rows, cols).view(np.uint32)
    want = want_states.view(np.uint32)
    bad = np.argwhere(got_states != want)
    assert not len(bad), [(tuple(i), hex(int(got_states[tuple(i)])), hex(int(want[tuple(i)]))) for i in bad[:8]]
    bad = np.nonzero(got_mem != want_mem)[0]
    assert not len(bad), [(hex(4*i), hex(int(got_mem[i])), hex(int(want_mem[i]))) for i in bad[:8]]


@pytest.mark.parametrize("pcts", [(100, 100, 100), (40, 60, 50)])
def test_small_geometry(tmp_path_factory, pcts):
    tmp = tmp_path_factory.mktemp("dns_small")
    lanes, rows, cols, heads = 2, 16, 16, 9
    binary = build(lanes, rows, cols)
    mem, states, table, want_mem, want_states = scenario(np.random.default_rng(3), heads, rows, cols, 3)
    got_mem, got_lanes, cycles = run(binary, tmp, mem, states, lanes, heads, table, pcts)
    check(got_mem, got_lanes, want_mem, want_states, lanes, rows, cols)


@pytest.mark.parametrize("pcts", [(100, 100, 100), (40, 60, 50)])
def test_small_geometry_two_sublanes(tmp_path_factory, pcts):
    """Two sub-lanes per channel: the same streams and layout, each accumulator set on half
    the rows (rows 32 so that 32/(2*2) = 8 rows per sub-lane cover the adder latency)."""
    tmp = tmp_path_factory.mktemp("dns_small_s2")
    lanes, rows, cols, heads = 2, 32, 16, 9
    binary = build(lanes, rows, cols, sublanes=2)
    mem, states, table, want_mem, want_states = scenario(np.random.default_rng(4), heads, rows, cols, 3)
    got_mem, got_lanes, cycles = run(binary, tmp, mem, states, lanes, heads, table, pcts)
    check(got_mem, got_lanes, want_mem, want_states, lanes, rows, cols)


@pytest.fixture(scope="module")
def binary_ypcb_s2():
    return build(4, 128, 128, sublanes=2)


def test_ypcb_geometry_two_sublanes_stream_a_head_per_2048_clocks(tmp_path, binary_ypcb_s2):
    """The YPCB's 4 channels with 2 sub-lanes each: a 128x128 head per cols*R = 128*16 clocks."""
    lanes, rows, cols = 4, 128, 128
    cycles = {}
    for heads in (6, 12):
        mem, states, table, want_mem, want_states = scenario(np.random.default_rng(heads), heads, rows, cols, 2)
        got_mem, got_lanes, cycles[heads] = run(binary_ypcb_s2, tmp_path, mem, states, lanes, heads, table,
                                                (100, 100, 100))
        check(got_mem, got_lanes, want_mem, want_states, lanes, rows, cols)
    per_head = (cycles[12] - cycles[6])/6
    print("YPCB geometry, 2 sub-lanes:", cycles, "cycles;", per_head, "per head in steady state")
    assert per_head < 2048*1.02, cycles
    assert cycles[6] < 7*2048 + 800, cycles


def test_ypcb_geometry_two_sublanes_under_backpressure(tmp_path, binary_ypcb_s2):
    lanes, rows, cols, heads = 4, 128, 128, 5
    mem, states, table, want_mem, want_states = scenario(np.random.default_rng(9), heads, rows, cols, 5)
    got_mem, got_lanes, cycles = run(binary_ypcb_s2, tmp_path, mem, states, lanes, heads, table, (30, 50, 40))
    check(got_mem, got_lanes, want_mem, want_states, lanes, rows, cols)


@pytest.fixture(scope="module")
def binary_ypcb_s4():
    return build(4, 128, 128, sublanes=4)


def test_ypcb_geometry_four_sublanes_stream_a_head_per_1024_clocks(tmp_path, binary_ypcb_s4):
    """4 channels x 4 sub-lanes (R = 8 rows per virtual lane, above the adder's feedback latency):
    a 128x128 head per cols*R = 128*8 clocks, the 27B geometry's rate on the YPCB."""
    lanes, rows, cols = 4, 128, 128
    cycles = {}
    for heads in (6, 12):
        mem, states, table, want_mem, want_states = scenario(np.random.default_rng(heads), heads, rows, cols, 2)
        got_mem, got_lanes, cycles[heads] = run(binary_ypcb_s4, tmp_path, mem, states, lanes, heads, table,
                                                (100, 100, 100))
        check(got_mem, got_lanes, want_mem, want_states, lanes, rows, cols)
    per_head = (cycles[12] - cycles[6])/6
    print("YPCB geometry, 4 sub-lanes:", cycles, "cycles;", per_head, "per head in steady state")
    assert per_head < 1024*1.02, cycles
    assert cycles[6] < 7*1024 + 800, cycles


def test_ypcb_geometry_four_sublanes_under_backpressure(tmp_path, binary_ypcb_s4):
    lanes, rows, cols, heads = 4, 128, 128, 5
    mem, states, table, want_mem, want_states = scenario(np.random.default_rng(11), heads, rows, cols, 5)
    got_mem, got_lanes, cycles = run(binary_ypcb_s4, tmp_path, mem, states, lanes, heads, table, (30, 50, 40))
    check(got_mem, got_lanes, want_mem, want_states, lanes, rows, cols)


@pytest.mark.parametrize("lanes,sublanes", [(1, 4), (2, 4), (2, 2)])
def test_small_board_geometries_stream_a_head(tmp_path, lanes, sublanes):
    """The lite profile's lanes (= channels) at 1 and 2: 128x128 heads over 1 or 2 lanes at 4 (or
    2) sub-lanes - the state traffic per lane doubles/quadruples against the YPCB's 4 lanes, the
    head cost is cols x rows / (lanes x sublanes) clocks: 4,096 at 1x4 and 2x2, 2,048 at 2x4.
    Exact against the model, with and without back-pressure."""
    rows, cols = 128, 128
    binary = build(lanes, rows, cols, sublanes=sublanes)
    cycles = {}
    for heads in (3, 6):
        mem, states, table, want_mem, want_states = scenario(np.random.default_rng(heads + 10*lanes), heads, rows, cols, 2)
        got_mem, got_lanes, cycles[heads] = run(binary, tmp_path, mem, states, lanes, heads, table, (100, 100, 100))
        check(got_mem, got_lanes, want_mem, want_states, lanes, rows, cols)
    per_head = (cycles[6] - cycles[3])/3
    expect = rows*cols//(lanes*sublanes)
    print(f"{lanes} lanes x {sublanes} sub-lanes:", cycles, "cycles;", per_head, "per head in steady state")
    assert per_head < expect*1.02 + 64, (cycles, expect)
    mem, states, table, want_mem, want_states = scenario(np.random.default_rng(7*lanes + sublanes), 4, rows, cols, 5)
    got_mem, got_lanes, _ = run(binary, tmp_path, mem, states, lanes, 4, table, (30, 50, 40))
    check(got_mem, got_lanes, want_mem, want_states, lanes, rows, cols)


@pytest.fixture(scope="module")
def binary27():
    return build(16, 128, 128)


def test_27b_geometry_streams_a_head_per_1024_clocks(tmp_path, binary27):
    lanes, rows, cols = 16, 128, 128
    cycles = {}
    for heads in (6, 12):
        mem, states, table, want_mem, want_states = scenario(np.random.default_rng(heads), heads, rows, cols, 2)
        got_mem, got_lanes, cycles[heads] = run(binary27, tmp_path, mem, states, lanes, heads, table,
                                                (100, 100, 100))
        check(got_mem, got_lanes, want_mem, want_states, lanes, rows, cols)
    # P1 and P2 overlap: one head per cols*R clocks once the pipe is full, plus one head of
    # fill (the last P2) and the load/delta/scale latencies.
    per_head = (cycles[12] - cycles[6])/6
    print("27B geometry:", cycles, "cycles;", per_head, "per head in steady state")
    assert per_head < 1024*1.02, cycles
    assert cycles[6] < 7*1024 + 800, cycles


def test_27b_geometry_under_backpressure(tmp_path, binary27):
    lanes, rows, cols, heads = 16, 128, 128, 5
    mem, states, table, want_mem, want_states = scenario(np.random.default_rng(8), heads, rows, cols, 5)
    got_mem, got_lanes, cycles = run(binary27, tmp_path, mem, states, lanes, heads, table, (30, 50, 40))
    check(got_mem, got_lanes, want_mem, want_states, lanes, rows, cols)


@pytest.fixture(scope="module")
def binary27_s2():
    return build(16, 128, 128, sublanes=2, add3=True)


def test_27b_geometry_two_sublanes_on_the_three_stage_adder(tmp_path, binary27_s2):
    """The FK33's 16 channels with 2 sub-lanes on ExactFP32Add3 (R = 4 rows per sub-lane, the
    adder's feedback latency 3 + 1): a 128x128 head per cols*R = 512 clocks, exact."""
    lanes, rows, cols = 16, 128, 128
    cycles = {}
    for heads in (6, 12):
        mem, states, table, want_mem, want_states = scenario(np.random.default_rng(heads + 100), heads, rows, cols, 2)
        got_mem, got_lanes, cycles[heads] = run(binary27_s2, tmp_path, mem, states, lanes, heads, table,
                                                (100, 100, 100))
        check(got_mem, got_lanes, want_mem, want_states, lanes, rows, cols)
    per_head = (cycles[12] - cycles[6])/6
    print("27B geometry, 2 sub-lanes, 3-stage adder:", cycles, "cycles;", per_head, "per head in steady state")
    assert per_head < 512*1.02, cycles
    mem, states, table, want_mem, want_states = scenario(np.random.default_rng(13), 5, rows, cols, 5)
    got_mem, got_lanes, _ = run(binary27_s2, tmp_path, mem, states, lanes, 5, table, (30, 50, 40))
    check(got_mem, got_lanes, want_mem, want_states, lanes, rows, cols)


@pytest.mark.parametrize("pcts,sublanes", [((100, 100, 100), 1), ((40, 60, 50), 1), ((40, 60, 50), 2), ((40, 60, 50), 4)])
def test_zero_flag_ignores_the_incoming_state(tmp_path_factory, pcts, sublanes):
    """`zero`: the first token's state is +0.0 whatever the DDR holds (NaN, Inf included);
    the streams are still consumed; with the flag low the same netlist reads the state."""
    tmp = tmp_path_factory.mktemp("dns_zero")
    lanes, rows, cols, heads = 2, 16*sublanes, 16, 9
    binary = build(lanes, rows, cols, sublanes)
    rng = np.random.default_rng(5)
    mem, states, table, want_mem, want_states = scenario(rng, heads, rows, cols, 3, zero=True)
    garbage = rng.integers(0, 1 << 32, states.size, dtype=np.uint64).astype(np.uint32).reshape(states.shape)
    garbage[0, 0, :4] = [0x7FC00000, 0x7F800000, 0xFF800000, 0x80000000]    # NaN, +-Inf, -0
    got_mem, got_lanes, _ = run(binary, tmp, mem, garbage.view(f32), lanes, heads, table, pcts, zero=True)
    check(got_mem, got_lanes, want_mem, want_states, lanes, rows, cols)
    # Same netlist, flag low: the incoming stream is the state.
    mem, states, table, want_mem, want_states = scenario(np.random.default_rng(3), heads, rows, cols, 3)
    got_mem, got_lanes, _ = run(binary, tmp, mem, states, lanes, heads, table, pcts)
    check(got_mem, got_lanes, want_mem, want_states, lanes, rows, cols)


# Engine Op 5 on the Shared Cluster ----------------------------------------------------------------
# Engine op 5 through the shared cluster: channel readers -> stream lanes -> loader writers.
#
# The plumbing test. A small geometry on integer operators (the unit's arithmetic is
# qualified bit for bit on the exact operators above) through the real
# integration: CSR submit, per-channel reader offsets, the unit's scratchpad reads and
# writes on the engine's ports, the loader's multi-channel store and the op's completion.

MASK = 0xFFFFFFFF


def int_reference(m, q, k, v, decay, beta, scale):
    m = [list(r) for r in m]
    out = []
    for j, row in enumerate(m):
        d = 0
        for i in range(len(row)):
            row[i] = (row[i]*decay) & MASK
            d = (d + row[i]*k[i]) & MASK
        delta = ((v[j] - d)*beta) & MASK
        o = 0
        for i in range(len(row)):
            row[i] = (row[i] + delta*k[i]) & MASK
            o = (o + row[i]*q[i]) & MASK
        out.append((o*scale) & MASK)
    return m, out


# Compiled cluster; the plain placement also on Migen's simulator (~2 min).
# woff: the write-back offset in beats (dstride, signed): the other state set.
@pytest.mark.parametrize('placement,backend,woff,sublanes', [
    pytest.param(dict(), "verilator", 0, 1, id="placement0-verilator"),
    pytest.param(dict(chan_stride=0x10000, chan_mod=2, chan_skew=0x1000), "verilator", 0, 1, id="placement1-verilator"),
    pytest.param(dict(), "verilator", 0x200, 1, id="placement0-woff-verilator"),
    pytest.param(dict(chan_stride=0x10000, chan_mod=2, chan_skew=0x1000), "verilator", -0x100, 1,
                 id="placement1-woff-neg-verilator"),
    pytest.param(dict(chan_stride=0x10000, chan_mod=2, chan_skew=0x1000), "verilator", 0x200, 2,
                 id="placement1-woff-sublanes2-verilator"),
    pytest.param(dict(), "migen", 0, 1, marks=pytest.mark.slow, id="placement0-migen")])
def test_dnstream_op_through_the_cluster(placement, backend, woff, sublanes):
    L, rows, cols, heads = 2, 16*sublanes, 16, 5    # 2 sub-lanes: 32 rows, 8 per sub-lane (IntAdd5)
    R, G = rows//L, cols//8
    config = TriXiumConfig(with_vecunit=True, scratchpad_size=16*1024, with_dnstream=True,
        dnstream_options=(("rows", rows), ("cols", cols), ("sublanes", sublanes), ("add_factory", IntAdd5),
                          ("mul_factory", IntMul5), ("negate", lambda x: -x)),
        **placement)
    dut = SoC(config, n=L, backend=backend)
    rng = np.random.default_rng(1)
    rnd = lambda *shape: rng.integers(0, 1 << 12, shape).tolist()
    states = [[rnd(cols) for _ in range(rows)] for _ in range(heads)]
    q, k = rnd(heads, cols), rnd(heads, cols)
    v = rnd(heads, rows)
    dec, bet, scl = rnd(heads), rnd(heads), rnd(heads)
    Q, V, O, T = 0x0000, 0x1000, 0x1800, 0x2000     # q|k per head, v, out, records
    wbase, wlen = 0x4000, heads*G*R
    offset = [0, 0x10000 + 0x1000] if placement else [0, 0]
    beat = lambda words: sum(w << (32*i) for i, w in enumerate(words))
    sp = {}
    for h in range(heads):
        for g in range(G):
            sp[Q//32 + 2*G*h + g] = beat(q[h][8*g:8*g + 8])
            sp[Q//32 + 2*G*h + G + g] = beat(k[h][8*g:8*g + 8])
        for b in range(rows//8):
            sp[V//32 + (rows//8)*h + b] = beat(v[h][8*b:8*b + 8])
        sp[T//32 + h] = beat([Q + 64*G*h, Q + 64*G*h + 32*G, V + 4*rows*h, O + 4*rows*h,
                              dec[h], bet[h], scl[h], 0])
    want = [int_reference(states[h], q[h], k[h], v[h], dec[h], bet[h], scl[h]) for h in range(heads)]

    def lane_beats(st, l):     # This lane's stream: beat g*R + r = row r*L + l, cols 8g..
        per = [[beat(st[h][r*L + l][8*g:8*g + 8]) for g in range(G) for r in range(R)] for h in range(heads)]
        return [b for h in per for b in h]

    def gen():
        for a, value in sp.items():
            yield dut.scratchpad.mem[a].eq(value)
        for l in range(L):
            for i, value in enumerate(lane_beats(states, l)):
                yield dut.models[l].mem[(offset[l] + wbase)//32 + i].eq(value)
        for name, value in dict(kind=5, rows=heads, wbase=wbase, wlen=wlen, xsrc=T,
                                dstride=woff & 0xFFFFFF).items():
            yield from write(getattr(dut.engine_csr, name), value)
        yield from write(dut.engine_csr.submit, 1)
        aw_max = 0
        for cycle in range(20000):
            if (yield dut.engine_csr.done_count.status):
                break
            for l in range(L):   # the write addresses on the 33-bit port (the model's memory wraps)
                if (yield dut.models[l].axi.aw.valid):
                    aw_max = max(aw_max, (yield dut.models[l].axi.aw.addr))
            yield
        else:
            raise AssertionError("op 5 did not complete")
        print("op 5:", cycle, "cycles for", heads, "heads")
        # A negative offset is signed over the whole address: no carry into bit 32 (4 GB away
        # on a memory wider than 32 bits, the FK33's HBM).
        assert 0 < aw_max < offset[-1] + wbase + 32*(max(woff, 0) + wlen), hex(aw_max)
        yield
        for l in range(L):
            got, src = [], []
            for i in range(wlen):
                got.append((yield dut.models[l].mem[(offset[l] + wbase)//32 + woff + i]))
                src.append((yield dut.models[l].mem[(offset[l] + wbase)//32 + i]))
            assert got == lane_beats([w[0] for w in want], l), l
            if woff:
                assert src == lane_beats(states, l), l      # the read set is untouched
        for h in range(heads):
            got = []
            for b in range(rows//8):
                value = yield dut.scratchpad.mem[O//32 + (rows//8)*h + b]
                got += [(value >> (32*i)) & MASK for i in range(8)]
            assert got == want[h][1], h
        assert not (yield dut.engine.busy)

    run_cluster(dut, [gen()])
    assert 'TRIXIUM_HAS_DNSTREAM' in dut.constants
