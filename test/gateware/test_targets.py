#
# This file is part of TriXium.
#
# Copyright (c) 2026 Enjoy-Digital <enjoy-digital.fr>
# SPDX-License-Identifier: BSD-2-Clause

"""The targets (trixium_xcu1525.py, trixium_fk33.py, trixium_sim.py): the XCU1525's CRG, and the
one shared core construction every target uses."""

import ast

import pytest

from migen import *

from common import ROOT

# XCU1525 CRG --------------------------------------------------------------------------------------
# The XCU1525's IDELAYCTRL reset sequence releases the sys domain.
#
# A reset counter in `sys` would deadlock (the whole SoC held in reset, PCIe up, every CSR
# 0xffffffff): LiteX holds `sys` in reset until the IDELAYCTRL is ready, which needs the counter
# to release RST. This models the IDELAYCTRL (RDY a few cycles after
# RST drops) and checks that RST drops on its own and sys.rst follows.

def test_idelayctrl_reset_releases_sys():
    from trixium_xcu1525 import _IDELAYCTRL

    class _DUT(Module):
        def __init__(self):
            self.cd_sys = ClockDomain("sys")
            self.cd_ref = ClockDomain("idelay")
            self.submodules.ic = _IDELAYCTRL(None, self.cd_ref, self.cd_sys, reset_cycles=8, ready_cycles=4)
            # The IDELAYCTRL model: RDY rises 5 cycles after RST is released.
            since = Signal(4)
            self.sync.idelayrst += If(self.ic.ic_reset, since.eq(0)).Elif(since != 15, since.eq(since + 1))
            self.comb += self.ic.ic_ready.eq(since >= 5)

    dut = _DUT()
    seen = {"rst_dropped": None, "sys_in_reset": None, "sys_released": None, "rst_back": None}

    def gen():
        # sys.rst starts low (its register's init), goes high once the ic domain runs, and
        # must come back low after RDY - with RST staying low throughout (the deadlock: RST
        # re-asserting when sys resets the counter that drives it).
        for t in range(80):
            rst = (yield dut.ic.ic_reset)
            srst = (yield dut.cd_sys.rst)
            if seen["rst_dropped"] is None and not rst:
                seen["rst_dropped"] = t
            if seen["rst_dropped"] is not None and rst and seen["rst_back"] is None:
                seen["rst_back"] = t
            if seen["sys_in_reset"] is None and srst:
                seen["sys_in_reset"] = t
            if seen["sys_in_reset"] is not None and seen["sys_released"] is None and not srst:
                seen["sys_released"] = t
            yield
        assert seen["rst_dropped"] is not None, "IDELAYCTRL RST never released"
        assert seen["rst_back"] is None, f"RST re-asserted at {seen['rst_back']} (the reset deadlock)"
        assert seen["sys_in_reset"] is not None and seen["sys_released"] is not None, seen
        assert seen["sys_released"] > seen["rst_dropped"], seen

    run_simulation(dut, [gen()], clocks={"sys": 10, "idelay": 4, "idelayrst": 10, "ic": 10})


def test_idelayctrl_reset_waits_for_mmcm_lock():
    """RST stays asserted while the MMCM is unlocked, drops reset_cycles after lock, and
    comes back (counter reloaded) if lock is lost - UG571's "reset after REFCLK is stable"."""
    from trixium_xcu1525 import _IDELAYCTRL

    class _DUT(Module):
        def __init__(self):
            self.cd_sys = ClockDomain("sys")
            self.cd_ref = ClockDomain("idelay")
            self.locked = Signal()
            self.submodules.ic = _IDELAYCTRL(None, self.cd_ref, self.cd_sys, reset_cycles=8,
                                             ready_cycles=4, locked=self.locked)
            since = Signal(4)
            self.sync.idelayrst += If(self.ic.ic_reset, since.eq(0)).Elif(since != 15, since.eq(since + 1))
            self.comb += self.ic.ic_ready.eq(since >= 5)

    dut = _DUT()
    trace = []

    def gen():
        # 30 cycles unlocked: RST must not drop. Then lock: RST drops ~8 (+2 sync) cycles
        # later and sys.rst follows. Then a lock loss re-asserts RST at once.
        for t in range(30):
            assert (yield dut.ic.ic_reset) == 1, f"RST released at {t} before MMCM lock"
            yield
        yield dut.locked.eq(1)
        for t in range(30):
            trace.append(((yield dut.ic.ic_reset), (yield dut.cd_sys.rst)))
            yield
        drops = [i for i, (r, _) in enumerate(trace) if r == 0]
        assert drops, "RST never released after lock"
        assert 8 <= drops[0] <= 12, f"RST released {drops[0]} cycles after lock (want ~8+sync)"
        assert any(s == 0 for r, s in trace[drops[0]:]), "sys.rst never released"
        yield dut.locked.eq(0)
        for t in range(6):
            yield
        assert (yield dut.ic.ic_reset) == 1, "RST not re-asserted on lock loss"

    run_simulation(dut, [gen()], clocks={"sys": 10, "idelay": 4, "idelayrst": 10, "ic": 10})


def test_serializer_clock_group_uses_related_buffer_outputs():
    from litex_boards.platforms.sqrl_xcu1525 import Platform
    from trixium_xcu1525 import _CRG
    platform = Platform()
    crg = _CRG(platform, 125e6, ddr_clk_freq=187.5e6)
    groups = [(command, signals) for command, signals in platform.constraint_manager.platform_commands
              if 'CLOCK_DELAY_GROUP' in command]
    assert len(groups) == 1
    command, signals = groups[0]
    assert signals['slow'] is crg.cd_ddr.clk
    assert signals['fast'] is crg.cd_ddr4x.clk
    assert command.format(slow='ddr_clk', fast='ddr4x_clk') == (
        'set_property CLOCK_DELAY_GROUP trixium_ddr4 [get_nets {ddr_clk ddr4x_clk}]')
    assert 'false_path' not in command and 'uncertainty' not in command


def test_serializer_buffers_share_mmcm_output_and_preserve_fabric_clock():
    """Structural test, not a primitive simulation or a routed timing result."""
    from litex_boards.platforms.sqrl_xcu1525 import Platform
    from trixium_xcu1525 import _CRG

    crg = _CRG(Platform(), 125e6, ddr_clk_freq=187.5e6)
    buffers = [special for special in crg._fragment.specials if isinstance(special, Instance)]
    assert len(buffers) == 2
    by_output = {}
    for buffer in buffers:
        pins = {item.name: item.expr for item in buffer.items
                if isinstance(item, (Instance.Input, Instance.Output))}
        params = {item.name: item.value for item in buffer.items
                  if isinstance(item, Instance.Parameter)}
        assert pins["I"] is crg.cd_pll4x.clk
        assert pins["CE"].value == 1
        by_output[id(pins["O"])] = buffer.of, pins, params

    slow_type, slow_pins, slow_params = by_output[id(crg.cd_ddr.clk)]
    assert slow_type == "BUFGCE_DIV"
    assert slow_params["BUFGCE_DIVIDE"].value == 4
    fast_type, fast_pins, fast_params = by_output[id(crg.cd_ddr4x.clk)]
    assert fast_type == "BUFGCE"
    assert not fast_params

# Shared Core Construction -------------------------------------------------------------------------

def test_targets_use_one_cluster_implementation():
    """The former source-copy guard is replaced by a shared construction boundary.

    Functional seam/reset/store tests live in test/system/test_integration.py; these checks
    prevent a target from silently reinstating its own divergent third copy.
    Internal Migen names are allowed to change, but require fresh physical gates.
    """
    root = ROOT
    for fname in ("trixium_fk33.py", "trixium_xcu1525.py", "trixium_ypcb.py", "trixium_sim.py"):
        tree = ast.parse((root / fname).read_text())
        calls = [node.func.id for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
        assert calls.count("TriXiumCore") == 1, fname
        for constructor in ("MatVecEngine", "VectorUnit", "Sequencer",
                            "EngineCSR", "Loader", "EngineResetDomain"):
            assert constructor not in calls, (fname, constructor)

    portable = (root / "gateware/core/core.py").read_text()
    assert "vecunit.seq_seed7.eq(seq.vec_seed7)" in portable
    assert "platform.add_ip" not in portable
    assert "add_platform_command" not in portable

# YPCB ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("engine_channels", [4, 8])
def test_ypcb_windows_and_banks(engine_channels):
    """The YPCB's channel windows: each 2 GB controller above the weight base split evenly
    between its channels/2 windows, inside it, above main_ram and the header staging area, and
    a controller's windows in distinct DDR3 banks at every offset under LiteDRAM's ROW_BANK_COL
    mapping (8 KB rows on a 64-bit channel: bank = byte address bits 13..15), so its crossbar
    ports never meet in a bank."""
    import inspect
    from trixium_ypcb import TriXiumYPCBSoC, YPCBDDR3
    from model.layout import HBM_WEIGHT_BASE, ddr_chan_stride

    d        = {k: v.default for k, v in inspect.signature(TriXiumYPCBSoC.__init__).parameters.items()}
    chan_mod = engine_channels//2
    module   = YPCBDDR3(400e6/3, "1:4")
    g        = module.geom_settings
    ctrl     = (1 << (g.bankbits + g.rowbits + g.colbits))*8
    assert ctrl == 2 << 30
    row_bytes = (1 << g.colbits)*8
    assert row_bytes == 8192

    def bank(addr):
        return (addr // row_bytes) % (1 << g.bankbits)

    assert d["chan_stride"] is None and d["chan_skew"] is None # The target derives both.
    stride = ddr_chan_stride(ctrl, chan_mod)
    skew   = 0x10000//chan_mod
    window = stride - (chan_mod - 1)*skew # TRIXIUM_CHAN_WINDOW, the converter's window.
    windows = [(HBM_WEIGHT_BASE + j*(stride + skew),) for j in range(chan_mod)]
    windows = [(base, base + window) for (base,) in windows]
    assert windows[0][0] >= d["main_ram_size"] + 0x100000  # Staging MB above main_ram.
    assert windows[-1][1] <= ctrl
    assert all(a[1] <= b[0] for a, b in zip(windows, windows[1:]))
    for off in range(0, 1 << 20, 4096):
        banks = [bank(w[0] + off) for w in windows]
        assert len(set(banks)) == chan_mod
        assert (banks[1] - banks[0]) % 8 == 8//chan_mod


def test_ypcb_crg_clocks():
    """One MMCM on the 50 MHz oscillator: sys 150, ddr 133.33 (DDR3-1066), IDELAY 200 MHz."""
    from litex_boards.platforms.ypcb_00338_1p1 import Platform
    from trixium_ypcb import _CRG
    crg = _CRG(Platform(), 150e6, 400e6/3)
    freqs = sorted(round(v[1]/1e6, 2) for v in crg.pll.clkouts.values())
    assert freqs == [133.33, 150.0, 200.0]
    assert crg.pll.clkin_freq == 50e6

# FK33 hybrid --------------------------------------------------------------------------------------

def test_fk33_hybrid_windows_and_ports():
    """The FK33's 27B build (trixium_fk33.py --hybrid): the 8 GB HBM as one memory. The sixteen
    channel windows sit above the CPU's main_ram and the header staging area and end inside the
    8 GB; each holds the 27B at 5 trits per byte with its KV reservation, both DeltaNet state
    sets and the attention stream's rows; every channel has an HBM AXI port of its own (never
    the CPU's port 0), the one of a pseudo-channel its weights lie on; and the board's
    converter windows (software/cli.py) are the target's."""
    import trixium_fk33 as target
    from model.layout import HBM_WEIGHT_BASE, ddr_chan_stride
    from software.cli import board_windows, BOARDS

    n      = 16
    stride = ddr_chan_stride(target.HYBRID_HBM_SIZE, n)
    assert stride % 0x10000 == 0 and stride % 32 == 0
    assert HBM_WEIGHT_BASE >= target.HYBRID_MAIN_RAM_SIZE + 0x100000
    assert HBM_WEIGHT_BASE + n*stride <= target.HYBRID_HBM_SIZE

    # The 27B per channel (bytes): weights (trit5, no emb16: 6.384 GB over 16 channels), the
    # converter's KV reservation, two DeltaNet state sets, the attention stream's K and V rows
    # at 2,048 positions (hybrid.c's placement).
    n_layer, n_kv_head, head_dim, max_ctx = 64, 4, 256, 2048
    n_dn, nv, n_attn = 48, 48, 16
    weights = 399_000_000
    kv      = n_layer*n_kv_head*2*((max_ctx + n - 1)//n)*(1 + head_dim//32)*32
    state   = 2*((n_dn*nv + n - 1)//n)*128*128*4
    attn    = n_attn*2*((max_ctx + n - 1)//n)*(n_kv_head*head_dim//8)*32
    assert weights + kv + state + attn + 0x10000 <= stride - 0x1000

    ports = [target.hybrid_chan_port(c, stride) for c in range(n)]
    assert len(set(ports)) == n and 0 not in ports and max(ports) < 32
    for c, p in enumerate(ports):
        base = HBM_WEIGHT_BASE + c*stride
        assert base//target.HYBRID_PC_SIZE <= p <= (base + target.HYBRID_WEIGHT_SPAN)//target.HYBRID_PC_SIZE

    assert BOARDS["fk33-hybrid"]["channels"] == n and BOARDS["fk33-hybrid"]["trit5"]
    assert board_windows("fk33-hybrid", n) == (stride, stride, 0)


def test_fk33_hybrid_hbm_clock_window():
    """The HBM AXI clock (sys) sits in [tck/4, tck/2] of the stack clock: 212.5 MHz at 800 MHz,
    the hybrid build's 125 MHz at 400 MHz; and the 400 MHz IP file differs from the 800 MHz one
    in its clocks and the timings derived from them only (same stacks, AXI switch, address maps,
    read/write reordering)."""
    import json, re
    import trixium_fk33 as target

    assert target.HBM_CLK_FREQS["hbm_800"]/4 <= 212.5e6 <= target.HBM_CLK_FREQS["hbm_800"]/2
    assert target.HBM_CLK_FREQS["hbm_400"]/4 <= 125e6   <= target.HBM_CLK_FREQS["hbm_400"]/2
    def params(path):
        p = json.load(open(path))["ip_inst"]["parameters"]["component_parameters"]
        return {k: v[0].get("value") for k, v in p.items()}
    a, b = params(target.HBM_XCI), params(target.HBM_XCI_HYBRID)
    assert a.keys() == b.keys()
    clocked = re.compile(r"Component_Name|MMCM|_CLK|TCK|FREQ|LINE_RATE|HBM_CP|FBDIV|CP_RES|REF_CMD_PERIOD|"
                         r"USER_t[A-Z]")
    diff = sorted(k for k in a if a[k] != b[k] and not clocked.search(k))
    assert diff == [], diff
    assert b["USER_HBM_TCK_0"] == b["USER_HBM_TCK_1"] == "400" and b["USER_EN_LOW_FREQ"] == "TRUE"
    assert b["USER_SWITCH_ENABLE_00"] == b["USER_SWITCH_ENABLE_01"] == "TRUE"
