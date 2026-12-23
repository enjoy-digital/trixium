#!/usr/bin/env python3

#
# This file is part of TriXium.
#
# Copyright (c) 2026 Enjoy-Digital <enjoy-digital.fr>
# SPDX-License-Identifier: BSD-2-Clause

"""TriXium on the SQRL FK33 (XCVU33P, 8 GB HBM2, PCIe Gen3 x4).

The TriXium core streams its weights from HBM: engine channel c is pseudo-channel c + 1
(channel 0 carries the CPU's main_ram). The defaults are the configuration that runs the
Bonsai 1.7B and 8B (16 channels, HBM at 800 MHz, sys = HBM AXI clock = 212.5 MHz), built with
the CPU, Vivado directives and timing gate it shipped with. Board bring-up and operation:
doc/boards.md.

--hybrid is the Ternary-Bonsai-2 / 2.5 27B's build (not run on the card yet): the XCU1525's
scratchpad units and streams, 5-trit weight codes, the whole 8 GB as one memory (the CPU's
256 MB at the bottom, sixteen 492 MB channel windows above), and the HBM at 400 MHz so that its
AXI clock is the units' 125 MHz.

From the repository root:
  ./trixium_fk33.py --build                          # -> build/fk33/ + build/fk33.verdict
  ./trixium_fk33.py --hybrid --build                 # -> build/fk33_hybrid/ (the 27B)
  ./trixium_fk33.py --load                           # OpenOCD (JTAG, onboard FT2232)
  trixium deploy --board fk33 --model 1p7b           # the lab board: software/lab/deploy.py

What the recipe's directives and caches are worth:
- fetch-l1 128 sets x 4 ways = 32 KB instruction cache: the per-layer firmware code path
  (~24 KB) does not fit 16 KB (-15% on the token); lsu-l1 the same (-5.5%).
- AreaOptimized_medium: on this ~98%-full die the synthesis area directive closes timing;
  AltSpreadLogic_low is the placer directive that does. Judge a build by TNS and failing
  endpoints against the last shipped one, never by WNS alone (software/lab/timing.py).
- update_repo "no": never let LiteX update ext/VexiiRiscv from here (needs network, and a
  half-done update leaves a CPU that does not compile against the local SpinalHDL).
- If post-route phys_opt crashes, re-route from the placed checkpoint and skip it (worth
  ~0.15 ns of WNS, not correctness).
Vivado 2024.1 (the 2025.2 install lacks the VU33P; --vivado-settings). A route peaks at ~11-15 GB.
"""

import os
import sys
import shutil

from migen import *

from litex.gen import *

from litex_boards.platforms.sqrl_fk33 import Platform

from litex.soc.cores.clock import *
from litex.soc.cores.led import LedChaser
from litex.soc.cores.ram.xilinx_usp_hbm2 import USPHBM2, add_usphbm2_pseudochannels
from litex.soc.integration.soc import *
from litex.soc.interconnect import stream
from gateware.memory.ddr import AXICrossing
from litex.soc.interconnect.axi import AXIInterface, AXILiteInterface, AXILite2AXI, AXILiteOffset
from litex.soc.integration.builder import *

from litepcie.phy.usppciephy import USPHBMPCIEPHY
from litepcie.software import generate_litepcie_software

from model.layout import HBM_WEIGHT_BASE, HBM_CHAN_STRIDE, HDR_CPU_OFFSET, ddr_chan_stride
from gateware.core.core import TriXiumConfig, TriXiumCore
from gateware.common import add_cluster_constraints, add_zbb_constant
from gateware.common import set_main_ram_executable
from gateware.common import VIVADO_PATH, set_vivado_env, write_verdict

# Constants ----------------------------------------------------------------------------------------

# The HBM IP: stack clock 800 MHz (PLL divider 8), AXI clock window 200..400 MHz (PG276). Builds
# use a copy in their own directory: Vivado generates the IP's outputs next to the xci.
HBM_XCI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gateware", "memory", "hbm_800.xci")

# --hybrid: the same IP with the stack clock at 400 MHz (its low-frequency mode,
# USER_EN_LOW_FREQ: AXI clock window 100..200 MHz), the 800 MHz file's memory-controller
# settings (address maps, read/write reordering, refresh) otherwise. The 27B's scratchpad
# units close at 125-150 MHz, not at the 200 MHz an 800 MHz stack needs on its AXI ports; at
# 400 MHz a pseudo-channel still delivers 6.4 GB/s, above the 4 GB/s a 256-bit port takes at
# 125 MHz.
HBM_XCI_HYBRID = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gateware", "memory", "hbm_400.xci")
HBM_CLK_FREQS  = {"hbm_800": 800e6, "hbm_400": 400e6}

# --hybrid memory map: one flat 8 GB (both stacks, the AXI switch on). The CPU's main_ram is
# the first 256 MB (pseudo-channel 0, on its own port); engine channel c's window starts at
# HBM_WEIGHT_BASE + c*stride, the 8 GB above the weight base split evenly: 492 MB per channel
# (the 27B at 5 trits per byte: 381 MB of weights, then the KV reservation, the DeltaNet state
# and the attention stream's K/V rows, ~435 MB in all). The BONS staging area is the MB below
# channel 0's window.
HYBRID_HBM_SIZE      = 8 << 30
HYBRID_MAIN_RAM_SIZE = 0x1000_0000
HYBRID_PC_SIZE       = 0x1000_0000 # One pseudo-channel (one AXI port's own memory).
HYBRID_WEIGHT_SPAN   = 381 << 20   # The 27B's weights per channel: what a port should sit under.
HYBRID_BUS_PORT      = 2           # The SoC bus's port to main_ram (the CPU's memory bus has port 0).

def hybrid_chan_port(c, chan_stride, weight_base=HBM_WEIGHT_BASE):
    """The HBM AXI port of engine channel c: the pseudo-channel under the middle of its weights
    (a port reads its own pseudo-channel without crossing the AXI switch; the windows are not
    pseudo-channel aligned, so the ends of a window sit on a neighbour's)."""
    return (weight_base + c*chan_stride + HYBRID_WEIGHT_SPAN//2)//HYBRID_PC_SIZE

# The 27B's attention stream: 12 lanes, 2 kv groups (half the XCU1525's 24 / 4: the 27B's 24
# heads over 4 kv heads run as two commands per layer, one per kv-head pair), head_dim up to
# 256, 1,024 positions. With the XCU1525's sizes the build does not fit the VU33P: 699 block RAM
# tiles of 672 and 97 % of the LUTs after synthesis (2026-11-25); the Hadamard unit at 16 lanes
# and the SiLU unit at 2 ways (the YPCB's sizes) for the same reason.
HYBRID_ATTN = (12, 2, 256, 1024)

# CRG ----------------------------------------------------------------------------------------------

class _CRG(LiteXModule):
    """Clocks: sys (CPU, TriXium core, HBM AXI), the HBM reference and the HBM APB clock."""
    def __init__(self, platform, sys_clk_freq, hbm_axi_clk_freq=0, pipe_clk_freq=0):
        self.rst        = Signal()
        self.cd_sys     = ClockDomain()
        self.cd_hbm_ref = ClockDomain()
        self.cd_apb     = ClockDomain()
        if hbm_axi_clk_freq:
            self.cd_hbm_axi = ClockDomain() # The HBM AXI ports, the channel readers and pipes.
        if pipe_clk_freq:
            self.cd_pipeclk = ClockDomain("pipeclk") # The channel pipes alone (PipeIsland).

        # # #

        self.pll = pll = USPMMCM(speedgrade=-2)
        self.comb += pll.reset.eq(self.rst)
        pll.register_clkin(platform.request("clk200"), 200e6)
        pll.create_clkout(self.cd_sys,     sys_clk_freq)
        pll.create_clkout(self.cd_hbm_ref, 100e6)
        pll.create_clkout(self.cd_apb,     100e6)
        platform.add_false_path_constraints(self.cd_sys.clk, pll.clkin) # Ignore sys_clk to pll.clkin path created by SoC's rst.
        if hbm_axi_clk_freq:
            # Crossed with async FIFOs, synchronizers and quasi-static parameters only.
            pll.create_clkout(self.cd_hbm_axi, hbm_axi_clk_freq)
            platform.add_false_path_constraints(self.cd_sys.clk, self.cd_hbm_axi.clk)
        if pipe_clk_freq:
            # Crossed with async FIFOs, a pulse synchronizer and quasi-static parameters.
            pll.create_clkout(self.cd_pipeclk, pipe_clk_freq)
            platform.add_false_path_constraints(self.cd_sys.clk, self.cd_pipeclk.clk)

# TriXiumFK33SoC -----------------------------------------------------------------------------------

class TriXiumFK33SoC(SoCCore):
    def __init__(self, sys_clk_freq=212.5e6, engine_channels=16, hbm_xci=HBM_XCI, hybrid=False,
        attn_geometry = HYBRID_ATTN, hbm_axi_clk_freq=0, with_softmax=False, pipe_clk_freq=0, dn_sublanes=1, silu_ways=2, hadamard_lanes=16, hadamard_kernels=1, with_vecunit=True, reader_slots=False,
        **kwargs):
        # The HBM AXI clock (sys) must sit in [tck/4, tck/2] of the IP's stack clock (800 MHz;
        # --hybrid: 400 MHz).
        hbm_ip_name  = os.path.splitext(os.path.basename(hbm_xci))[0]
        hbm_clk_freq = HBM_CLK_FREQS[hbm_ip_name]
        # hbm_axi_clk_freq (--hybrid): the HBM AXI ports on a clock of their own, faster than
        # sys, with the channel readers and pipes in it (reader/pipe islands): the weight
        # stream at more than one beat per channel per sys clock.
        assert not hbm_axi_clk_freq or hybrid
        # pipe_clk_freq (--hybrid): the channel pipes alone on a faster clock (PipeIsland), the
        # readers and the HBM ports in sys. A 5-trit code beat feeds the pipe 128 trits from 26
        # of its 32 bytes: at one pipe beat per sys clock the stream runs at 26/32 of the
        # memory's beat rate; the pipes at 32/26 of sys take it all.
        assert not pipe_clk_freq or (hybrid and not hbm_axi_clk_freq)
        assert hbm_clk_freq/4 <= (hbm_axi_clk_freq or sys_clk_freq) <= hbm_clk_freq/2
        hbm_cd = "hbm_axi" if hbm_axi_clk_freq else "sys"
        assert 1 <= engine_channels <= 31
        if hybrid:
            assert engine_channels & (engine_channels - 1) == 0, "one flat memory: chan_mod = channels"
        platform = Platform()

        # CRG --------------------------------------------------------------------------------------
        self.crg = _CRG(platform, sys_clk_freq, hbm_axi_clk_freq, pipe_clk_freq)

        # SoCCore ----------------------------------------------------------------------------------
        if kwargs.get("uart_name", "serial") == "serial":
            kwargs["uart_name"] = "crossover" # No physical UART: console over JTAGBone/PCIe.
        kwargs["with_jtagbone"]  = True
        kwargs["jtagbone_chain"] = 2 # Chain 1 already used by HBM2 debug probes.
        if hybrid:
            # 16 KB of SRAM (LiteX's default 8 KB), as the XCU1525: the firmware's .data/.bss
            # must leave the 4 KB stack (firmware/linker.ld).
            kwargs["integrated_sram_size"] = max(kwargs.get("integrated_sram_size") or 0, 0x4000)
        SoCCore.__init__(self, platform, sys_clk_freq,
            ident = "TriXium B on FK33" + (" hybrid" if hybrid else ""), **kwargs)
        self.add_constant("TRIXIUM_VARIANT", ord("b"))

        # HBM --------------------------------------------------------------------------------------
        # 32 pseudo-channels: channel 0 is the CPU's main_ram, channels 1..N the TriXium memory
        # ports (their own AXI ports: the SoC bus bridges do not burst).
        hbm = USPHBM2(platform, hbm_ip_name=hbm_ip_name, xci_path=hbm_xci)
        self.hbm = hbm = ClockDomainsRenamer({"axi": hbm_cd})(hbm)
        if hybrid:
            # main_ram = the HBM's first 256 MB: the bus origin stripped, so the CPU's memory
            # sits below every engine window (TRIXIUM_MEM_CPU_OFFSET = 0, as on the DDR boards).
            self.add_hybrid_main_ram(hbm, hbm_cd)
        else:
            add_usphbm2_pseudochannels(soc=self, hbm=hbm, channels=(0,), main_channel=0)
        set_main_ram_executable(self)
        # The apb<->sys crossings (HBM AXI resets driven from the apb domain, apb_complete
        # status into CSRs) are quasi-static: false paths.
        platform.add_false_path_constraints(self.crg.cd_sys.clk, self.crg.cd_apb.clk)
        if hbm_axi_clk_freq:
            platform.add_false_path_constraints(self.crg.cd_hbm_axi.clk, self.crg.cd_apb.clk)
        # The HBM IP embeds HBM monitor debug cores: the auto-inserted debug hub needs its
        # clock connected explicitly (opt_design: "dbg_hub/clk has 1 unconnected channels").
        platform.add_platform_command("connect_debug_port dbg_hub/clk [get_nets apb_clk]")

        # TriXium Memory Ports ---------------------------------------------------------------------
        # Engine channel c -> HBM pseudo-channel c + 1, on an AXI port of its own.
        # --hybrid: the port under the middle of the channel's weights (hybrid_chan_port).
        if hybrid:
            chan_stride = ddr_chan_stride(HYBRID_HBM_SIZE, engine_channels)
            chan_ports  = [hybrid_chan_port(c, chan_stride) for c in range(engine_channels)]
            assert HYBRID_MAIN_RAM_SIZE <= HBM_WEIGHT_BASE - 0x100000
            assert HBM_WEIGHT_BASE + engine_channels*chan_stride <= HYBRID_HBM_SIZE
            assert len(set(chan_ports)) == engine_channels and not {0, HYBRID_BUS_PORT} & set(chan_ports), chan_ports
        else:
            chan_ports = [1 + c for c in range(engine_channels)]
        memory_ports, read_ports = [hbm.axi[p] for p in chan_ports], None
        if hbm_axi_clk_freq:
            # The readers' ports in the HBM's AXI clock; the sys-side ports carry the writes
            # only, crossed (AW, W, B).
            memory_ports, read_ports = [], []
            for c, p in enumerate(chan_ports):
                port  = hbm.axi[p]
                axi   = AXIInterface(data_width=256, address_width=33, id_width=6)
                axi_r = AXIInterface(data_width=256, address_width=33, id_width=6)
                axi_r.clock_domain = hbm_cd
                self.add_module(f"engwcross{c}", AXICrossing(axi, port, "sys", hbm_cd,
                    register=True, channels=("aw", "w", "b")))
                self.comb += [axi_r.ar.connect(port.ar), port.r.connect(axi_r.r)]
                memory_ports.append(axi)
                read_ports.append(axi_r)

        # PCIe -------------------------------------------------------------------------------------
        self.pcie_phy = USPHBMPCIEPHY(platform, platform.request("pcie_x4"),
            data_width = 128,
            bar0_size  = 0x20000)
        self.add_pcie(phy=self.pcie_phy, ndmas=1, address_width=32)

        # Leds -------------------------------------------------------------------------------------
        self.leds = LedChaser(
            pads         = platform.request_all("user_led"),
            sys_clk_freq = sys_clk_freq)

        # TriXium ----------------------------------------------------------------------------------
        # One flat HBM address space: channel c's window is pseudo-channel c + 1's, at
        # HBM_WEIGHT_BASE + c*HBM_CHAN_STRIDE (256 MB per pseudo-channel, port-matched).

        # Core: engine, sequencer and vector unit (no scratchpad units).
        # --hybrid: the XCU1525's 27B set - every scratchpad unit, the DeltaNet and attention
        # streams - with 5-trit weight codes and without the Qwen3 attention's AXPY datapath
        # (the hybrid path never issues it). The vector unit stays: the 27B's FFN down
        # projection (K = 17,408) runs as two K-segments whose sum is a vector program.
        if hybrid:
            config = TriXiumConfig(scratchpad_xpm=True,
                chan_stride              = chan_stride,
                chan_mod                 = engine_channels, # One memory: a window per channel.
                chan_skew                = 0,
                with_trit5               = True,
                with_axpy                = False,
                with_hadamard            = True,
                with_activation_quantize = True,
                with_projection_restore  = True,
                with_silu                = True,
                with_norm                = True,
                with_conv                = True,
                with_dnstream            = True,
                with_attnstream          = True,
                with_softmax             = with_softmax, # Unit 14: the attention softmax off the CPU.
                hadamard_lanes           = hadamard_lanes,
                hadamard_kernels         = hadamard_kernels,
                silu_ways                = silu_ways,
                # Without the vector unit the restore sums the FFN down's two K-segments
                # (unit 8 ABI 1.1): ~30k LUTs back (2026-11-30).
                with_vecunit             = with_vecunit,
                reader_slots             = reader_slots,
                dnstream_options         = (("sublanes", dn_sublanes),) if dn_sublanes > 1 else (),
                pipe_clk                 = hbm_cd if hbm_axi_clk_freq else ("pipeclk" if pipe_clk_freq else ""),
                readers_cd               = hbm_cd if hbm_axi_clk_freq else "",
                attnstream_options       = tuple(zip(("lanes", "groups", "hb_max", "t_max"),
                    (attn_geometry[0], attn_geometry[1], attn_geometry[2]//8, attn_geometry[3]))))
        else:
            config = TriXiumConfig(scratchpad_xpm=True,
                chan_stride = HBM_CHAN_STRIDE,
                chan_mod    = 0,
                chan_skew   = 0)
        self.trixium = TriXiumCore(memory_ports, config, read_ports=read_ports)
        if hbm_axi_clk_freq or pipe_clk_freq:
            self.add_constant("TRIXIUM_PIPE_CLK_FREQ", int(hbm_axi_clk_freq or pipe_clk_freq))
        for name, value in self.trixium.constants.items():
            self.add_constant(name, value)
        add_cluster_constraints(platform)
        if hybrid:
            # Block RAM: the 27B's set asks for 680 tiles of the part's 672 (2026-11-25), 112 of
            # them for 28 small wide memories - the DeltaNet stream's output buffers (16 x 256
            # bits) and the attention stream's accumulators (32 x 256), four tiles each. As LUT
            # RAM they cost ~250 LUTs each. (synth_design -max_bram instead demotes the pipes' x
            # buffers, 2,048 LUT RAMs each: 109 % of the LUTs.)
            platform.add_platform_command("set_property RAM_STYLE distributed [get_cells -quiet "
                "{{dns_ob?_reg dns_ob??_reg attn_acc?_reg attn_acc??_reg}}]")
            # The DeltaNet stream's decay memories (32 bits x 4*cols*R): one URAM each at R=8;
            # with 2 sub-lanes they halve to 2,048 words and Vivado moves them to block RAM
            # (64 tiles, 1,361 of 1,344 RAMB18 sites on 2026-11-29): keep them in URAM.
            platform.add_platform_command("set_property RAM_STYLE ultra [get_cells -quiet "
                "{{dns_md?_reg dns_md??_reg}}]")

        # Scratchpad on the SoC bus (CPU access).
        self.bus.add_slave("scratchpad", self.trixium.bus,
            SoCRegion(origin=0xa000_0000, size=self.trixium.scratchpad.size, cached=False))

        # PCIe DMA0 (host -> FPGA) -> TriXium upload stream.
        self.comb += self.pcie_dma0.source.connect(self.trixium.upload,
            keep={"valid", "ready", "data"})

        # Board memory map, for the firmware.
        self.add_constant("TRIXIUM_LOADER_ADDS_CHAN_OFFSET", 1)
        self.add_constant("TRIXIUM_HDR_ADDR",         0x4000_0000 + HDR_CPU_OFFSET)
        self.add_constant("TRIXIUM_CHAN_WEIGHT_BASE", HBM_WEIGHT_BASE)
        self.add_constant("TRIXIUM_N_CHANNELS",       engine_channels)
        if hybrid:
            self.add_constant("TRIXIUM_CHAN_STRIDE",    chan_stride)
            self.add_constant("TRIXIUM_CHAN_WINDOW",    chan_stride)
            self.add_constant("TRIXIUM_CHAN_MOD",       engine_channels)
            self.add_constant("TRIXIUM_CHAN_SKEW",      0)
            self.add_constant("TRIXIUM_MEM_CPU_OFFSET", 0)
        else:
            self.add_constant("TRIXIUM_CHAN_STRIDE",    HBM_CHAN_STRIDE)

    def hbm_sys_port(self, hbm, p, hbm_cd):
        """HBM port p for a master in sys: the port itself, or crossed into the HBM's AXI clock."""
        port = hbm.axi[p]
        if hbm_cd == "sys":
            return port
        axi = AXIInterface(data_width=port.data_width, address_width=port.address_width,
                           id_width=port.id_width)
        self.add_module(f"hbm_port{p}_cross", AXICrossing(axi, port, "sys", hbm_cd, register=True))
        return axi

    def add_hybrid_main_ram(self, hbm, hbm_cd="sys", origin=0x4000_0000):
        """--hybrid: main_ram on two HBM ports. The CPU's memory bus on port 0 (pseudo-channel
        0's own): a cache line is one burst of two 256-bit beats. The SoC bus (PCIe, JTAGBone:
        the firmware upload) on HYBRID_BUS_PORT through the AXI switch, a single 256-bit read
        or write per bus word - the path the CPU's refills took too (16 HBM reads per line)
        before it had its memory bus."""
        self.bus.add_region("main_ram", SoCRegion(origin=origin, size=HYBRID_MAIN_RAM_SIZE,
            mode="rwx"))

        # CPU memory bus -> HBM port 0, registered (the port sits at the bottom of the device).
        self.cpu.add_memory_buses(address_width=32, data_width=256)
        mbus, = self.cpu.memory_buses
        port  = self.hbm_sys_port(hbm, 0, hbm_cd)
        assert isinstance(mbus, AXIInterface) and mbus.data_width == port.data_width
        for name in ("aw", "w", "ar", "b", "r"):
            m, s   = getattr(mbus, name), getattr(port, name)
            to_hbm = name in ("aw", "w", "ar")
            buf    = stream.Buffer(m.description if to_hbm else s.description)
            self.add_module(f"main_ram_{name}_buf", buf)
            if to_hbm:
                self.comb += m.connect(buf.sink, omit={"addr", "id"} if name != "w" else set())
                self.comb += buf.source.connect(s)
                if name != "w":
                    # The region's base off the address; the memory bus uses few IDs.
                    self.comb += buf.sink.addr.eq(m.addr - origin)
                    self.comb += buf.sink.id.eq(m.id[:len(s.id)])
            else:
                self.comb += s.connect(buf.sink)
                self.comb += buf.source.connect(m, omit={"id"})
                self.comb += m.id.eq(buf.source.id)

        # SoC bus -> HBM port HYBRID_BUS_PORT.
        axi_lite_bus = AXILiteInterface(data_width=256, address_width=self.bus.address_width)
        axi_lite_hbm = AXILiteInterface(data_width=256, address_width=33)
        self.submodules += AXILiteOffset(master=axi_lite_bus, slave=axi_lite_hbm, offset=origin)
        self.submodules += AXILite2AXI(axi_lite_hbm, self.hbm_sys_port(hbm, HYBRID_BUS_PORT, hbm_cd))
        self.bus.add_slave("main_ram", axi_lite_bus)
        self.add_constant("HBM_CHANNELS",     1)
        self.add_constant("HBM_MAIN_CHANNEL", 0)

# Build --------------------------------------------------------------------------------------------

# CPU: 32 KB I$ + 32 KB D$, branch prediction, Zcbm (cache maintenance for the resident lists)
# and Zbb (clz).
VEXII_ARGS = ("--fetch-l1-ways=4 --fetch-l1-sets=128 --lsu-l1-ways=4 --lsu-l1-sets=128 "
    "--with-btb --with-ras --with-gshare --with-rvZcbm --with-rvZbb")
# --hybrid: with the FPU, as the XCU1525 (the 27B's CPU share is float work).
VEXII_ARGS_HYBRID = VEXII_ARGS + " --with-rvf"

def main():
    # VexiiRiscv's netlist cache key must not depend on set ordering: hash randomization is
    # fixed at interpreter start, so run again with PYTHONHASHSEED=0.
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)

    from litex.build.parser import LiteXArgumentParser
    from software.lab.timing import gate
    parser = LiteXArgumentParser(platform=Platform, description="TriXium on the SQRL FK33.")
    parser.add_target_argument("--sys-clk-freq",    default=None,    type=float,                             help="System clock frequency (= HBM AXI clock): 212.5e6, --hybrid: 125e6.")
    parser.add_target_argument("--hbm-axi-clk-freq", default=0,       type=float,                             help="--hybrid: the HBM AXI ports, the channel readers and pipes on a clock of their own (ex: 200e6), 0: the system clock.")
    parser.add_target_argument("--pipe-clk-freq",   default=0,       type=float,                             help="--hybrid: the channel pipes alone on a clock of their own (ex: 200e6 with a 162.5 MHz sys: 32/26 of sys for 5-trit codes), 0: the system clock.")
    parser.add_target_argument("--with-softmax",    action="store_true",                                     help="--hybrid: the attention softmax on unit 14 (scores, softmax and values in one list; the CPU's softmax grows with the context).")
    parser.add_target_argument("--dn-sublanes",     default=1,       type=int,                               help="--hybrid: DeltaNet stream sub-lanes per channel (2: a head per 512 clocks, on the three-stage FP32 adder).")
    parser.add_target_argument("--silu-ways",       default=2,       type=int,                               help="--hybrid: unit 11's kernels in lockstep (elements per clock x 2).")
    parser.add_target_argument("--hadamard-lanes",  default=16,      type=int,                               help="--hybrid: unit 3's butterflies per clock (32: one input beat per clock, ~2x faster blocks).")
    parser.add_target_argument("--hadamard-kernels", default=1,      type=int,                               help="--hybrid: unit 3's kernels (2: alternate blocks, needs --hadamard-lanes 32).")
    parser.add_target_argument("--reader-slots",    action="store_true",                                     help="--hybrid: the HBM readers reorder in their output RAM (no per-ID landing FIFOs, ~16k LUTs).")
    parser.add_target_argument("--no-vecunit",      action="store_true",                                     help="--hybrid: no vector unit (the restore sums the K-segments, ~30k LUTs).")
    parser.add_target_argument("--hybrid",          action="store_true",                                     help="The 27B's build: scratchpad units, DeltaNet and attention streams, 5-trit codes, the 8 GB as one memory, HBM at 400 MHz.")
    parser.add_target_argument("--engine-channels", default=16,      type=int,                               help="Engine channels (HBM pseudo-channels 1..N, max 31).")
    parser.add_target_argument("--driver",          action="store_true",                                     help="Generate PCIe driver (always with --build).")
    parser.add_target_argument("--vivado-settings", default=os.environ.get("LITEX_ENV_VIVADO", VIVADO_PATH), help="Vivado install sourced by the build (settings64.sh).")
    # The shipping recipe (overridable from the command line).
    parser.set_defaults(
        cpu_type                             = "vexiiriscv",
        update_repo                          = "no",
        vexii_args                           = VEXII_ARGS_HYBRID if "--hybrid" in sys.argv else VEXII_ARGS,
        vivado_synth_directive               = "AreaOptimized_medium",
        vivado_opt_directive                 = "ExploreWithRemap",
        vivado_place_directive               = "AltSpreadLogic_low",
        vivado_post_place_phys_opt_directive = "AggressiveExplore",
        vivado_route_directive               = "AggressiveExplore",
        vivado_post_route_phys_opt_directive = "AggressiveExplore",
    )
    args = parser.parse_args()

    builder_argd = parser.builder_argdict
    if builder_argd.get("output_dir") is None:
        builder_argd["output_dir"] = os.path.join("build", "fk33_hybrid" if args.hybrid else "fk33")
    if args.sys_clk_freq is None:
        args.sys_clk_freq = 125e6 if args.hybrid else 212.5e6
    hbm_src  = HBM_XCI_HYBRID if args.hybrid else HBM_XCI
    hbm_name = os.path.splitext(os.path.basename(hbm_src))[0]
    hbm_xci  = os.path.join(builder_argd["output_dir"], "ip", hbm_name, hbm_name + ".xci")
    os.makedirs(os.path.dirname(hbm_xci), exist_ok=True)
    shutil.copyfile(hbm_src, hbm_xci)

    soc = TriXiumFK33SoC(
        sys_clk_freq    = args.sys_clk_freq,
        engine_channels = args.engine_channels,
        hbm_xci         = hbm_xci,
        hybrid          = args.hybrid,
        hbm_axi_clk_freq = args.hbm_axi_clk_freq,
        with_softmax     = args.with_softmax,
        pipe_clk_freq    = args.pipe_clk_freq,
        dn_sublanes      = args.dn_sublanes,
        silu_ways        = args.silu_ways,
        hadamard_lanes   = args.hadamard_lanes,
        hadamard_kernels = args.hadamard_kernels,
        with_vecunit     = not args.no_vecunit,
        reader_slots     = args.reader_slots,
        **parser.soc_argdict)
    add_zbb_constant(soc, args)

    if builder_argd.get("csr_csv") is None:
        builder_argd["csr_csv"] = os.path.join(builder_argd["output_dir"], "csr.csv")
    builder = Builder(soc, **builder_argd)
    if args.build or args.driver:
        if not args.build:
            builder.compile_software = False
            builder.compile_gateware = False
        set_vivado_env(args.vivado_settings)
        verdict = builder.output_dir.rstrip("/") + ".verdict"
        try:
            builder.build(**parser.toolchain_argdict)
        except OSError:
            if builder.compile_gateware:
                write_verdict(verdict, 1)
            raise
        generate_litepcie_software(soc, os.path.join(builder.output_dir, "driver"), name="trixium")

        # The FK33 ships on the empirical gate (no worse than the builds that have run on the
        # card): no FK33 build has closed the strict gate. --hybrid has no build on the card to
        # compare with: the strict gate.
        if builder.compile_gateware:
            report = os.path.join(builder.gateware_dir, f"{soc.platform.name}_timing.rpt")
            print("\nTiming gate:")
            rc = gate(report, strict=args.hybrid)
            write_verdict(verdict, rc)
            if rc:
                sys.exit(rc)

    # Load: litex-boards' OpenOCD programmer (onboard FT2232, pld load); openFPGALoader reports
    # "done" on this board while the factory flash image wins the race.
    if args.load:
        prog = soc.platform.create_programmer()
        prog.load_bitstream(builder.get_bitstream_filename(mode="sram"))

if __name__ == "__main__":
    main()
