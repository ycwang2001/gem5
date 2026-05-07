import argparse
import os

import m5
from m5.objects import *


def default_binary():
    thispath = os.path.dirname(os.path.realpath(__file__))
    return os.path.join(
        thispath,
        "../../tests/test-progs/hello/bin/riscv/linux/hello",
    )


parser = argparse.ArgumentParser()
parser.add_argument("--binary", default=default_binary())
parser.add_argument("--binary-args", nargs="*", default=[])
parser.add_argument("--max-tick", type=int, default=1000000)
parser.add_argument("--instantiate-only", action="store_true")
parser.add_argument("--smem-base", default="0x40000000")
args = parser.parse_args()

system = System()
system.clk_domain = SrcClockDomain()
system.clk_domain.clock = "1GHz"
system.clk_domain.voltage_domain = VoltageDomain()

system.mem_mode = "timing"
system.mem_ranges = [AddrRange("512MiB")]

system.cpu = RiscvO3CPU()
system.membus = SystemXBar()

system.cpu.icache_port = system.membus.cpu_side_ports
system.cpu.dcache_port = system.membus.cpu_side_ports
system.cpu.createInterruptController()

system.mem_ctrl = MemCtrl()
system.mem_ctrl.dram = DDR3_1600_8x8()
system.mem_ctrl.dram.range = system.mem_ranges[0]
system.mem_ctrl.port = system.membus.mem_side_ports

system.lpu = LPUTile(smem_base=args.smem_base)
system.lpu.cpu_side = system.membus.mem_side_ports
system.lpu.gmem = system.membus.cpu_side_ports
system.cpu.lpu = system.lpu

system.system_port = system.membus.cpu_side_ports

binary = os.path.abspath(args.binary)
system.workload = SEWorkload.init_compatible(binary)

process = Process()
process.cmd = [binary] + list(args.binary_args)
system.cpu.workload = process
system.cpu.createThreads()

root = Root(full_system=False, system=system)
m5.instantiate()

if args.instantiate_only:
    print("LPUTile PR0 config instantiated")
else:
    print("Beginning LPUTile PR0 smoke simulation")
    exit_event = m5.simulate(args.max_tick)
    print(f"Exiting @ tick {m5.curTick()} because {exit_event.getCause()}")
