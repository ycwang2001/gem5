from m5.objects.ClockedObject import ClockedObject
from m5.params import *
from m5.proxy import *


class LPUTile(ClockedObject):
    type = "LPUTile"
    cxx_header = "lpu/LPUTile.hh"
    cxx_class = "gem5::lpu::LPUTile"

    system = Param.System(Parent.any, "System this LPU tile belongs to")

    smem_base = Param.Addr(0x40000000, "SMEM local physical base")
    smem_size = Param.MemorySize("256KiB", "SMEM local range size")
    tmem_size = Param.MemorySize("256KiB", "TMEM capacity")
    completion_entries = Param.Unsigned(64, "CompletionTable token slots")
    smem_profile = Param.String("smem_lpu_256k_2bg", "SMEM SRAM profile")
    tmem_profile = Param.String(
        "tmem_lpu_256k_4bg_512B", "TMEM SRAM profile"
    )
    m64_fast_path = Param.Bool(
        True, "Enable M64N64K64 fast-path profile checks"
    )
    functional_backend = Param.String(
        "internal", "Tensor functional backend selector"
    )
    dma_queue_entries = Param.Unsigned(16, "DMA queue entries")
    tcp_queue_entries = Param.Unsigned(16, "TCP queue entries")
    ldst_queue_entries = Param.Unsigned(16, "LDST queue entries")
    mma_queue_entries = Param.Unsigned(16, "MMA queue entries")
    gmem_requestor_name = Param.String("lpu.dma", "DMA requestor name")
    max_outstanding_gmem_packets = Param.Unsigned(
        32, "Maximum accepted GMEM timing packets per DMA engine"
    )
    expose_tmem_as_cpu_memory = Param.Bool(
        False, "Expose TMEM as CPU-visible memory"
    )

    enable_lpu_trace = Param.Bool(False, "Enable LPU trace sink")
    trace_format = Param.String("jsonl", "Trace format: jsonl or csv")
    trace_include_payload_digest = Param.Bool(True, "Trace payload digest")
    trace_include_payload_preview = Param.Bool(
        False, "Trace bounded payload preview"
    )
    trace_max_queued_records = Param.Unsigned(4096, "Trace queue limit")

    cpu_side = ResponsePort("CPU-side SMEM timing port")
    gmem = RequestPort("LPU GMEM DMA timing request port")
