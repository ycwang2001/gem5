#include "lpu/o3/LpuO3Bridge.hh"

#include <string>

#include "arch/riscv/faults.hh"
#include "arch/riscv/types.hh"
#include "debug/LpuO3.hh"
#include "lpu/LPUTile.hh"

namespace gem5
{
namespace lpu
{

namespace
{

RiscvISA::ExtMachInst
rawXtmInst(RegVal raw)
{
    RiscvISA::ExtMachInst mach_inst = 0;
    mach_inst.instBits = static_cast<RiscvISA::MachInst>(raw);
    return mach_inst;
}

Fault
xtmIllegalFault(const XtmO3Command &cmd, const std::string &reason)
{
    return std::make_shared<RiscvISA::IllegalInstFault>(
        reason, rawXtmInst(cmd.rawInst));
}

[[maybe_unused]]
XtmO3Response
retryLater(XtmCommitStallReason stall_reason)
{
    XtmO3Response response;
    response.result = XtmO3Result::RetryLater;
    response.stallReason = stall_reason;
    return response;
}

XtmO3Response
syncFault(const XtmO3Command &cmd, const std::string &reason)
{
    XtmO3Response response;
    response.result = XtmO3Result::SyncFault;
    response.stallReason = XtmCommitStallReason::Unsupported;
    response.fault = xtmIllegalFault(cmd, reason);
    return response;
}

} // namespace

LpuO3Bridge::LpuO3Bridge(LPUTile &owner) : owner(owner)
{
}

XtmO3Response
LpuO3Bridge::tryExecuteAtRobHead(const XtmO3Command &cmd)
{
    ++owner.stats.o3.xtmIssued;

    if (!cmd.reservedFieldsValid) {
        DPRINTF(LpuO3,
                "XTM sync fault for reserved fields [tid:%u] [sn:%llu]\n",
                cmd.tid, cmd.seqNum);
        return syncFault(
            cmd, "XTM instruction has nonzero reserved register field");
    }

    switch (cmd.opcode) {
      case XtmOpcode::Talloc:
        DPRINTF(LpuO3,
                "XTM PR1 scaffold rejects talloc until the allocator exists "
                "[tid:%u] [sn:%llu]\n",
                cmd.tid, cmd.seqNum);
        return syncFault(
            cmd, "XTM PR1 scaffold requires the PR2 allocator path");

      case XtmOpcode::TfenceDesc:
        DPRINTF(LpuO3,
                "XTM PR1 scaffold rejects tfence.desc until descriptor-visible "
                "ordering state exists "
                "[tid:%u] [sn:%llu]\n",
                cmd.tid, cmd.seqNum);
        return syncFault(
            cmd, "XTM PR1 scaffold requires descriptor-visible ordering state");

      case XtmOpcode::Twait:
        DPRINTF(LpuO3,
                "XTM PR1 scaffold rejects twait until token state exists "
                "[tid:%u] [sn:%llu]\n",
                cmd.tid, cmd.seqNum);
        return syncFault(
            cmd, "XTM PR1 scaffold requires CompletionTable token state");

      case XtmOpcode::Tdma:
      case XtmOpcode::Tcp:
      case XtmOpcode::TmmaLaunch:
      case XtmOpcode::Tld:
      case XtmOpcode::Tst:
      case XtmOpcode::Tfree:
      case XtmOpcode::Tquery:
        DPRINTF(LpuO3,
                "XTM PR1 scaffold rejects unsupported op [tid:%u] [sn:%llu]\n",
                cmd.tid, cmd.seqNum);
        return syncFault(
            cmd, "XTM PR1 scaffold requires downstream PR2+ LPU modules");
    }

    return syncFault(cmd, "unknown XTM opcode");
}

} // namespace lpu
} // namespace gem5
