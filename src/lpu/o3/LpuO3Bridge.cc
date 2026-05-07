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

XtmO3Response
completed(RegVal rd_value = 0, bool writes_rd = false)
{
    XtmO3Response response;
    response.result = XtmO3Result::Completed;
    response.rdValue = rd_value;
    response.writesRd = writes_rd;
    return response;
}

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
        ++owner.stats.o3.xtmAccepted;
        DPRINTF(LpuO3,
                "XTM talloc PR1 scaffold completed with zero taddr "
                "[tid:%u] [sn:%llu]\n",
                cmd.tid, cmd.seqNum);
        return completed(0, true);

      case XtmOpcode::TfenceDesc:
        ++owner.stats.o3.xtmAccepted;
        DPRINTF(LpuO3,
                "XTM tfence.desc PR1 scaffold accepted "
                "[tid:%u] [sn:%llu]\n",
                cmd.tid, cmd.seqNum);
        return completed();

      case XtmOpcode::Twait:
        ++owner.stats.o3.xtmRetries;
        ++owner.stats.o3.commitStallAccept;
        DPRINTF(LpuO3,
                "XTM twait PR1 scaffold retries until token table exists "
                "[tid:%u] [sn:%llu]\n",
                cmd.tid, cmd.seqNum);
        return retryLater(XtmCommitStallReason::TokenBusy);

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
