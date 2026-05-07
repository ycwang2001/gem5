#include "lpu/o3/LpuO3Bridge.hh"

#include <functional>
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

std::size_t
LpuO3Bridge::RobKeyHash::operator()(const RobKey &key) const
{
    const auto tid_hash = std::hash<ThreadID>{}(key.tid);
    const auto seq_hash = std::hash<InstSeqNum>{}(key.seqNum);

    return tid_hash ^ (seq_hash + 0x9e3779b9 + (tid_hash << 6) +
                       (tid_hash >> 2));
}

LpuO3Bridge::XtmAttemptRecord &
LpuO3Bridge::recordAttempt(const XtmO3Command &cmd)
{
    const RobKey key{cmd.tid, cmd.seqNum};
    auto [it, inserted] = attempts.emplace(key, XtmAttemptRecord{});

    if (inserted) {
        it->second.opcode = cmd.opcode;
        it->second.firstTick = curTick();
    }

    it->second.attempts++;
    it->second.lastTick = curTick();
    return it->second;
}

void
LpuO3Bridge::recordRetry(
    const XtmO3Command &cmd, XtmCommitStallReason stall_reason)
{
    auto &record = recordAttempt(cmd);

    if (record.firstReason == XtmCommitStallReason::None) {
        record.firstReason = stall_reason;
    }
    record.lastReason = stall_reason;
    DPRINTF(LpuO3,
            "XTM retry record [tid:%u] [sn:%llu] attempts=%llu reason=%u\n",
            cmd.tid, cmd.seqNum, record.attempts,
            static_cast<unsigned>(stall_reason));
}

void
LpuO3Bridge::recordAccepted(
    const XtmO3Command &cmd, const XtmO3Response &resp)
{
    auto &record = recordAttempt(cmd);
    record.accepted = true;
    acceptedResponses[{cmd.tid, cmd.seqNum}] = resp;
}

void
LpuO3Bridge::eraseRobKey(ThreadID tid, InstSeqNum seq_num)
{
    const RobKey key{tid, seq_num};
    attempts.erase(key);
    acceptedResponses.erase(key);
}

void
LpuO3Bridge::squashYoungerThan(
    ThreadID tid, InstSeqNum seq_num, uint64_t squashed_xtm)
{
    owner.stats.o3.xtmSquashed += squashed_xtm;
    if (squashed_xtm != 0) {
        DPRINTF(LpuO3,
                "O3 squash removed %llu younger XTM dyninst(s) "
                "[tid:%u] [sn>%llu]\n",
                static_cast<unsigned long long>(squashed_xtm),
                tid, seq_num);
    }

    for (auto it = attempts.begin(); it != attempts.end();) {
        const auto key = it->first;

        if (key.tid == tid && key.seqNum > seq_num) {
            const bool accepted = it->second.accepted ||
                acceptedResponses.find(key) != acceptedResponses.end();

            if (accepted) {
                DPRINTF(LpuO3,
                        "XTM post-accept younger squash drops local cache "
                        "[tid:%u] [sn:%llu]\n",
                        key.tid, key.seqNum);
                acceptedResponses.erase(key);
            } else {
                ++owner.stats.o3.preAcceptSquash;
                DPRINTF(LpuO3,
                        "XTM pre-accept squash drops attempt "
                        "[tid:%u] [sn:%llu]\n",
                        key.tid, key.seqNum);
            }
            it = attempts.erase(it);
        } else {
            ++it;
        }
    }
}

void
LpuO3Bridge::notifyDynInstExecuted(ThreadID tid, InstSeqNum seq_num)
{
    DPRINTF(LpuO3,
            "XTM dyninst executed, clearing bridge-local metadata "
            "[tid:%u] [sn:%llu]\n",
            tid, seq_num);
    eraseRobKey(tid, seq_num);
}

XtmO3Response
LpuO3Bridge::tryExecuteAtRobHead(const XtmO3Command &cmd)
{
    ++owner.stats.o3.xtmIssued;

    const RobKey key{cmd.tid, cmd.seqNum};
    if (auto cached = acceptedResponses.find(key);
        cached != acceptedResponses.end()) {
        DPRINTF(LpuO3,
                "XTM reusing accepted response [tid:%u] [sn:%llu]\n",
                cmd.tid, cmd.seqNum);
        return cached->second;
    }

    if (!cmd.reservedFieldsValid) {
        DPRINTF(LpuO3,
                "XTM sync fault for reserved fields [tid:%u] [sn:%llu]\n",
                cmd.tid, cmd.seqNum);
        auto response = syncFault(
            cmd, "XTM instruction has nonzero reserved register field");
        eraseRobKey(cmd.tid, cmd.seqNum);
        return response;
    }

    switch (cmd.opcode) {
      case XtmOpcode::Talloc:
        ++owner.stats.o3.xtmAccepted;
        DPRINTF(LpuO3,
                "XTM talloc shell completed with zero taddr "
                "[tid:%u] [sn:%llu]\n",
                cmd.tid, cmd.seqNum);
        {
            auto response = completed(0, true);
            recordAccepted(cmd, response);
            return response;
        }

      case XtmOpcode::TfenceDesc:
        ++owner.stats.o3.xtmAccepted;
        DPRINTF(LpuO3,
                "XTM tfence.desc shell accepted "
                "[tid:%u] [sn:%llu]\n",
                cmd.tid, cmd.seqNum);
        {
            auto response = completed();
            recordAccepted(cmd, response);
            return response;
        }

      case XtmOpcode::Tcp:
        ++owner.stats.o3.xtmAccepted;
        DPRINTF(LpuO3,
                "XTM tcp PR1 shell accepted with synthetic token "
                "[tid:%u] [sn:%llu]\n",
                cmd.tid, cmd.seqNum);
        {
            auto response = completed(1, true);
            recordAccepted(cmd, response);
            return response;
        }

      case XtmOpcode::Twait:
        ++owner.stats.o3.xtmRetries;
        ++owner.stats.o3.commitStallAccept;
        DPRINTF(LpuO3,
                "XTM twait shell retry until token state exists "
                "[tid:%u] [sn:%llu]\n",
                cmd.tid, cmd.seqNum);
        recordRetry(cmd, XtmCommitStallReason::TokenBusy);
        return retryLater(XtmCommitStallReason::TokenBusy);

      case XtmOpcode::Tdma:
      case XtmOpcode::TmmaLaunch:
      case XtmOpcode::Tld:
      case XtmOpcode::Tst:
      case XtmOpcode::Tfree:
      case XtmOpcode::Tquery:
        DPRINTF(LpuO3,
                "XTM PR1 scaffold rejects unsupported op [tid:%u] [sn:%llu]\n",
                cmd.tid, cmd.seqNum);
        eraseRobKey(cmd.tid, cmd.seqNum);
        return syncFault(
            cmd, "XTM PR1 scaffold requires downstream PR2+ LPU modules");
    }

    eraseRobKey(cmd.tid, cmd.seqNum);
    return syncFault(cmd, "unknown XTM opcode");
}

} // namespace lpu
} // namespace gem5
