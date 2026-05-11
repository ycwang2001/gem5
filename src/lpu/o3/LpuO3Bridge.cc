#include "lpu/o3/LpuO3Bridge.hh"

#include <functional>
#include <string>

#include "arch/riscv/faults.hh"
#include "arch/riscv/types.hh"
#include "debug/LpuO3.hh"
#include "lpu/LPUTile.hh"
#include "lpu/frontend/TensorFrontEnd.hh"
#include "lpu/state/completion_table.hh"
#include "lpu/state/taddr_table.hh"
#include "sim/serialize.hh"

namespace gem5
{
namespace lpu
{

namespace
{

constexpr RegVal pr2HarnessMask = 0xffffffff00000000ULL;
constexpr RegVal pr2HarnessBase = 0x5052320000000000ULL;
constexpr RegVal tqueryStateMask = 0x3;
constexpr unsigned tqueryErrcodeShift = 8;
constexpr RegVal tqueryErrcodeMask = 0xff;

Pr2HarnessMode
pr2HarnessMode(RegVal descriptor)
{
    if ((descriptor & pr2HarnessMask) != pr2HarnessBase) {
        return Pr2HarnessMode::None;
    }
    return static_cast<Pr2HarnessMode>(descriptor);
}

XtmCommitStallReason
tfeStallReason(const TensorFrontEndAcceptResp &resp)
{
    switch (resp.header.backpressure) {
      case LpuBackpressureClass::QueueFull:
        return XtmCommitStallReason::TargetQueueFull;
      case LpuBackpressureClass::DrainBlocked:
        return XtmCommitStallReason::LpuDrainInProgress;
      default:
        return XtmCommitStallReason::CompletionSlotUnavailable;
    }
}

XtmCommitStallReason
taddrStallReason(const LpuRespHeader &header)
{
    switch (header.backpressure) {
      case LpuBackpressureClass::DrainBlocked:
        return XtmCommitStallReason::LpuDrainInProgress;
      case LpuBackpressureClass::CreditUnavailable:
        return XtmCommitStallReason::TAddrRefcountUnavailable;
      default:
        return XtmCommitStallReason::TAddrAllocatorBusy;
    }
}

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

RegVal
tqueryStatusWord(const CompletionQueryResp &resp)
{
    RegVal word = static_cast<RegVal>(resp.isaStateBits) & tqueryStateMask;
    if (resp.status == LpuStatus::DoneErr) {
        word |= (static_cast<RegVal>(resp.errcode) & tqueryErrcodeMask)
            << tqueryErrcodeShift;
    }
    return word;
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
makeSyncFault(const XtmO3Command &cmd, const std::string &reason)
{
    XtmO3Response response;
    response.result = XtmO3Result::SyncFault;
    response.stallReason = XtmCommitStallReason::Unsupported;
    response.fault = xtmIllegalFault(cmd, reason);
    return response;
}

DebugId
debugIdFor(const XtmO3Command &cmd)
{
    DebugId debug_id;
    debug_id.tid = cmd.tid;
    debug_id.seqNum = cmd.seqNum;
    debug_id.moduleId = 1;
    return debug_id;
}

LpuReqHeader
bridgeHeader(const XtmO3Command &cmd, const char *dest)
{
    LpuReqHeader header;
    header.sourceModule = "LpuO3Bridge";
    header.destModule = dest;
    header.lifetime = PayloadLifetime::UntilAcceptCommit;
    header.ownership = PayloadOwnership::CopiedBytes;
    header.copyMovePolicy = "copy-scalar-operands";
    header.readyTick = curTick();
    header.tid = cmd.tid;
    header.contextId = cmd.contextId;
    header.seqNum = cmd.seqNum;
    header.debugId = debugIdFor(cmd);
    return header;
}

TfeAcceptId
acceptIdFor(const XtmO3Command &cmd)
{
    const uint64_t tid_part = static_cast<uint64_t>(cmd.tid + 1) << 56;
    const uint64_t seq_part = static_cast<uint64_t>(cmd.seqNum);
    const uint64_t accept_id = tid_part ^ seq_part;
    return accept_id == 0 ? 1 : accept_id;
}

} // namespace

LpuO3Bridge::LpuO3Bridge(LPUTile &owner) : owner(owner)
{
}

void
LpuO3Bridge::scheduleOwnerTick()
{
    owner.scheduleTickIfNeeded();
}

CompletionReserveReq
LpuO3Bridge::makeReserveReq(
    const XtmO3Command &cmd, CompletionEngine engine,
    uint64_t resource_mask) const
{
    CompletionReserveReq req;
    req.header = bridgeHeader(cmd, "CompletionTable");
    req.acceptId = acceptIdFor(cmd);
    req.robKey = RobKey{cmd.tid, cmd.seqNum};
    req.engine = engine;
    req.resourceMask = resource_mask;
    return req;
}

CompletionUpdateReq
LpuO3Bridge::makeUpdateReq(
    const XtmO3Command &cmd, Token token,
    CompletionUpdateKind kind, LpuErrorCode errcode,
    uint64_t release_mask) const
{
    CompletionUpdateReq req;
    req.header = bridgeHeader(cmd, "CompletionTable");
    req.token = token;
    req.kind = kind;
    req.errcode = errcode;
    req.releaseMask = release_mask;
    return req;
}

CompletionUpdateReq
LpuO3Bridge::makeReleaseUpdateReq(
    const XtmO3Command &cmd, Token token, uint64_t visibility_mask,
    uint64_t reuse_mask) const
{
    auto req = makeUpdateReq(
        cmd, token, CompletionUpdateKind::ReleaseAck,
        LpuErrorCode::None, visibility_mask | reuse_mask);
    req.visibilityReleaseMask = visibility_mask;
    req.reuseReleaseMask = reuse_mask;
    return req;
}

XtmO3Response
LpuO3Bridge::acceptTcpReservationForPr2Harness(
    const XtmO3Command &cmd, CompletionEngine engine,
    uint64_t resource_mask, CompletionCommitAcceptResp *commit_out)
{
    auto reserve_req = makeReserveReq(cmd, engine, resource_mask);
    auto reserve_resp = owner.completionTable->reserveAccept(reserve_req);
    if (reserve_resp.status == LpuStatus::Stall) {
        scheduleOwnerTick();
        DPRINTF(LpuO3,
                "XTM tcp waits for CompletionTable slot "
                "[tid:%u] [sn:%llu]\n",
                cmd.tid, cmd.seqNum);
        recordRetry(cmd, XtmCommitStallReason::CompletionSlotUnavailable);
        return retryLater(XtmCommitStallReason::CompletionSlotUnavailable);
    }
    if (reserve_resp.status != LpuStatus::Accept) {
        scheduleOwnerTick();
        eraseRobKey(cmd.tid, cmd.seqNum);
        return syncFault(cmd, "XTM tcp CompletionTable reserve failed");
    }

    CompletionCommitAcceptReq commit_req;
    commit_req.header = bridgeHeader(cmd, "CompletionTable");
    commit_req.acceptId = reserve_req.acceptId;
    commit_req.robKey = reserve_req.robKey;
    commit_req.provisionalToken = reserve_resp.reservation.provisionalToken;
    commit_req.reservation = reserve_resp.reservation;
    commit_req.downstreamReservationsCommitted = true;
    commit_req.debugId = reserve_resp.debugId;

    auto commit_resp = owner.completionTable->commitAccept(commit_req);
    if (commit_resp.status != LpuStatus::Accept) {
        CompletionAbortAcceptReq abort_req;
        abort_req.header = bridgeHeader(cmd, "CompletionTable");
        abort_req.acceptId = reserve_req.acceptId;
        abort_req.robKey = reserve_req.robKey;
        abort_req.provisionalToken = reserve_resp.reservation.provisionalToken;
        abort_req.reservation = reserve_resp.reservation;
        abort_req.reason = TfeReservationAbortReason::Reject;
        abort_req.debugId = reserve_resp.debugId;
        owner.completionTable->abortAccept(abort_req);
        scheduleOwnerTick();
        eraseRobKey(cmd.tid, cmd.seqNum);
        return syncFault(cmd, "XTM tcp CompletionTable commit failed");
    }

    if (commit_out != nullptr) {
        *commit_out = commit_resp;
    }
    owner.processTick();
    return completed(commit_resp.publishedToken.bits, true);
}

XtmO3Response
LpuO3Bridge::runPr2Harness(
    const XtmO3Command &cmd, Pr2HarnessMode mode)
{
    if (mode == Pr2HarnessMode::ReturnLastDescriptorDigest) {
        auto response = completed(
            owner.tensorFrontEnd->lastAcceptedDescriptorDigest(), true);
        recordAccepted(cmd, response);
        return response;
    }

    if (mode == Pr2HarnessMode::ReserveAbort) {
        auto reserve_req = makeReserveReq(cmd, CompletionEngine::Tcp, 0);
        auto reserve_resp = owner.completionTable->reserveAccept(reserve_req);
        if (reserve_resp.status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 reserve-abort harness reserve failed");
        }

        CompletionAbortAcceptReq abort_req;
        abort_req.header = bridgeHeader(cmd, "CompletionTable");
        abort_req.acceptId = reserve_req.acceptId;
        abort_req.robKey = reserve_req.robKey;
        abort_req.provisionalToken = reserve_resp.reservation.provisionalToken;
        abort_req.reservation = reserve_resp.reservation;
        abort_req.reason = TfeReservationAbortReason::Reject;
        abort_req.debugId = reserve_resp.debugId;
        auto abort_resp = owner.completionTable->abortAccept(abort_req);
        owner.processTick();
        if (abort_resp.status != LpuStatus::Accept) {
            return syncFault(cmd, "PR2 reserve-abort harness abort failed");
        }
        auto response = completed(reserve_resp.reservation.provisionalToken.bits,
                                  true);
        recordAccepted(cmd, response);
        return response;
    }

    if (mode == Pr2HarnessMode::MissingDownstreamAck ||
        mode == Pr2HarnessMode::CommitThenAbort ||
        mode == Pr2HarnessMode::AbortThenCommit) {
        auto reserve_req = makeReserveReq(cmd, CompletionEngine::Tcp, 0);
        auto reserve_resp = owner.completionTable->reserveAccept(reserve_req);
        if (reserve_resp.status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 accept-boundary reserve failed");
        }

        CompletionCommitAcceptReq commit_req;
        commit_req.header = bridgeHeader(cmd, "CompletionTable");
        commit_req.acceptId = reserve_req.acceptId;
        commit_req.robKey = reserve_req.robKey;
        commit_req.provisionalToken =
            reserve_resp.reservation.provisionalToken;
        commit_req.reservation = reserve_resp.reservation;
        commit_req.downstreamReservationsCommitted =
            mode != Pr2HarnessMode::MissingDownstreamAck;
        commit_req.debugId = reserve_resp.debugId;

        CompletionAbortAcceptReq abort_req;
        abort_req.header = bridgeHeader(cmd, "CompletionTable");
        abort_req.acceptId = reserve_req.acceptId;
        abort_req.robKey = reserve_req.robKey;
        abort_req.provisionalToken =
            reserve_resp.reservation.provisionalToken;
        abort_req.reservation = reserve_resp.reservation;
        abort_req.reason = TfeReservationAbortReason::Reject;
        abort_req.debugId = reserve_resp.debugId;

        if (mode == Pr2HarnessMode::MissingDownstreamAck) {
            auto commit_resp = owner.completionTable->commitAccept(commit_req);
            auto abort_resp = owner.completionTable->abortAccept(abort_req);
            owner.processTick();
            if (commit_resp.status != LpuStatus::Reject ||
                abort_resp.status != LpuStatus::Accept) {
                return syncFault(
                    cmd, "PR2 missing downstream ack harness failed");
            }
        } else if (mode == Pr2HarnessMode::CommitThenAbort) {
            auto commit_resp = owner.completionTable->commitAccept(commit_req);
            auto abort_resp = owner.completionTable->abortAccept(abort_req);
            owner.processTick();
            if (commit_resp.status != LpuStatus::Accept ||
                abort_resp.status != LpuStatus::Reject) {
                return syncFault(
                    cmd, "PR2 commit-then-abort harness failed");
            }
        } else {
            auto abort_resp = owner.completionTable->abortAccept(abort_req);
            auto commit_resp = owner.completionTable->commitAccept(commit_req);
            owner.processTick();
            if (abort_resp.status != LpuStatus::Accept ||
                commit_resp.status != LpuStatus::Reject) {
                return syncFault(
                    cmd, "PR2 abort-then-commit harness failed");
            }
        }

        auto response = completed(1, true);
        recordAccepted(cmd, response);
        return response;
    }

    if (mode == Pr2HarnessMode::VisibilityReleaseBlocksTerminal) {
        auto release_req = makeReserveReq(cmd, CompletionEngine::Tcp, 0x1);
        release_req.visibilityReleaseMask = 0x1;
        release_req.reuseReleaseMask = 0x0;
        auto reserve_resp = owner.completionTable->reserveAccept(release_req);
        if (reserve_resp.status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 visibility-release reserve failed");
        }

        CompletionCommitAcceptReq commit_req;
        commit_req.header = bridgeHeader(cmd, "CompletionTable");
        commit_req.acceptId = release_req.acceptId;
        commit_req.robKey = release_req.robKey;
        commit_req.provisionalToken = reserve_resp.reservation.provisionalToken;
        commit_req.reservation = reserve_resp.reservation;
        commit_req.downstreamReservationsCommitted = true;
        commit_req.debugId = reserve_resp.debugId;
        auto commit = owner.completionTable->commitAccept(commit_req);
        if (commit.status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 visibility-release commit failed");
        }
        const Token release_token = commit.publishedToken;
        owner.processTick();

        if (owner.completionTable->tryUpdate(makeUpdateReq(
                cmd, release_token, CompletionUpdateKind::ExecDone,
                LpuErrorCode::None, 0)).status != LpuStatus::Accept ||
            owner.completionTable->tryUpdate(makeUpdateReq(
                cmd, release_token, CompletionUpdateKind::VisDoneOk,
                LpuErrorCode::None, 0)).status != LpuStatus::Reject) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 visibility-release terminal reject failed");
        }
        owner.processTick();

        CompletionQueryReq busy_req;
        busy_req.header = bridgeHeader(cmd, "CompletionTable");
        busy_req.token = release_token;
        busy_req.observeTerminal = true;
        auto busy = owner.completionTable->query(busy_req);
        if (busy.status != LpuStatus::Accept || busy.isaStateBits != 0) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 visibility-release busy proof failed");
        }
        owner.processTick();

        if (owner.completionTable->tryUpdate(makeReleaseUpdateReq(
                cmd, release_token, 0x1, 0)).status != LpuStatus::Accept ||
            owner.completionTable->tryUpdate(makeUpdateReq(
                cmd, release_token, CompletionUpdateKind::VisDoneOk,
                LpuErrorCode::None, 0)).status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 visibility-release ack terminal failed");
        }
        owner.processTick();

        CompletionQueryReq done_req = busy_req;
        auto done = owner.completionTable->query(done_req);
        auto recycle = owner.completionTable->tryRecycleObserved(release_token);
        if (done.status != LpuStatus::DoneOk || done.isaStateBits != 1 ||
            !done.observedThisCycle || recycle.status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 visibility-release observe failed");
        }
        owner.processTick();
        auto response = completed(1, true);
        recordAccepted(cmd, response);
        return response;
    }

    if (mode == Pr2HarnessMode::SplitReleaseLedger) {
        auto split_req = makeReserveReq(cmd, CompletionEngine::Tcp, 0x1);
        split_req.visibilityReleaseMask = 0x1;
        split_req.reuseReleaseMask = 0x1;
        auto reserve_resp = owner.completionTable->reserveAccept(split_req);
        if (reserve_resp.status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 split-release reserve failed");
        }

        CompletionCommitAcceptReq commit_req;
        commit_req.header = bridgeHeader(cmd, "CompletionTable");
        commit_req.acceptId = split_req.acceptId;
        commit_req.robKey = split_req.robKey;
        commit_req.provisionalToken = reserve_resp.reservation.provisionalToken;
        commit_req.reservation = reserve_resp.reservation;
        commit_req.downstreamReservationsCommitted = true;
        commit_req.debugId = reserve_resp.debugId;
        auto commit = owner.completionTable->commitAccept(commit_req);
        if (commit.status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 split-release commit failed");
        }
        const Token split_token = commit.publishedToken;
        owner.processTick();

        if (owner.completionTable->tryUpdate(makeUpdateReq(
                cmd, split_token, CompletionUpdateKind::ExecDone,
                LpuErrorCode::None, 0)).status != LpuStatus::Accept ||
            owner.completionTable->tryUpdate(makeUpdateReq(
                cmd, split_token, CompletionUpdateKind::VisDoneOk,
                LpuErrorCode::None, 0)).status != LpuStatus::Reject) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 split-release terminal reject failed");
        }
        owner.processTick();

        if (owner.completionTable->tryUpdate(makeReleaseUpdateReq(
                cmd, split_token, 0x1, 0)).status != LpuStatus::Accept ||
            owner.completionTable->tryUpdate(makeUpdateReq(
                cmd, split_token, CompletionUpdateKind::VisDoneOk,
                LpuErrorCode::None, 0)).status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 split-release visibility ack failed");
        }
        owner.processTick();

        CompletionQueryReq query_req;
        query_req.header = bridgeHeader(cmd, "CompletionTable");
        query_req.token = split_token;
        query_req.observeTerminal = true;
        auto query = owner.completionTable->query(query_req);
        auto recycle_before_reuse_release =
            owner.completionTable->tryRecycleObserved(split_token);
        if (query.status != LpuStatus::DoneOk ||
            !query.observedThisCycle ||
            recycle_before_reuse_release.status != LpuStatus::Stall) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 split-release reuse gate cleared too early");
        }
        owner.processTick();

        if (owner.completionTable->tryUpdate(makeReleaseUpdateReq(
                cmd, split_token, 0, 0x1)).status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 split-release reuse ack failed");
        }
        owner.processTick();

        CompletionQueryReq stale_req = query_req;
        auto stale = owner.completionTable->query(stale_req);
        if (stale.status != LpuStatus::Reject) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 split-release stale missing");
        }
        owner.processTick();
        auto response = completed(1, true);
        recordAccepted(cmd, response);
        return response;
    }

    if (mode == Pr2HarnessMode::ForeignReleaseOwnerRejected) {
        auto release_req = makeReserveReq(cmd, CompletionEngine::Tcp, 0x1);
        auto reserve_resp = owner.completionTable->reserveAccept(release_req);
        if (reserve_resp.status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 foreign-release-owner reserve failed");
        }

        CompletionCommitAcceptReq commit_req;
        commit_req.header = bridgeHeader(cmd, "CompletionTable");
        commit_req.acceptId = release_req.acceptId;
        commit_req.robKey = release_req.robKey;
        commit_req.provisionalToken =
            reserve_resp.reservation.provisionalToken;
        commit_req.reservation = reserve_resp.reservation;
        commit_req.downstreamReservationsCommitted = true;
        commit_req.debugId = reserve_resp.debugId;
        auto commit = owner.completionTable->commitAccept(commit_req);
        if (commit.status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 foreign-release-owner commit failed");
        }
        const Token release_token = commit.publishedToken;
        owner.processTick();

        if (owner.completionTable->tryUpdate(makeUpdateReq(
                cmd, release_token, CompletionUpdateKind::ExecDone,
                LpuErrorCode::None, 0)).status != LpuStatus::Accept ||
            owner.completionTable->tryUpdate(makeUpdateReq(
                cmd, release_token, CompletionUpdateKind::VisDoneOk,
                LpuErrorCode::None, 0)).status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 foreign-release-owner terminal update failed");
        }
        owner.processTick();

        CompletionQueryReq query_req;
        query_req.header = bridgeHeader(cmd, "CompletionTable");
        query_req.token = release_token;
        query_req.observeTerminal = true;
        auto query = owner.completionTable->query(query_req);
        auto recycle_before_release =
            owner.completionTable->tryRecycleObserved(release_token);
        if (query.status != LpuStatus::DoneOk ||
            !query.observedThisCycle ||
            recycle_before_release.status != LpuStatus::Stall) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 foreign-release-owner observe failed");
        }
        owner.processTick();

        CompletionUpdateReq foreign_release =
            makeReleaseUpdateReq(cmd, release_token, 0, 0x1);
        foreign_release.header.sourceModule = "ForeignReleaseOwner";
        if (owner.completionTable->tryUpdate(foreign_release).status !=
            LpuStatus::Reject) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 foreign-release-owner ack did not reject");
        }
        owner.processTick();

        auto recycle_after_foreign =
            owner.completionTable->tryRecycleObserved(release_token);
        if (recycle_after_foreign.status != LpuStatus::Stall) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 foreign-release-owner cleared live slot");
        }
        owner.processTick();

        if (owner.completionTable->tryUpdate(makeReleaseUpdateReq(
                cmd, release_token, 0, 0x1)).status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 foreign-release-owner valid ack failed");
        }
        owner.processTick();

        CompletionQueryReq stale_req = query_req;
        auto stale = owner.completionTable->query(stale_req);
        if (stale.status != LpuStatus::Reject) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 foreign-release-owner stale missing");
        }
        owner.processTick();
        auto response = completed(1, true);
        recordAccepted(cmd, response);
        return response;
    }

    if (mode == Pr2HarnessMode::ForeignTidRejectedToken) {
        CompletionCommitAcceptResp commit_resp;
        auto accept_resp = acceptTcpReservationForPr2Harness(
            cmd, CompletionEngine::Tcp, 0, &commit_resp);
        if (accept_resp.result != XtmO3Result::Completed) {
            return accept_resp;
        }

        const Token token = commit_resp.publishedToken;
        CompletionUpdateReq foreign_update = makeUpdateReq(
            cmd, token, CompletionUpdateKind::ExecDone,
            LpuErrorCode::None, 0);
        foreign_update.header.tid = cmd.tid + 1;
        auto rejected = owner.completionTable->tryUpdate(foreign_update);
        owner.processTick();
        if (rejected.status != LpuStatus::Reject) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 foreign-tid update did not reject");
        }

        if (owner.completionTable->tryUpdate(makeUpdateReq(
                cmd, token, CompletionUpdateKind::ExecDone,
                LpuErrorCode::None, 0)).status != LpuStatus::Accept ||
            owner.completionTable->tryUpdate(makeUpdateReq(
                cmd, token, CompletionUpdateKind::VisDoneOk,
                LpuErrorCode::None, 0)).status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 foreign-tid valid owner completion failed");
        }
        owner.processTick();
        auto response = completed(token.bits, true);
        recordAccepted(cmd, response);
        return response;
    }

    if (mode == Pr2HarnessMode::GuestVisibilityBlockedToken) {
        auto release_req = makeReserveReq(cmd, CompletionEngine::Tcp, 0x1);
        release_req.visibilityReleaseMask = 0x1;
        release_req.reuseReleaseMask = 0x0;
        auto reserve_resp = owner.completionTable->reserveAccept(release_req);
        if (reserve_resp.status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 guest visibility-release reserve failed");
        }

        CompletionCommitAcceptReq commit_req;
        commit_req.header = bridgeHeader(cmd, "CompletionTable");
        commit_req.acceptId = release_req.acceptId;
        commit_req.robKey = release_req.robKey;
        commit_req.provisionalToken =
            reserve_resp.reservation.provisionalToken;
        commit_req.reservation = reserve_resp.reservation;
        commit_req.downstreamReservationsCommitted = true;
        commit_req.debugId = reserve_resp.debugId;
        auto commit = owner.completionTable->commitAccept(commit_req);
        if (commit.status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 guest visibility-release commit failed");
        }
        const Token release_token = commit.publishedToken;
        owner.processTick();

        if (owner.completionTable->tryUpdate(makeUpdateReq(
                cmd, release_token, CompletionUpdateKind::ExecDone,
                LpuErrorCode::None, 0)).status != LpuStatus::Accept ||
            owner.completionTable->tryUpdate(makeUpdateReq(
                cmd, release_token, CompletionUpdateKind::VisDoneOk,
                LpuErrorCode::None, 0)).status != LpuStatus::Reject) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 guest visibility-release terminal reject failed");
        }
        owner.processTick();

        pr2GuestReleaseTokenBits[cmd.tid] = release_token.bits;
        auto response = completed(release_token.bits, true);
        recordAccepted(cmd, response);
        return response;
    }

    if (mode == Pr2HarnessMode::GuestVisibilityReleaseDoneOk) {
        auto token_it = pr2GuestReleaseTokenBits.find(cmd.tid);
        if (token_it == pr2GuestReleaseTokenBits.end()) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 guest visibility-release token missing");
        }
        const Token release_token{token_it->second};
        pr2GuestReleaseTokenBits.erase(token_it);

        if (owner.completionTable->tryUpdate(makeReleaseUpdateReq(
                cmd, release_token, 0x1, 0)).status != LpuStatus::Accept ||
            owner.completionTable->tryUpdate(makeUpdateReq(
                cmd, release_token, CompletionUpdateKind::VisDoneOk,
                LpuErrorCode::None, 0)).status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 guest visibility-release ack terminal failed");
        }
        owner.processTick();
        auto response = completed(1, true);
        recordAccepted(cmd, response);
        return response;
    }

    if (mode == Pr2HarnessMode::GuestReleaseReuse) {
        auto token_it = pr2GuestReleaseTokenBits.find(cmd.tid);
        if (token_it == pr2GuestReleaseTokenBits.end()) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 guest release-reuse token missing");
        }
        const Token release_token{token_it->second};
        pr2GuestReleaseTokenBits.erase(token_it);

        if (owner.completionTable->tryUpdate(makeReleaseUpdateReq(
                cmd, release_token, 0, 0x1)).status != LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 guest release-reuse ack failed");
        }
        owner.processTick();

        CompletionCommitAcceptResp second_commit_resp;
        auto second_accept_resp = acceptTcpReservationForPr2Harness(
            cmd, CompletionEngine::Tcp, 0, &second_commit_resp);
        if (second_accept_resp.result != XtmO3Result::Completed ||
            second_commit_resp.publishedToken.bits == release_token.bits) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 guest release-reuse second token failed");
        }
        auto response = completed(second_commit_resp.publishedToken.bits, true);
        recordAccepted(cmd, response);
        return response;
    }

    const uint64_t resource_mask =
        (mode == Pr2HarnessMode::ReleaseGated ||
         mode == Pr2HarnessMode::ObserveThenReleaseReuse ||
         mode == Pr2HarnessMode::DoneErrObserveThenReleaseReuse ||
         mode == Pr2HarnessMode::GuestObserveReleaseDoneOk ||
         mode == Pr2HarnessMode::GuestObserveReleaseDoneErr) ? 0x1 : 0;
    CompletionCommitAcceptResp commit_resp;
    auto accept_resp = acceptTcpReservationForPr2Harness(
        cmd, CompletionEngine::Tcp, resource_mask, &commit_resp);
    if (accept_resp.result != XtmO3Result::Completed) {
        return accept_resp;
    }

    const Token token = commit_resp.publishedToken;
    auto update = [this, &cmd, token](
        CompletionUpdateKind kind, LpuErrorCode errcode = LpuErrorCode::None,
        uint64_t release_mask = 0) {
        return owner.completionTable->tryUpdate(
            makeUpdateReq(cmd, token, kind, errcode, release_mask));
    };

    switch (mode) {
      case Pr2HarnessMode::DoneOk:
        if (update(CompletionUpdateKind::ExecDone).status !=
            LpuStatus::Accept ||
            update(CompletionUpdateKind::VisDoneOk).status !=
            LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 done-ok harness update failed");
        }
        owner.processTick();
        break;
      case Pr2HarnessMode::ExecDoneOnly:
        if (update(CompletionUpdateKind::ExecDone).status !=
            LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 exec-done harness update failed");
        }
        owner.processTick();
        break;
      case Pr2HarnessMode::DoneErr:
        if (update(CompletionUpdateKind::RuntimeErrorPendingVis,
                   LpuErrorCode::AsyncRuntimeFault).status !=
            LpuStatus::Accept ||
            update(CompletionUpdateKind::VisDoneErr,
                   LpuErrorCode::AsyncRuntimeFault).status !=
            LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 done-err harness update failed");
        }
        owner.processTick();
        break;
      case Pr2HarnessMode::DoneErrDoubleObserver:
        if (update(CompletionUpdateKind::RuntimeErrorPendingVis,
                   LpuErrorCode::AsyncRuntimeFault).status !=
            LpuStatus::Accept ||
            update(CompletionUpdateKind::VisDoneErr,
                   LpuErrorCode::AsyncRuntimeFault).status !=
            LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 done-err double-observer update failed");
        }
        owner.processTick();
        {
            CompletionQueryReq first_req;
            first_req.header = bridgeHeader(cmd, "CompletionTable");
            first_req.token = token;
            first_req.observeTerminal = true;
            auto first = owner.completionTable->query(first_req);

            CompletionQueryReq second_req = first_req;
            auto second = owner.completionTable->query(second_req);
            auto recycle = owner.completionTable->tryRecycleObserved(token);
            const RegVal expected = static_cast<RegVal>(2) |
                (static_cast<RegVal>(LpuErrorCode::AsyncRuntimeFault)
                 << tqueryErrcodeShift);
            if (first.status != LpuStatus::DoneErr ||
                second.status != LpuStatus::DoneErr ||
                tqueryStatusWord(first) != expected ||
                tqueryStatusWord(second) != expected ||
                first.errcode != LpuErrorCode::AsyncRuntimeFault ||
                second.errcode != LpuErrorCode::AsyncRuntimeFault ||
                !first.observedThisCycle ||
                second.observedThisCycle ||
                recycle.status != LpuStatus::Accept) {
                scheduleOwnerTick();
                return syncFault(
                    cmd, "PR2 done-err double-observer failed");
            }
            owner.processTick();
            auto response = completed(expected, true);
            recordAccepted(cmd, response);
            return response;
        }
      case Pr2HarnessMode::ReleaseGated:
        if (update(CompletionUpdateKind::ExecDone).status !=
            LpuStatus::Accept ||
            owner.completionTable->tryUpdate(makeReleaseUpdateReq(
                cmd, token, 0, resource_mask)).status != LpuStatus::Accept ||
            update(CompletionUpdateKind::VisDoneOk).status !=
            LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 release-gated harness update failed");
        }
        owner.processTick();
        break;
      case Pr2HarnessMode::ObserveThenReleaseReuse:
        if (update(CompletionUpdateKind::ExecDone).status !=
            LpuStatus::Accept ||
            update(CompletionUpdateKind::VisDoneOk).status !=
            LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 observe-then-release update failed");
        }
        owner.processTick();
        {
            CompletionQueryReq query_req;
            query_req.header = bridgeHeader(cmd, "CompletionTable");
            query_req.token = token;
            query_req.observeTerminal = true;
            auto query = owner.completionTable->query(query_req);
            auto recycle_before_release =
                owner.completionTable->tryRecycleObserved(token);
            if (query.status != LpuStatus::DoneOk ||
                query.isaStateBits != 1 ||
                !query.observedThisCycle) {
                scheduleOwnerTick();
                return syncFault(
                    cmd, "PR2 observe-then-release observe failed");
            }
            if (recycle_before_release.status != LpuStatus::Stall) {
                scheduleOwnerTick();
                return syncFault(
                    cmd, "PR2 observe-then-release stall missing");
            }
            owner.processTick();
            if (owner.completionTable->tryUpdate(makeReleaseUpdateReq(
                    cmd, token, 0, resource_mask)).status !=
                LpuStatus::Accept) {
                scheduleOwnerTick();
                return syncFault(
                    cmd, "PR2 observe-then-release ack failed");
            }
            owner.processTick();
            CompletionQueryReq stale_req;
            stale_req.header = bridgeHeader(cmd, "CompletionTable");
            stale_req.token = token;
            stale_req.observeTerminal = true;
            auto stale = owner.completionTable->query(stale_req);
            if (stale.status != LpuStatus::Reject) {
                scheduleOwnerTick();
                return syncFault(
                    cmd, "PR2 observe-then-release stale missing");
            }
            owner.processTick();

            CompletionCommitAcceptResp second_commit_resp;
            auto second_accept_resp = acceptTcpReservationForPr2Harness(
                cmd, CompletionEngine::Tcp, 0, &second_commit_resp);
            if (second_accept_resp.result != XtmO3Result::Completed ||
                second_commit_resp.publishedToken.bits == token.bits) {
                scheduleOwnerTick();
                return syncFault(
                    cmd, "PR2 observe-then-release reuse failed");
            }
            auto response = completed(1, true);
            recordAccepted(cmd, response);
            return response;
        }
      case Pr2HarnessMode::DoneErrObserveThenReleaseReuse:
        if (update(CompletionUpdateKind::RuntimeErrorPendingVis,
                   LpuErrorCode::AsyncRuntimeFault).status !=
                LpuStatus::Accept ||
            update(CompletionUpdateKind::VisDoneErr,
                   LpuErrorCode::AsyncRuntimeFault).status !=
                LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 done-err observe-then-release update failed");
        }
        owner.processTick();
        {
            CompletionQueryReq query_req;
            query_req.header = bridgeHeader(cmd, "CompletionTable");
            query_req.token = token;
            query_req.observeTerminal = false;
            auto first = owner.completionTable->query(query_req);

            CompletionQueryReq observe_req = query_req;
            observe_req.observeTerminal = true;
            auto second = owner.completionTable->query(observe_req);
            auto recycle_before_release =
                owner.completionTable->tryRecycleObserved(token);
            if (first.status != LpuStatus::DoneErr ||
                second.status != LpuStatus::DoneErr ||
                first.errcode != LpuErrorCode::AsyncRuntimeFault ||
                second.errcode != LpuErrorCode::AsyncRuntimeFault ||
                !second.observedThisCycle ||
                recycle_before_release.status != LpuStatus::Stall) {
                scheduleOwnerTick();
                return syncFault(
                    cmd, "PR2 done-err observe-then-release observe failed");
            }
            owner.processTick();
            if (owner.completionTable->tryUpdate(makeReleaseUpdateReq(
                    cmd, token, 0, resource_mask)).status !=
                LpuStatus::Accept) {
                scheduleOwnerTick();
                return syncFault(
                    cmd, "PR2 done-err observe-then-release ack failed");
            }
            owner.processTick();

            CompletionQueryReq stale_req = query_req;
            stale_req.observeTerminal = true;
            auto stale = owner.completionTable->query(stale_req);
            if (stale.status != LpuStatus::Reject) {
                scheduleOwnerTick();
                return syncFault(
                    cmd, "PR2 done-err observe-then-release stale missing");
            }
            owner.processTick();

            CompletionCommitAcceptResp second_commit_resp;
            auto second_accept_resp = acceptTcpReservationForPr2Harness(
                cmd, CompletionEngine::Tcp, 0, &second_commit_resp);
            if (second_accept_resp.result != XtmO3Result::Completed ||
                second_commit_resp.publishedToken.bits == token.bits) {
                scheduleOwnerTick();
                return syncFault(
                    cmd, "PR2 done-err observe-then-release reuse failed");
            }
            auto response = completed(
                static_cast<RegVal>(2) |
                (static_cast<RegVal>(LpuErrorCode::AsyncRuntimeFault)
                 << tqueryErrcodeShift),
                true);
            recordAccepted(cmd, response);
            return response;
        }
      case Pr2HarnessMode::GuestObserveReleaseDoneOk:
        if (update(CompletionUpdateKind::ExecDone).status !=
                LpuStatus::Accept ||
            update(CompletionUpdateKind::VisDoneOk).status !=
                LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 guest observe-release done-ok update failed");
        }
        owner.processTick();
        pr2GuestReleaseTokenBits[cmd.tid] = token.bits;
        break;
      case Pr2HarnessMode::GuestObserveReleaseDoneErr:
        if (update(CompletionUpdateKind::RuntimeErrorPendingVis,
                   LpuErrorCode::AsyncRuntimeFault).status !=
                LpuStatus::Accept ||
            update(CompletionUpdateKind::VisDoneErr,
                   LpuErrorCode::AsyncRuntimeFault).status !=
                LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(
                cmd, "PR2 guest observe-release done-err update failed");
        }
        owner.processTick();
        pr2GuestReleaseTokenBits[cmd.tid] = token.bits;
        break;
      case Pr2HarnessMode::GuestReleaseReuse:
        break;
      case Pr2HarnessMode::DirectVisDoneOk:
        if (update(CompletionUpdateKind::VisDoneOk).status !=
            LpuStatus::Reject) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 direct vis-done-ok harness failed");
        }
        owner.processTick();
        break;
      case Pr2HarnessMode::DoubleObserver:
        if (update(CompletionUpdateKind::ExecDone).status !=
            LpuStatus::Accept ||
            update(CompletionUpdateKind::VisDoneOk).status !=
            LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 double-observer update failed");
        }
        owner.processTick();
        {
            CompletionQueryReq first_req;
            first_req.header = bridgeHeader(cmd, "CompletionTable");
            first_req.token = token;
            first_req.observeTerminal = true;
            auto first = owner.completionTable->query(first_req);

            CompletionQueryReq second_req = first_req;
            auto second = owner.completionTable->query(second_req);
            auto recycle = owner.completionTable->tryRecycleObserved(token);
            if (first.status != LpuStatus::DoneOk ||
                second.status != LpuStatus::DoneOk ||
                first.isaStateBits != second.isaStateBits ||
                first.isaStateBits != 1 ||
                !first.observedThisCycle ||
                second.observedThisCycle ||
                recycle.status != LpuStatus::Accept) {
                scheduleOwnerTick();
                return syncFault(
                    cmd, "PR2 double-observer collapse failed");
            }
            owner.processTick();
            auto response = completed(1, true);
            recordAccepted(cmd, response);
            return response;
        }
      case Pr2HarnessMode::TerrStickySuppressed:
        {
            CompletionCommitAcceptResp second_commit_resp;
            auto second_accept_resp = acceptTcpReservationForPr2Harness(
                cmd, CompletionEngine::Tcp, 0, &second_commit_resp);
            if (second_accept_resp.result != XtmO3Result::Completed) {
                return second_accept_resp;
            }
            const Token second_token = second_commit_resp.publishedToken;
            if (update(CompletionUpdateKind::RuntimeErrorPendingVis,
                       LpuErrorCode::AsyncRuntimeFault).status !=
                LpuStatus::Accept ||
                update(CompletionUpdateKind::VisDoneErr,
                       LpuErrorCode::AsyncRuntimeFault).status !=
                LpuStatus::Accept ||
                owner.completionTable->tryUpdate(makeUpdateReq(
                    cmd, second_token,
                    CompletionUpdateKind::RuntimeErrorPendingVis,
                    LpuErrorCode::AsyncRuntimeFault, 0)).status !=
                LpuStatus::Accept ||
                owner.completionTable->tryUpdate(makeUpdateReq(
                    cmd, second_token, CompletionUpdateKind::VisDoneErr,
                    LpuErrorCode::AsyncRuntimeFault, 0)).status !=
                LpuStatus::Accept) {
                scheduleOwnerTick();
                return syncFault(cmd, "PR2 terr sticky harness failed");
            }
            owner.processTick();
            auto response = completed(token.bits, true);
            recordAccepted(cmd, response);
            return response;
        }
      case Pr2HarnessMode::ForeignContextRejected:
        {
            CompletionQueryReq foreign_query;
            foreign_query.header = bridgeHeader(cmd, "CompletionTable");
            foreign_query.header.contextId = cmd.contextId + 1;
            foreign_query.token = token;
            foreign_query.observeTerminal = true;
            auto rejected = owner.completionTable->query(foreign_query);
            owner.processTick();
            if (rejected.status != LpuStatus::Reject) {
                scheduleOwnerTick();
                return syncFault(
                    cmd, "PR2 foreign-context query did not reject");
            }

            if (update(CompletionUpdateKind::ExecDone).status !=
                LpuStatus::Accept ||
                update(CompletionUpdateKind::VisDoneOk).status !=
                LpuStatus::Accept) {
                scheduleOwnerTick();
                return syncFault(
                    cmd, "PR2 foreign-context terminal update failed");
            }
            owner.processTick();

            CompletionQueryReq valid_query;
            valid_query.header = bridgeHeader(cmd, "CompletionTable");
            valid_query.token = token;
            valid_query.observeTerminal = true;
            auto done = owner.completionTable->query(valid_query);
            auto recycle = owner.completionTable->tryRecycleObserved(token);
            if (done.status != LpuStatus::DoneOk ||
                !done.observedThisCycle ||
                recycle.status != LpuStatus::Accept) {
                scheduleOwnerTick();
                return syncFault(
                    cmd, "PR2 foreign-context valid owner mutated");
            }
            owner.processTick();
            auto response = completed(1, true);
            recordAccepted(cmd, response);
            return response;
        }
      case Pr2HarnessMode::TerrOwnerFromAcceptedSlot:
        {
            CompletionUpdateReq runtime_req = makeUpdateReq(
                cmd, token, CompletionUpdateKind::RuntimeErrorPendingVis,
                LpuErrorCode::AsyncRuntimeFault, 0);
            runtime_req.header.tid = InvalidThreadID;
            runtime_req.header.contextId = InvalidContextID;
            CompletionUpdateReq vis_req = makeUpdateReq(
                cmd, token, CompletionUpdateKind::VisDoneErr,
                LpuErrorCode::AsyncRuntimeFault, 0);
            vis_req.header.tid = InvalidThreadID;
            vis_req.header.contextId = InvalidContextID;
            if (owner.completionTable->tryUpdate(runtime_req).status !=
                    LpuStatus::Accept ||
                owner.completionTable->tryUpdate(vis_req).status !=
                    LpuStatus::Accept) {
                scheduleOwnerTick();
                return syncFault(
                    cmd, "PR2 terr owner wildcard update failed");
            }
            owner.processTick();

            CompletionCommitAcceptResp second_commit_resp;
            auto second_accept_resp = acceptTcpReservationForPr2Harness(
                cmd, CompletionEngine::Tcp, 0, &second_commit_resp);
            if (second_accept_resp.result != XtmO3Result::Completed) {
                return second_accept_resp;
            }
            const Token second_token = second_commit_resp.publishedToken;
            CompletionUpdateReq second_runtime = makeUpdateReq(
                cmd, second_token,
                CompletionUpdateKind::RuntimeErrorPendingVis,
                LpuErrorCode::AsyncRuntimeFault, 0);
            second_runtime.header.tid = InvalidThreadID;
            second_runtime.header.contextId = InvalidContextID;
            CompletionUpdateReq second_vis = makeUpdateReq(
                cmd, second_token, CompletionUpdateKind::VisDoneErr,
                LpuErrorCode::AsyncRuntimeFault, 0);
            second_vis.header.tid = InvalidThreadID;
            second_vis.header.contextId = InvalidContextID;
            if (owner.completionTable->tryUpdate(second_runtime).status !=
                    LpuStatus::Accept ||
                owner.completionTable->tryUpdate(second_vis).status !=
                    LpuStatus::Accept) {
                scheduleOwnerTick();
                return syncFault(
                    cmd, "PR2 terr owner second wildcard update failed");
            }
            owner.processTick();
            if (!owner.completionTable->hasTerrStickyForThread(cmd.tid) ||
                !owner.completionTable->hasTerrMirrorEventForThread(cmd.tid) ||
                owner.completionTable->hasTerrStickyForThread(
                    InvalidThreadID) ||
                owner.completionTable->hasTerrMirrorEventForThread(
                    InvalidThreadID)) {
                scheduleOwnerTick();
                return syncFault(
                    cmd, "PR2 terr owner did not follow accepted slot");
            }
            auto response = completed(token.bits, true);
            recordAccepted(cmd, response);
            return response;
        }
      case Pr2HarnessMode::TwaitDoneOk:
        if (update(CompletionUpdateKind::ExecDone).status !=
            LpuStatus::Accept ||
            update(CompletionUpdateKind::VisDoneOk).status !=
            LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 twait done-ok update failed");
        }
        owner.processTick();
        {
            CompletionWaitReq wait_req;
            wait_req.header = bridgeHeader(cmd, "CompletionTable");
            wait_req.token = token;
            auto wait = owner.completionTable->wait(wait_req);
            auto recycle = owner.completionTable->tryRecycleObserved(token);
            if (wait.status != LpuStatus::DoneOk ||
                wait.isaStateBits != 1 ||
                !wait.observedThisCycle ||
                recycle.status != LpuStatus::Accept) {
                scheduleOwnerTick();
                return syncFault(cmd, "PR2 twait done-ok harness failed");
            }
            owner.processTick();
            auto response = completed(1, true);
            recordAccepted(cmd, response);
            return response;
        }
      case Pr2HarnessMode::StaleAfterReuse:
        if (update(CompletionUpdateKind::ExecDone).status !=
            LpuStatus::Accept ||
            update(CompletionUpdateKind::VisDoneOk).status !=
            LpuStatus::Accept) {
            scheduleOwnerTick();
            return syncFault(cmd, "PR2 stale-after-reuse update failed");
        }
        owner.processTick();
        {
            CompletionQueryReq query_req;
            query_req.header = bridgeHeader(cmd, "CompletionTable");
            query_req.token = token;
            query_req.observeTerminal = true;
            auto query = owner.completionTable->query(query_req);
            auto recycle = owner.completionTable->tryRecycleObserved(token);
            if (query.status != LpuStatus::DoneOk ||
                recycle.status != LpuStatus::Accept) {
                scheduleOwnerTick();
                return syncFault(cmd, "PR2 stale-after-reuse recycle failed");
            }
            owner.processTick();
            CompletionQueryReq stale_req = query_req;
            auto stale = owner.completionTable->query(stale_req);
            if (stale.status != LpuStatus::Reject) {
                scheduleOwnerTick();
                return syncFault(cmd, "PR2 stale-after-reuse reject failed");
            }
            owner.processTick();
            auto response = completed(1, true);
            recordAccepted(cmd, response);
            return response;
        }
      case Pr2HarnessMode::None:
      case Pr2HarnessMode::ReserveAbort:
      case Pr2HarnessMode::MissingDownstreamAck:
      case Pr2HarnessMode::CommitThenAbort:
      case Pr2HarnessMode::AbortThenCommit:
      case Pr2HarnessMode::VisibilityReleaseBlocksTerminal:
      case Pr2HarnessMode::SplitReleaseLedger:
      case Pr2HarnessMode::ForeignTidRejectedToken:
      case Pr2HarnessMode::GuestVisibilityBlockedToken:
      case Pr2HarnessMode::GuestVisibilityReleaseDoneOk:
      case Pr2HarnessMode::ForeignReleaseOwnerRejected:
      case Pr2HarnessMode::ReturnLastDescriptorDigest:
        break;
    }

    auto response = completed(token.bits, true);
    recordAccepted(cmd, response);
    return response;
}

LpuO3Bridge::XtmAttemptRecord &
LpuO3Bridge::recordAttempt(const XtmO3Command &cmd)
{
    const RobKey key{cmd.tid, cmd.seqNum};
    auto [it, inserted] = attempts.emplace(key, XtmAttemptRecord{});

    if (inserted) {
        it->second.command = cmd;
        it->second.opcode = cmd.opcode;
        it->second.firstTick = curTick();
        it->second.hasCommand = true;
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
    owner.stats.recordRobHeadRetry(cmd, stall_reason);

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
    recordAccepted(cmd, resp, Token{});
}

void
LpuO3Bridge::recordAccepted(
    const XtmO3Command &cmd, const XtmO3Response &resp, Token token)
{
    auto &record = recordAttempt(cmd);
    record.accepted = true;
    owner.stats.recordO3Accept(cmd, token);
    acceptedResponses[{cmd.tid, cmd.seqNum}] = resp;
}

XtmO3Response
LpuO3Bridge::syncFault(const XtmO3Command &cmd, const std::string &reason)
{
    owner.stats.recordSyncReject(cmd);
    return makeSyncFault(cmd, reason);
}

void
LpuO3Bridge::eraseRobKey(ThreadID tid, InstSeqNum seq_num)
{
    const RobKey key{tid, seq_num};
    attempts.erase(key);
    acceptedResponses.erase(key);
}

bool
LpuO3Bridge::hasSerializableState() const
{
    return !acceptedResponses.empty() || !pr2GuestReleaseTokenBits.empty();
}

void
LpuO3Bridge::serialize(CheckpointOut &cp) const
{
    std::vector<uint64_t> responseTids;
    std::vector<uint64_t> responseSeqNums;
    std::vector<uint64_t> responseResults;
    std::vector<uint64_t> responseRdValues;
    std::vector<uint64_t> responseWritesRd;
    std::vector<uint64_t> responseStallReasons;
    std::vector<uint64_t> responseRetryAfters;
    std::vector<uint64_t> guestReleaseTids;
    std::vector<uint64_t> guestReleaseTokens;

    for (const auto &[key, response] : acceptedResponses) {
        responseTids.push_back(key.tid);
        responseSeqNums.push_back(key.seqNum);
        responseResults.push_back(static_cast<uint64_t>(response.result));
        responseRdValues.push_back(response.rdValue);
        responseWritesRd.push_back(response.writesRd);
        responseStallReasons.push_back(
            static_cast<uint64_t>(response.stallReason));
        responseRetryAfters.push_back(response.retryAfter);
    }
    for (const auto &[tid, token] : pr2GuestReleaseTokenBits) {
        guestReleaseTids.push_back(tid);
        guestReleaseTokens.push_back(token);
    }

    const uint64_t responseCount = acceptedResponses.size();
    const uint64_t guestReleaseCount = pr2GuestReleaseTokenBits.size();
    paramOut(cp, "o3BridgeAcceptedResponseCount", responseCount);
    arrayParamOut(cp, "o3BridgeAcceptedTid", responseTids);
    arrayParamOut(cp, "o3BridgeAcceptedSeqNum", responseSeqNums);
    arrayParamOut(cp, "o3BridgeAcceptedResult", responseResults);
    arrayParamOut(cp, "o3BridgeAcceptedRdValue", responseRdValues);
    arrayParamOut(cp, "o3BridgeAcceptedWritesRd", responseWritesRd);
    arrayParamOut(cp, "o3BridgeAcceptedStallReason", responseStallReasons);
    arrayParamOut(cp, "o3BridgeAcceptedRetryAfter", responseRetryAfters);
    paramOut(cp, "o3BridgePr2GuestReleaseTokenCount", guestReleaseCount);
    arrayParamOut(cp, "o3BridgePr2GuestReleaseTid", guestReleaseTids);
    arrayParamOut(cp, "o3BridgePr2GuestReleaseToken", guestReleaseTokens);
}

void
LpuO3Bridge::unserialize(CheckpointIn &cp)
{
    uint64_t responseCount = 0;
    std::vector<uint64_t> responseTids;
    std::vector<uint64_t> responseSeqNums;
    std::vector<uint64_t> responseResults;
    std::vector<uint64_t> responseRdValues;
    std::vector<uint64_t> responseWritesRd;
    std::vector<uint64_t> responseStallReasons;
    std::vector<uint64_t> responseRetryAfters;
    uint64_t guestReleaseCount = 0;
    std::vector<uint64_t> guestReleaseTids;
    std::vector<uint64_t> guestReleaseTokens;

    paramIn(cp, "o3BridgeAcceptedResponseCount", responseCount);
    arrayParamIn(cp, "o3BridgeAcceptedTid", responseTids);
    arrayParamIn(cp, "o3BridgeAcceptedSeqNum", responseSeqNums);
    arrayParamIn(cp, "o3BridgeAcceptedResult", responseResults);
    arrayParamIn(cp, "o3BridgeAcceptedRdValue", responseRdValues);
    arrayParamIn(cp, "o3BridgeAcceptedWritesRd", responseWritesRd);
    arrayParamIn(cp, "o3BridgeAcceptedStallReason", responseStallReasons);
    arrayParamIn(cp, "o3BridgeAcceptedRetryAfter", responseRetryAfters);
    if (optParamIn(
            cp, "o3BridgePr2GuestReleaseTokenCount",
            guestReleaseCount, false)) {
        arrayParamIn(cp, "o3BridgePr2GuestReleaseTid", guestReleaseTids);
        arrayParamIn(cp, "o3BridgePr2GuestReleaseToken", guestReleaseTokens);
    }

    fatal_if(responseTids.size() != responseCount ||
             responseSeqNums.size() != responseCount ||
             responseResults.size() != responseCount ||
             responseRdValues.size() != responseCount ||
             responseWritesRd.size() != responseCount ||
             responseStallReasons.size() != responseCount ||
             responseRetryAfters.size() != responseCount,
             "LpuO3Bridge checkpoint accepted response arrays have "
             "inconsistent sizes\n");
    fatal_if(guestReleaseTids.size() != guestReleaseCount ||
             guestReleaseTokens.size() != guestReleaseCount,
             "LpuO3Bridge checkpoint guest release token arrays have "
             "inconsistent sizes\n");

    attempts.clear();
    acceptedResponses.clear();
    pr2GuestReleaseTokenBits.clear();
    for (uint64_t i = 0; i < responseCount; ++i) {
        RobKey key{
            static_cast<ThreadID>(responseTids[i]),
            static_cast<InstSeqNum>(responseSeqNums[i])};
        XtmO3Response response;
        response.result = static_cast<XtmO3Result>(responseResults[i]);
        response.rdValue = responseRdValues[i];
        response.writesRd = responseWritesRd[i] != 0;
        response.stallReason =
            static_cast<XtmCommitStallReason>(responseStallReasons[i]);
        response.retryAfter = responseRetryAfters[i];
        acceptedResponses[key] = response;

        XtmAttemptRecord record;
        record.firstTick = curTick();
        record.lastTick = curTick();
        record.accepted = true;
        attempts[key] = record;
    }
    for (uint64_t i = 0; i < guestReleaseCount; ++i) {
        pr2GuestReleaseTokenBits[static_cast<ThreadID>(guestReleaseTids[i])] =
            guestReleaseTokens[i];
    }
}

void
LpuO3Bridge::squashYoungerThan(
    ThreadID tid, InstSeqNum seq_num, uint64_t squashed_xtm)
{
    if (squashed_xtm != 0) {
        DPRINTF(LpuO3,
                "O3 squash removed %llu younger XTM dyninst(s) "
                "[tid:%u] [sn>%llu]\n",
                static_cast<unsigned long long>(squashed_xtm),
                tid, seq_num);
    }

    for (auto it = attempts.begin(); it != attempts.end();) {
        const auto key = it->first;
        auto &record = it->second;

        if (key.tid == tid && key.seqNum > seq_num) {
            const bool accepted = record.accepted ||
                acceptedResponses.find(key) != acceptedResponses.end();

            if (accepted) {
                DPRINTF(LpuO3,
                        "XTM post-accept younger squash drops local cache "
                        "[tid:%u] [sn:%llu]\n",
                        key.tid, key.seqNum);
                acceptedResponses.erase(key);
            } else {
                if (record.hasCommand) {
                    owner.stats.recordPreAcceptSquash(record.command);
                } else {
                    owner.stats.recordPreAcceptSquash();
                }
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
    owner.stats.recordO3CommitAttempt(cmd);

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
        {
            TAddrAllocReq req;
            req.header = bridgeHeader(cmd, "TAddrTable");
            req.requestWord = cmd.rs1;
            auto alloc_resp = owner.taddrTable->tryAllocAtRobHead(req);

            if (alloc_resp.status == LpuStatus::Stall) {
                const auto stall_reason = taddrStallReason(alloc_resp.header);
                scheduleOwnerTick();
                recordRetry(cmd, stall_reason);
                return retryLater(stall_reason);
            }
            if (alloc_resp.status != LpuStatus::Accept) {
                scheduleOwnerTick();
                eraseRobKey(cmd.tid, cmd.seqNum);
                return syncFault(cmd, "XTM talloc TAddrTable accept failed");
            }

            owner.processTick();
            DPRINTF(LpuO3,
                    "XTM talloc accepted taddr %#x [tid:%u] [sn:%llu]\n",
                    alloc_resp.taddr.bits, cmd.tid, cmd.seqNum);
            auto response = completed(alloc_resp.taddr.bits, true);
            recordAccepted(cmd, response);
            return response;
        }

      case XtmOpcode::TfenceDesc:
        {
            TensorFrontEndFenceReq fence_req;
            fence_req.header = bridgeHeader(cmd, "TensorFrontEnd");
            fence_req.robKey = RobKey{cmd.tid, cmd.seqNum};
            auto tfe_resp = owner.tensorFrontEnd->acceptTfenceDesc(fence_req);
            if (tfe_resp.status == LpuStatus::Stall) {
                const auto stall_reason = tfeStallReason(tfe_resp);
                scheduleOwnerTick();
                recordRetry(cmd, stall_reason);
                return retryLater(stall_reason);
            }
            if (tfe_resp.status != LpuStatus::Accept) {
                scheduleOwnerTick();
                eraseRobKey(cmd.tid, cmd.seqNum);
                return syncFault(
                    cmd, "XTM tfence.desc TensorFrontEnd accept failed");
            }
            DPRINTF(LpuO3,
                    "XTM tfence.desc accepted by TensorFrontEnd "
                    "[tid:%u] [sn:%llu]\n",
                    cmd.tid, cmd.seqNum);
            auto response = completed();
            recordAccepted(cmd, response);
            return response;
        }

      case XtmOpcode::Tcp:
        {
            if (auto mode = pr2HarnessMode(cmd.rs1);
                mode != Pr2HarnessMode::None) {
                return runPr2Harness(cmd, mode);
            }

            TensorFrontEndTcpReq tfe_req;
            tfe_req.header = bridgeHeader(cmd, "TensorFrontEnd");
            tfe_req.header.debugId.descriptorId = cmd.rs1;
            tfe_req.robKey = RobKey{cmd.tid, cmd.seqNum};
            tfe_req.engine = CompletionEngine::Tcp;
            tfe_req.resourceMask = 0;
            tfe_req.o3.descriptorWord = cmd.rs1;
            tfe_req.o3.rs2 = cmd.rs2;
            tfe_req.o3.rs3 = cmd.rs3;
            tfe_req.o3.rawInst = cmd.rawInst;
            tfe_req.o3.pc = cmd.pc;
            tfe_req.o3.contextId = cmd.contextId;
            tfe_req.descriptorSnapshotRef.typedHandle = cmd.rs1;
            auto tfe_resp = owner.tensorFrontEnd->acceptTcp(tfe_req);

            if (tfe_resp.status == LpuStatus::Stall) {
                const auto stall_reason = tfeStallReason(tfe_resp);
                scheduleOwnerTick();
                DPRINTF(LpuO3,
                        "XTM tcp waits for TensorFrontEnd accept bundle "
                        "[tid:%u] [sn:%llu]\n",
                        cmd.tid, cmd.seqNum);
                recordRetry(cmd, stall_reason);
                return retryLater(stall_reason);
            }

            if (tfe_resp.status != LpuStatus::Accept) {
                scheduleOwnerTick();
                eraseRobKey(cmd.tid, cmd.seqNum);
                return syncFault(cmd, "XTM tcp TensorFrontEnd accept failed");
            }

            owner.processTick();
            auto publish_resp = owner.tensorFrontEnd->finalizePublishedTcp(
                tfe_req, tfe_resp.publishedToken);
            if (publish_resp.status == LpuStatus::Stall) {
                const auto stall_reason = tfeStallReason(publish_resp);
                scheduleOwnerTick();
                DPRINTF(LpuO3,
                        "XTM tcp waits for TensorFrontEnd publish boundary "
                        "[tid:%u] [sn:%llu]\n",
                        cmd.tid, cmd.seqNum);
                recordRetry(cmd, stall_reason);
                return retryLater(stall_reason);
            }
            if (publish_resp.status != LpuStatus::Accept) {
                scheduleOwnerTick();
                eraseRobKey(cmd.tid, cmd.seqNum);
                return syncFault(cmd, "XTM tcp TensorFrontEnd publish failed");
            }

            scheduleOwnerTick();
            DPRINTF(LpuO3,
                    "XTM tcp accepted with TensorFrontEnd token %#llx "
                    "[tid:%u] [sn:%llu]\n",
                    static_cast<unsigned long long>(
                        publish_resp.publishedToken.bits),
                    cmd.tid, cmd.seqNum);
            auto response = completed(publish_resp.publishedToken.bits, true);
            recordAccepted(cmd, response, publish_resp.publishedToken);
            return response;
        }

      case XtmOpcode::TmmaLaunch:
        {
            TensorFrontEndMmaReq tfe_req;
            tfe_req.header = bridgeHeader(cmd, "TensorFrontEnd");
            tfe_req.header.debugId.descriptorId = cmd.rs1;
            tfe_req.robKey = RobKey{cmd.tid, cmd.seqNum};
            tfe_req.engine = CompletionEngine::Mma;
            tfe_req.resourceMask = 0;
            tfe_req.o3.descriptorWord = cmd.rs1;
            tfe_req.o3.rs2 = cmd.rs2;
            tfe_req.o3.rs3 = cmd.rs3;
            tfe_req.o3.rawInst = cmd.rawInst;
            tfe_req.o3.pc = cmd.pc;
            tfe_req.o3.contextId = cmd.contextId;
            tfe_req.descriptorSnapshotRef.typedHandle = cmd.rs1;
            auto tfe_resp = owner.tensorFrontEnd->acceptMma(tfe_req);

            if (tfe_resp.status == LpuStatus::Stall) {
                const auto stall_reason = tfeStallReason(tfe_resp);
                scheduleOwnerTick();
                DPRINTF(LpuO3,
                        "XTM tmma.launch waits for TensorFrontEnd accept "
                        "bundle [tid:%u] [sn:%llu]\n",
                        cmd.tid, cmd.seqNum);
                recordRetry(cmd, stall_reason);
                return retryLater(stall_reason);
            }

            if (tfe_resp.status != LpuStatus::Accept) {
                scheduleOwnerTick();
                eraseRobKey(cmd.tid, cmd.seqNum);
                return syncFault(
                    cmd, "XTM tmma.launch TensorFrontEnd accept failed");
            }

            owner.processTick();
            auto publish_resp = owner.tensorFrontEnd->finalizePublishedMma(
                tfe_req, tfe_resp.publishedToken);
            if (publish_resp.status == LpuStatus::Stall) {
                const auto stall_reason = tfeStallReason(publish_resp);
                scheduleOwnerTick();
                DPRINTF(LpuO3,
                        "XTM tmma.launch waits for TensorFrontEnd publish "
                        "boundary [tid:%u] [sn:%llu]\n",
                        cmd.tid, cmd.seqNum);
                recordRetry(cmd, stall_reason);
                return retryLater(stall_reason);
            }
            if (publish_resp.status != LpuStatus::Accept) {
                scheduleOwnerTick();
                eraseRobKey(cmd.tid, cmd.seqNum);
                return syncFault(
                    cmd, "XTM tmma.launch TensorFrontEnd publish failed");
            }

            scheduleOwnerTick();
            DPRINTF(LpuO3,
                    "XTM tmma.launch accepted with TensorFrontEnd token "
                    "%#llx [tid:%u] [sn:%llu]\n",
                    static_cast<unsigned long long>(
                        publish_resp.publishedToken.bits),
                    cmd.tid, cmd.seqNum);
            auto response = completed(publish_resp.publishedToken.bits, true);
            recordAccepted(cmd, response, publish_resp.publishedToken);
            return response;
        }

      case XtmOpcode::Twait:
        {
            CompletionWaitReq wait_req;
            wait_req.header = bridgeHeader(cmd, "CompletionTable");
            wait_req.token = Token{static_cast<uint64_t>(cmd.rs1)};
            auto wait_resp = owner.completionTable->wait(wait_req);

            if (wait_resp.status == LpuStatus::Stall) {
                owner.processTick();
                DPRINTF(LpuO3,
                        "XTM twait retry on busy token %#llx "
                        "[tid:%u] [sn:%llu]\n",
                        static_cast<unsigned long long>(cmd.rs1),
                        cmd.tid, cmd.seqNum);
                recordRetry(cmd, XtmCommitStallReason::TokenBusy);
                return retryLater(XtmCommitStallReason::TokenBusy);
            }
            if (wait_resp.status == LpuStatus::DoneOk ||
                wait_resp.status == LpuStatus::DoneErr) {
                owner.completionTable->tryRecycleObserved(wait_req.token);
                owner.processTick();
                auto response = completed();
                recordAccepted(cmd, response);
                return response;
            }

            owner.processTick();
            eraseRobKey(cmd.tid, cmd.seqNum);
            return syncFault(cmd, "XTM twait invalid or stale token");
        }

      case XtmOpcode::Tquery:
        {
            CompletionQueryReq query_req;
            query_req.header = bridgeHeader(cmd, "CompletionTable");
            query_req.token = Token{static_cast<uint64_t>(cmd.rs1)};
            query_req.observeTerminal = true;
            auto query_resp = owner.completionTable->query(query_req);

            if (query_resp.status == LpuStatus::Accept ||
                query_resp.status == LpuStatus::DoneOk ||
                query_resp.status == LpuStatus::DoneErr) {
                if (query_resp.terminalVisible) {
                    owner.completionTable->tryRecycleObserved(query_req.token);
                }
                owner.processTick();
                auto response = completed(tqueryStatusWord(query_resp), true);
                recordAccepted(cmd, response);
                return response;
            }

            owner.processTick();
            eraseRobKey(cmd.tid, cmd.seqNum);
            return syncFault(cmd, "XTM tquery invalid or stale token");
        }

      case XtmOpcode::Tdma:
        {
            TensorFrontEndDmaReq tfe_req;
            tfe_req.header = bridgeHeader(cmd, "TensorFrontEnd");
            tfe_req.header.debugId.descriptorId = cmd.rs1;
            tfe_req.robKey = RobKey{cmd.tid, cmd.seqNum};
            tfe_req.engine = CompletionEngine::Dma;
            tfe_req.resourceMask = 0;
            tfe_req.o3.descriptorWord = cmd.rs1;
            tfe_req.o3.rs2 = cmd.rs2;
            tfe_req.o3.rs3 = cmd.rs3;
            tfe_req.o3.rawInst = cmd.rawInst;
            tfe_req.o3.pc = cmd.pc;
            tfe_req.o3.contextId = cmd.contextId;
            tfe_req.descriptorSnapshotRef.typedHandle = cmd.rs1;
            auto tfe_resp = owner.tensorFrontEnd->acceptDma(tfe_req);

            if (tfe_resp.status == LpuStatus::Stall) {
                const auto stall_reason = tfeStallReason(tfe_resp);
                scheduleOwnerTick();
                DPRINTF(LpuO3,
                        "XTM tdma waits for TensorFrontEnd accept bundle "
                        "[tid:%u] [sn:%llu]\n",
                        cmd.tid, cmd.seqNum);
                recordRetry(cmd, stall_reason);
                return retryLater(stall_reason);
            }

            if (tfe_resp.status != LpuStatus::Accept) {
                scheduleOwnerTick();
                eraseRobKey(cmd.tid, cmd.seqNum);
                return syncFault(cmd, "XTM tdma TensorFrontEnd accept failed");
            }

            owner.processTick();
            auto publish_resp = owner.tensorFrontEnd->finalizePublishedDma(
                tfe_req, tfe_resp.publishedToken);
            if (publish_resp.status == LpuStatus::Stall) {
                const auto stall_reason = tfeStallReason(publish_resp);
                scheduleOwnerTick();
                DPRINTF(LpuO3,
                        "XTM tdma waits for TensorFrontEnd publish boundary "
                        "[tid:%u] [sn:%llu]\n",
                        cmd.tid, cmd.seqNum);
                recordRetry(cmd, stall_reason);
                return retryLater(stall_reason);
            }
            if (publish_resp.status != LpuStatus::Accept) {
                scheduleOwnerTick();
                eraseRobKey(cmd.tid, cmd.seqNum);
                return syncFault(cmd, "XTM tdma TensorFrontEnd publish failed");
            }

            scheduleOwnerTick();
            DPRINTF(LpuO3,
                    "XTM tdma accepted with TensorFrontEnd token %#llx "
                    "[tid:%u] [sn:%llu]\n",
                    static_cast<unsigned long long>(
                        publish_resp.publishedToken.bits),
                    cmd.tid, cmd.seqNum);
            auto response = completed(publish_resp.publishedToken.bits, true);
            recordAccepted(cmd, response, publish_resp.publishedToken);
            return response;
        }

      case XtmOpcode::Tld:
      case XtmOpcode::Tst:
        {
            TensorFrontEndLdstReq tfe_req;
            tfe_req.header = bridgeHeader(cmd, "TensorFrontEnd");
            tfe_req.header.debugId.descriptorId = cmd.rs1;
            tfe_req.robKey = RobKey{cmd.tid, cmd.seqNum};
            tfe_req.opcode = cmd.opcode;
            tfe_req.engine = CompletionEngine::Ldst;
            tfe_req.resourceMask = 0;
            tfe_req.o3.descriptorWord = cmd.rs1;
            tfe_req.o3.rs2 = cmd.rs2;
            tfe_req.o3.rs3 = cmd.rs3;
            tfe_req.o3.rawInst = cmd.rawInst;
            tfe_req.o3.pc = cmd.pc;
            tfe_req.o3.contextId = cmd.contextId;
            tfe_req.descriptorSnapshotRef.typedHandle = cmd.rs1;
            auto tfe_resp = owner.tensorFrontEnd->acceptLdst(tfe_req);

            if (tfe_resp.status == LpuStatus::Stall) {
                const auto stall_reason = tfeStallReason(tfe_resp);
                scheduleOwnerTick();
                DPRINTF(LpuO3,
                        "XTM ldst waits for TensorFrontEnd accept bundle "
                        "[tid:%u] [sn:%llu]\n",
                        cmd.tid, cmd.seqNum);
                recordRetry(cmd, stall_reason);
                return retryLater(stall_reason);
            }

            if (tfe_resp.status != LpuStatus::Accept) {
                scheduleOwnerTick();
                eraseRobKey(cmd.tid, cmd.seqNum);
                return syncFault(cmd, "XTM ldst TensorFrontEnd accept failed");
            }

            owner.processTick();
            auto publish_resp = owner.tensorFrontEnd->finalizePublishedLdst(
                tfe_req, tfe_resp.publishedToken);
            if (publish_resp.status == LpuStatus::Stall) {
                const auto stall_reason = tfeStallReason(publish_resp);
                scheduleOwnerTick();
                DPRINTF(LpuO3,
                        "XTM ldst waits for TensorFrontEnd publish boundary "
                        "[tid:%u] [sn:%llu]\n",
                        cmd.tid, cmd.seqNum);
                recordRetry(cmd, stall_reason);
                return retryLater(stall_reason);
            }
            if (publish_resp.status != LpuStatus::Accept) {
                scheduleOwnerTick();
                eraseRobKey(cmd.tid, cmd.seqNum);
                return syncFault(cmd, "XTM ldst TensorFrontEnd publish failed");
            }

            scheduleOwnerTick();
            DPRINTF(LpuO3,
                    "XTM ldst accepted with TensorFrontEnd token %#llx "
                    "[tid:%u] [sn:%llu]\n",
                    static_cast<unsigned long long>(
                        publish_resp.publishedToken.bits),
                    cmd.tid, cmd.seqNum);
            auto response = completed(publish_resp.publishedToken.bits, true);
            recordAccepted(cmd, response, publish_resp.publishedToken);
            return response;
        }

      case XtmOpcode::Tfree:
        {
            TAddrFreeReq req;
            req.header = bridgeHeader(cmd, "TAddrTable");
            req.taddr = TAddr{static_cast<uint32_t>(cmd.rs1)};
            req.rs2 = cmd.rs2;
            auto free_resp = owner.taddrTable->tryFreeAtRobHead(req);

            if (free_resp.status == LpuStatus::Stall) {
                const auto stall_reason = taddrStallReason(free_resp.header);
                scheduleOwnerTick();
                recordRetry(cmd, stall_reason);
                return retryLater(stall_reason);
            }
            if (free_resp.status != LpuStatus::Accept) {
                scheduleOwnerTick();
                eraseRobKey(cmd.tid, cmd.seqNum);
                return syncFault(cmd, "XTM tfree TAddrTable accept failed");
            }

            owner.processTick();
            DPRINTF(LpuO3,
                    "XTM tfree accepted taddr %#llx [tid:%u] [sn:%llu]\n",
                    static_cast<unsigned long long>(cmd.rs1),
                    cmd.tid, cmd.seqNum);
            auto response = completed();
            recordAccepted(cmd, response);
            return response;
        }
    }

    eraseRobKey(cmd.tid, cmd.seqNum);
    return syncFault(cmd, "unknown XTM opcode");
}

} // namespace lpu
} // namespace gem5
