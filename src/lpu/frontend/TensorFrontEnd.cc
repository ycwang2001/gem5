#include "lpu/frontend/TensorFrontEnd.hh"

#include <cassert>
#include <vector>

#include "base/trace.hh"
#include "base/logging.hh"
#include "debug/LpuTFE.hh"
#include "sim/core.hh"

namespace gem5::lpu
{

TensorFrontEnd::TensorFrontEnd(
    const std::string &name, CompletionTable &completion_table,
    uint64_t tcp_queue_entries)
    : frontendName(name),
      completionTable(completion_table)
{
    for (uint64_t slot = 0; slot < tcp_queue_entries; ++slot) {
        freeTcpQueueSlots.push_back(static_cast<uint16_t>(slot + 1));
    }
}

TfeAcceptId
TensorFrontEnd::acceptIdFor(const RobKey &rob_key) const
{
    const uint64_t tid_part = static_cast<uint64_t>(rob_key.tid + 1) << 56;
    const uint64_t seq_part = static_cast<uint64_t>(rob_key.seqNum);
    const uint64_t accept_id = tid_part ^ seq_part;
    return accept_id == 0 ? 1 : accept_id;
}

CompletionReserveReq
TensorFrontEnd::makeReserveReq(
    const TensorFrontEndTcpReq &req, TfeAcceptId accept_id) const
{
    CompletionReserveReq reserve_req;
    reserve_req.header = req.header;
    reserve_req.header.sourceModule = "TensorFrontEnd";
    reserve_req.header.destModule = "CompletionTable";
    reserve_req.header.debugId.descriptorId = req.o3.descriptorWord;
    reserve_req.acceptId = accept_id;
    reserve_req.robKey = req.robKey;
    reserve_req.engine = req.engine;
    reserve_req.resourceMask = req.resourceMask;
    reserve_req.visibilityReleaseMask = req.visibilityReleaseMask;
    reserve_req.reuseReleaseMask = req.reuseReleaseMask;
    reserve_req.descriptorSnapshotRef = req.descriptorSnapshotRef;
    if (reserve_req.descriptorSnapshotRef.typedHandle == 0) {
        reserve_req.descriptorSnapshotRef.typedHandle = req.o3.descriptorWord;
    }
    return reserve_req;
}

CompletionCommitAcceptReq
TensorFrontEnd::makeCommitReq(
    const TensorFrontEndTcpReq &req,
    const TfeAcceptBundle &bundle) const
{
    CompletionCommitAcceptReq commit_req;
    commit_req.header = req.header;
    commit_req.header.sourceModule = "TensorFrontEnd";
    commit_req.header.destModule = "CompletionTable";
    commit_req.acceptId = bundle.acceptId;
    commit_req.robKey = bundle.robKey;
    commit_req.provisionalToken = bundle.completion.provisionalToken;
    commit_req.reservation = bundle.completion;
    commit_req.downstreamReservationsCommitted =
        bundle.downstreamReservationsCommitted();
    commit_req.debugId = bundle.completion.debugId;
    return commit_req;
}

CompletionAbortAcceptReq
TensorFrontEnd::makeAbortReq(
    const TensorFrontEndTcpReq &req,
    const TfeAcceptBundle &bundle,
    TfeReservationAbortReason reason) const
{
    CompletionAbortAcceptReq abort_req;
    abort_req.header = req.header;
    abort_req.header.sourceModule = "TensorFrontEnd";
    abort_req.header.destModule = "CompletionTable";
    abort_req.acceptId = bundle.acceptId;
    abort_req.robKey = bundle.robKey;
    abort_req.provisionalToken = bundle.completion.provisionalToken;
    abort_req.reservation = bundle.completion;
    abort_req.reason = reason;
    abort_req.debugId = bundle.completion.debugId;
    return abort_req;
}

TensorFrontEnd::TcpQueueReservation
TensorFrontEnd::reserveTcpQueue(
    const TensorFrontEndTcpReq &req,
    const CompletionReservation &reservation)
{
    TcpQueueReservation queue_reservation;
    queue_reservation.acceptId = reservation.acceptId;
    queue_reservation.robKey = req.robKey;
    queue_reservation.provisionalToken = reservation.provisionalToken;
    if (!freeTcpQueueSlots.empty()) {
        queue_reservation.queueSlot = freeTcpQueueSlots.front();
        freeTcpQueueSlots.pop_front();
        queue_reservation.creditHeld = true;
    }
    queue_reservation.state = queue_reservation.creditHeld ?
        TfeReservationState::Reserved : TfeReservationState::None;
    queue_reservation.debugId = reservation.debugId;
    return queue_reservation;
}

bool
TensorFrontEnd::commitTcpQueueReservation(TfeAcceptBundle &bundle) const
{
    if (!bundle.tcpQueue.creditHeld ||
        bundle.tcpQueue.queueSlot == 0 ||
        bundle.tcpQueue.state != TfeReservationState::Reserved ||
        bundle.tcpQueue.acceptId != bundle.acceptId ||
        !(bundle.tcpQueue.robKey == bundle.robKey) ||
        bundle.tcpQueue.provisionalToken.bits !=
        bundle.completion.provisionalToken.bits) {
        return false;
    }

    bundle.tcpQueue.state = TfeReservationState::Committed;
    return true;
}

void
TensorFrontEnd::releaseTcpQueueReservation(
    TcpQueueReservation &reservation, Token published_token)
{
    assert(reservation.creditHeld);
    assert(reservation.state == TfeReservationState::Committed);
    assert(reservation.provisionalToken.bits == published_token.bits);
    const uint16_t released_slot = reservation.queueSlot;
    reservation.creditHeld = false;
    reservation.state = TfeReservationState::None;
    reservation.queueSlot = 0;
    if (released_slot != 0) {
        freeTcpQueueSlots.push_back(released_slot);
    }
}

void
TensorFrontEnd::abortTcpQueueReservation(
    TcpQueueReservation &reservation,
    TfeReservationAbortReason reason)
{
    if (reservation.state == TfeReservationState::None ||
        reservation.state == TfeReservationState::Aborted) {
        return;
    }

    const uint16_t released_slot = reservation.queueSlot;
    reservation.creditHeld = false;
    reservation.state = TfeReservationState::Aborted;
    reservation.queueSlot = 0;
    if (released_slot != 0) {
        freeTcpQueueSlots.push_back(released_slot);
    }
    DPRINTF(LpuTFE,
            "%s aborts minimal TCP queue reservation "
            "acceptId=%llu reason=%u\n",
            frontendName.c_str(),
            static_cast<unsigned long long>(reservation.acceptId),
            static_cast<unsigned>(reason));
}

TensorFrontEndAcceptResp
TensorFrontEnd::reject(
    const TensorFrontEndTcpReq &req, LpuErrorCode error) const
{
    TensorFrontEndAcceptResp resp;
    resp.header.sourceModule = "TensorFrontEnd";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Reject;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Reject;
    resp.error = error;
    resp.debugId = req.header.debugId;
    return resp;
}

TensorFrontEndAcceptResp
TensorFrontEnd::stall(
    const TensorFrontEndTcpReq &req, Tick retry_after,
    LpuBackpressureClass backpressure) const
{
    TensorFrontEndAcceptResp resp;
    resp.header.sourceModule = "TensorFrontEnd";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Stall;
    resp.header.backpressure = backpressure;
    resp.header.retryAfter = retry_after;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Stall;
    resp.retryAfter = retry_after;
    resp.debugId = req.header.debugId;
    return resp;
}

TensorFrontEnd::TfeAcceptBundle *
TensorFrontEnd::findPendingTcpBundle(const RobKey &rob_key)
{
    for (auto &bundle : pendingTcpPublishes) {
        if (bundle.robKey == rob_key) {
            return &bundle;
        }
    }
    return nullptr;
}

TensorFrontEndAcceptResp
TensorFrontEnd::acceptTcp(const TensorFrontEndTcpReq &req)
{
    if (auto *pending = findPendingTcpBundle(req.robKey)) {
        TensorFrontEndAcceptResp resp;
        resp.header.sourceModule = "TensorFrontEnd";
        resp.header.destModule = req.header.sourceModule;
        resp.header.status = LpuStatus::Accept;
        resp.header.tid = req.header.tid;
        resp.header.seqNum = req.header.seqNum;
        resp.header.debugId = pending->completion.debugId;
        resp.status = LpuStatus::Accept;
        resp.publishedToken = pending->completion.provisionalToken;
        resp.debugId = pending->completion.debugId;
        return resp;
    }

    const TfeAcceptId accept_id = acceptIdFor(req.robKey);
    auto reserve_resp = completionTable.reserveAccept(
        makeReserveReq(req, accept_id));

    if (reserve_resp.status == LpuStatus::Stall) {
        TensorFrontEndAcceptResp resp;
        resp.header.sourceModule = "TensorFrontEnd";
        resp.header.destModule = req.header.sourceModule;
        resp.header.status = LpuStatus::Stall;
        resp.header.backpressure = reserve_resp.header.backpressure;
        resp.header.retryAfter = reserve_resp.retryAfter;
        resp.header.tid = req.header.tid;
        resp.header.seqNum = req.header.seqNum;
        resp.header.debugId = req.header.debugId;
        resp.status = LpuStatus::Stall;
        resp.retryAfter = reserve_resp.retryAfter;
        resp.debugId = req.header.debugId;
        return resp;
    }

    if (reserve_resp.status != LpuStatus::Accept) {
        return reject(req, reserve_resp.error);
    }

    TfeAcceptBundle bundle;
    bundle.acceptId = accept_id;
    bundle.robKey = req.robKey;
    bundle.completion = reserve_resp.reservation;
    bundle.tcpQueue = reserveTcpQueue(req, reserve_resp.reservation);
    if (!bundle.tcpQueue.creditHeld ||
        bundle.tcpQueue.state != TfeReservationState::Reserved) {
        completionTable.abortAccept(
            makeAbortReq(req, bundle, TfeReservationAbortReason::Stall));
        return stall(req, curTick() + 1, LpuBackpressureClass::QueueFull);
    }

    if (!commitTcpQueueReservation(bundle)) {
        abortTcpQueueReservation(bundle.tcpQueue, TfeReservationAbortReason::Reject);
        completionTable.abortAccept(
            makeAbortReq(req, bundle, TfeReservationAbortReason::Reject));
        return reject(req, LpuErrorCode::InternalInvariant);
    }

    DPRINTF(LpuTFE,
            "%s T5 commits typed TCP queue accept bundle "
            "[tid:%u] [sn:%llu] acceptId=%llu\n",
            frontendName.c_str(), req.robKey.tid, req.robKey.seqNum,
            static_cast<unsigned long long>(bundle.acceptId));

    auto commit_resp = completionTable.commitAccept(
        makeCommitReq(req, bundle));
    if (commit_resp.status != LpuStatus::Accept) {
        abortTcpQueueReservation(bundle.tcpQueue, TfeReservationAbortReason::Reject);
        completionTable.abortAccept(
            makeAbortReq(req, bundle, TfeReservationAbortReason::Reject));
        return reject(req, commit_resp.error);
    }

    pendingTcpPublishes.push_back(bundle);

    TensorFrontEndAcceptResp resp;
    resp.header.sourceModule = "TensorFrontEnd";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Accept;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = commit_resp.debugId;
    resp.status = LpuStatus::Accept;
    resp.publishedToken = commit_resp.publishedToken;
    resp.debugId = commit_resp.debugId;
    return resp;
}

TensorFrontEndAcceptResp
TensorFrontEnd::finalizePublishedTcp(
    const TensorFrontEndTcpReq &req, Token published_token)
{
    for (auto it = pendingTcpPublishes.begin();
         it != pendingTcpPublishes.end(); ++it) {
        if (!(it->robKey == req.robKey) ||
            it->completion.provisionalToken.bits != published_token.bits) {
            continue;
        }

        const auto snapshot = completionTable.peekToken(published_token);
        if (!snapshot.valid) {
            return stall(
                req, curTick() + 1, LpuBackpressureClass::RetryAfterTick);
        }

        releaseTcpQueueReservation(it->tcpQueue, published_token);

        TensorFrontEndAcceptResp resp;
        resp.header.sourceModule = "TensorFrontEnd";
        resp.header.destModule = req.header.sourceModule;
        resp.header.status = LpuStatus::Accept;
        resp.header.tid = req.header.tid;
        resp.header.seqNum = req.header.seqNum;
        resp.header.debugId = snapshot.debugId;
        resp.status = LpuStatus::Accept;
        resp.publishedToken = published_token;
        resp.debugId = snapshot.debugId;
        pendingTcpPublishes.erase(it);
        return resp;
    }

    return reject(req, LpuErrorCode::StaleToken);
}

bool
TensorFrontEnd::hasSerializableState() const
{
    return !pendingTcpPublishes.empty();
}

void
TensorFrontEnd::serialize(CheckpointOut &cp) const
{
    std::vector<uint64_t> freeSlots;
    for (auto slot : freeTcpQueueSlots) {
        freeSlots.push_back(slot);
    }

    std::vector<uint64_t> acceptIds;
    std::vector<uint64_t> robTids;
    std::vector<uint64_t> robSeqNums;
    std::vector<uint64_t> completionTokens;
    std::vector<uint64_t> completionSlots;
    std::vector<uint64_t> completionEpochs;
    std::vector<uint64_t> completionEngines;
    std::vector<uint64_t> completionResourceMasks;
    std::vector<uint64_t> completionVisibilityMasks;
    std::vector<uint64_t> completionReuseMasks;
    std::vector<uint64_t> completionReleaseRecordCounts;
    std::vector<std::string> completionReleaseRecordOwners;
    std::vector<uint64_t> completionReleaseRecordMasks;
    std::vector<uint64_t> completionReleaseRecordGates;
    std::vector<uint64_t> completionRangeDigests;
    std::vector<uint64_t> completionStates;
    std::vector<uint64_t> completionDebugTids;
    std::vector<uint64_t> completionDebugSeqNums;
    std::vector<uint64_t> completionDebugTokenBits;
    std::vector<uint64_t> completionDebugDescriptorIds;
    std::vector<uint64_t> completionDebugModuleIds;
    std::vector<uint64_t> tcpKinds;
    std::vector<uint64_t> tcpTokens;
    std::vector<uint64_t> tcpSlots;
    std::vector<uint64_t> tcpCreditHeld;
    std::vector<uint64_t> tcpStates;
    std::vector<uint64_t> tcpDebugTids;
    std::vector<uint64_t> tcpDebugSeqNums;
    std::vector<uint64_t> tcpDebugTokenBits;
    std::vector<uint64_t> tcpDebugDescriptorIds;
    std::vector<uint64_t> tcpDebugModuleIds;

    for (const auto &bundle : pendingTcpPublishes) {
        acceptIds.push_back(bundle.acceptId);
        robTids.push_back(bundle.robKey.tid);
        robSeqNums.push_back(bundle.robKey.seqNum);
        completionTokens.push_back(bundle.completion.provisionalToken.bits);
        completionSlots.push_back(bundle.completion.slot);
        completionEpochs.push_back(bundle.completion.epoch);
        completionEngines.push_back(
            static_cast<uint64_t>(bundle.completion.engine));
        completionResourceMasks.push_back(bundle.completion.resourceMask);
        completionVisibilityMasks.push_back(
            bundle.completion.visibilityReleaseMask);
        completionReuseMasks.push_back(bundle.completion.reuseReleaseMask);
        completionReleaseRecordCounts.push_back(
            bundle.completion.releaseRecords.size());
        for (const auto &record : bundle.completion.releaseRecords) {
            completionReleaseRecordOwners.push_back(record.ownerModule);
            completionReleaseRecordMasks.push_back(record.releaseMask);
            completionReleaseRecordGates.push_back(
                static_cast<uint64_t>(record.gateClass));
        }
        completionRangeDigests.push_back(bundle.completion.rangeDigest);
        completionStates.push_back(static_cast<uint64_t>(
            bundle.completion.state));
        completionDebugTids.push_back(bundle.completion.debugId.tid);
        completionDebugSeqNums.push_back(bundle.completion.debugId.seqNum);
        completionDebugTokenBits.push_back(
            bundle.completion.debugId.tokenBits);
        completionDebugDescriptorIds.push_back(
            bundle.completion.debugId.descriptorId);
        completionDebugModuleIds.push_back(
            bundle.completion.debugId.moduleId);
        tcpKinds.push_back(static_cast<uint64_t>(bundle.tcpQueue.kind));
        tcpTokens.push_back(bundle.tcpQueue.provisionalToken.bits);
        tcpSlots.push_back(bundle.tcpQueue.queueSlot);
        tcpCreditHeld.push_back(bundle.tcpQueue.creditHeld);
        tcpStates.push_back(static_cast<uint64_t>(bundle.tcpQueue.state));
        tcpDebugTids.push_back(bundle.tcpQueue.debugId.tid);
        tcpDebugSeqNums.push_back(bundle.tcpQueue.debugId.seqNum);
        tcpDebugTokenBits.push_back(bundle.tcpQueue.debugId.tokenBits);
        tcpDebugDescriptorIds.push_back(bundle.tcpQueue.debugId.descriptorId);
        tcpDebugModuleIds.push_back(bundle.tcpQueue.debugId.moduleId);
    }

    const uint64_t pendingCount = pendingTcpPublishes.size();
    arrayParamOut(cp, "tfeFreeTcpQueueSlots", freeSlots);
    paramOut(cp, "tfePendingTcpPublishCount", pendingCount);
    arrayParamOut(cp, "tfePendingAcceptId", acceptIds);
    arrayParamOut(cp, "tfePendingRobTid", robTids);
    arrayParamOut(cp, "tfePendingRobSeqNum", robSeqNums);
    arrayParamOut(cp, "tfePendingCompletionToken", completionTokens);
    arrayParamOut(cp, "tfePendingCompletionSlot", completionSlots);
    arrayParamOut(cp, "tfePendingCompletionEpoch", completionEpochs);
    arrayParamOut(cp, "tfePendingCompletionEngine", completionEngines);
    arrayParamOut(cp, "tfePendingCompletionResourceMask",
                  completionResourceMasks);
    arrayParamOut(cp, "tfePendingCompletionVisibilityReleaseMask",
                  completionVisibilityMasks);
    arrayParamOut(cp, "tfePendingCompletionReuseReleaseMask",
                  completionReuseMasks);
    arrayParamOut(cp, "tfePendingCompletionReleaseRecordCount",
                  completionReleaseRecordCounts);
    arrayParamOut(cp, "tfePendingCompletionReleaseRecordOwner",
                  completionReleaseRecordOwners);
    arrayParamOut(cp, "tfePendingCompletionReleaseRecordMask",
                  completionReleaseRecordMasks);
    arrayParamOut(cp, "tfePendingCompletionReleaseRecordGate",
                  completionReleaseRecordGates);
    arrayParamOut(cp, "tfePendingCompletionRangeDigest",
                  completionRangeDigests);
    arrayParamOut(cp, "tfePendingCompletionState", completionStates);
    arrayParamOut(cp, "tfePendingCompletionDebugTid", completionDebugTids);
    arrayParamOut(cp, "tfePendingCompletionDebugSeqNum",
                  completionDebugSeqNums);
    arrayParamOut(cp, "tfePendingCompletionDebugTokenBits",
                  completionDebugTokenBits);
    arrayParamOut(cp, "tfePendingCompletionDebugDescriptorId",
                  completionDebugDescriptorIds);
    arrayParamOut(cp, "tfePendingCompletionDebugModuleId",
                  completionDebugModuleIds);
    arrayParamOut(cp, "tfePendingTcpKind", tcpKinds);
    arrayParamOut(cp, "tfePendingTcpToken", tcpTokens);
    arrayParamOut(cp, "tfePendingTcpSlot", tcpSlots);
    arrayParamOut(cp, "tfePendingTcpCreditHeld", tcpCreditHeld);
    arrayParamOut(cp, "tfePendingTcpState", tcpStates);
    arrayParamOut(cp, "tfePendingTcpDebugTid", tcpDebugTids);
    arrayParamOut(cp, "tfePendingTcpDebugSeqNum", tcpDebugSeqNums);
    arrayParamOut(cp, "tfePendingTcpDebugTokenBits", tcpDebugTokenBits);
    arrayParamOut(cp, "tfePendingTcpDebugDescriptorId",
                  tcpDebugDescriptorIds);
    arrayParamOut(cp, "tfePendingTcpDebugModuleId", tcpDebugModuleIds);
}

void
TensorFrontEnd::unserialize(CheckpointIn &cp)
{
    std::vector<uint64_t> freeSlots;
    std::vector<uint64_t> acceptIds;
    std::vector<uint64_t> robTids;
    std::vector<uint64_t> robSeqNums;
    std::vector<uint64_t> completionTokens;
    std::vector<uint64_t> completionSlots;
    std::vector<uint64_t> completionEpochs;
    std::vector<uint64_t> completionEngines;
    std::vector<uint64_t> completionResourceMasks;
    std::vector<uint64_t> completionVisibilityMasks;
    std::vector<uint64_t> completionReuseMasks;
    std::vector<uint64_t> completionReleaseRecordCounts;
    std::vector<std::string> completionReleaseRecordOwners;
    std::vector<uint64_t> completionReleaseRecordMasks;
    std::vector<uint64_t> completionReleaseRecordGates;
    std::vector<uint64_t> completionRangeDigests;
    std::vector<uint64_t> completionStates;
    std::vector<uint64_t> completionDebugTids;
    std::vector<uint64_t> completionDebugSeqNums;
    std::vector<uint64_t> completionDebugTokenBits;
    std::vector<uint64_t> completionDebugDescriptorIds;
    std::vector<uint64_t> completionDebugModuleIds;
    std::vector<uint64_t> tcpKinds;
    std::vector<uint64_t> tcpTokens;
    std::vector<uint64_t> tcpSlots;
    std::vector<uint64_t> tcpCreditHeld;
    std::vector<uint64_t> tcpStates;
    std::vector<uint64_t> tcpDebugTids;
    std::vector<uint64_t> tcpDebugSeqNums;
    std::vector<uint64_t> tcpDebugTokenBits;
    std::vector<uint64_t> tcpDebugDescriptorIds;
    std::vector<uint64_t> tcpDebugModuleIds;
    uint64_t pendingCount = 0;

    arrayParamIn(cp, "tfeFreeTcpQueueSlots", freeSlots);
    paramIn(cp, "tfePendingTcpPublishCount", pendingCount);
    arrayParamIn(cp, "tfePendingAcceptId", acceptIds);
    arrayParamIn(cp, "tfePendingRobTid", robTids);
    arrayParamIn(cp, "tfePendingRobSeqNum", robSeqNums);
    arrayParamIn(cp, "tfePendingCompletionToken", completionTokens);
    arrayParamIn(cp, "tfePendingCompletionSlot", completionSlots);
    arrayParamIn(cp, "tfePendingCompletionEpoch", completionEpochs);
    arrayParamIn(cp, "tfePendingCompletionEngine", completionEngines);
    arrayParamIn(cp, "tfePendingCompletionResourceMask",
                 completionResourceMasks);
    arrayParamIn(cp, "tfePendingCompletionVisibilityReleaseMask",
                 completionVisibilityMasks);
    arrayParamIn(cp, "tfePendingCompletionReuseReleaseMask",
                 completionReuseMasks);
    arrayParamIn(cp, "tfePendingCompletionReleaseRecordCount",
                 completionReleaseRecordCounts);
    arrayParamIn(cp, "tfePendingCompletionReleaseRecordOwner",
                 completionReleaseRecordOwners);
    arrayParamIn(cp, "tfePendingCompletionReleaseRecordMask",
                 completionReleaseRecordMasks);
    arrayParamIn(cp, "tfePendingCompletionReleaseRecordGate",
                 completionReleaseRecordGates);
    arrayParamIn(cp, "tfePendingCompletionRangeDigest",
                 completionRangeDigests);
    arrayParamIn(cp, "tfePendingCompletionState", completionStates);
    arrayParamIn(cp, "tfePendingCompletionDebugTid", completionDebugTids);
    arrayParamIn(cp, "tfePendingCompletionDebugSeqNum",
                 completionDebugSeqNums);
    arrayParamIn(cp, "tfePendingCompletionDebugTokenBits",
                 completionDebugTokenBits);
    arrayParamIn(cp, "tfePendingCompletionDebugDescriptorId",
                 completionDebugDescriptorIds);
    arrayParamIn(cp, "tfePendingCompletionDebugModuleId",
                 completionDebugModuleIds);
    arrayParamIn(cp, "tfePendingTcpKind", tcpKinds);
    arrayParamIn(cp, "tfePendingTcpToken", tcpTokens);
    arrayParamIn(cp, "tfePendingTcpSlot", tcpSlots);
    arrayParamIn(cp, "tfePendingTcpCreditHeld", tcpCreditHeld);
    arrayParamIn(cp, "tfePendingTcpState", tcpStates);
    arrayParamIn(cp, "tfePendingTcpDebugTid", tcpDebugTids);
    arrayParamIn(cp, "tfePendingTcpDebugSeqNum", tcpDebugSeqNums);
    arrayParamIn(cp, "tfePendingTcpDebugTokenBits", tcpDebugTokenBits);
    arrayParamIn(cp, "tfePendingTcpDebugDescriptorId",
                 tcpDebugDescriptorIds);
    arrayParamIn(cp, "tfePendingTcpDebugModuleId", tcpDebugModuleIds);

    fatal_if(acceptIds.size() != pendingCount ||
             robTids.size() != pendingCount ||
             robSeqNums.size() != pendingCount ||
             completionTokens.size() != pendingCount ||
             completionSlots.size() != pendingCount ||
             completionEpochs.size() != pendingCount ||
             completionEngines.size() != pendingCount ||
             completionResourceMasks.size() != pendingCount ||
             completionVisibilityMasks.size() != pendingCount ||
             completionReuseMasks.size() != pendingCount ||
             completionReleaseRecordCounts.size() != pendingCount ||
             completionRangeDigests.size() != pendingCount ||
             completionStates.size() != pendingCount ||
             completionDebugTids.size() != pendingCount ||
             completionDebugSeqNums.size() != pendingCount ||
             completionDebugTokenBits.size() != pendingCount ||
             completionDebugDescriptorIds.size() != pendingCount ||
             completionDebugModuleIds.size() != pendingCount ||
             tcpKinds.size() != pendingCount ||
             tcpTokens.size() != pendingCount ||
             tcpSlots.size() != pendingCount ||
             tcpCreditHeld.size() != pendingCount ||
             tcpStates.size() != pendingCount ||
             tcpDebugTids.size() != pendingCount ||
             tcpDebugSeqNums.size() != pendingCount ||
             tcpDebugTokenBits.size() != pendingCount ||
             tcpDebugDescriptorIds.size() != pendingCount ||
             tcpDebugModuleIds.size() != pendingCount,
             "%s checkpoint TFE pending TCP arrays have inconsistent sizes\n",
             frontendName.c_str());
    fatal_if(completionReleaseRecordOwners.size() !=
                 completionReleaseRecordMasks.size() ||
             completionReleaseRecordOwners.size() !=
                 completionReleaseRecordGates.size(),
             "%s checkpoint TFE release record arrays have inconsistent "
             "sizes\n",
             frontendName.c_str());

    freeTcpQueueSlots.clear();
    for (auto slot : freeSlots) {
        freeTcpQueueSlots.push_back(static_cast<uint16_t>(slot));
    }

    pendingTcpPublishes.clear();
    std::size_t release_record_index = 0;
    for (uint64_t i = 0; i < pendingCount; ++i) {
        TfeAcceptBundle bundle;
        bundle.acceptId = acceptIds[i];
        bundle.robKey.tid = static_cast<ThreadID>(robTids[i]);
        bundle.robKey.seqNum = static_cast<InstSeqNum>(robSeqNums[i]);
        bundle.completion.acceptId = acceptIds[i];
        bundle.completion.provisionalToken.bits = completionTokens[i];
        bundle.completion.slot = static_cast<uint16_t>(completionSlots[i]);
        bundle.completion.epoch = static_cast<uint16_t>(completionEpochs[i]);
        bundle.completion.engine =
            static_cast<CompletionEngine>(completionEngines[i]);
        bundle.completion.resourceMask = completionResourceMasks[i];
        bundle.completion.visibilityReleaseMask = completionVisibilityMasks[i];
        bundle.completion.reuseReleaseMask = completionReuseMasks[i];
        bundle.completion.releaseRecords.clear();
        uint64_t visibility_mask = 0;
        uint64_t reuse_mask = 0;
        for (uint64_t record = 0; record < completionReleaseRecordCounts[i];
             ++record) {
            fatal_if(release_record_index >=
                         completionReleaseRecordOwners.size(),
                     "%s checkpoint TFE release records end inside bundle "
                     "%llu\n",
                     frontendName.c_str(),
                     static_cast<unsigned long long>(i));
            ResourceReleaseRecord release_record;
            release_record.ownerModule =
                completionReleaseRecordOwners[release_record_index];
            release_record.releaseMask =
                completionReleaseRecordMasks[release_record_index];
            release_record.gateClass = static_cast<ReleaseGateClass>(
                completionReleaseRecordGates[release_record_index]);
            fatal_if(release_record.ownerModule.empty() ||
                     release_record.releaseMask == 0 ||
                     (release_record.gateClass !=
                          ReleaseGateClass::Visibility &&
                      release_record.gateClass != ReleaseGateClass::Reuse),
                     "%s checkpoint TFE bundle %llu has invalid release "
                     "record\n",
                     frontendName.c_str(),
                     static_cast<unsigned long long>(i));
            if (release_record.gateClass == ReleaseGateClass::Visibility) {
                visibility_mask |= release_record.releaseMask;
            } else {
                reuse_mask |= release_record.releaseMask;
            }
            bundle.completion.releaseRecords.push_back(release_record);
            ++release_record_index;
        }
        fatal_if(bundle.completion.resourceMask !=
                     (visibility_mask | reuse_mask) ||
                 bundle.completion.visibilityReleaseMask != visibility_mask ||
                 bundle.completion.reuseReleaseMask != reuse_mask,
                 "%s checkpoint TFE bundle %llu release records do not "
                 "match cached masks\n",
                 frontendName.c_str(),
                 static_cast<unsigned long long>(i));
        bundle.completion.rangeDigest = completionRangeDigests[i];
        bundle.completion.state =
            static_cast<TfeReservationState>(completionStates[i]);
        bundle.completion.debugId.tid =
            static_cast<ThreadID>(completionDebugTids[i]);
        bundle.completion.debugId.seqNum =
            static_cast<InstSeqNum>(completionDebugSeqNums[i]);
        bundle.completion.debugId.tokenBits = completionDebugTokenBits[i];
        bundle.completion.debugId.descriptorId =
            completionDebugDescriptorIds[i];
        bundle.completion.debugId.moduleId =
            static_cast<uint32_t>(completionDebugModuleIds[i]);
        bundle.tcpQueue.kind =
            static_cast<DownstreamReservationKind>(tcpKinds[i]);
        bundle.tcpQueue.acceptId = acceptIds[i];
        bundle.tcpQueue.robKey = bundle.robKey;
        bundle.tcpQueue.provisionalToken.bits = tcpTokens[i];
        bundle.tcpQueue.queueSlot = static_cast<uint16_t>(tcpSlots[i]);
        bundle.tcpQueue.creditHeld = tcpCreditHeld[i] != 0;
        bundle.tcpQueue.state =
            static_cast<TfeReservationState>(tcpStates[i]);
        bundle.tcpQueue.debugId.tid = static_cast<ThreadID>(tcpDebugTids[i]);
        bundle.tcpQueue.debugId.seqNum =
            static_cast<InstSeqNum>(tcpDebugSeqNums[i]);
        bundle.tcpQueue.debugId.tokenBits = tcpDebugTokenBits[i];
        bundle.tcpQueue.debugId.descriptorId = tcpDebugDescriptorIds[i];
        bundle.tcpQueue.debugId.moduleId =
            static_cast<uint32_t>(tcpDebugModuleIds[i]);
        fatal_if(bundle.tcpQueue.kind != DownstreamReservationKind::TcpQueue ||
                 !bundle.downstreamReservationsCommitted(),
                 "%s checkpoint TFE pending publish is not a committed "
                 "typed TCP reservation\n",
                 frontendName.c_str());
        pendingTcpPublishes.push_back(bundle);
    }
    fatal_if(release_record_index != completionReleaseRecordOwners.size(),
             "%s checkpoint TFE has trailing release records\n",
             frontendName.c_str());
}

} // namespace gem5::lpu
