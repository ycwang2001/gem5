#include "lpu/frontend/TensorFrontEnd.hh"

#include <cassert>

#include "base/trace.hh"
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
            "%s T5 commits minimal TCP accept bundle "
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

} // namespace gem5::lpu
