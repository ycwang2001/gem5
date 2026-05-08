#include "lpu/state/completion_table.hh"

#include <algorithm>
#include <limits>
#include <vector>

#include "base/logging.hh"
#include "sim/core.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

namespace
{

constexpr uint8_t doneOkIsaState = 1;
constexpr uint8_t doneErrIsaState = 2;

Token
makeToken(CompletionEngine engine, uint16_t slot, uint16_t epoch,
          uint8_t flags)
{
    return Token{encodeToken(TokenBits{engine, slot, epoch, flags, 0})};
}

} // namespace

CompletionTable::CompletionStats::CompletionStats(statistics::Group *parent)
    : statistics::Group(parent, "completion"),
      ADD_STAT(reserveAccepted, statistics::units::Count::get(),
               "CompletionTable provisional reservations accepted"),
      ADD_STAT(tokensCommitted, statistics::units::Count::get(),
               "CompletionTable tokens published after TFE accept commit"),
      ADD_STAT(aborts, statistics::units::Count::get(),
               "CompletionTable provisional reservations aborted"),
      ADD_STAT(queryBusy, statistics::units::Count::get(),
               "CompletionTable tquery busy observations"),
      ADD_STAT(queryDoneOk, statistics::units::Count::get(),
               "CompletionTable done_ok observations"),
      ADD_STAT(queryDoneErr, statistics::units::Count::get(),
               "CompletionTable done_err observations"),
      ADD_STAT(waitBusy, statistics::units::Count::get(),
               "CompletionTable twait busy stalls"),
      ADD_STAT(staleTokenRejects, statistics::units::Count::get(),
               "CompletionTable stale, invalid, or foreign token rejects"),
      ADD_STAT(terrMirrorEvents, statistics::units::Count::get(),
               "CompletionTable async error mirror events emitted"),
      ADD_STAT(terrMirrorSuppressed, statistics::units::Count::get(),
               "CompletionTable async error mirror events suppressed")
{
}

CompletionTable::CompletionTable(
    const std::string &name, uint64_t entries, statistics::Group *stats_parent)
    : tableName(name),
      slots(entries),
      stats(stats_parent)
{
    fatal_if(entries < 2 || entries > std::numeric_limits<uint16_t>::max(),
             "%s requires 2..65535 token slots, got %llu\n",
             tableName.c_str(), static_cast<unsigned long long>(entries));

    slots[0].epoch = 0;
    for (uint64_t i = 1; i < slots.size(); ++i) {
        slots[i].epoch = 1;
        freeFifo.push_back(static_cast<uint16_t>(i));
    }
}

CompletionReserveResp
CompletionTable::rejectReserve(
    const CompletionReserveReq &req, LpuErrorCode error) const
{
    CompletionReserveResp resp;
    resp.header.sourceModule = "CompletionTable";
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

CompletionQueryResp
CompletionTable::rejectToken(const LpuReqHeader &header, Token token) const
{
    CompletionQueryResp resp;
    resp.header.sourceModule = "CompletionTable";
    resp.header.destModule = header.sourceModule;
    resp.header.status = LpuStatus::Reject;
    resp.header.error = LpuErrorCode::StaleToken;
    resp.header.tid = header.tid;
    resp.header.seqNum = header.seqNum;
    resp.header.debugId = header.debugId;
    resp.status = LpuStatus::Reject;
    resp.errcode = LpuErrorCode::StaleToken;
    resp.debugId = header.debugId;
    return resp;
}

CompletionCommitAcceptResp
CompletionTable::rejectCommit(
    const CompletionCommitAcceptReq &req, LpuErrorCode error) const
{
    CompletionCommitAcceptResp resp;
    resp.header.sourceModule = "CompletionTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Reject;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.debugId;
    resp.status = LpuStatus::Reject;
    resp.error = error;
    resp.debugId = req.debugId;
    return resp;
}

CompletionAbortAcceptResp
CompletionTable::rejectAbort(
    const CompletionAbortAcceptReq &req, LpuErrorCode error) const
{
    CompletionAbortAcceptResp resp;
    resp.header.sourceModule = "CompletionTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Reject;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.debugId;
    resp.status = LpuStatus::Reject;
    resp.error = error;
    resp.debugId = req.debugId;
    return resp;
}

CompletionUpdateResp
CompletionTable::rejectUpdate(
    const CompletionUpdateReq &req, LpuErrorCode error) const
{
    CompletionUpdateResp resp;
    resp.header.sourceModule = "CompletionTable";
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

CompletionTable::CompletionSlot *
CompletionTable::findLiveSlot(Token token)
{
    return findSlot(slots, token);
}

const CompletionTable::CompletionSlot *
CompletionTable::findLiveSlot(Token token) const
{
    return findSlot(slots, token);
}

CompletionTable::CompletionSlot *
CompletionTable::findSlot(
    std::vector<CompletionSlot> &slot_state, Token token)
{
    const TokenBits parts = decodeToken(token);
    if (!token.validBits() || parts.slot == 0 ||
        parts.slot >= slot_state.size() || parts.epoch == 0 ||
        parts.engine == CompletionEngine::Invalid || parts.profileTag != 0) {
        return nullptr;
    }

    auto &slot = slot_state[parts.slot];
    if (slot.epoch != parts.epoch || slot.engine != parts.engine ||
        slot.flags != parts.flags || slot.state == SlotState::Free ||
        slot.state == SlotState::Reusable) {
        return nullptr;
    }
    return &slot;
}

const CompletionTable::CompletionSlot *
CompletionTable::findSlot(
    const std::vector<CompletionSlot> &slot_state, Token token) const
{
    return const_cast<CompletionTable *>(this)->findSlot(
        const_cast<std::vector<CompletionSlot> &>(slot_state), token);
}

bool
CompletionTable::tokenMatchesHeader(
    const CompletionSlot &slot, const LpuReqHeader &header) const
{
    return header.tid == InvalidThreadID || slot.robKey.tid == InvalidThreadID ||
        header.tid == slot.robKey.tid;
}

CompletionReservation
CompletionTable::makeReservation(uint16_t slot_index) const
{
    return makeReservation(slots, slot_index);
}

CompletionReservation
CompletionTable::makeReservation(
    const std::vector<CompletionSlot> &slot_state,
    uint16_t slot_index) const
{
    const auto &slot = slot_state[slot_index];
    CompletionReservation reservation;
    reservation.acceptId = slot.acceptId;
    reservation.provisionalToken =
        makeToken(slot.engine, slot_index, slot.epoch, slot.flags);
    reservation.slot = slot_index;
    reservation.epoch = slot.epoch;
    reservation.engine = slot.engine;
    reservation.resourceMask = slot.resourceMask;
    reservation.rangeDigest = slot.rangeDigest;
    reservation.state = TfeReservationState::Reserved;
    reservation.debugId = slot.debugId;
    reservation.debugId.tokenBits = reservation.provisionalToken.bits;
    return reservation;
}

bool
CompletionTable::reserveRequestMatchesSlot(
    const CompletionSlot &slot, const CompletionReserveReq &req) const
{
    return slot.acceptId == req.acceptId &&
        slot.robKey == req.robKey &&
        slot.engine == req.engine &&
        slot.flags == req.tokenFlags &&
        slot.resourceMask == req.resourceMask &&
        slot.rangeDigest == req.rangeDigest;
}

bool
CompletionTable::reservationMatches(
    const CompletionSlot &slot,
    const CompletionReservation &reservation) const
{
    return slot.acceptId == reservation.acceptId &&
        reservation.slot != 0 &&
        slot.epoch == reservation.epoch &&
        slot.engine == reservation.engine &&
        slot.resourceMask == reservation.resourceMask &&
        slot.rangeDigest == reservation.rangeDigest &&
        reservation.provisionalToken.bits ==
            makeToken(slot.engine, reservation.slot, slot.epoch,
                      slot.flags).bits;
}

bool
CompletionTable::bumpSlotEpoch(CompletionSlot &slot)
{
    bool wrapped = false;
    ++slot.epoch;
    if (slot.epoch == 0) {
        wrapped = true;
        ++slot.epoch;
    }
    return wrapped;
}

void
CompletionTable::returnSlotToFree(uint16_t slot_index)
{
    returnSlotToFree(slots, freeFifo, epochWrapBlocked, slot_index);
}

void
CompletionTable::returnSlotToFree(
    std::vector<CompletionSlot> &slot_state,
    std::deque<uint16_t> &free_fifo,
    bool &epoch_wrap_blocked,
    uint16_t slot_index)
{
    auto &slot = slot_state[slot_index];
    if (epoch_wrap_blocked) {
        slot.state = SlotState::Reusable;
        return;
    }
    fatal_if(std::find(free_fifo.begin(), free_fifo.end(), slot_index) !=
             free_fifo.end(),
             "%s attempted to insert duplicate free slot %u\n",
             tableName.c_str(), slot_index);
    const auto epoch = slot.epoch;
    slot = CompletionSlot{};
    slot.epoch = epoch;
    free_fifo.push_back(slot_index);
}

void
CompletionTable::ensureCommitBundle()
{
    if (pendingCommit.active) {
        return;
    }
    pendingCommit = CommitBundle{};
    pendingCommit.active = true;
    pendingCommit.slots = slots;
    pendingCommit.freeFifo = freeFifo;
    pendingCommit.terrMirrorQueue = terrMirrorQueue;
    pendingCommit.terrStickyPending = terrStickyPending;
    pendingCommit.epochWrapBlocked = epochWrapBlocked;
}

std::vector<CompletionTable::CompletionSlot> &
CompletionTable::stagedSlots()
{
    ensureCommitBundle();
    return pendingCommit.slots;
}

const std::vector<CompletionTable::CompletionSlot> &
CompletionTable::visibleSlots() const
{
    return pendingCommit.active ? pendingCommit.slots : slots;
}

std::deque<uint16_t> &
CompletionTable::stagedFreeFifo()
{
    ensureCommitBundle();
    return pendingCommit.freeFifo;
}

std::deque<CompletionTable::TerrMirrorEvent> &
CompletionTable::stagedTerrMirrorQueue()
{
    ensureCommitBundle();
    return pendingCommit.terrMirrorQueue;
}

bool &
CompletionTable::stagedTerrStickyPending()
{
    ensureCommitBundle();
    return pendingCommit.terrStickyPending;
}

bool &
CompletionTable::stagedEpochWrapBlocked()
{
    ensureCommitBundle();
    return pendingCommit.epochWrapBlocked;
}

bool
CompletionTable::hasPendingCommit() const
{
    return pendingCommit.active;
}

void
CompletionTable::applyStatsDelta(const CommitStatsDelta &delta)
{
    stats.reserveAccepted += delta.reserveAccepted;
    stats.tokensCommitted += delta.tokensCommitted;
    stats.aborts += delta.aborts;
    stats.queryBusy += delta.queryBusy;
    stats.queryDoneOk += delta.queryDoneOk;
    stats.queryDoneErr += delta.queryDoneErr;
    stats.waitBusy += delta.waitBusy;
    stats.staleTokenRejects += delta.staleTokenRejects;
    stats.terrMirrorEvents += delta.terrMirrorEvents;
    stats.terrMirrorSuppressed += delta.terrMirrorSuppressed;
}

CompletionReserveResp
CompletionTable::reserveAccept(const CompletionReserveReq &req)
{
    if (req.acceptId == 0 || req.engine == CompletionEngine::Invalid ||
        req.tokenFlags != 0) {
        return rejectReserve(req, LpuErrorCode::InternalInvariant);
    }

    auto &slot_state = stagedSlots();
    auto &free_fifo = stagedFreeFifo();
    pendingCommit.stagedReserve = true;

    for (uint16_t slot_index = 1; slot_index < slot_state.size();
         ++slot_index) {
        const auto &slot = slot_state[slot_index];
        if (slot.state == SlotState::ReservedNonVisible &&
            slot.acceptId == req.acceptId && slot.robKey == req.robKey) {
            if (!reserveRequestMatchesSlot(slot, req)) {
                return rejectReserve(req, LpuErrorCode::InternalInvariant);
            }
            CompletionReserveResp resp;
            resp.header.sourceModule = "CompletionTable";
            resp.header.destModule = req.header.sourceModule;
            resp.header.status = LpuStatus::Accept;
            resp.header.tid = req.header.tid;
            resp.header.seqNum = req.header.seqNum;
            resp.header.debugId = slot.debugId;
            resp.status = LpuStatus::Accept;
            resp.reservation = makeReservation(slot_state, slot_index);
            resp.debugId = slot.debugId;
            return resp;
        }
    }

    if (free_fifo.empty()) {
        CompletionReserveResp resp;
        resp.header.sourceModule = "CompletionTable";
        resp.header.destModule = req.header.sourceModule;
        resp.header.status = LpuStatus::Stall;
        resp.header.backpressure = LpuBackpressureClass::QueueFull;
        resp.header.tid = req.header.tid;
        resp.header.seqNum = req.header.seqNum;
        resp.status = LpuStatus::Stall;
        resp.retryAfter = curTick() + 1;
        return resp;
    }

    const uint16_t slot_index = free_fifo.front();
    free_fifo.pop_front();
    auto &slot = slot_state[slot_index];
    slot.state = SlotState::ReservedNonVisible;
    slot.engine = req.engine;
    slot.flags = req.tokenFlags;
    slot.acceptId = req.acceptId;
    slot.robKey = req.robKey;
    slot.resourceMask = req.resourceMask;
    slot.rangeDigest = req.rangeDigest;
    slot.debugId = req.header.debugId;

    CompletionReserveResp resp;
    resp.header.sourceModule = "CompletionTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Accept;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.reservation = makeReservation(slot_state, slot_index);
    slot.debugId = resp.reservation.debugId;
    resp.header.debugId = slot.debugId;
    resp.status = LpuStatus::Accept;
    resp.debugId = slot.debugId;
    ++pendingCommit.stats.reserveAccepted;
    return resp;
}

CompletionCommitAcceptResp
CompletionTable::commitAccept(const CompletionCommitAcceptReq &req)
{
    auto &slot_state = stagedSlots();
    pendingCommit.stagedCommit = true;

    if (!req.downstreamReservationsCommitted ||
        req.reservation.slot == 0 ||
        req.reservation.slot >= slot_state.size()) {
        return rejectCommit(req, LpuErrorCode::InternalInvariant);
    }

    auto &slot = slot_state[req.reservation.slot];
    if (slot.state != SlotState::ReservedNonVisible ||
        req.acceptId != slot.acceptId ||
        !(req.robKey == slot.robKey) ||
        !reservationMatches(slot, req.reservation) ||
        req.provisionalToken.bits != req.reservation.provisionalToken.bits) {
        return rejectCommit(req, LpuErrorCode::InternalInvariant);
    }

    slot.state = SlotState::AllocatedBusy;
    slot.valid = true;
    slot.allocateTick = curTick();
    slot.debugId.tokenBits = req.provisionalToken.bits;

    CompletionCommitAcceptResp resp;
    resp.header.sourceModule = "CompletionTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.status = LpuStatus::Accept;
    resp.header.debugId = slot.debugId;
    resp.status = LpuStatus::Accept;
    resp.publishedToken = req.provisionalToken;
    resp.debugId = slot.debugId;
    ++pendingCommit.stats.tokensCommitted;
    return resp;
}

CompletionAbortAcceptResp
CompletionTable::abortAccept(const CompletionAbortAcceptReq &req)
{
    auto &slot_state = stagedSlots();
    auto &free_fifo = stagedFreeFifo();
    auto &epoch_wrap_blocked = stagedEpochWrapBlocked();
    pendingCommit.stagedAbort = true;

    if (req.reservation.slot == 0 ||
        req.reservation.slot >= slot_state.size()) {
        return rejectAbort(req, LpuErrorCode::InternalInvariant);
    }

    auto &slot = slot_state[req.reservation.slot];
    if (slot.state != SlotState::ReservedNonVisible ||
        req.acceptId != slot.acceptId ||
        !(req.robKey == slot.robKey) ||
        req.provisionalToken.bits != req.reservation.provisionalToken.bits ||
        !reservationMatches(slot, req.reservation)) {
        return rejectAbort(req, LpuErrorCode::InternalInvariant);
    }

    epoch_wrap_blocked |= bumpSlotEpoch(slot);
    returnSlotToFree(
        slot_state, free_fifo, epoch_wrap_blocked, req.reservation.slot);

    CompletionAbortAcceptResp resp;
    resp.header.sourceModule = "CompletionTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Accept;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.debugId;
    resp.status = LpuStatus::Accept;
    resp.returnedSlot = epoch_wrap_blocked ? 0 : req.reservation.slot;
    resp.debugId = req.debugId;
    ++pendingCommit.stats.aborts;
    return resp;
}

bool
CompletionTable::canApplyUpdate(
    const CompletionSlot &slot, const CompletionUpdateReq &req) const
{
    switch (req.kind) {
      case CompletionUpdateKind::ExecDone:
        return slot.state == SlotState::AllocatedBusy;
      case CompletionUpdateKind::RuntimeErrorPendingVis:
        return slot.state == SlotState::AllocatedBusy ||
            slot.state == SlotState::ExecDone;
      case CompletionUpdateKind::VisDoneOk:
        return (slot.state == SlotState::AllocatedBusy ||
                slot.state == SlotState::ExecDone) &&
            slot.errcode == LpuErrorCode::None && slot.resourceMask == 0;
      case CompletionUpdateKind::VisDoneErr:
        return (slot.state == SlotState::AllocatedBusy ||
                slot.state == SlotState::ExecDone) &&
            slot.resourceMask == 0;
      case CompletionUpdateKind::ReleaseAck:
        return req.releaseMask != 0 &&
            (req.releaseMask & ~slot.resourceMask) == 0;
    }
    return false;
}

CompletionUpdateResp
CompletionTable::tryUpdate(const CompletionUpdateReq &req)
{
    auto &slot_state = stagedSlots();
    auto *slot = findSlot(slot_state, req.token);
    if (slot == nullptr || slot->state == SlotState::ReservedNonVisible ||
        !tokenMatchesHeader(*slot, req.header)) {
        ++pendingCommit.stats.staleTokenRejects;
        return rejectUpdate(req, LpuErrorCode::StaleToken);
    }
    if (!canApplyUpdate(*slot, req)) {
        return rejectUpdate(req, LpuErrorCode::InternalInvariant);
    }

    switch (req.kind) {
      case CompletionUpdateKind::ExecDone:
        pendingCommit.stagedUpdate = true;
        slot->state = SlotState::ExecDone;
        slot->execDoneTick = curTick();
        break;
      case CompletionUpdateKind::VisDoneOk:
        pendingCommit.stagedUpdate = true;
        slot->state = SlotState::VisDoneDoneOk;
        slot->visDoneTick = curTick();
        break;
      case CompletionUpdateKind::RuntimeErrorPendingVis:
        pendingCommit.stagedUpdate = true;
        slot->errcode = req.errcode == LpuErrorCode::None ?
            LpuErrorCode::AsyncRuntimeFault : req.errcode;
        if (slot->state == SlotState::AllocatedBusy) {
            slot->state = SlotState::ExecDone;
            slot->execDoneTick = curTick();
        }
        break;
      case CompletionUpdateKind::VisDoneErr:
        pendingCommit.stagedUpdate = true;
        slot->state = SlotState::VisDoneDoneErr;
        slot->errcode = req.errcode == LpuErrorCode::None ?
            (slot->errcode == LpuErrorCode::None ?
             LpuErrorCode::AsyncRuntimeFault : slot->errcode) :
            req.errcode;
        slot->visDoneTick = curTick();
        if (stagedTerrStickyPending()) {
            ++pendingCommit.stats.terrMirrorSuppressed;
        } else {
            stagedTerrStickyPending() = true;
            stagedTerrMirrorQueue().push_back(TerrMirrorEvent{
                req.header.tid, req.token, slot->errcode,
                slot->debugId, curTick()});
            ++pendingCommit.stats.terrMirrorEvents;
        }
        break;
      case CompletionUpdateKind::ReleaseAck:
        pendingCommit.stagedReleaseAck = true;
        slot->resourceMask &= ~req.releaseMask;
        break;
    }

    CompletionUpdateResp resp;
    resp.header.sourceModule = "CompletionTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.header.status = LpuStatus::Accept;
    resp.status = LpuStatus::Accept;
    resp.debugId = req.header.debugId;
    return resp;
}

void
CompletionTable::markObserved(CompletionSlot &slot, CompletionQueryResp &resp)
{
    if (!slot.observed) {
        slot.observed = true;
        slot.observedTick = curTick();
        slot.state = SlotState::Observed;
        resp.observedThisCycle = true;
    }
}

CompletionQueryResp
CompletionTable::query(const CompletionQueryReq &req)
{
    auto &slot_state = stagedSlots();
    auto *slot = findSlot(slot_state, req.token);
    if (slot == nullptr || slot->state == SlotState::ReservedNonVisible ||
        !tokenMatchesHeader(*slot, req.header)) {
        ++pendingCommit.stats.staleTokenRejects;
        return rejectToken(req.header, req.token);
    }

    CompletionQueryResp resp;
    resp.header.sourceModule = "CompletionTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = slot->debugId;
    resp.debugId = slot->debugId;

    if (slot->state == SlotState::AllocatedBusy ||
        slot->state == SlotState::ExecDone) {
        resp.header.status = LpuStatus::Accept;
        resp.status = LpuStatus::Accept;
        resp.isaStateBits = 0;
        ++pendingCommit.stats.queryBusy;
        return resp;
    }

    if (slot->state == SlotState::VisDoneDoneOk) {
        resp.header.status = LpuStatus::DoneOk;
        resp.status = LpuStatus::DoneOk;
        resp.isaStateBits = doneOkIsaState;
        resp.terminalVisible = true;
        if (req.observeTerminal) {
            markObserved(*slot, resp);
            pendingCommit.stagedObserve = resp.observedThisCycle;
        }
        ++pendingCommit.stats.queryDoneOk;
        return resp;
    }

    if (slot->state == SlotState::VisDoneDoneErr) {
        resp.header.status = LpuStatus::DoneErr;
        resp.header.error = slot->errcode;
        resp.status = LpuStatus::DoneErr;
        resp.isaStateBits = doneErrIsaState;
        resp.errcode = slot->errcode;
        resp.terminalVisible = true;
        if (req.observeTerminal) {
            markObserved(*slot, resp);
            pendingCommit.stagedObserve = resp.observedThisCycle;
        }
        ++pendingCommit.stats.queryDoneErr;
        return resp;
    }

    ++pendingCommit.stats.staleTokenRejects;
    return rejectToken(req.header, req.token);
}

CompletionWaitResp
CompletionTable::wait(const CompletionWaitReq &req)
{
    CompletionQueryReq query_req;
    query_req.header = req.header;
    query_req.token = req.token;
    query_req.observeTerminal = true;
    auto resp = query(query_req);
    if (resp.status == LpuStatus::Accept && !resp.terminalVisible) {
        resp.header.status = LpuStatus::Stall;
        resp.header.backpressure = LpuBackpressureClass::CreditUnavailable;
        resp.status = LpuStatus::Stall;
        resp.retryAfter = curTick() + 1;
        if (pendingCommit.active) {
            --pendingCommit.stats.queryBusy;
            ++pendingCommit.stats.waitBusy;
        }
    }
    return resp;
}

CompletionRecycleResp
CompletionTable::tryRecycleObserved(const Token &token)
{
    CompletionRecycleResp resp;
    auto &slot_state = stagedSlots();
    auto &free_fifo = stagedFreeFifo();
    auto &epoch_wrap_blocked = stagedEpochWrapBlocked();
    auto *slot = findSlot(slot_state, token);
    if (slot == nullptr || slot->state != SlotState::Observed ||
        slot->resourceMask != 0) {
        resp.status = LpuStatus::Reject;
        resp.error = LpuErrorCode::StaleToken;
        return resp;
    }

    const TokenBits parts = decodeToken(token);
    slot->state = SlotState::Reusable;
    pendingCommit.stagedRecycle = true;
    epoch_wrap_blocked |= bumpSlotEpoch(*slot);
    returnSlotToFree(slot_state, free_fifo, epoch_wrap_blocked, parts.slot);
    resp.status = LpuStatus::Accept;
    resp.recycledSlot = epoch_wrap_blocked ? 0 : parts.slot;
    return resp;
}

CompletionTokenSnapshot
CompletionTable::peekToken(const Token &token) const
{
    CompletionTokenSnapshot snapshot;
    const TokenBits parts = decodeToken(token);
    const auto &slot_state = visibleSlots();
    const auto *slot = findSlot(slot_state, token);
    if (slot == nullptr) {
        return snapshot;
    }
    snapshot.valid = true;
    snapshot.slot = parts.slot;
    snapshot.epoch = parts.epoch;
    snapshot.state = static_cast<uint8_t>(slot->state);
    snapshot.engine = slot->engine;
    snapshot.errcode = slot->errcode;
    snapshot.debugId = slot->debugId;
    return snapshot;
}

void
CompletionTable::evaluate()
{
    if (pendingCommit.active) {
        pendingCommit.evaluated = true;
    }
}

void
CompletionTable::commitTick()
{
    if (!pendingCommit.active) {
        return;
    }

    fatal_if(!pendingCommit.evaluated,
             "%s commitTick called before evaluate on pending bundle\n",
             tableName.c_str());
    for (uint16_t slot_index = 1; slot_index < pendingCommit.slots.size();
         ++slot_index) {
        auto &slot = pendingCommit.slots[slot_index];
        if (slot.state == SlotState::Observed && slot.resourceMask == 0) {
            slot.state = SlotState::Reusable;
            pendingCommit.stagedRecycle = true;
            pendingCommit.epochWrapBlocked |= bumpSlotEpoch(slot);
            returnSlotToFree(
                pendingCommit.slots, pendingCommit.freeFifo,
                pendingCommit.epochWrapBlocked, slot_index);
        }
    }
    slots = pendingCommit.slots;
    freeFifo = pendingCommit.freeFifo;
    terrMirrorQueue = pendingCommit.terrMirrorQueue;
    terrStickyPending = pendingCommit.terrStickyPending;
    epochWrapBlocked = pendingCommit.epochWrapBlocked;
    applyStatsDelta(pendingCommit.stats);
    pendingCommit = CommitBundle{};
}

DrainState
CompletionTable::drain()
{
    if (pendingCommit.active) {
        return DrainState::Draining;
    }
    if (epochWrapBlocked) {
        return DrainState::Draining;
    }
    for (const auto &slot : slots) {
        if (slot.state != SlotState::Free) {
            return DrainState::Draining;
        }
    }
    return DrainState::Drained;
}

void
CompletionTable::serialize(CheckpointOut &cp) const
{
    uint64_t completionSlotCount = slots.size();
    std::vector<uint64_t> slotState;
    std::vector<uint64_t> slotEpoch;
    std::vector<uint64_t> slotEngine;
    std::vector<uint64_t> slotFlags;
    std::vector<uint64_t> slotAcceptId;
    std::vector<uint64_t> slotRobTid;
    std::vector<uint64_t> slotRobSeqNum;
    std::vector<uint64_t> slotTid;
    std::vector<uint64_t> slotSeqNum;
    std::vector<uint64_t> slotDebugTokenBits;
    std::vector<uint64_t> slotDebugDescriptorId;
    std::vector<uint64_t> slotDebugModuleId;
    std::vector<uint64_t> slotValid;
    std::vector<uint64_t> slotObserved;
    std::vector<uint64_t> slotErrcode;
    std::vector<uint64_t> slotResourceMask;
    std::vector<uint64_t> slotRangeDigest;
    std::vector<uint64_t> slotAllocateTick;
    std::vector<uint64_t> slotExecDoneTick;
    std::vector<uint64_t> slotVisDoneTick;
    std::vector<uint64_t> slotObservedTick;

    for (const auto &slot : slots) {
        slotState.push_back(static_cast<uint64_t>(slot.state));
        slotEpoch.push_back(slot.epoch);
        slotEngine.push_back(static_cast<uint64_t>(slot.engine));
        slotFlags.push_back(slot.flags);
        slotAcceptId.push_back(slot.acceptId);
        slotRobTid.push_back(slot.robKey.tid);
        slotRobSeqNum.push_back(slot.robKey.seqNum);
        slotTid.push_back(slot.debugId.tid);
        slotSeqNum.push_back(slot.debugId.seqNum);
        slotDebugTokenBits.push_back(slot.debugId.tokenBits);
        slotDebugDescriptorId.push_back(slot.debugId.descriptorId);
        slotDebugModuleId.push_back(slot.debugId.moduleId);
        slotValid.push_back(slot.valid);
        slotObserved.push_back(slot.observed);
        slotErrcode.push_back(static_cast<uint64_t>(slot.errcode));
        slotResourceMask.push_back(slot.resourceMask);
        slotRangeDigest.push_back(slot.rangeDigest);
        slotAllocateTick.push_back(slot.allocateTick);
        slotExecDoneTick.push_back(slot.execDoneTick);
        slotVisDoneTick.push_back(slot.visDoneTick);
        slotObservedTick.push_back(slot.observedTick);
    }

    std::vector<uint64_t> freeSlots;
    for (auto slot : freeFifo) {
        freeSlots.push_back(slot);
    }

    std::vector<uint64_t> terrMirrorTid;
    std::vector<uint64_t> terrMirrorToken;
    std::vector<uint64_t> terrMirrorErrcode;
    std::vector<uint64_t> terrMirrorDebugTid;
    std::vector<uint64_t> terrMirrorDebugSeqNum;
    std::vector<uint64_t> terrMirrorDebugTokenBits;
    std::vector<uint64_t> terrMirrorDebugDescriptorId;
    std::vector<uint64_t> terrMirrorDebugModuleId;
    std::vector<uint64_t> terrMirrorCycle;
    for (const auto &event : terrMirrorQueue) {
        terrMirrorTid.push_back(event.tid);
        terrMirrorToken.push_back(event.token.bits);
        terrMirrorErrcode.push_back(static_cast<uint64_t>(event.errcode));
        terrMirrorDebugTid.push_back(event.debugId.tid);
        terrMirrorDebugSeqNum.push_back(event.debugId.seqNum);
        terrMirrorDebugTokenBits.push_back(event.debugId.tokenBits);
        terrMirrorDebugDescriptorId.push_back(event.debugId.descriptorId);
        terrMirrorDebugModuleId.push_back(event.debugId.moduleId);
        terrMirrorCycle.push_back(event.cycle);
    }

    uint64_t terrSticky = terrStickyPending;
    uint64_t terrMirrorCount = terrMirrorQueue.size();
    uint64_t completionEpochWrapBlocked = epochWrapBlocked;

    paramOut(cp, "completionSlotCount", completionSlotCount);
    arrayParamOut(cp, "completionSlotState", slotState);
    arrayParamOut(cp, "completionSlotEpoch", slotEpoch);
    arrayParamOut(cp, "completionSlotEngine", slotEngine);
    arrayParamOut(cp, "completionSlotFlags", slotFlags);
    arrayParamOut(cp, "completionSlotAcceptId", slotAcceptId);
    arrayParamOut(cp, "completionSlotRobTid", slotRobTid);
    arrayParamOut(cp, "completionSlotRobSeqNum", slotRobSeqNum);
    arrayParamOut(cp, "completionSlotTid", slotTid);
    arrayParamOut(cp, "completionSlotSeqNum", slotSeqNum);
    arrayParamOut(cp, "completionSlotDebugTokenBits", slotDebugTokenBits);
    arrayParamOut(cp, "completionSlotDebugDescriptorId",
                  slotDebugDescriptorId);
    arrayParamOut(cp, "completionSlotDebugModuleId", slotDebugModuleId);
    arrayParamOut(cp, "completionSlotValid", slotValid);
    arrayParamOut(cp, "completionSlotObserved", slotObserved);
    arrayParamOut(cp, "completionSlotErrcode", slotErrcode);
    arrayParamOut(cp, "completionSlotResourceMask", slotResourceMask);
    arrayParamOut(cp, "completionSlotRangeDigest", slotRangeDigest);
    arrayParamOut(cp, "completionSlotAllocateTick", slotAllocateTick);
    arrayParamOut(cp, "completionSlotExecDoneTick", slotExecDoneTick);
    arrayParamOut(cp, "completionSlotVisDoneTick", slotVisDoneTick);
    arrayParamOut(cp, "completionSlotObservedTick", slotObservedTick);
    arrayParamOut(cp, "completionFreeFifo", freeSlots);
    paramOut(cp, "completionTerrStickyPending", terrSticky);
    paramOut(cp, "completionEpochWrapBlocked", completionEpochWrapBlocked);
    paramOut(cp, "completionTerrMirrorCount", terrMirrorCount);
    arrayParamOut(cp, "completionTerrMirrorTid", terrMirrorTid);
    arrayParamOut(cp, "completionTerrMirrorToken", terrMirrorToken);
    arrayParamOut(cp, "completionTerrMirrorErrcode", terrMirrorErrcode);
    arrayParamOut(cp, "completionTerrMirrorDebugTid", terrMirrorDebugTid);
    arrayParamOut(cp, "completionTerrMirrorDebugSeqNum",
                  terrMirrorDebugSeqNum);
    arrayParamOut(cp, "completionTerrMirrorDebugTokenBits",
                  terrMirrorDebugTokenBits);
    arrayParamOut(cp, "completionTerrMirrorDebugDescriptorId",
                  terrMirrorDebugDescriptorId);
    arrayParamOut(cp, "completionTerrMirrorDebugModuleId",
                  terrMirrorDebugModuleId);
    arrayParamOut(cp, "completionTerrMirrorCycle", terrMirrorCycle);
}

void
CompletionTable::unserialize(CheckpointIn &cp)
{
    uint64_t completionSlotCount = 0;
    std::vector<uint64_t> slotState;
    std::vector<uint64_t> slotEpoch;
    std::vector<uint64_t> slotEngine;
    std::vector<uint64_t> slotFlags;
    std::vector<uint64_t> slotAcceptId;
    std::vector<uint64_t> slotRobTid;
    std::vector<uint64_t> slotRobSeqNum;
    std::vector<uint64_t> slotTid;
    std::vector<uint64_t> slotSeqNum;
    std::vector<uint64_t> slotDebugTokenBits;
    std::vector<uint64_t> slotDebugDescriptorId;
    std::vector<uint64_t> slotDebugModuleId;
    std::vector<uint64_t> slotValid;
    std::vector<uint64_t> slotObserved;
    std::vector<uint64_t> slotErrcode;
    std::vector<uint64_t> slotResourceMask;
    std::vector<uint64_t> slotRangeDigest;
    std::vector<uint64_t> slotAllocateTick;
    std::vector<uint64_t> slotExecDoneTick;
    std::vector<uint64_t> slotVisDoneTick;
    std::vector<uint64_t> slotObservedTick;
    std::vector<uint64_t> freeSlots;
    std::vector<uint64_t> terrMirrorTid;
    std::vector<uint64_t> terrMirrorToken;
    std::vector<uint64_t> terrMirrorErrcode;
    std::vector<uint64_t> terrMirrorDebugTid;
    std::vector<uint64_t> terrMirrorDebugSeqNum;
    std::vector<uint64_t> terrMirrorDebugTokenBits;
    std::vector<uint64_t> terrMirrorDebugDescriptorId;
    std::vector<uint64_t> terrMirrorDebugModuleId;
    std::vector<uint64_t> terrMirrorCycle;
    uint64_t terrSticky = 0;
    uint64_t terrMirrorCount = 0;
    uint64_t completionEpochWrapBlocked = 0;

    paramIn(cp, "completionSlotCount", completionSlotCount);
    fatal_if(completionSlotCount != slots.size(),
             "%s checkpoint has %llu slots, expected %llu\n",
             tableName.c_str(),
             static_cast<unsigned long long>(completionSlotCount),
             static_cast<unsigned long long>(slots.size()));

    arrayParamIn(cp, "completionSlotState", slotState);
    arrayParamIn(cp, "completionSlotEpoch", slotEpoch);
    arrayParamIn(cp, "completionSlotEngine", slotEngine);
    arrayParamIn(cp, "completionSlotFlags", slotFlags);
    arrayParamIn(cp, "completionSlotAcceptId", slotAcceptId);
    arrayParamIn(cp, "completionSlotRobTid", slotRobTid);
    arrayParamIn(cp, "completionSlotRobSeqNum", slotRobSeqNum);
    arrayParamIn(cp, "completionSlotTid", slotTid);
    arrayParamIn(cp, "completionSlotSeqNum", slotSeqNum);
    arrayParamIn(cp, "completionSlotDebugTokenBits", slotDebugTokenBits);
    arrayParamIn(cp, "completionSlotDebugDescriptorId",
                 slotDebugDescriptorId);
    arrayParamIn(cp, "completionSlotDebugModuleId", slotDebugModuleId);
    arrayParamIn(cp, "completionSlotValid", slotValid);
    arrayParamIn(cp, "completionSlotObserved", slotObserved);
    arrayParamIn(cp, "completionSlotErrcode", slotErrcode);
    arrayParamIn(cp, "completionSlotResourceMask", slotResourceMask);
    arrayParamIn(cp, "completionSlotRangeDigest", slotRangeDigest);
    arrayParamIn(cp, "completionSlotAllocateTick", slotAllocateTick);
    arrayParamIn(cp, "completionSlotExecDoneTick", slotExecDoneTick);
    arrayParamIn(cp, "completionSlotVisDoneTick", slotVisDoneTick);
    arrayParamIn(cp, "completionSlotObservedTick", slotObservedTick);
    arrayParamIn(cp, "completionFreeFifo", freeSlots);
    paramIn(cp, "completionTerrStickyPending", terrSticky);
    paramIn(cp, "completionEpochWrapBlocked", completionEpochWrapBlocked);
    paramIn(cp, "completionTerrMirrorCount", terrMirrorCount);
    arrayParamIn(cp, "completionTerrMirrorTid", terrMirrorTid);
    arrayParamIn(cp, "completionTerrMirrorToken", terrMirrorToken);
    arrayParamIn(cp, "completionTerrMirrorErrcode", terrMirrorErrcode);
    arrayParamIn(cp, "completionTerrMirrorDebugTid", terrMirrorDebugTid);
    arrayParamIn(cp, "completionTerrMirrorDebugSeqNum",
                 terrMirrorDebugSeqNum);
    arrayParamIn(cp, "completionTerrMirrorDebugTokenBits",
                 terrMirrorDebugTokenBits);
    arrayParamIn(cp, "completionTerrMirrorDebugDescriptorId",
                 terrMirrorDebugDescriptorId);
    arrayParamIn(cp, "completionTerrMirrorDebugModuleId",
                 terrMirrorDebugModuleId);
    arrayParamIn(cp, "completionTerrMirrorCycle", terrMirrorCycle);

    const auto expected = slots.size();
    fatal_if(slotState.size() != expected || slotEpoch.size() != expected ||
             slotEngine.size() != expected || slotFlags.size() != expected ||
             slotAcceptId.size() != expected || slotRobTid.size() != expected ||
             slotRobSeqNum.size() != expected || slotTid.size() != expected ||
             slotSeqNum.size() != expected ||
             slotDebugTokenBits.size() != expected ||
             slotDebugDescriptorId.size() != expected ||
             slotDebugModuleId.size() != expected ||
             slotValid.size() != expected || slotObserved.size() != expected ||
             slotErrcode.size() != expected ||
             slotResourceMask.size() != expected ||
             slotRangeDigest.size() != expected ||
             slotAllocateTick.size() != expected ||
             slotExecDoneTick.size() != expected ||
             slotVisDoneTick.size() != expected ||
             slotObservedTick.size() != expected,
             "%s checkpoint completion slot arrays have inconsistent sizes\n",
             tableName.c_str());

    for (std::size_t i = 0; i < slots.size(); ++i) {
        auto &slot = slots[i];
        slot.state = static_cast<SlotState>(slotState[i]);
        slot.epoch = static_cast<uint16_t>(slotEpoch[i]);
        slot.engine = static_cast<CompletionEngine>(slotEngine[i]);
        slot.flags = static_cast<uint8_t>(slotFlags[i]);
        slot.acceptId = slotAcceptId[i];
        slot.robKey.tid = static_cast<ThreadID>(slotRobTid[i]);
        slot.robKey.seqNum = static_cast<InstSeqNum>(slotRobSeqNum[i]);
        slot.debugId.tid = static_cast<ThreadID>(slotTid[i]);
        slot.debugId.seqNum = static_cast<InstSeqNum>(slotSeqNum[i]);
        slot.debugId.tokenBits = slotDebugTokenBits[i];
        slot.debugId.descriptorId = slotDebugDescriptorId[i];
        slot.debugId.moduleId = static_cast<uint32_t>(slotDebugModuleId[i]);
        slot.valid = slotValid[i] != 0;
        slot.observed = slotObserved[i] != 0;
        slot.errcode = static_cast<LpuErrorCode>(slotErrcode[i]);
        slot.resourceMask = slotResourceMask[i];
        slot.rangeDigest = slotRangeDigest[i];
        slot.allocateTick = slotAllocateTick[i];
        slot.execDoneTick = slotExecDoneTick[i];
        slot.visDoneTick = slotVisDoneTick[i];
        slot.observedTick = slotObservedTick[i];
        if (slot.debugId.tokenBits == 0) {
            slot.debugId.tokenBits = makeToken(
                slot.engine, static_cast<uint16_t>(i), slot.epoch,
                slot.flags).bits;
        }
    }

    fatal_if(slots[0].state != SlotState::Free || slots[0].epoch != 0 ||
             slots[0].valid || slots[0].engine != CompletionEngine::Invalid,
             "%s checkpoint slot zero must remain permanently invalid\n",
             tableName.c_str());

    std::vector<bool> seenFree(slots.size(), false);
    freeFifo.clear();
    for (auto slot : freeSlots) {
        fatal_if(slot == 0 || slot >= slots.size() ||
                 slots[slot].state != SlotState::Free,
                 "%s checkpoint free FIFO contains invalid slot %llu\n",
                 tableName.c_str(), static_cast<unsigned long long>(slot));
        fatal_if(seenFree[slot],
                 "%s checkpoint free FIFO contains duplicate slot %llu\n",
                 tableName.c_str(), static_cast<unsigned long long>(slot));
        seenFree[slot] = true;
        freeFifo.push_back(static_cast<uint16_t>(slot));
    }
    for (std::size_t i = 1; i < slots.size(); ++i) {
        const auto &slot = slots[i];
        if (slot.state == SlotState::Free) {
            fatal_if(!seenFree[i],
                     "%s checkpoint free slot %llu is missing from FIFO\n",
                     tableName.c_str(),
                     static_cast<unsigned long long>(i));
            continue;
        }
        fatal_if(seenFree[i],
                 "%s checkpoint live slot %llu also appears in free FIFO\n",
                 tableName.c_str(), static_cast<unsigned long long>(i));
        fatal_if(slot.epoch == 0 ||
                 slot.engine == CompletionEngine::Invalid,
                 "%s checkpoint live slot %llu has invalid epoch/engine\n",
                 tableName.c_str(), static_cast<unsigned long long>(i));
        fatal_if((slot.state == SlotState::VisDoneDoneOk &&
                  slot.errcode != LpuErrorCode::None) ||
                 (slot.state == SlotState::VisDoneDoneErr &&
                  slot.errcode == LpuErrorCode::None),
                 "%s checkpoint terminal slot %llu has inconsistent errcode\n",
                 tableName.c_str(), static_cast<unsigned long long>(i));
    }
    terrStickyPending = terrSticky != 0;
    epochWrapBlocked = completionEpochWrapBlocked != 0;
    terrMirrorQueue.clear();
    fatal_if(terrMirrorTid.size() != terrMirrorCount ||
             terrMirrorToken.size() != terrMirrorCount ||
             terrMirrorErrcode.size() != terrMirrorCount ||
             terrMirrorDebugTid.size() != terrMirrorCount ||
             terrMirrorDebugSeqNum.size() != terrMirrorCount ||
             terrMirrorDebugTokenBits.size() != terrMirrorCount ||
             terrMirrorDebugDescriptorId.size() != terrMirrorCount ||
             terrMirrorDebugModuleId.size() != terrMirrorCount ||
             terrMirrorCycle.size() != terrMirrorCount,
             "%s checkpoint terr mirror arrays have inconsistent sizes\n",
             tableName.c_str());
    for (uint64_t i = 0; i < terrMirrorCount; ++i) {
        TerrMirrorEvent event;
        event.tid = static_cast<ThreadID>(terrMirrorTid[i]);
        event.token.bits = terrMirrorToken[i];
        event.errcode = static_cast<LpuErrorCode>(terrMirrorErrcode[i]);
        event.debugId.tid = static_cast<ThreadID>(terrMirrorDebugTid[i]);
        event.debugId.seqNum =
            static_cast<InstSeqNum>(terrMirrorDebugSeqNum[i]);
        event.debugId.tokenBits = terrMirrorDebugTokenBits[i];
        event.debugId.descriptorId = terrMirrorDebugDescriptorId[i];
        event.debugId.moduleId =
            static_cast<uint32_t>(terrMirrorDebugModuleId[i]);
        event.cycle = terrMirrorCycle[i];
        terrMirrorQueue.push_back(event);
    }
}

} // namespace gem5::lpu
