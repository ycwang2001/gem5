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

void
CompletionTable::setSharedStats(LpuStatsRoot *stats_root)
{
    sharedStats = stats_root;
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
    const bool tid_matches = header.tid == InvalidThreadID ||
        slot.robKey.tid == InvalidThreadID || header.tid == slot.robKey.tid;
    const bool context_matches = header.contextId == InvalidContextID ||
        slot.contextId == InvalidContextID ||
        header.contextId == slot.contextId;
    return tid_matches && context_matches;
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
    reservation.visibilityReleaseMask = slot.visibilityReleaseMask;
    reservation.reuseReleaseMask = slot.reuseReleaseMask;
    reservation.releaseRecords = slot.releaseRecords;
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
        slot.resourceMask == initialResourceMask(req) &&
        slot.visibilityReleaseMask == initialVisibilityReleaseMask(req) &&
        slot.reuseReleaseMask == initialReuseReleaseMask(req) &&
        releaseRecordsMatch(slot.releaseRecords, initialReleaseRecords(req)) &&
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
        slot.visibilityReleaseMask == reservation.visibilityReleaseMask &&
        slot.reuseReleaseMask == reservation.reuseReleaseMask &&
        releaseRecordsMatch(slot.releaseRecords, reservation.releaseRecords) &&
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
}

CompletionTable::WorkingState
CompletionTable::buildWorkingState() const
{
    WorkingState state;
    state.slots = slots;
    state.freeFifo = freeFifo;
    state.terrMirrorQueue = terrMirrorQueue;
    state.terrStickyPending = terrStickyPending;
    state.terrStickyTids = terrStickyTids;
    state.epochWrapBlocked = epochWrapBlocked;
    return state;
}

void
CompletionTable::applyReserveIntent(
    WorkingState &state, const ReserveIntent &intent) const
{
    const uint16_t slot_index = intent.reservation.slot;
    auto &slot = state.slots[slot_index];

    slot.state = SlotState::ReservedNonVisible;
    slot.engine = intent.req.engine;
    slot.flags = intent.req.tokenFlags;
    slot.acceptId = intent.req.acceptId;
    slot.robKey = intent.req.robKey;
    slot.contextId = intent.req.header.contextId;
    slot.resourceMask = initialResourceMask(intent.req);
    slot.visibilityReleaseMask =
        initialVisibilityReleaseMask(intent.req);
    slot.reuseReleaseMask = initialReuseReleaseMask(intent.req);
    slot.releaseRecords = initialReleaseRecords(intent.req);
    slot.rangeDigest = intent.req.rangeDigest;
    slot.debugId = intent.req.header.debugId;
    slot.debugId.tokenBits = intent.reservation.provisionalToken.bits;

    auto free_it = std::find(state.freeFifo.begin(), state.freeFifo.end(),
                             slot_index);
    fatal_if(free_it == state.freeFifo.end(),
             "%s reserve intent references non-free slot %u\n",
             tableName.c_str(), slot_index);
    state.freeFifo.erase(free_it);
}

void
CompletionTable::applyAbortIntent(
    WorkingState &state, const AbortAcceptIntent &intent)
{
    auto &slot = state.slots[intent.req.reservation.slot];
    state.epochWrapBlocked |= bumpSlotEpoch(slot);
    returnSlotToFree(state.slots, state.freeFifo, state.epochWrapBlocked,
                     intent.req.reservation.slot);
}

void
CompletionTable::applyCommitIntent(
    WorkingState &state, const CommitAcceptIntent &intent, bool count_stats)
{
    auto &slot = state.slots[intent.req.reservation.slot];
    const Token token = intent.req.provisionalToken;
    slot.state = SlotState::AllocatedBusy;
    slot.valid = true;
    slot.allocateTick = curTick();
    slot.debugId.tokenBits = token.bits;
    if (count_stats) {
        pendingCommit.stats.tokenLifecycle.push_back(
            {token, LpuTokenTransition::Allocated, 0, slot.debugId,
             slot.allocateTick});
    }
}

void
CompletionTable::applyUpdateIntents(WorkingState &state, bool count_stats)
{
    for (const auto &intent : pendingCommit.updateIntents) {
        if (intent.req.kind == CompletionUpdateKind::ExecDone ||
            intent.req.kind == CompletionUpdateKind::RuntimeErrorPendingVis) {
            applyUpdateIntent(state, intent, count_stats);
        }
    }
    for (const auto &intent : pendingCommit.updateIntents) {
        if (intent.req.kind == CompletionUpdateKind::ReleaseAck) {
            applyUpdateIntent(state, intent, count_stats);
        }
    }
    for (const auto &intent : pendingCommit.updateIntents) {
        if (intent.req.kind == CompletionUpdateKind::VisDoneOk ||
            intent.req.kind == CompletionUpdateKind::VisDoneErr) {
            applyUpdateIntent(state, intent, count_stats);
        }
    }
}

void
CompletionTable::applyUpdateIntent(
    WorkingState &state, const UpdateIntent &intent, bool count_stats)
{
    auto *slot = findSlot(state.slots, intent.req.token);
    fatal_if(slot == nullptr,
             "%s update intent lost token %#llx before commit\n",
             tableName.c_str(),
             static_cast<unsigned long long>(intent.req.token.bits));

    switch (intent.req.kind) {
      case CompletionUpdateKind::ExecDone:
        slot->state = SlotState::ExecDone;
        slot->execDoneTick = curTick();
        if (count_stats) {
            pendingCommit.stats.tokenLifecycle.push_back(
                {intent.req.token, LpuTokenTransition::ExecDone, 0,
                 slot->debugId, slot->execDoneTick});
        }
        break;
      case CompletionUpdateKind::VisDoneOk:
        fatal_if(hasVisibilityReleaseBlockers(*slot),
                 "%s terminal visibility still has release blockers %#llx\n",
                 tableName.c_str(),
                 static_cast<unsigned long long>(
                     slot->visibilityReleaseMask));
        slot->state = SlotState::VisDoneDoneOk;
        slot->visDoneTick = curTick();
        if (count_stats) {
            pendingCommit.stats.tokenLifecycle.push_back(
                {intent.req.token, LpuTokenTransition::VisDone,
                 slot->visDoneTick - slot->execDoneTick, slot->debugId,
                 slot->visDoneTick});
        }
        break;
      case CompletionUpdateKind::RuntimeErrorPendingVis:
        slot->errcode = intent.req.errcode == LpuErrorCode::None ?
            LpuErrorCode::AsyncRuntimeFault : intent.req.errcode;
        if (slot->state == SlotState::AllocatedBusy) {
            slot->state = SlotState::ExecDone;
            slot->execDoneTick = curTick();
            if (count_stats) {
                pendingCommit.stats.tokenLifecycle.push_back(
                    {intent.req.token, LpuTokenTransition::ExecDone, 0,
                     slot->debugId, slot->execDoneTick});
            }
        }
        break;
      case CompletionUpdateKind::VisDoneErr:
        {
        fatal_if(hasVisibilityReleaseBlockers(*slot),
                 "%s terminal error visibility still has release blockers "
                 "%#llx\n",
                 tableName.c_str(),
                 static_cast<unsigned long long>(
                     slot->visibilityReleaseMask));
        slot->state = SlotState::VisDoneDoneErr;
        slot->errcode = intent.req.errcode == LpuErrorCode::None ?
            (slot->errcode == LpuErrorCode::None ?
             LpuErrorCode::AsyncRuntimeFault : slot->errcode) :
            intent.req.errcode;
        slot->visDoneTick = curTick();
        if (count_stats) {
            pendingCommit.stats.tokenLifecycle.push_back(
                {intent.req.token, LpuTokenTransition::VisDone,
                 slot->visDoneTick - slot->execDoneTick, slot->debugId,
                 slot->visDoneTick, slot->errcode});
            pendingCommit.stats.tokenLifecycle.push_back(
                {intent.req.token, LpuTokenTransition::DoneErr, 0,
                 slot->debugId, slot->visDoneTick, slot->errcode});
            pendingCommit.stats.asyncFaults.push_back(
                {asyncModuleForEngine(slot->engine), intent.req.token,
                 slot->debugId, slot->visDoneTick, slot->errcode});
        }
        const ThreadID owner_tid = slot->robKey.tid;
        if (terrStickyForTid(state, owner_tid)) {
            if (count_stats) {
                ++pendingCommit.stats.terrMirrorSuppressed;
            }
        } else {
            setTerrStickyForTid(state, owner_tid);
            state.terrMirrorQueue.push_back(TerrMirrorEvent{
                owner_tid, intent.req.token, slot->errcode,
                slot->debugId, curTick()});
            if (count_stats) {
                ++pendingCommit.stats.terrMirrorEvents;
            }
        }
        break;
        }
      case CompletionUpdateKind::ReleaseAck:
        {
        const uint64_t visibility_mask =
            visibilityReleaseMaskForReq(intent.req);
        const uint64_t reuse_mask = reuseReleaseMaskForReq(intent.req);
        const std::string owner_module =
            releaseOwnerModule(intent.req.header);
        clearReleaseRecords(
            slot->releaseRecords, owner_module, ReleaseGateClass::Visibility,
            visibility_mask);
        clearReleaseRecords(
            slot->releaseRecords, owner_module, ReleaseGateClass::Reuse,
            reuse_mask);
        refreshReleaseMaskCaches(*slot);
        break;
        }
    }
}

void
CompletionTable::applyObserveIntent(
    WorkingState &state, const ObserveIntent &intent, bool count_stats)
{
    auto *slot = findSlot(state.slots, intent.token);
    fatal_if(slot == nullptr,
             "%s observe intent lost token %#llx before commit\n",
             tableName.c_str(),
             static_cast<unsigned long long>(intent.token.bits));
    if (!slot->observed) {
        slot->observed = true;
        slot->observedTick = curTick();
        slot->state = SlotState::Observed;
        if (count_stats) {
            pendingCommit.stats.tokenLifecycle.push_back(
                {intent.token, LpuTokenTransition::Observed, 0,
                 slot->debugId, slot->observedTick});
        }
    }
}

void
CompletionTable::applyRecycleIntent(
    WorkingState &state, const RecycleIntent &intent, bool count_stats)
{
    auto *slot = findSlot(state.slots, intent.token);
    fatal_if(slot == nullptr,
             "%s recycle intent lost token %#llx before commit\n",
             tableName.c_str(),
             static_cast<unsigned long long>(intent.token.bits));
    const TokenBits parts = decodeToken(intent.token);
    slot->state = SlotState::Reusable;
    if (count_stats) {
        pendingCommit.stats.tokenLifecycle.push_back(
            {intent.token, LpuTokenTransition::Reusable, 0,
             slot->debugId, curTick()});
    }
    state.epochWrapBlocked |= bumpSlotEpoch(*slot);
    returnSlotToFree(state.slots, state.freeFifo, state.epochWrapBlocked,
                     parts.slot);
}

bool
CompletionTable::terrStickyForTid(
    const WorkingState &state, ThreadID tid) const
{
    if (tid == InvalidThreadID) {
        return state.terrStickyPending;
    }
    return std::find(
        state.terrStickyTids.begin(), state.terrStickyTids.end(), tid) !=
        state.terrStickyTids.end();
}

void
CompletionTable::setTerrStickyForTid(
    WorkingState &state, ThreadID tid) const
{
    if (tid == InvalidThreadID) {
        state.terrStickyPending = true;
        return;
    }
    if (!terrStickyForTid(state, tid)) {
        state.terrStickyTids.push_back(tid);
    }
}

bool
CompletionTable::hasPendingCommitAccept(
    const CompletionReservation &reservation) const
{
    return std::any_of(
        pendingCommit.commitIntents.begin(), pendingCommit.commitIntents.end(),
        [&reservation](const CommitAcceptIntent &intent) {
            return intent.req.reservation.slot == reservation.slot &&
                intent.req.reservation.epoch == reservation.epoch &&
                intent.req.reservation.provisionalToken.bits ==
                reservation.provisionalToken.bits;
        });
}

bool
CompletionTable::hasPendingAbortAccept(
    const CompletionReservation &reservation) const
{
    return std::any_of(
        pendingCommit.abortIntents.begin(), pendingCommit.abortIntents.end(),
        [&reservation](const AbortAcceptIntent &intent) {
            return intent.req.reservation.slot == reservation.slot &&
                intent.req.reservation.epoch == reservation.epoch &&
                intent.req.reservation.provisionalToken.bits ==
                reservation.provisionalToken.bits;
        });
}

bool
CompletionTable::hasPendingObserve(Token token) const
{
    return std::any_of(
        pendingCommit.observeIntents.begin(), pendingCommit.observeIntents.end(),
        [token](const ObserveIntent &intent) {
            return intent.token.bits == token.bits;
        });
}

bool
CompletionTable::hasPendingRecycle(Token token) const
{
    return std::any_of(
        pendingCommit.recycleIntents.begin(), pendingCommit.recycleIntents.end(),
        [token](const RecycleIntent &intent) {
            return intent.token.bits == token.bits;
        });
}

bool
CompletionTable::hasPendingCommit() const
{
    return pendingCommit.active;
}

uint64_t
CompletionTable::initialVisibilityReleaseMask(
    const CompletionReserveReq &req) const
{
    return releaseMaskForGate(
        initialReleaseRecords(req), ReleaseGateClass::Visibility);
}

uint64_t
CompletionTable::initialReuseReleaseMask(const CompletionReserveReq &req) const
{
    return releaseMaskForGate(
        initialReleaseRecords(req), ReleaseGateClass::Reuse);
}

uint64_t
CompletionTable::initialResourceMask(const CompletionReserveReq &req) const
{
    return aggregateReleaseMask(initialReleaseRecords(req));
}

std::vector<ResourceReleaseRecord>
CompletionTable::initialReleaseRecords(const CompletionReserveReq &req) const
{
    std::vector<ResourceReleaseRecord> records;
    const std::string owner_module = releaseOwnerModule(req.header);
    if (req.visibilityReleaseMask != 0) {
        records.push_back(ResourceReleaseRecord{
            owner_module, req.visibilityReleaseMask,
            ReleaseGateClass::Visibility});
    }
    if (req.reuseReleaseMask != 0 || req.visibilityReleaseMask != 0) {
        if (req.reuseReleaseMask != 0) {
            records.push_back(ResourceReleaseRecord{
                owner_module, req.reuseReleaseMask, ReleaseGateClass::Reuse});
        }
        return records;
    }
    if (req.resourceMask != 0) {
        records.push_back(ResourceReleaseRecord{
            owner_module, req.resourceMask, ReleaseGateClass::Reuse});
    }
    return records;
}

std::string
CompletionTable::releaseOwnerModule(const LpuReqHeader &header) const
{
    return header.sourceModule != nullptr ? header.sourceModule :
        "UnknownReleaseOwner";
}

bool
CompletionTable::hasVisibilityReleaseBlockers(
    const CompletionSlot &slot) const
{
    return slot.visibilityReleaseMask != 0;
}

bool
CompletionTable::hasReuseReleaseBlockers(const CompletionSlot &slot) const
{
    return slot.reuseReleaseMask != 0;
}

uint64_t
CompletionTable::visibilityReleaseMaskForReq(
    const CompletionUpdateReq &req) const
{
    return req.visibilityReleaseMask;
}

uint64_t
CompletionTable::reuseReleaseMaskForReq(const CompletionUpdateReq &req) const
{
    if (req.visibilityReleaseMask != 0 || req.reuseReleaseMask != 0) {
        return req.reuseReleaseMask;
    }
    return req.releaseMask;
}

uint64_t
CompletionTable::releaseMaskForGate(
    const std::vector<ResourceReleaseRecord> &records,
    ReleaseGateClass gate_class) const
{
    uint64_t mask = 0;
    for (const auto &record : records) {
        if (record.gateClass == gate_class) {
            mask |= record.releaseMask;
        }
    }
    return mask;
}

uint64_t
CompletionTable::aggregateReleaseMask(
    const std::vector<ResourceReleaseRecord> &records) const
{
    uint64_t mask = 0;
    for (const auto &record : records) {
        mask |= record.releaseMask;
    }
    return mask;
}

void
CompletionTable::refreshReleaseMaskCaches(CompletionSlot &slot) const
{
    slot.visibilityReleaseMask =
        releaseMaskForGate(slot.releaseRecords, ReleaseGateClass::Visibility);
    slot.reuseReleaseMask =
        releaseMaskForGate(slot.releaseRecords, ReleaseGateClass::Reuse);
    slot.resourceMask = aggregateReleaseMask(slot.releaseRecords);
}

void
CompletionTable::refreshReleaseMaskCaches(
    CompletionReservation &reservation) const
{
    reservation.visibilityReleaseMask = releaseMaskForGate(
        reservation.releaseRecords, ReleaseGateClass::Visibility);
    reservation.reuseReleaseMask = releaseMaskForGate(
        reservation.releaseRecords, ReleaseGateClass::Reuse);
    reservation.resourceMask = aggregateReleaseMask(reservation.releaseRecords);
}

bool
CompletionTable::releaseRecordsMatch(
    const std::vector<ResourceReleaseRecord> &lhs,
    const std::vector<ResourceReleaseRecord> &rhs) const
{
    if (lhs.size() != rhs.size()) {
        return false;
    }
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        if (lhs[i].ownerModule != rhs[i].ownerModule ||
            lhs[i].releaseMask != rhs[i].releaseMask ||
            lhs[i].gateClass != rhs[i].gateClass) {
            return false;
        }
    }
    return true;
}

bool
CompletionTable::releaseRecordsCover(
    const std::vector<ResourceReleaseRecord> &records,
    const std::string &owner_module, ReleaseGateClass gate_class,
    uint64_t mask) const
{
    uint64_t covered = 0;
    for (const auto &record : records) {
        if (record.ownerModule == owner_module &&
            record.gateClass == gate_class) {
            covered |= record.releaseMask;
        }
    }
    return (mask & ~covered) == 0;
}

void
CompletionTable::clearReleaseRecords(
    std::vector<ResourceReleaseRecord> &records,
    const std::string &owner_module, ReleaseGateClass gate_class,
    uint64_t mask) const
{
    for (auto &record : records) {
        if (record.ownerModule == owner_module &&
            record.gateClass == gate_class) {
            record.releaseMask &= ~mask;
        }
    }
    records.erase(
        std::remove_if(
            records.begin(), records.end(),
            [](const ResourceReleaseRecord &record) {
                return record.releaseMask == 0;
            }),
        records.end());
}

bool
CompletionTable::validReleaseGateClass(ReleaseGateClass gate_class) const
{
    return gate_class == ReleaseGateClass::Visibility ||
        gate_class == ReleaseGateClass::Reuse;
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
    if (sharedStats != nullptr) {
        for (const auto &entry : delta.tokenLifecycle) {
            sharedStats->recordTokenLifecycle(
                entry.token, entry.transition, entry.latency, entry.debugId,
                entry.cycle, entry.error);
        }
        for (const auto &fault : delta.asyncFaults) {
            sharedStats->recordAsyncFault(
                fault.module, fault.token, fault.debugId, fault.cycle,
                fault.error);
        }
        sharedStats->o3.tokenStaleEpochReject += delta.staleTokenRejects;
        sharedStats->o3.tqueryBusy += delta.queryBusy;
        sharedStats->o3.tqueryTerminalObserve +=
            delta.queryDoneOk + delta.queryDoneErr;
    }
}

LpuAsyncFaultModule
CompletionTable::asyncModuleForEngine(CompletionEngine engine) const
{
    switch (engine) {
      case CompletionEngine::Dma:
        return LpuAsyncFaultModule::Dma;
      case CompletionEngine::Tcp:
        return LpuAsyncFaultModule::Tcp;
      case CompletionEngine::Mma:
        return LpuAsyncFaultModule::Mma;
      case CompletionEngine::Ldst:
        return LpuAsyncFaultModule::Ldst;
      case CompletionEngine::Invalid:
      case CompletionEngine::Other:
        return LpuAsyncFaultModule::Completion;
    }
    return LpuAsyncFaultModule::Completion;
}

CompletionReserveResp
CompletionTable::reserveAccept(const CompletionReserveReq &req)
{
    if (req.acceptId == 0 || req.engine == CompletionEngine::Invalid ||
        req.tokenFlags != 0) {
        return rejectReserve(req, LpuErrorCode::InternalInvariant);
    }

    ensureCommitBundle();
    auto state = buildWorkingState();
    for (const auto &intent : pendingCommit.reserveIntents) {
        applyReserveIntent(state, intent);
    }

    for (uint16_t slot_index = 1; slot_index < state.slots.size();
         ++slot_index) {
        const auto &slot = state.slots[slot_index];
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
            resp.reservation = makeReservation(state.slots, slot_index);
            resp.debugId = slot.debugId;
            return resp;
        }
    }

    if (state.freeFifo.empty()) {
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

    const uint16_t slot_index = state.freeFifo.front();
    ReserveIntent intent;
    intent.req = req;
    intent.reservation.slot = slot_index;
    intent.reservation.epoch = state.slots[slot_index].epoch;
    intent.reservation.acceptId = req.acceptId;
    intent.reservation.engine = req.engine;
    intent.reservation.releaseRecords = initialReleaseRecords(req);
    intent.reservation.resourceMask = initialResourceMask(req);
    intent.reservation.visibilityReleaseMask =
        initialVisibilityReleaseMask(req);
    intent.reservation.reuseReleaseMask = initialReuseReleaseMask(req);
    intent.reservation.rangeDigest = req.rangeDigest;
    intent.reservation.provisionalToken = makeToken(
        req.engine, slot_index, state.slots[slot_index].epoch, req.tokenFlags);
    intent.reservation.state = TfeReservationState::Reserved;
    intent.reservation.debugId = req.header.debugId;
    intent.reservation.debugId.tokenBits =
        intent.reservation.provisionalToken.bits;
    pendingCommit.reserveIntents.push_back(intent);

    CompletionReserveResp resp;
    resp.header.sourceModule = "CompletionTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Accept;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.reservation = intent.reservation;
    resp.header.debugId = intent.reservation.debugId;
    resp.status = LpuStatus::Accept;
    resp.debugId = intent.reservation.debugId;
    ++pendingCommit.stats.reserveAccepted;
    return resp;
}

CompletionCommitAcceptResp
CompletionTable::commitAccept(const CompletionCommitAcceptReq &req)
{
    ensureCommitBundle();
    auto state = buildWorkingState();
    for (const auto &intent : pendingCommit.reserveIntents) {
        applyReserveIntent(state, intent);
    }
    for (const auto &intent : pendingCommit.abortIntents) {
        applyAbortIntent(state, intent);
    }
    for (const auto &intent : pendingCommit.commitIntents) {
        applyCommitIntent(state, intent, false);
    }

    if (!req.downstreamReservationsCommitted ||
        req.reservation.slot == 0 ||
        req.reservation.slot >= state.slots.size() ||
        hasPendingAbortAccept(req.reservation)) {
        return rejectCommit(req, LpuErrorCode::InternalInvariant);
    }

    auto &slot = state.slots[req.reservation.slot];
    if (slot.state != SlotState::ReservedNonVisible ||
        req.acceptId != slot.acceptId ||
        !(req.robKey == slot.robKey) ||
        !reservationMatches(slot, req.reservation) ||
        req.provisionalToken.bits != req.reservation.provisionalToken.bits) {
        return rejectCommit(req, LpuErrorCode::InternalInvariant);
    }

    CommitAcceptIntent intent;
    intent.req = req;
    pendingCommit.commitIntents.push_back(intent);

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
    ensureCommitBundle();
    auto state = buildWorkingState();
    for (const auto &intent : pendingCommit.reserveIntents) {
        applyReserveIntent(state, intent);
    }
    for (const auto &intent : pendingCommit.abortIntents) {
        applyAbortIntent(state, intent);
    }

    if (req.reservation.slot == 0 ||
        req.reservation.slot >= state.slots.size() ||
        hasPendingCommitAccept(req.reservation)) {
        return rejectAbort(req, LpuErrorCode::InternalInvariant);
    }

    auto &slot = state.slots[req.reservation.slot];
    if (slot.state != SlotState::ReservedNonVisible ||
        req.acceptId != slot.acceptId ||
        !(req.robKey == slot.robKey) ||
        req.provisionalToken.bits != req.reservation.provisionalToken.bits ||
        !reservationMatches(slot, req.reservation)) {
        return rejectAbort(req, LpuErrorCode::InternalInvariant);
    }

    AbortAcceptIntent intent;
    intent.req = req;
    pendingCommit.abortIntents.push_back(intent);

    CompletionAbortAcceptResp resp;
    resp.header.sourceModule = "CompletionTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Accept;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.debugId;
    resp.status = LpuStatus::Accept;
    resp.returnedSlot = state.epochWrapBlocked ? 0 : req.reservation.slot;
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
        return slot.state == SlotState::ExecDone &&
            slot.errcode == LpuErrorCode::None &&
            !hasVisibilityReleaseBlockers(slot);
      case CompletionUpdateKind::VisDoneErr:
        return (slot.state == SlotState::AllocatedBusy ||
                slot.state == SlotState::ExecDone) &&
            !hasVisibilityReleaseBlockers(slot);
      case CompletionUpdateKind::ReleaseAck:
        {
        const uint64_t visibility_mask = visibilityReleaseMaskForReq(req);
        const uint64_t reuse_mask = reuseReleaseMaskForReq(req);
        const std::string owner_module = releaseOwnerModule(req.header);
        return (visibility_mask != 0 || reuse_mask != 0) &&
            releaseRecordsCover(
                slot.releaseRecords, owner_module,
                ReleaseGateClass::Visibility, visibility_mask) &&
            releaseRecordsCover(
                slot.releaseRecords, owner_module,
                ReleaseGateClass::Reuse, reuse_mask);
        }
    }
    return false;
}

CompletionUpdateResp
CompletionTable::tryUpdate(const CompletionUpdateReq &req)
{
    ensureCommitBundle();
    const auto *live_slot = findLiveSlot(req.token);
    if (live_slot == nullptr ||
        live_slot->state == SlotState::ReservedNonVisible ||
        !tokenMatchesHeader(*live_slot, req.header)) {
        ++pendingCommit.stats.staleTokenRejects;
        return rejectUpdate(req, LpuErrorCode::StaleToken);
    }

    auto state = buildWorkingState();
    applyUpdateIntents(state, false);

    auto *slot = findSlot(state.slots, req.token);
    if (slot == nullptr || slot->state == SlotState::ReservedNonVisible) {
        ++pendingCommit.stats.staleTokenRejects;
        return rejectUpdate(req, LpuErrorCode::StaleToken);
    }
    if (!canApplyUpdate(*slot, req)) {
        return rejectUpdate(req, LpuErrorCode::InternalInvariant);
    }

    pendingCommit.updateIntents.push_back(UpdateIntent{req});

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
CompletionTable::markObserved(
    Token token, const CompletionSlot &slot, CompletionQueryResp &resp)
{
    if (!slot.observed && !hasPendingObserve(token)) {
        resp.observedThisCycle = true;
    }
}

CompletionQueryResp
CompletionTable::query(const CompletionQueryReq &req)
{
    ensureCommitBundle();
    const auto *slot = findLiveSlot(req.token);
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
            markObserved(req.token, *slot, resp);
            if (resp.observedThisCycle) {
                pendingCommit.observeIntents.push_back(ObserveIntent{req.token});
            }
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
            markObserved(req.token, *slot, resp);
            if (resp.observedThisCycle) {
                pendingCommit.observeIntents.push_back(ObserveIntent{req.token});
            }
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
    ensureCommitBundle();
    auto state = buildWorkingState();
    for (const auto &intent : pendingCommit.observeIntents) {
        applyObserveIntent(state, intent, false);
    }

    auto *slot = findSlot(state.slots, token);
    if (slot == nullptr || slot->state != SlotState::Observed) {
        resp.status = LpuStatus::Reject;
        resp.header.status = LpuStatus::Reject;
        resp.error = LpuErrorCode::StaleToken;
        resp.header.error = resp.error;
        return resp;
    }
    resp.debugId = slot->debugId;
    resp.header.debugId = slot->debugId;

    if (hasReuseReleaseBlockers(*slot)) {
        resp.status = LpuStatus::Stall;
        resp.header.status = LpuStatus::Stall;
        resp.header.backpressure = LpuBackpressureClass::CreditUnavailable;
        resp.header.retryAfter = curTick() + 1;
        return resp;
    }

    if (!hasPendingRecycle(token)) {
        pendingCommit.recycleIntents.push_back(RecycleIntent{token});
    }
    resp.status = LpuStatus::Accept;
    resp.header.status = LpuStatus::Accept;
    resp.recycledSlot = state.epochWrapBlocked ? 0 : decodeToken(token).slot;
    return resp;
}

CompletionTokenSnapshot
CompletionTable::peekToken(const Token &token) const
{
    CompletionTokenSnapshot snapshot;
    const TokenBits parts = decodeToken(token);
    const auto *slot = findSlot(slots, token);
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
    auto state = buildWorkingState();
    for (const auto &intent : pendingCommit.reserveIntents) {
        applyReserveIntent(state, intent);
    }
    for (const auto &intent : pendingCommit.abortIntents) {
        applyAbortIntent(state, intent);
    }
    for (const auto &intent : pendingCommit.commitIntents) {
        applyCommitIntent(state, intent, true);
    }
    applyUpdateIntents(state, true);
    for (const auto &intent : pendingCommit.observeIntents) {
        applyObserveIntent(state, intent, true);
    }
    for (uint16_t slot_index = 1; slot_index < state.slots.size();
         ++slot_index) {
        const auto &slot = state.slots[slot_index];
        if (slot.state == SlotState::Observed &&
            !hasReuseReleaseBlockers(slot)) {
            const Token token = makeToken(
                slot.engine, slot_index, slot.epoch, slot.flags);
            if (!hasPendingRecycle(token)) {
                pendingCommit.recycleIntents.push_back(RecycleIntent{token});
            }
        }
    }
    for (const auto &intent : pendingCommit.recycleIntents) {
        applyRecycleIntent(state, intent, true);
    }
    slots = state.slots;
    freeFifo = state.freeFifo;
    terrMirrorQueue = state.terrMirrorQueue;
    terrStickyPending = state.terrStickyPending;
    terrStickyTids = state.terrStickyTids;
    epochWrapBlocked = state.epochWrapBlocked;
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
        if (slot.state == SlotState::ReservedNonVisible) {
            return DrainState::Draining;
        }
    }
    return DrainState::Drained;
}

bool
CompletionTable::hasSerializableLiveState() const
{
    if (!terrMirrorQueue.empty() || terrStickyPending) {
        return true;
    }
    for (const auto &slot : slots) {
        if (slot.state != SlotState::Free &&
            slot.state != SlotState::ReservedNonVisible) {
            return true;
        }
    }
    return false;
}

bool
CompletionTable::hasTerrMirrorEventForThread(ThreadID tid) const
{
    return std::any_of(
        terrMirrorQueue.begin(), terrMirrorQueue.end(),
        [tid](const TerrMirrorEvent &event) {
            return event.tid == tid;
        });
}

bool
CompletionTable::hasTerrStickyForThread(ThreadID tid) const
{
    if (tid == InvalidThreadID) {
        return terrStickyPending;
    }
    return std::find(terrStickyTids.begin(), terrStickyTids.end(), tid) !=
        terrStickyTids.end();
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
    std::vector<uint64_t> slotContextId;
    std::vector<uint64_t> slotTid;
    std::vector<uint64_t> slotSeqNum;
    std::vector<uint64_t> slotDebugTokenBits;
    std::vector<uint64_t> slotDebugDescriptorId;
    std::vector<uint64_t> slotDebugModuleId;
    std::vector<uint64_t> slotValid;
    std::vector<uint64_t> slotObserved;
    std::vector<uint64_t> slotErrcode;
    std::vector<uint64_t> slotResourceMask;
    std::vector<uint64_t> slotVisibilityReleaseMask;
    std::vector<uint64_t> slotReuseReleaseMask;
    std::vector<uint64_t> slotReleaseRecordCount;
    std::vector<std::string> releaseRecordOwner;
    std::vector<uint64_t> releaseRecordMask;
    std::vector<uint64_t> releaseRecordGate;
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
        slotContextId.push_back(slot.contextId);
        slotTid.push_back(slot.debugId.tid);
        slotSeqNum.push_back(slot.debugId.seqNum);
        slotDebugTokenBits.push_back(slot.debugId.tokenBits);
        slotDebugDescriptorId.push_back(slot.debugId.descriptorId);
        slotDebugModuleId.push_back(slot.debugId.moduleId);
        slotValid.push_back(slot.valid);
        slotObserved.push_back(slot.observed);
        slotErrcode.push_back(static_cast<uint64_t>(slot.errcode));
        slotResourceMask.push_back(slot.resourceMask);
        slotVisibilityReleaseMask.push_back(slot.visibilityReleaseMask);
        slotReuseReleaseMask.push_back(slot.reuseReleaseMask);
        slotReleaseRecordCount.push_back(slot.releaseRecords.size());
        for (const auto &record : slot.releaseRecords) {
            releaseRecordOwner.push_back(record.ownerModule);
            releaseRecordMask.push_back(record.releaseMask);
            releaseRecordGate.push_back(
                static_cast<uint64_t>(record.gateClass));
        }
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

    std::vector<uint64_t> terrStickyTid;
    for (auto tid : terrStickyTids) {
        terrStickyTid.push_back(static_cast<uint64_t>(tid));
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
    arrayParamOut(cp, "completionSlotContextId", slotContextId);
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
    arrayParamOut(cp, "completionSlotVisibilityReleaseMask",
                  slotVisibilityReleaseMask);
    arrayParamOut(cp, "completionSlotReuseReleaseMask",
                  slotReuseReleaseMask);
    arrayParamOut(cp, "completionSlotReleaseRecordCount",
                  slotReleaseRecordCount);
    arrayParamOut(cp, "completionReleaseRecordOwner", releaseRecordOwner);
    arrayParamOut(cp, "completionReleaseRecordMask", releaseRecordMask);
    arrayParamOut(cp, "completionReleaseRecordGate", releaseRecordGate);
    arrayParamOut(cp, "completionSlotRangeDigest", slotRangeDigest);
    arrayParamOut(cp, "completionSlotAllocateTick", slotAllocateTick);
    arrayParamOut(cp, "completionSlotExecDoneTick", slotExecDoneTick);
    arrayParamOut(cp, "completionSlotVisDoneTick", slotVisDoneTick);
    arrayParamOut(cp, "completionSlotObservedTick", slotObservedTick);
    arrayParamOut(cp, "completionFreeFifo", freeSlots);
    paramOut(cp, "completionTerrStickyPending", terrSticky);
    arrayParamOut(cp, "completionTerrStickyTid", terrStickyTid);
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
    std::vector<uint64_t> slotContextId;
    std::vector<uint64_t> slotTid;
    std::vector<uint64_t> slotSeqNum;
    std::vector<uint64_t> slotDebugTokenBits;
    std::vector<uint64_t> slotDebugDescriptorId;
    std::vector<uint64_t> slotDebugModuleId;
    std::vector<uint64_t> slotValid;
    std::vector<uint64_t> slotObserved;
    std::vector<uint64_t> slotErrcode;
    std::vector<uint64_t> slotResourceMask;
    std::vector<uint64_t> slotVisibilityReleaseMask;
    std::vector<uint64_t> slotReuseReleaseMask;
    std::vector<uint64_t> slotReleaseRecordCount;
    std::vector<std::string> releaseRecordOwner;
    std::vector<uint64_t> releaseRecordMask;
    std::vector<uint64_t> releaseRecordGate;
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
    std::vector<uint64_t> terrStickyTid;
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
    arrayParamIn(cp, "completionSlotContextId", slotContextId);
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
    arrayParamIn(cp, "completionSlotVisibilityReleaseMask",
                 slotVisibilityReleaseMask);
    arrayParamIn(cp, "completionSlotReuseReleaseMask", slotReuseReleaseMask);
    arrayParamIn(cp, "completionSlotReleaseRecordCount",
                 slotReleaseRecordCount);
    arrayParamIn(cp, "completionReleaseRecordOwner", releaseRecordOwner);
    arrayParamIn(cp, "completionReleaseRecordMask", releaseRecordMask);
    arrayParamIn(cp, "completionReleaseRecordGate", releaseRecordGate);
    arrayParamIn(cp, "completionSlotRangeDigest", slotRangeDigest);
    arrayParamIn(cp, "completionSlotAllocateTick", slotAllocateTick);
    arrayParamIn(cp, "completionSlotExecDoneTick", slotExecDoneTick);
    arrayParamIn(cp, "completionSlotVisDoneTick", slotVisDoneTick);
    arrayParamIn(cp, "completionSlotObservedTick", slotObservedTick);
    arrayParamIn(cp, "completionFreeFifo", freeSlots);
    paramIn(cp, "completionTerrStickyPending", terrSticky);
    arrayParamIn(cp, "completionTerrStickyTid", terrStickyTid);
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
             slotRobSeqNum.size() != expected ||
             slotContextId.size() != expected ||
             slotTid.size() != expected ||
             slotSeqNum.size() != expected ||
             slotDebugTokenBits.size() != expected ||
             slotDebugDescriptorId.size() != expected ||
             slotDebugModuleId.size() != expected ||
             slotValid.size() != expected || slotObserved.size() != expected ||
             slotErrcode.size() != expected ||
             slotResourceMask.size() != expected ||
             slotVisibilityReleaseMask.size() != expected ||
             slotReuseReleaseMask.size() != expected ||
             slotReleaseRecordCount.size() != expected ||
             slotRangeDigest.size() != expected ||
             slotAllocateTick.size() != expected ||
             slotExecDoneTick.size() != expected ||
             slotVisDoneTick.size() != expected ||
             slotObservedTick.size() != expected,
             "%s checkpoint completion slot arrays have inconsistent sizes\n",
             tableName.c_str());

    fatal_if(releaseRecordOwner.size() != releaseRecordMask.size() ||
             releaseRecordOwner.size() != releaseRecordGate.size(),
             "%s checkpoint release record arrays have inconsistent sizes\n",
             tableName.c_str());

    std::size_t release_record_index = 0;
    for (std::size_t i = 0; i < slots.size(); ++i) {
        auto &slot = slots[i];
        slot.state = static_cast<SlotState>(slotState[i]);
        slot.epoch = static_cast<uint16_t>(slotEpoch[i]);
        slot.engine = static_cast<CompletionEngine>(slotEngine[i]);
        slot.flags = static_cast<uint8_t>(slotFlags[i]);
        slot.acceptId = slotAcceptId[i];
        slot.robKey.tid = static_cast<ThreadID>(slotRobTid[i]);
        slot.robKey.seqNum = static_cast<InstSeqNum>(slotRobSeqNum[i]);
        slot.contextId = static_cast<ContextID>(slotContextId[i]);
        slot.debugId.tid = static_cast<ThreadID>(slotTid[i]);
        slot.debugId.seqNum = static_cast<InstSeqNum>(slotSeqNum[i]);
        slot.debugId.tokenBits = slotDebugTokenBits[i];
        slot.debugId.descriptorId = slotDebugDescriptorId[i];
        slot.debugId.moduleId = static_cast<uint32_t>(slotDebugModuleId[i]);
        slot.valid = slotValid[i] != 0;
        slot.observed = slotObserved[i] != 0;
        slot.errcode = static_cast<LpuErrorCode>(slotErrcode[i]);
        slot.resourceMask = slotResourceMask[i];
        slot.visibilityReleaseMask = slotVisibilityReleaseMask[i];
        slot.reuseReleaseMask = slotReuseReleaseMask[i];
        slot.releaseRecords.clear();
        for (uint64_t record = 0; record < slotReleaseRecordCount[i];
             ++record) {
            fatal_if(release_record_index >= releaseRecordOwner.size(),
                     "%s checkpoint release records end inside slot %llu\n",
                     tableName.c_str(), static_cast<unsigned long long>(i));
            ResourceReleaseRecord release_record;
            release_record.ownerModule =
                releaseRecordOwner[release_record_index];
            release_record.releaseMask =
                releaseRecordMask[release_record_index];
            release_record.gateClass = static_cast<ReleaseGateClass>(
                releaseRecordGate[release_record_index]);
            fatal_if(release_record.ownerModule.empty() ||
                     release_record.releaseMask == 0 ||
                     !validReleaseGateClass(release_record.gateClass),
                     "%s checkpoint slot %llu has invalid release record\n",
                     tableName.c_str(),
                     static_cast<unsigned long long>(i));
            slot.releaseRecords.push_back(release_record);
            ++release_record_index;
        }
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
        fatal_if(slot.resourceMask != aggregateReleaseMask(slot.releaseRecords) ||
                 slot.visibilityReleaseMask != releaseMaskForGate(
                     slot.releaseRecords, ReleaseGateClass::Visibility) ||
                 slot.reuseReleaseMask != releaseMaskForGate(
                     slot.releaseRecords, ReleaseGateClass::Reuse),
                 "%s checkpoint slot %llu release records do not match "
                 "cached masks\n",
                 tableName.c_str(), static_cast<unsigned long long>(i));
    }
    fatal_if(release_record_index != releaseRecordOwner.size(),
             "%s checkpoint has trailing release records\n",
             tableName.c_str());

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
            fatal_if(!slot.releaseRecords.empty() || slot.resourceMask != 0 ||
                     slot.visibilityReleaseMask != 0 ||
                     slot.reuseReleaseMask != 0,
                     "%s checkpoint free slot %llu keeps release records\n",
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
        fatal_if(slot.resourceMask !=
                 (slot.visibilityReleaseMask | slot.reuseReleaseMask),
                 "%s checkpoint live slot %llu has inconsistent release "
                 "masks\n",
                 tableName.c_str(), static_cast<unsigned long long>(i));
        fatal_if((slot.state == SlotState::VisDoneDoneOk ||
                  slot.state == SlotState::VisDoneDoneErr ||
                  slot.state == SlotState::Observed) &&
                 slot.visibilityReleaseMask != 0,
                 "%s checkpoint terminal slot %llu has visibility release "
                 "blockers\n",
                 tableName.c_str(), static_cast<unsigned long long>(i));
    }
    terrStickyPending = terrSticky != 0;
    epochWrapBlocked = completionEpochWrapBlocked != 0;
    terrStickyTids.clear();
    for (auto tid : terrStickyTid) {
        auto thread_id = static_cast<ThreadID>(tid);
        fatal_if(thread_id == InvalidThreadID,
                 "%s checkpoint terr sticky tid uses invalid thread id\n",
                 tableName.c_str());
        fatal_if(std::find(terrStickyTids.begin(), terrStickyTids.end(),
                           thread_id) != terrStickyTids.end(),
                 "%s checkpoint terr sticky tid duplicate %llu\n",
                 tableName.c_str(),
                 static_cast<unsigned long long>(tid));
        terrStickyTids.push_back(thread_id);
    }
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
