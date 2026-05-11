#include "lpu/state/range_scoreboard.hh"

#include <algorithm>
#include <limits>

#include "base/logging.hh"
#include "base/str.hh"
#include "base/trace.hh"
#include "debug/LpuScoreboard.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

namespace
{

constexpr uint64_t localMemoryBytes = 256 * 1024;
constexpr unsigned numRangeSpaces =
    static_cast<unsigned>(TensorRangeSpace::NumSpaces);
constexpr unsigned numHazards =
    static_cast<unsigned>(RangeHazardKind::NumHazards);

const char *
hazardName(RangeHazardKind hazard)
{
    switch (hazard) {
      case RangeHazardKind::None:
        return "None";
      case RangeHazardKind::RAW:
        return "RAW";
      case RangeHazardKind::WAR:
        return "WAR";
      case RangeHazardKind::WAW:
        return "WAW";
      case RangeHazardKind::SameOutputAccumulate:
        return "SameOutputAccumulate";
      case RangeHazardKind::NumHazards:
        break;
    }
    return "Invalid";
}

uint64_t
fnvUpdate(uint64_t hash, uint64_t value)
{
    for (unsigned i = 0; i < sizeof(value); ++i) {
        hash ^= (value >> (i * 8)) & 0xff;
        hash *= 1099511628211ULL;
    }
    return hash;
}

} // namespace

RangeScoreboard::RangeStats::RangeStats(statistics::Group *parent)
    : statistics::Group(parent, "range"),
      ADD_STAT(acquireAccepted, statistics::units::Count::get(),
               "Accepted range acquire bundles"),
      ADD_STAT(acquireStallRAW, statistics::units::Count::get(),
               "Range acquire stalls attributed to RAW hazards"),
      ADD_STAT(acquireStallWAR, statistics::units::Count::get(),
               "Range acquire stalls attributed to WAR hazards"),
      ADD_STAT(acquireStallWAW, statistics::units::Count::get(),
               "Range acquire stalls attributed to WAW hazards"),
      ADD_STAT(acquireStallAccumulate, statistics::units::Count::get(),
               "Range acquire stalls attributed to same-output accumulate"),
      ADD_STAT(acquireReplayArb, statistics::units::Count::get(),
               "Range acquire transient arbitration replays"),
      ADD_STAT(rejectMalformed, statistics::units::Count::get(),
               "Malformed range acquire rejects"),
      ADD_STAT(releaseOnVisDone, statistics::units::Count::get(),
               "Range locks released by visible terminal tokens"),
      ADD_STAT(bypassAccepted, statistics::units::Count::get(),
               "Range bypass marks accepted"),
      ADD_STAT(bypassDenied, statistics::units::Count::get(),
               "Range bypass marks denied"),
      activeLocksBySpace(this, "activeLocksBySpace",
                         statistics::units::Count::get(),
                         "Current active range locks by space"),
      waitCyclesByProducerEngine(this, "waitCyclesByProducerEngine",
                                 statistics::units::Count::get(),
                                 "Blocked acquire cycles by hazard class")
{
    activeLocksBySpace.init(numRangeSpaces);
    activeLocksBySpace.subname(
        static_cast<unsigned>(TensorRangeSpace::Smem), "SMEM");
    activeLocksBySpace.subname(
        static_cast<unsigned>(TensorRangeSpace::Tmem), "TMEM");
    activeLocksBySpace.subname(
        static_cast<unsigned>(TensorRangeSpace::Vrf), "VRF");

    waitCyclesByProducerEngine.init(numHazards);
    waitCyclesByProducerEngine.subname(
        static_cast<unsigned>(RangeHazardKind::None), "None");
    waitCyclesByProducerEngine.subname(
        static_cast<unsigned>(RangeHazardKind::RAW), "RAW");
    waitCyclesByProducerEngine.subname(
        static_cast<unsigned>(RangeHazardKind::WAR), "WAR");
    waitCyclesByProducerEngine.subname(
        static_cast<unsigned>(RangeHazardKind::WAW), "WAW");
    waitCyclesByProducerEngine.subname(
        static_cast<unsigned>(RangeHazardKind::SameOutputAccumulate),
        "SameOutputAccumulate");
}

RangeScoreboard::RangeScoreboard(
    const std::string &name, statistics::Group *stats_parent)
    : scoreboardName(name),
      stats(stats_parent)
{
}

void
RangeScoreboard::ensureCommitBundle()
{
    if (!pendingCommit.active) {
        pendingCommit = CommitBundle{};
        pendingCommit.active = true;
    }
}

RangeAcquireResp
RangeScoreboard::makeAcquireResp(
    const RangeAcquireReq &req, LpuStatus status, LpuErrorCode error) const
{
    RangeAcquireResp resp;
    resp.header.sourceModule = "RangeScoreboard";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = status;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = status;
    resp.error = error;
    resp.debugId = req.header.debugId;
    return resp;
}

RangeCommitAcceptResp
RangeScoreboard::makeCommitResp(
    const RangeCommitAcceptReq &req, LpuStatus status,
    LpuErrorCode error) const
{
    RangeCommitAcceptResp resp;
    resp.header.sourceModule = "RangeScoreboard";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = status;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = status;
    resp.error = error;
    resp.debugId = req.header.debugId;
    return resp;
}

RangeAbortAcceptResp
RangeScoreboard::makeAbortResp(
    const RangeAbortAcceptReq &req, LpuStatus status,
    LpuErrorCode error) const
{
    RangeAbortAcceptResp resp;
    resp.header.sourceModule = "RangeScoreboard";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = status;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = status;
    resp.error = error;
    resp.debugId = req.header.debugId;
    return resp;
}

RangeReleaseResp
RangeScoreboard::makeReleaseResp(
    const LpuReqHeader &header, LpuStatus status, LpuErrorCode error) const
{
    RangeReleaseResp resp;
    resp.header.sourceModule = "RangeScoreboard";
    resp.header.destModule = header.sourceModule;
    resp.header.status = status;
    resp.header.error = error;
    resp.header.tid = header.tid;
    resp.header.contextId = header.contextId;
    resp.header.seqNum = header.seqNum;
    resp.header.debugId = header.debugId;
    resp.status = status;
    resp.error = error;
    resp.debugId = header.debugId;
    return resp;
}

bool
RangeScoreboard::validRange(const TensorRange &range) const
{
    if (range.space >= TensorRangeSpace::NumSpaces || range.sizeBytes == 0) {
        return false;
    }
    if (range.base > std::numeric_limits<uint64_t>::max() -
        range.sizeBytes) {
        return false;
    }

    const uint64_t end = range.base + range.sizeBytes;
    if ((range.space == TensorRangeSpace::Smem ||
         range.space == TensorRangeSpace::Tmem) && end > localMemoryBytes) {
        return false;
    }
    if (range.space == TensorRangeSpace::Tmem &&
        (range.taddrSlot == 0 || range.taddrEpoch == 0)) {
        return false;
    }
    if (range.space == TensorRangeSpace::Vrf &&
        (range.vrfRegCount == 0 ||
         range.vrfFirstReg > std::numeric_limits<uint8_t>::max() -
         range.vrfRegCount)) {
        return false;
    }
    return true;
}

bool
RangeScoreboard::overlaps(
    const TensorRange &a, const TensorRange &b) const
{
    if (a.space != b.space || !validRange(a) || !validRange(b)) {
        return false;
    }
    if (a.space == TensorRangeSpace::Tmem &&
        (a.taddrSlot != b.taddrSlot || a.taddrEpoch != b.taddrEpoch)) {
        return false;
    }
    if (a.space == TensorRangeSpace::Vrf) {
        const uint64_t a_end = a.vrfFirstReg + a.vrfRegCount;
        const uint64_t b_end = b.vrfFirstReg + b.vrfRegCount;
        return a.vrfFirstReg < b_end && b.vrfFirstReg < a_end;
    }

    const uint64_t a_end = a.base + a.sizeBytes;
    const uint64_t b_end = b.base + b.sizeBytes;
    return a.base < b_end && b.base < a_end;
}

bool
RangeScoreboard::writes(RangeAccess access) const
{
    return access == RangeAccess::Write ||
        access == RangeAccess::ReadWrite ||
        access == RangeAccess::AccumulateReadWrite;
}

bool
RangeScoreboard::reads(RangeAccess access) const
{
    return access == RangeAccess::Read ||
        access == RangeAccess::ReadWrite ||
        access == RangeAccess::AccumulateReadWrite;
}

bool
RangeScoreboard::rangeCovers(
    const TensorRange &covering, const TensorRange &candidate) const
{
    if (covering.space != candidate.space ||
        !validRange(covering) || !validRange(candidate)) {
        return false;
    }
    if (covering.space == TensorRangeSpace::Tmem &&
        (covering.taddrSlot != candidate.taddrSlot ||
         covering.taddrEpoch != candidate.taddrEpoch)) {
        return false;
    }
    if (covering.space == TensorRangeSpace::Vrf) {
        return covering.vrfFirstReg <= candidate.vrfFirstReg &&
            covering.vrfFirstReg + covering.vrfRegCount >=
            candidate.vrfFirstReg + candidate.vrfRegCount;
    }
    return covering.base <= candidate.base &&
        covering.base + covering.sizeBytes >=
        candidate.base + candidate.sizeBytes;
}

RangeHazardKind
RangeScoreboard::classifyHazard(
    const RangeLock &lock, const TensorRange &range,
    RangeAccess candidate_access, bool accumulate_dest) const
{
    if (!overlaps(lock.range, range)) {
        return RangeHazardKind::None;
    }
    if (accumulate_dest &&
        lock.access == RangeAccess::AccumulateReadWrite &&
        candidate_access == RangeAccess::AccumulateReadWrite) {
        return RangeHazardKind::SameOutputAccumulate;
    }
    if (writes(lock.access) && reads(candidate_access)) {
        return RangeHazardKind::RAW;
    }
    if (reads(lock.access) && writes(candidate_access)) {
        return RangeHazardKind::WAR;
    }
    if (writes(lock.access) && writes(candidate_access)) {
        return RangeHazardKind::WAW;
    }
    return RangeHazardKind::None;
}

bool
RangeScoreboard::bypassAllows(
    const RangeLock &lock, const TensorRange &range,
    RangeAccess candidate_access, bool accumulate_dest) const
{
    if (lock.bypassKind == RangeBypassKind::None ||
        !lock.bypassStableUntilVisDone ||
        !rangeCovers(lock.range, range)) {
        return false;
    }
    if (accumulate_dest &&
        candidate_access == RangeAccess::AccumulateReadWrite &&
        (lock.bypassKind == RangeBypassKind::StableDAccumulator ||
         lock.bypassKind == RangeBypassKind::StableAccSram) &&
        lock.bypassConsumerClass == "MMA") {
        return true;
    }
    return reads(candidate_access) &&
        lock.bypassKind == RangeBypassKind::VisibleReadBypass &&
        !lock.bypassConsumerClass.empty();
}

void
RangeScoreboard::appendConflictsAgainstLocks(
    const TensorRange &range, RangeAccess access, bool accumulate_dest,
    const std::vector<RangeLock> &locks,
    std::vector<RangeConflict> &conflicts) const
{
    for (const auto &lock : locks) {
        const auto hazard = classifyHazard(
            lock, range, access, accumulate_dest);
        if (hazard == RangeHazardKind::None ||
            bypassAllows(lock, range, access, accumulate_dest)) {
            continue;
        }

        RangeConflict conflict;
        conflict.blockingToken = lock.token;
        conflict.blockingRange = lock.range;
        conflict.requestedRange = range;
        conflict.hazard = hazard;
        conflict.bypassAvailable = lock.bypassKind;
        conflict.stallReason = hazardName(hazard);
        conflicts.push_back(conflict);
    }
}

void
RangeScoreboard::appendConflicts(
    const TensorRange &range, RangeAccess access, bool accumulate_dest,
    std::vector<RangeConflict> &conflicts) const
{
    appendConflictsAgainstLocks(
        range, access, accumulate_dest, activeLocks, conflicts);
}

RangeAccess
RangeScoreboard::destinationAccess(bool accumulate_dest) const
{
    return accumulate_dest ? RangeAccess::AccumulateReadWrite :
        RangeAccess::Write;
}

uint64_t
RangeScoreboard::computeDigest(
    const std::vector<TensorRange> &sources,
    const std::vector<TensorRange> &destinations,
    bool accumulate_dest) const
{
    uint64_t digest = 1469598103934665603ULL;
    digest = fnvUpdate(digest, accumulate_dest);
    for (const auto *ranges : {&sources, &destinations}) {
        digest = fnvUpdate(digest, ranges->size());
        for (const auto &range : *ranges) {
            digest = fnvUpdate(digest, static_cast<uint64_t>(range.space));
            digest = fnvUpdate(digest, range.base);
            digest = fnvUpdate(digest, range.sizeBytes);
            digest = fnvUpdate(digest, range.taddr.bits);
            digest = fnvUpdate(digest, range.taddrSlot);
            digest = fnvUpdate(digest, range.taddrEpoch);
            digest = fnvUpdate(digest, range.vrfFirstReg);
            digest = fnvUpdate(digest, range.vrfRegCount);
        }
    }
    return digest;
}

std::vector<RangeLock>
RangeScoreboard::makeLocks(
    const RangeAcquireReq &req, uint64_t digest) const
{
    std::vector<RangeLock> locks;
    locks.reserve(req.sources.size() + req.destinations.size());
    for (const auto &source : req.sources) {
        RangeLock lock;
        lock.token = req.provisionalToken;
        lock.range = source;
        lock.access = RangeAccess::Read;
        lock.debugId = req.header.debugId;
        lock.debugId.tokenBits = req.provisionalToken.bits;
        lock.seqNum = req.header.seqNum;
        locks.push_back(lock);
    }
    for (const auto &dest : req.destinations) {
        RangeLock lock;
        lock.token = req.provisionalToken;
        lock.range = dest;
        lock.access = destinationAccess(req.accumulateDest);
        lock.hazardClass = req.accumulateDest ?
            RangeHazardKind::SameOutputAccumulate : RangeHazardKind::WAW;
        lock.debugId = req.header.debugId;
        lock.debugId.tokenBits = req.provisionalToken.bits;
        lock.seqNum = req.header.seqNum;
        locks.push_back(lock);
    }
    (void)digest;
    return locks;
}

RangeAcquireResp
RangeScoreboard::tryAcquire(const RangeAcquireReq &req)
{
    auto resp = makeAcquireResp(req, LpuStatus::Reject);
    if (!req.provisionalToken.validBits() ||
        (!req.atomicWithTfeAccept && req.acceptId == 0)) {
        ++stats.rejectMalformed;
        resp.error = LpuErrorCode::InvalidDescriptor;
        resp.header.error = resp.error;
        return resp;
    }

    for (const auto *ranges : {&req.sources, &req.destinations}) {
        for (const auto &range : *ranges) {
            if (!validRange(range)) {
                ++stats.rejectMalformed;
                resp.error = LpuErrorCode::InvalidDescriptor;
                resp.header.error = resp.error;
                return resp;
            }
        }
    }

    std::vector<RangeConflict> conflicts;
    for (const auto &source : req.sources) {
        appendConflicts(source, RangeAccess::Read, false, conflicts);
    }
    const auto dest_access = destinationAccess(req.accumulateDest);
    for (const auto &dest : req.destinations) {
        appendConflicts(dest, dest_access, req.accumulateDest, conflicts);
    }

    const uint64_t digest = computeDigest(
        req.sources, req.destinations, req.accumulateDest);
    if (!conflicts.empty()) {
        const auto hazard = conflicts.front().hazard;
        if (hazard == RangeHazardKind::RAW) {
            ++stats.acquireStallRAW;
        } else if (hazard == RangeHazardKind::WAR) {
            ++stats.acquireStallWAR;
        } else if (hazard == RangeHazardKind::WAW) {
            ++stats.acquireStallWAW;
        } else if (hazard == RangeHazardKind::SameOutputAccumulate) {
            ++stats.acquireStallAccumulate;
        }
        stats.waitCyclesByProducerEngine[static_cast<unsigned>(hazard)]++;
        resp.status = LpuStatus::Stall;
        resp.header.status = LpuStatus::Stall;
        resp.conflicts = std::move(conflicts);
        resp.rangeDigest = digest;
        return resp;
    }

    RangeReservation reservation;
    reservation.acceptId = req.acceptId;
    reservation.provisionalToken = req.provisionalToken;
    reservation.sources = req.sources;
    reservation.destinations = req.destinations;
    reservation.rangeDigest = digest;
    reservation.accumulateDest = req.accumulateDest;
    reservation.state = TfeReservationState::Reserved;
    reservation.debugId = req.header.debugId;
    reservation.debugId.tokenBits = req.provisionalToken.bits;

    PendingReservation pending;
    pending.reservation = reservation;
    pending.locks = makeLocks(req, digest);
    pendingReservations.push_back(pending);

    resp.status = LpuStatus::Accept;
    resp.header.status = LpuStatus::Accept;
    resp.reservation = reservation;
    resp.rangeDigest = digest;
    ++stats.acquireAccepted;

    DPRINTF(LpuScoreboard,
            "%s range_acquire accept token=%#llx sources=%zu dests=%zu "
            "digest=%#llx\n",
            scoreboardName.c_str(),
            static_cast<unsigned long long>(req.provisionalToken.bits),
            req.sources.size(), req.destinations.size(),
            static_cast<unsigned long long>(digest));
    return resp;
}

RangeScoreboard::PendingReservation *
RangeScoreboard::findReservation(TfeAcceptId accept_id, Token token)
{
    for (auto &pending : pendingReservations) {
        if (pending.reservation.acceptId == accept_id &&
            pending.reservation.provisionalToken.bits == token.bits) {
            return &pending;
        }
    }
    return nullptr;
}

const RangeScoreboard::PendingReservation *
RangeScoreboard::findReservation(TfeAcceptId accept_id, Token token) const
{
    return const_cast<RangeScoreboard *>(this)->findReservation(
        accept_id, token);
}

RangeCommitAcceptResp
RangeScoreboard::commitAccept(const RangeCommitAcceptReq &req)
{
    auto *pending = findReservation(req.acceptId, req.provisionalToken);
    if (pending == nullptr ||
        pending->reservation.rangeDigest != req.reservation.rangeDigest ||
        pending->reservation.state != TfeReservationState::Reserved) {
        return makeCommitResp(
            req, LpuStatus::Reject, LpuErrorCode::InvalidDescriptor);
    }

    std::vector<RangeConflict> conflicts;
    for (const auto &lock : pending->locks) {
        appendConflictsAgainstLocks(
            lock.range, lock.access,
            lock.access == RangeAccess::AccumulateReadWrite,
            pendingCommit.acquireLocks, conflicts);
    }
    if (!conflicts.empty()) {
        ensureCommitBundle();
        ++pendingCommit.stats.acquireReplayArb;
        return makeCommitResp(req, LpuStatus::Replay);
    }

    ensureCommitBundle();
    pendingCommit.acquireLocks.insert(
        pendingCommit.acquireLocks.end(),
        pending->locks.begin(), pending->locks.end());

    pending->reservation.state = TfeReservationState::Committed;
    pendingReservations.erase(
        std::remove_if(
            pendingReservations.begin(), pendingReservations.end(),
            [&req](const PendingReservation &entry) {
                return entry.reservation.acceptId == req.acceptId &&
                    entry.reservation.provisionalToken.bits ==
                    req.provisionalToken.bits;
            }),
        pendingReservations.end());
    return makeCommitResp(req, LpuStatus::Accept);
}

RangeAbortAcceptResp
RangeScoreboard::abortAccept(const RangeAbortAcceptReq &req)
{
    ensureCommitBundle();
    pendingCommit.abortTokens.push_back(req.provisionalToken);
    pendingReservations.erase(
        std::remove_if(
            pendingReservations.begin(), pendingReservations.end(),
            [&req](const PendingReservation &entry) {
                return entry.reservation.acceptId == req.acceptId &&
                    entry.reservation.provisionalToken.bits ==
                    req.provisionalToken.bits;
            }),
        pendingReservations.end());
    return makeAbortResp(req, LpuStatus::Accept);
}

RangeReleaseResp
RangeScoreboard::releaseOnVisDone(const RangeReleaseReq &req)
{
    auto resp = makeReleaseResp(req.header, LpuStatus::Reject);
    if (!req.token.validBits()) {
        resp.error = LpuErrorCode::StaleToken;
        resp.header.error = resp.error;
        return resp;
    }
    if (!req.tokenVisDone) {
        resp.status = LpuStatus::Stall;
        resp.header.status = LpuStatus::Stall;
        return resp;
    }

    ensureCommitBundle();
    pendingCommit.releaseTokens.push_back(req.token);
    resp.status = LpuStatus::Accept;
    resp.header.status = LpuStatus::Accept;
    resp.releasedLocks = std::count_if(
        activeLocks.begin(), activeLocks.end(),
        [&req](const RangeLock &lock) {
            return lock.token.bits == req.token.bits;
        });
    return resp;
}

RangeBypassResp
RangeScoreboard::markBypassVisible(const RangeBypassReq &req)
{
    auto resp = makeReleaseResp(req.header, LpuStatus::Reject);
    if (!req.producerToken.validBits() || req.kind == RangeBypassKind::None ||
        req.consumerClass == nullptr || !req.stableUntilVisDone ||
        !validRange(req.range)) {
        ++stats.bypassDenied;
        resp.error = LpuErrorCode::InvalidDescriptor;
        resp.header.error = resp.error;
        return resp;
    }
    const auto matches = std::any_of(
        activeLocks.begin(), activeLocks.end(),
        [&req, this](const RangeLock &lock) {
            return lock.token.bits == req.producerToken.bits &&
                rangeCovers(lock.range, req.range);
        });
    if (!matches) {
        ++stats.bypassDenied;
        resp.status = LpuStatus::Stall;
        resp.header.status = LpuStatus::Stall;
        return resp;
    }

    ensureCommitBundle();
    pendingCommit.bypassMarks.push_back(req);
    resp.status = LpuStatus::Accept;
    resp.header.status = LpuStatus::Accept;
    return resp;
}

RangeQueryResp
RangeScoreboard::queryConflicts(const RangeQueryReq &req) const
{
    RangeAcquireReq acquire_req;
    acquire_req.header = req.header;
    auto resp = makeAcquireResp(acquire_req, LpuStatus::Accept);
    if (req.ranges.size() != req.accesses.size()) {
        resp.status = LpuStatus::Reject;
        resp.header.status = LpuStatus::Reject;
        resp.error = LpuErrorCode::InvalidDescriptor;
        resp.header.error = resp.error;
        return resp;
    }
    for (std::size_t i = 0; i < req.ranges.size(); ++i) {
        if (!validRange(req.ranges[i])) {
            resp.status = LpuStatus::Reject;
            resp.header.status = LpuStatus::Reject;
            resp.error = LpuErrorCode::InvalidDescriptor;
            resp.header.error = resp.error;
            return resp;
        }
        appendConflicts(req.ranges[i], req.accesses[i],
                        req.accesses[i] == RangeAccess::AccumulateReadWrite,
                        resp.conflicts);
    }
    return resp;
}

std::vector<RangeLock>
RangeScoreboard::peekLocks(TensorRangeSpace space) const
{
    std::vector<RangeLock> locks;
    for (const auto &lock : activeLocks) {
        if (lock.range.space == space) {
            locks.push_back(lock);
        }
    }
    return locks;
}

uint32_t
RangeScoreboard::releaseToken(Token token)
{
    const auto old_size = activeLocks.size();
    activeLocks.erase(
        std::remove_if(
            activeLocks.begin(), activeLocks.end(),
            [token](const RangeLock &lock) {
                return lock.token.bits == token.bits;
            }),
        activeLocks.end());
    return old_size - activeLocks.size();
}

void
RangeScoreboard::applyStatsDelta(const CommitStatsDelta &delta)
{
    stats.acquireAccepted += delta.acquireAccepted;
    stats.acquireStallRAW += delta.acquireStallRAW;
    stats.acquireStallWAR += delta.acquireStallWAR;
    stats.acquireStallWAW += delta.acquireStallWAW;
    stats.acquireStallAccumulate += delta.acquireStallAccumulate;
    stats.acquireReplayArb += delta.acquireReplayArb;
    stats.rejectMalformed += delta.rejectMalformed;
    stats.releaseOnVisDone += delta.releaseOnVisDone;
    stats.bypassAccepted += delta.bypassAccepted;
    stats.bypassDenied += delta.bypassDenied;
}

void
RangeScoreboard::refreshActiveLockStats()
{
    for (unsigned i = 0; i < numRangeSpaces; ++i) {
        stats.activeLocksBySpace[i] = 0;
    }
    for (const auto &lock : activeLocks) {
        stats.activeLocksBySpace[static_cast<unsigned>(lock.range.space)]++;
    }
}

bool
RangeScoreboard::hasPendingCommit() const
{
    return pendingCommit.active;
}

bool
RangeScoreboard::hasSerializableLiveState() const
{
    return !activeLocks.empty() || !pendingReservations.empty() ||
        pendingCommit.active;
}

void
RangeScoreboard::evaluate()
{
}

void
RangeScoreboard::commitTick()
{
    if (!pendingCommit.active) {
        return;
    }

    for (const auto token : pendingCommit.releaseTokens) {
        const auto released = releaseToken(token);
        if (released != 0) {
            pendingCommit.stats.releaseOnVisDone += released;
            DPRINTF(LpuScoreboard,
                    "%s range_release_vis_done token=%#llx locks=%u\n",
                    scoreboardName.c_str(),
                    static_cast<unsigned long long>(token.bits), released);
        }
    }
    for (const auto &mark : pendingCommit.bypassMarks) {
        bool updated = false;
        for (auto &lock : activeLocks) {
            if (lock.token.bits == mark.producerToken.bits &&
                rangeCovers(lock.range, mark.range)) {
                lock.bypassKind = mark.kind;
                lock.bypassConsumerClass = mark.consumerClass;
                lock.bypassStableUntilVisDone = mark.stableUntilVisDone;
                updated = true;
            }
        }
        if (updated) {
            ++pendingCommit.stats.bypassAccepted;
            DPRINTF(LpuScoreboard,
                    "%s range_bypass_visible token=%#llx consumer=%s\n",
                    scoreboardName.c_str(),
                    static_cast<unsigned long long>(
                        mark.producerToken.bits),
                    mark.consumerClass);
        } else {
            ++pendingCommit.stats.bypassDenied;
        }
    }
    for (const auto token : pendingCommit.abortTokens) {
        releaseToken(token);
    }
    activeLocks.insert(
        activeLocks.end(), pendingCommit.acquireLocks.begin(),
        pendingCommit.acquireLocks.end());
    applyStatsDelta(pendingCommit.stats);
    pendingCommit = CommitBundle{};
    refreshActiveLockStats();
}

DrainState
RangeScoreboard::drain()
{
    return pendingCommit.active ? DrainState::Draining : DrainState::Drained;
}

void
RangeScoreboard::serialize(CheckpointOut &cp) const
{
    fatal_if(pendingCommit.active,
             "%s cannot serialize pending RangeScoreboard commit bundle\n",
             scoreboardName.c_str());

    std::vector<uint64_t> tokenBits;
    std::vector<uint64_t> space;
    std::vector<uint64_t> base;
    std::vector<uint64_t> sizeBytes;
    std::vector<uint64_t> taddrBits;
    std::vector<uint64_t> taddrSlot;
    std::vector<uint64_t> taddrEpoch;
    std::vector<uint64_t> vrfFirstReg;
    std::vector<uint64_t> vrfRegCount;
    std::vector<uint64_t> access;
    std::vector<uint64_t> hazard;
    std::vector<uint64_t> bypassKind;
    std::vector<uint64_t> bypassConsumerPresent;
    std::vector<std::string> bypassConsumer;
    std::vector<uint64_t> bypassStable;
    std::vector<uint64_t> releasePending;
    std::vector<uint64_t> debugTid;
    std::vector<uint64_t> debugSeqNum;
    std::vector<uint64_t> debugTokenBits;
    std::vector<uint64_t> debugDescriptorId;
    std::vector<uint64_t> debugModuleId;
    std::vector<uint64_t> seqNum;

    for (const auto &lock : activeLocks) {
        tokenBits.push_back(lock.token.bits);
        space.push_back(static_cast<uint64_t>(lock.range.space));
        base.push_back(lock.range.base);
        sizeBytes.push_back(lock.range.sizeBytes);
        taddrBits.push_back(lock.range.taddr.bits);
        taddrSlot.push_back(lock.range.taddrSlot);
        taddrEpoch.push_back(lock.range.taddrEpoch);
        vrfFirstReg.push_back(lock.range.vrfFirstReg);
        vrfRegCount.push_back(lock.range.vrfRegCount);
        access.push_back(static_cast<uint64_t>(lock.access));
        hazard.push_back(static_cast<uint64_t>(lock.hazardClass));
        bypassKind.push_back(static_cast<uint64_t>(lock.bypassKind));
        bypassConsumerPresent.push_back(!lock.bypassConsumerClass.empty());
        if (!lock.bypassConsumerClass.empty()) {
            bypassConsumer.push_back(lock.bypassConsumerClass);
        }
        bypassStable.push_back(lock.bypassStableUntilVisDone);
        releasePending.push_back(lock.releasePending);
        debugTid.push_back(lock.debugId.tid);
        debugSeqNum.push_back(lock.debugId.seqNum);
        debugTokenBits.push_back(lock.debugId.tokenBits);
        debugDescriptorId.push_back(lock.debugId.descriptorId);
        debugModuleId.push_back(lock.debugId.moduleId);
        seqNum.push_back(lock.seqNum);
    }

    const uint64_t rangeLockCount = activeLocks.size();
    paramOut(cp, "rangeLockCount", rangeLockCount);
    arrayParamOut(cp, "rangeLockToken", tokenBits);
    arrayParamOut(cp, "rangeLockSpace", space);
    arrayParamOut(cp, "rangeLockBase", base);
    arrayParamOut(cp, "rangeLockSizeBytes", sizeBytes);
    arrayParamOut(cp, "rangeLockTaddrBits", taddrBits);
    arrayParamOut(cp, "rangeLockTaddrSlot", taddrSlot);
    arrayParamOut(cp, "rangeLockTaddrEpoch", taddrEpoch);
    arrayParamOut(cp, "rangeLockVrfFirstReg", vrfFirstReg);
    arrayParamOut(cp, "rangeLockVrfRegCount", vrfRegCount);
    arrayParamOut(cp, "rangeLockAccess", access);
    arrayParamOut(cp, "rangeLockHazard", hazard);
    arrayParamOut(cp, "rangeLockBypassKind", bypassKind);
    arrayParamOut(cp, "rangeLockBypassConsumerPresent",
                  bypassConsumerPresent);
    arrayParamOut(cp, "rangeLockBypassConsumer", bypassConsumer);
    arrayParamOut(cp, "rangeLockBypassStable", bypassStable);
    arrayParamOut(cp, "rangeLockReleasePending", releasePending);
    arrayParamOut(cp, "rangeLockDebugTid", debugTid);
    arrayParamOut(cp, "rangeLockDebugSeqNum", debugSeqNum);
    arrayParamOut(cp, "rangeLockDebugTokenBits", debugTokenBits);
    arrayParamOut(cp, "rangeLockDebugDescriptorId", debugDescriptorId);
    arrayParamOut(cp, "rangeLockDebugModuleId", debugModuleId);
    arrayParamOut(cp, "rangeLockSeqNum", seqNum);
}

void
RangeScoreboard::unserialize(CheckpointIn &cp)
{
    uint64_t rangeLockCount = 0;
    std::vector<uint64_t> tokenBits;
    std::vector<uint64_t> space;
    std::vector<uint64_t> base;
    std::vector<uint64_t> sizeBytes;
    std::vector<uint64_t> taddrBits;
    std::vector<uint64_t> taddrSlot;
    std::vector<uint64_t> taddrEpoch;
    std::vector<uint64_t> vrfFirstReg;
    std::vector<uint64_t> vrfRegCount;
    std::vector<uint64_t> access;
    std::vector<uint64_t> hazard;
    std::vector<uint64_t> bypassKind;
    std::vector<uint64_t> bypassConsumerPresent;
    std::vector<std::string> bypassConsumer;
    std::vector<uint64_t> bypassStable;
    std::vector<uint64_t> releasePending;
    std::vector<uint64_t> debugTid;
    std::vector<uint64_t> debugSeqNum;
    std::vector<uint64_t> debugTokenBits;
    std::vector<uint64_t> debugDescriptorId;
    std::vector<uint64_t> debugModuleId;
    std::vector<uint64_t> seqNum;

    paramIn(cp, "rangeLockCount", rangeLockCount);
    arrayParamIn(cp, "rangeLockToken", tokenBits);
    arrayParamIn(cp, "rangeLockSpace", space);
    arrayParamIn(cp, "rangeLockBase", base);
    arrayParamIn(cp, "rangeLockSizeBytes", sizeBytes);
    arrayParamIn(cp, "rangeLockTaddrBits", taddrBits);
    arrayParamIn(cp, "rangeLockTaddrSlot", taddrSlot);
    arrayParamIn(cp, "rangeLockTaddrEpoch", taddrEpoch);
    arrayParamIn(cp, "rangeLockVrfFirstReg", vrfFirstReg);
    arrayParamIn(cp, "rangeLockVrfRegCount", vrfRegCount);
    arrayParamIn(cp, "rangeLockAccess", access);
    arrayParamIn(cp, "rangeLockHazard", hazard);
    arrayParamIn(cp, "rangeLockBypassKind", bypassKind);
    std::string bypass_consumer_present_raw;
    if (cp.find(Serializable::currentSection(),
                "rangeLockBypassConsumerPresent",
                bypass_consumer_present_raw)) {
        std::vector<std::string> tokens;
        tokenize(tokens, bypass_consumer_present_raw, ' ');
        bypassConsumerPresent.reserve(tokens.size());
        for (const auto &token : tokens) {
            uint64_t present = 0;
            fatal_if(!ParseParam<uint64_t>::parse(token, present),
                     "%s checkpoint failed parsing range bypass presence\n",
                     scoreboardName.c_str());
            bypassConsumerPresent.push_back(present);
        }
    }
    arrayParamIn(cp, "rangeLockBypassConsumer", bypassConsumer);
    arrayParamIn(cp, "rangeLockBypassStable", bypassStable);
    arrayParamIn(cp, "rangeLockReleasePending", releasePending);
    arrayParamIn(cp, "rangeLockDebugTid", debugTid);
    arrayParamIn(cp, "rangeLockDebugSeqNum", debugSeqNum);
    arrayParamIn(cp, "rangeLockDebugTokenBits", debugTokenBits);
    arrayParamIn(cp, "rangeLockDebugDescriptorId", debugDescriptorId);
    arrayParamIn(cp, "rangeLockDebugModuleId", debugModuleId);
    arrayParamIn(cp, "rangeLockSeqNum", seqNum);

    fatal_if(tokenBits.size() != rangeLockCount ||
             space.size() != rangeLockCount ||
             base.size() != rangeLockCount ||
             sizeBytes.size() != rangeLockCount ||
             taddrBits.size() != rangeLockCount ||
             taddrSlot.size() != rangeLockCount ||
             taddrEpoch.size() != rangeLockCount ||
             vrfFirstReg.size() != rangeLockCount ||
             vrfRegCount.size() != rangeLockCount ||
             access.size() != rangeLockCount ||
             hazard.size() != rangeLockCount ||
             bypassKind.size() != rangeLockCount ||
             bypassStable.size() != rangeLockCount ||
             releasePending.size() != rangeLockCount ||
             debugTid.size() != rangeLockCount ||
             debugSeqNum.size() != rangeLockCount ||
             debugTokenBits.size() != rangeLockCount ||
             debugDescriptorId.size() != rangeLockCount ||
             debugModuleId.size() != rangeLockCount ||
             seqNum.size() != rangeLockCount,
             "%s checkpoint range vector length mismatch\n",
             scoreboardName.c_str());
    fatal_if(!bypassConsumerPresent.empty() &&
             bypassConsumerPresent.size() != rangeLockCount,
             "%s checkpoint range bypass presence length mismatch\n",
             scoreboardName.c_str());
    fatal_if(bypassConsumerPresent.empty() &&
             !bypassConsumer.empty() &&
             bypassConsumer.size() != rangeLockCount,
             "%s checkpoint range bypass consumer length mismatch\n",
             scoreboardName.c_str());
    if (bypassConsumerPresent.empty()) {
        bypassConsumerPresent.assign(rangeLockCount, 0);
        if (!bypassConsumer.empty()) {
            std::fill(bypassConsumerPresent.begin(),
                      bypassConsumerPresent.end(), 1);
        }
    } else {
        const auto expected_consumers = std::count_if(
            bypassConsumerPresent.begin(), bypassConsumerPresent.end(),
            [](const uint64_t present) { return present != 0; });
        fatal_if(bypassConsumer.size() != expected_consumers,
                 "%s checkpoint range bypass consumer count mismatch\n",
                 scoreboardName.c_str());
    }

    activeLocks.clear();
    pendingReservations.clear();
    pendingCommit = CommitBundle{};
    activeLocks.reserve(rangeLockCount);
    std::size_t bypass_consumer_index = 0;
    for (std::size_t i = 0; i < rangeLockCount; ++i) {
        RangeLock lock;
        lock.token.bits = tokenBits[i];
        lock.range.space = static_cast<TensorRangeSpace>(space[i]);
        lock.range.base = base[i];
        lock.range.sizeBytes = sizeBytes[i];
        lock.range.taddr.bits = taddrBits[i];
        lock.range.taddrSlot = taddrSlot[i];
        lock.range.taddrEpoch = taddrEpoch[i];
        lock.range.vrfFirstReg = vrfFirstReg[i];
        lock.range.vrfRegCount = vrfRegCount[i];
        lock.access = static_cast<RangeAccess>(access[i]);
        lock.hazardClass = static_cast<RangeHazardKind>(hazard[i]);
        lock.bypassKind = static_cast<RangeBypassKind>(bypassKind[i]);
        if (bypassConsumerPresent[i] != 0) {
            lock.bypassConsumerClass = bypassConsumer[bypass_consumer_index++];
        }
        lock.bypassStableUntilVisDone = bypassStable[i] != 0;
        lock.releasePending = releasePending[i] != 0;
        lock.debugId.tid = debugTid[i];
        lock.debugId.seqNum = debugSeqNum[i];
        lock.debugId.tokenBits = debugTokenBits[i];
        lock.debugId.descriptorId = debugDescriptorId[i];
        lock.debugId.moduleId = debugModuleId[i];
        lock.seqNum = seqNum[i];
        fatal_if(!lock.token.validBits() || !validRange(lock.range),
                 "%s restored malformed range lock index %zu\n",
                 scoreboardName.c_str(), i);
        activeLocks.push_back(lock);
    }
    refreshActiveLockStats();
}

} // namespace gem5::lpu
