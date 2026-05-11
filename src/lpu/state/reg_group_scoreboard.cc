#include "lpu/state/reg_group_scoreboard.hh"

#include <algorithm>
#include <limits>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/LpuScoreboard.hh"
#include "sim/core.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

namespace
{

constexpr unsigned numRegGroups = 32;
constexpr unsigned numRegGroupStates =
    static_cast<unsigned>(RegGroupState::NumStates);

const char *
stateName(RegGroupState state)
{
    switch (state) {
      case RegGroupState::Idle:
        return "Idle";
      case RegGroupState::PendingTensorDst:
        return "PendingTensorDst";
      case RegGroupState::PendingTensorSrc:
        return "PendingTensorSrc";
      case RegGroupState::TensorSrcCaptured:
        return "TensorSrcCaptured";
      case RegGroupState::NumStates:
        break;
    }
    return "Invalid";
}

uint32_t
maskRange(unsigned first, unsigned regs)
{
    if (regs == 0 || first >= numRegGroups || first + regs > numRegGroups) {
        return 0;
    }
    if (regs == numRegGroups) {
        return std::numeric_limits<uint32_t>::max();
    }
    return ((1u << regs) - 1u) << first;
}

unsigned
popCount(uint32_t bits)
{
    return __builtin_popcount(bits);
}

} // namespace

RegGroupScoreboard::RegGroupStats::RegGroupStats(statistics::Group *parent)
    : statistics::Group(parent, "reggroupLocal"),
      ADD_STAT(tensorAcquireAccepted, statistics::units::Count::get(),
               "Accepted tensor RegGroup acquire bundles"),
      ADD_STAT(tensorAcquireStallDst, statistics::units::Count::get(),
               "Tensor RegGroup acquires stalled by pending tensor dst"),
      ADD_STAT(tensorAcquireStallSrc, statistics::units::Count::get(),
               "Tensor RegGroup acquires stalled by pending tensor src"),
      ADD_STAT(rvvIssueStallDst, statistics::units::Count::get(),
               "RVV issue stalls on pending tensor destination"),
      ADD_STAT(rvvIssueStallSrc, statistics::units::Count::get(),
               "RVV issue stalls on pending tensor source"),
      ADD_STAT(rvvIssueStallMask, statistics::units::Count::get(),
               "RVV issue stalls involving mask coverage"),
      ADD_STAT(rvvIssueStallLmul, statistics::units::Count::get(),
               "RVV issue stalls involving LMUL-expanded coverage"),
      ADD_STAT(sourceCaptureMarked, statistics::units::Count::get(),
               "TST source capture diagnostics marked"),
      ADD_STAT(ldstVisDoneRelease, statistics::units::Count::get(),
               "RegGroup locks released by LDST vis_done"),
      ADD_STAT(rejectMalformedCoverage, statistics::units::Count::get(),
               "Malformed tensor/RVV RegGroup coverage rejects"),
      activeLocks(this, "activeLocks", statistics::units::Count::get(),
                  "Current active RegGroup locks by state")
{
    activeLocks.init(numRegGroupStates);
    for (unsigned i = 0; i < numRegGroupStates; ++i) {
        activeLocks.subname(i, stateName(static_cast<RegGroupState>(i)));
    }
}

RegGroupScoreboard::RegGroupScoreboard(
    const std::string &name, statistics::Group *stats_parent)
    : scoreboardName(name),
      stats(stats_parent)
{
}

void
RegGroupScoreboard::setSharedStats(LpuStatsRoot *stats_root)
{
    sharedStats = stats_root;
}

void
RegGroupScoreboard::ensureCommitBundle()
{
    if (!pendingCommit.active) {
        pendingCommit = CommitBundle{};
        pendingCommit.active = true;
    }
}

RegGroupAcquireResp
RegGroupScoreboard::makeAcquireResp(
    const RegGroupAcquireReq &req, LpuStatus status,
    LpuErrorCode error) const
{
    RegGroupAcquireResp resp;
    resp.header.sourceModule = "RegGroupScoreboard";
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

RegGroupCommitAcceptResp
RegGroupScoreboard::makeCommitResp(
    const RegGroupCommitAcceptReq &req, LpuStatus status,
    LpuErrorCode error) const
{
    RegGroupCommitAcceptResp resp;
    resp.header.sourceModule = "RegGroupScoreboard";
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

RegGroupAbortAcceptResp
RegGroupScoreboard::makeAbortResp(
    const RegGroupAbortAcceptReq &req, LpuStatus status,
    LpuErrorCode error) const
{
    RegGroupAbortAcceptResp resp;
    resp.header.sourceModule = "RegGroupScoreboard";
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

RegGroupReleaseResp
RegGroupScoreboard::makeReleaseResp(
    const RegGroupReleaseReq &req, LpuStatus status,
    LpuErrorCode error) const
{
    RegGroupReleaseResp resp;
    resp.header.sourceModule = "RegGroupScoreboard";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = status;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.debugId;
    resp.status = status;
    resp.error = error;
    resp.debugId = req.debugId;
    return resp;
}

bool
RegGroupScoreboard::validCoverage(RegGroupMask coverage) const
{
    return coverage.bits != 0;
}

bool
RegGroupScoreboard::coverageAligned(uint8_t vbase, unsigned regs) const
{
    if (regs == 2 || regs == 4 || regs == 8) {
        return (vbase % regs) == 0;
    }
    return true;
}

RegGroupMask
RegGroupScoreboard::computeTensorCoverage(
    const TensorLdstRegSpec &spec) const
{
    if (spec.elemCount == 0 || spec.elemBytes == 0 || spec.vlenBytes == 0) {
        return {};
    }
    uint64_t coverage_bytes =
        static_cast<uint64_t>(spec.elemCount) * spec.elemBytes;
    if (spec.packOrUnpackExpandsCoverage) {
        coverage_bytes *= 2;
    }
    const unsigned regs = std::max<uint64_t>(
        1, (coverage_bytes + spec.vlenBytes - 1) / spec.vlenBytes);
    if (regs > numRegGroups || !coverageAligned(spec.vbase, regs)) {
        return {};
    }
    return RegGroupMask{maskRange(spec.vbase, regs)};
}

unsigned
RegGroupScoreboard::lmulRegs(int8_t vlmul) const
{
    if (vlmul <= 0) {
        return 1;
    }
    if (vlmul > 3) {
        return 8;
    }
    return 1u << vlmul;
}

RegGroupMask
RegGroupScoreboard::operandCoverage(uint8_t vreg, unsigned regs) const
{
    return RegGroupMask{maskRange(vreg, regs)};
}

RegGroupMask
RegGroupScoreboard::computeRvvCoverage(
    const RvvRegAccessSpec &spec) const
{
    const unsigned regs = lmulRegs(spec.vlmul);
    uint32_t bits = 0;
    for (const auto &operand : spec.operands) {
        const auto coverage = operandCoverage(operand.vreg, regs);
        if (coverage.bits == 0) {
            return {};
        }
        bits |= coverage.bits;
    }
    if (!spec.vm) {
        bits |= 0x1;
    }
    if (spec.writesMask) {
        bits |= 0x1;
    }
    return RegGroupMask{bits};
}

RegGroupMask
RegGroupScoreboard::normalizeCoverage(
    RegGroupMask supplied, const TensorLdstRegSpec &spec) const
{
    return supplied.bits != 0 ? supplied : computeTensorCoverage(spec);
}

void
RegGroupScoreboard::collectConflicts(
    RegGroupMask coverage, std::vector<RegGroupConflict> &conflicts,
    bool include_pending_reservations) const
{
    for (const auto &lock : activeLocks) {
        const uint32_t overlap = lock.coverage.bits & coverage.bits;
        if (overlap == 0) {
            continue;
        }
        RegGroupConflict conflict;
        conflict.blockingToken = lock.token;
        conflict.overlap.bits = overlap;
        conflict.blockingState = lock.state;
        conflict.stallReason = stateName(lock.state);
        conflicts.push_back(conflict);
    }
    if (!include_pending_reservations) {
        return;
    }
    for (const auto &reservation : pendingReservations) {
        const auto &lock = reservation.lock;
        const uint32_t overlap = lock.coverage.bits & coverage.bits;
        if (overlap == 0) {
            continue;
        }
        RegGroupConflict conflict;
        conflict.blockingToken = lock.token;
        conflict.overlap.bits = overlap;
        conflict.blockingState = lock.state;
        conflict.stallReason = stateName(lock.state);
        conflicts.push_back(conflict);
    }
}

RegGroupAcquireResp
RegGroupScoreboard::tryAcquireTensor(const RegGroupAcquireReq &req)
{
    auto resp = makeAcquireResp(req, LpuStatus::Reject);
    const auto coverage = normalizeCoverage(req.coverage, req.regSpec);
    if (!req.provisionalToken.validBits() || !validCoverage(coverage)) {
        ++stats.rejectMalformedCoverage;
        resp.error = LpuErrorCode::InvalidDescriptor;
        resp.header.error = resp.error;
        DPRINTF(LpuScoreboard,
                "%s reggroup_malformed_coverage token=%#llx coverage=%#x\n",
                scoreboardName.c_str(),
                static_cast<unsigned long long>(req.provisionalToken.bits),
                coverage.bits);
        return resp;
    }

    if (const auto *pending =
            findReservation(req.acceptId, req.provisionalToken)) {
        if (pending->reservation.op != req.op ||
            pending->reservation.coverage.bits != coverage.bits ||
            pending->reservation.state != TfeReservationState::Reserved) {
            resp.error = LpuErrorCode::InvalidDescriptor;
            resp.header.error = resp.error;
            return resp;
        }
        resp.status = LpuStatus::Accept;
        resp.header.status = LpuStatus::Accept;
        resp.reservation = pending->reservation;
        resp.coverage = coverage;
        return resp;
    }

    collectConflicts(coverage, resp.conflicts, true);
    if (!resp.conflicts.empty()) {
        for (const auto &conflict : resp.conflicts) {
            if (conflict.blockingState == RegGroupState::PendingTensorDst) {
                ++stats.tensorAcquireStallDst;
                if (sharedStats != nullptr) {
                    sharedStats->recordRegGroupStall(
                        static_cast<uint16_t>(
                            LpuRegGroupStallReason::PendingTensorDst),
                        req.header.debugId, true, curTick());
                }
            } else {
                ++stats.tensorAcquireStallSrc;
                if (sharedStats != nullptr) {
                    sharedStats->recordRegGroupStall(
                        static_cast<uint16_t>(
                            LpuRegGroupStallReason::PendingTensorSrc),
                        req.header.debugId, true, curTick());
                }
            }
        }
        resp.status = LpuStatus::Stall;
        resp.header.status = LpuStatus::Stall;
        resp.coverage = coverage;
        DPRINTF(LpuScoreboard,
                "%s reggroup_tensor_stall token=%#llx coverage=%#x "
                "blocking=%#llx reason=%s\n",
                scoreboardName.c_str(),
                static_cast<unsigned long long>(req.provisionalToken.bits),
                coverage.bits,
                static_cast<unsigned long long>(
                    resp.conflicts.front().blockingToken.bits),
                resp.conflicts.front().stallReason);
        return resp;
    }

    RegGroupReservation reservation;
    reservation.acceptId = req.acceptId;
    reservation.provisionalToken = req.provisionalToken;
    reservation.op = req.op;
    reservation.coverage = coverage;
    reservation.state = TfeReservationState::Reserved;
    reservation.debugId = req.header.debugId;
    reservation.debugId.tokenBits = req.provisionalToken.bits;

    RegGroupLock lock;
    lock.token = req.provisionalToken;
    lock.op = req.op;
    lock.state = req.op == RegGroupTensorOp::Tld ?
        RegGroupState::PendingTensorDst : RegGroupState::PendingTensorSrc;
    lock.coverage = coverage;
    lock.debugId = reservation.debugId;
    lock.seqNum = req.header.seqNum;

    pendingReservations.push_back(PendingReservation{reservation, lock});

    resp.status = LpuStatus::Accept;
    resp.header.status = LpuStatus::Accept;
    resp.reservation = reservation;
    resp.coverage = coverage;
    ++stats.tensorAcquireAccepted;
    DPRINTF(LpuScoreboard,
            "%s reggroup_tensor_acquire token=%#llx coverage=%#x state=%s\n",
            scoreboardName.c_str(),
            static_cast<unsigned long long>(req.provisionalToken.bits),
            coverage.bits, stateName(lock.state));
    return resp;
}

RegGroupScoreboard::PendingReservation *
RegGroupScoreboard::findReservation(TfeAcceptId accept_id, Token token)
{
    for (auto &reservation : pendingReservations) {
        if (reservation.reservation.acceptId == accept_id &&
            reservation.reservation.provisionalToken.bits == token.bits) {
            return &reservation;
        }
    }
    return nullptr;
}

const RegGroupScoreboard::PendingReservation *
RegGroupScoreboard::findReservation(TfeAcceptId accept_id, Token token) const
{
    return const_cast<RegGroupScoreboard *>(this)->findReservation(
        accept_id, token);
}

RegGroupCommitAcceptResp
RegGroupScoreboard::commitAccept(const RegGroupCommitAcceptReq &req)
{
    auto *pending = findReservation(req.acceptId, req.provisionalToken);
    if (pending == nullptr ||
        pending->reservation.op != req.reservation.op ||
        pending->reservation.coverage.bits != req.reservation.coverage.bits ||
        pending->reservation.state != TfeReservationState::Reserved) {
        return makeCommitResp(
            req, LpuStatus::Reject, LpuErrorCode::InvalidDescriptor);
    }
    ensureCommitBundle();
    pendingCommit.acquireLocks.push_back(pending->lock);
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

RegGroupAbortAcceptResp
RegGroupScoreboard::abortAccept(const RegGroupAbortAcceptReq &req)
{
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

RegGroupIssueResp
RegGroupScoreboard::checkRvvIssue(const RvvIssueCheckReq &req) const
{
    RegGroupAcquireReq acquire_req;
    acquire_req.header = req.header;
    auto resp = makeAcquireResp(acquire_req, LpuStatus::Accept);
    const auto coverage = computeRvvCoverage(req.regSpec);
    if (!validCoverage(coverage)) {
        resp.status = LpuStatus::Reject;
        resp.header.status = LpuStatus::Reject;
        resp.error = LpuErrorCode::InvalidDescriptor;
        resp.header.error = resp.error;
        return resp;
    }

    resp.coverage = coverage;
    collectConflicts(coverage, resp.conflicts, false);
    if (!resp.conflicts.empty()) {
        resp.status = LpuStatus::Stall;
        resp.header.status = LpuStatus::Stall;
        const bool mask_involved =
            !req.regSpec.vm || req.regSpec.writesMask || (coverage.bits & 0x1);
        const bool lmul_involved = popCount(coverage.bits) > 1;
        for (const auto &conflict : resp.conflicts) {
            if (conflict.blockingState == RegGroupState::PendingTensorDst) {
                ++const_cast<RegGroupStats &>(stats).rvvIssueStallDst;
                if (sharedStats != nullptr) {
                    sharedStats->recordRegGroupStall(
                        static_cast<uint16_t>(
                            LpuRegGroupStallReason::PendingTensorDst),
                        req.header.debugId, true, curTick());
                }
            } else {
                ++const_cast<RegGroupStats &>(stats).rvvIssueStallSrc;
                if (sharedStats != nullptr) {
                    sharedStats->recordRegGroupStall(
                        static_cast<uint16_t>(
                            LpuRegGroupStallReason::PendingTensorSrc),
                        req.header.debugId, true, curTick());
                }
            }
        }
        if (mask_involved) {
            ++const_cast<RegGroupStats &>(stats).rvvIssueStallMask;
            if (sharedStats != nullptr) {
                sharedStats->recordRegGroupStall(
                    static_cast<uint16_t>(
                        LpuRegGroupStallReason::MaskOverlap),
                    req.header.debugId, false, curTick());
            }
        }
        if (lmul_involved) {
            ++const_cast<RegGroupStats &>(stats).rvvIssueStallLmul;
            if (sharedStats != nullptr) {
                sharedStats->recordRegGroupStall(
                    static_cast<uint16_t>(
                        LpuRegGroupStallReason::LmulOverlap),
                    req.header.debugId, false, curTick());
            }
        }
        DPRINTF(LpuScoreboard,
                "%s reggroup_rvv_issue_stall seq=%llu coverage=%#x "
                "blocking=%#llx\n",
                scoreboardName.c_str(),
                static_cast<unsigned long long>(req.rvvSeqNum),
                coverage.bits,
                static_cast<unsigned long long>(
                    resp.conflicts.front().blockingToken.bits));
    } else {
        DPRINTF(LpuScoreboard,
                "%s reggroup_rvv_issue_allow seq=%llu coverage=%#x\n",
                scoreboardName.c_str(),
                static_cast<unsigned long long>(req.rvvSeqNum),
                coverage.bits);
    }
    return resp;
}

RegGroupLock *
RegGroupScoreboard::findLock(Token token, RegGroupMask coverage)
{
    for (auto &lock : activeLocks) {
        if (lock.token.bits == token.bits &&
            (lock.coverage.bits & coverage.bits) != 0) {
            return &lock;
        }
    }
    return nullptr;
}

const RegGroupLock *
RegGroupScoreboard::findLock(Token token, RegGroupMask coverage) const
{
    return const_cast<RegGroupScoreboard *>(this)->findLock(token, coverage);
}

RegGroupReleaseResp
RegGroupScoreboard::notifySourceCaptured(const RegGroupReleaseReq &req)
{
    auto resp = makeReleaseResp(req, LpuStatus::Reject);
    const auto *lock = findLock(req.token, req.coverage);
    if (lock == nullptr || lock->op != RegGroupTensorOp::Tst) {
        resp.error = LpuErrorCode::StaleToken;
        resp.header.error = resp.error;
        return resp;
    }
    ensureCommitBundle();
    pendingCommit.sourceCaptured.push_back(req);
    resp.status = LpuStatus::Accept;
    resp.header.status = LpuStatus::Accept;
    resp.released = {};
    return resp;
}

RegGroupReleaseResp
RegGroupScoreboard::notifyVrfWriteVisible(const RegGroupReleaseReq &req)
{
    auto resp = makeReleaseResp(req, LpuStatus::Reject);
    const auto *lock = findLock(req.token, req.coverage);
    if (lock == nullptr || lock->op != RegGroupTensorOp::Tld) {
        resp.error = LpuErrorCode::StaleToken;
        resp.header.error = resp.error;
        return resp;
    }
    ensureCommitBundle();
    pendingCommit.vrfWriteVisible.push_back(req);
    resp.status = LpuStatus::Accept;
    resp.header.status = LpuStatus::Accept;
    resp.released = {};
    return resp;
}

RegGroupReleaseResp
RegGroupScoreboard::releaseOnLdstVisDone(const RegGroupReleaseReq &req)
{
    auto resp = makeReleaseResp(req, LpuStatus::Reject);
    if (!req.token.validBits() || !validCoverage(req.coverage)) {
        resp.error = LpuErrorCode::InvalidDescriptor;
        resp.header.error = resp.error;
        return resp;
    }
    const auto *lock = findLock(req.token, req.coverage);
    if (lock == nullptr) {
        resp.error = LpuErrorCode::StaleToken;
        resp.header.error = resp.error;
        return resp;
    }
    ensureCommitBundle();
    pendingCommit.releases.push_back(req);
    resp.status = LpuStatus::Accept;
    resp.header.status = LpuStatus::Accept;
    resp.released.bits = lock->coverage.bits & req.coverage.bits;
    return resp;
}

void
RegGroupScoreboard::applyAcquire(const RegGroupLock &lock)
{
    activeLocks.push_back(lock);
    for (unsigned reg = 0; reg < numRegGroups; ++reg) {
        if ((lock.coverage.bits & (1u << reg)) == 0) {
            continue;
        }
        entries[reg].state = lock.state;
        entries[reg].token = lock.token;
        entries[reg].coverage = lock.coverage;
        entries[reg].op = lock.op;
        entries[reg].sourceCaptured = lock.sourceCaptured;
        entries[reg].vrfWriteVisible = lock.vrfWriteVisible;
        entries[reg].debugId = lock.debugId;
        entries[reg].seqNum = lock.seqNum;
    }
}

RegGroupMask
RegGroupScoreboard::releaseLock(Token token, RegGroupMask coverage)
{
    RegGroupMask released;
    activeLocks.erase(
        std::remove_if(
            activeLocks.begin(), activeLocks.end(),
            [token, coverage, &released](const RegGroupLock &lock) {
                if (lock.token.bits != token.bits ||
                    (lock.coverage.bits & coverage.bits) == 0) {
                    return false;
                }
                released.bits |= lock.coverage.bits & coverage.bits;
                return true;
            }),
        activeLocks.end());
    for (unsigned reg = 0; reg < numRegGroups; ++reg) {
        if ((released.bits & (1u << reg)) != 0) {
            entries[reg] = RegGroupEntry{};
        }
    }
    return released;
}

void
RegGroupScoreboard::applyStatsDelta(const CommitStatsDelta &delta)
{
    stats.sourceCaptureMarked += delta.sourceCaptureMarked;
    stats.ldstVisDoneRelease += delta.ldstVisDoneRelease;
}

void
RegGroupScoreboard::refreshActiveLockStats()
{
    for (unsigned i = 0; i < numRegGroupStates; ++i) {
        stats.activeLocks[i] = 0;
    }
    for (const auto &lock : activeLocks) {
        stats.activeLocks[static_cast<unsigned>(lock.state)]++;
    }
}

bool
RegGroupScoreboard::hasPendingCommit() const
{
    return pendingCommit.active;
}

bool
RegGroupScoreboard::hasSerializableLiveState() const
{
    return pendingCommit.active || !pendingReservations.empty() ||
        !activeLocks.empty();
}

void
RegGroupScoreboard::evaluate()
{
}

void
RegGroupScoreboard::commitTick()
{
    if (!pendingCommit.active) {
        return;
    }
    for (const auto &req : pendingCommit.sourceCaptured) {
        if (auto *lock = findLock(req.token, req.coverage)) {
            lock->sourceCaptured = true;
            lock->state = RegGroupState::TensorSrcCaptured;
            for (unsigned reg = 0; reg < numRegGroups; ++reg) {
                if ((lock->coverage.bits & (1u << reg)) != 0) {
                    entries[reg].state = RegGroupState::TensorSrcCaptured;
                    entries[reg].sourceCaptured = true;
                }
            }
            ++pendingCommit.stats.sourceCaptureMarked;
            DPRINTF(LpuScoreboard,
                    "%s reggroup_source_captured token=%#llx mask=%#x\n",
                    scoreboardName.c_str(),
                    static_cast<unsigned long long>(req.token.bits),
                    req.coverage.bits);
        }
    }
    for (const auto &req : pendingCommit.vrfWriteVisible) {
        if (auto *lock = findLock(req.token, req.coverage)) {
            lock->vrfWriteVisible = true;
            for (unsigned reg = 0; reg < numRegGroups; ++reg) {
                if ((lock->coverage.bits & (1u << reg)) != 0) {
                    entries[reg].vrfWriteVisible = true;
                }
            }
            DPRINTF(LpuScoreboard,
                    "%s reggroup_vrf_write_visible token=%#llx mask=%#x\n",
                    scoreboardName.c_str(),
                    static_cast<unsigned long long>(req.token.bits),
                    req.coverage.bits);
        }
    }
    for (const auto &req : pendingCommit.releases) {
        const auto released = releaseLock(req.token, req.coverage);
        if (released.bits != 0) {
            pendingCommit.stats.ldstVisDoneRelease += popCount(released.bits);
            DPRINTF(LpuScoreboard,
                    "%s reggroup_release token=%#llx mask=%#x error=%d\n",
                    scoreboardName.c_str(),
                    static_cast<unsigned long long>(req.token.bits),
                    released.bits, req.errorState);
        }
    }
    for (const auto &lock : pendingCommit.acquireLocks) {
        applyAcquire(lock);
    }
    applyStatsDelta(pendingCommit.stats);
    pendingCommit = CommitBundle{};
    refreshActiveLockStats();
}

DrainState
RegGroupScoreboard::drain()
{
    return pendingCommit.active ? DrainState::Draining : DrainState::Drained;
}

std::vector<RegGroupLock>
RegGroupScoreboard::activeLockSnapshot() const
{
    return activeLocks;
}

void
RegGroupScoreboard::serialize(CheckpointOut &cp) const
{
    fatal_if(pendingCommit.active,
             "%s cannot serialize pending RegGroupScoreboard commit bundle\n",
             scoreboardName.c_str());

    std::vector<uint64_t> tokenBits;
    std::vector<uint64_t> op;
    std::vector<uint64_t> state;
    std::vector<uint64_t> coverage;
    std::vector<uint64_t> sourceCaptured;
    std::vector<uint64_t> vrfWriteVisible;
    std::vector<uint64_t> debugTid;
    std::vector<uint64_t> debugSeqNum;
    std::vector<uint64_t> debugTokenBits;
    std::vector<uint64_t> debugDescriptorId;
    std::vector<uint64_t> debugModuleId;
    std::vector<uint64_t> seqNum;

    for (const auto &lock : activeLocks) {
        tokenBits.push_back(lock.token.bits);
        op.push_back(static_cast<uint64_t>(lock.op));
        state.push_back(static_cast<uint64_t>(lock.state));
        coverage.push_back(lock.coverage.bits);
        sourceCaptured.push_back(lock.sourceCaptured);
        vrfWriteVisible.push_back(lock.vrfWriteVisible);
        debugTid.push_back(lock.debugId.tid);
        debugSeqNum.push_back(lock.debugId.seqNum);
        debugTokenBits.push_back(lock.debugId.tokenBits);
        debugDescriptorId.push_back(lock.debugId.descriptorId);
        debugModuleId.push_back(lock.debugId.moduleId);
        seqNum.push_back(lock.seqNum);
    }

    const uint64_t regGroupLockCount = activeLocks.size();
    paramOut(cp, "regGroupLockCount", regGroupLockCount);
    arrayParamOut(cp, "regGroupLockToken", tokenBits);
    arrayParamOut(cp, "regGroupLockOp", op);
    arrayParamOut(cp, "regGroupLockState", state);
    arrayParamOut(cp, "regGroupLockCoverage", coverage);
    arrayParamOut(cp, "regGroupLockSourceCaptured", sourceCaptured);
    arrayParamOut(cp, "regGroupLockVrfWriteVisible", vrfWriteVisible);
    arrayParamOut(cp, "regGroupLockDebugTid", debugTid);
    arrayParamOut(cp, "regGroupLockDebugSeqNum", debugSeqNum);
    arrayParamOut(cp, "regGroupLockDebugTokenBits", debugTokenBits);
    arrayParamOut(cp, "regGroupLockDebugDescriptorId", debugDescriptorId);
    arrayParamOut(cp, "regGroupLockDebugModuleId", debugModuleId);
    arrayParamOut(cp, "regGroupLockSeqNum", seqNum);
}

void
RegGroupScoreboard::unserialize(CheckpointIn &cp)
{
    uint64_t regGroupLockCount = 0;
    std::vector<uint64_t> tokenBits;
    std::vector<uint64_t> op;
    std::vector<uint64_t> state;
    std::vector<uint64_t> coverage;
    std::vector<uint64_t> sourceCaptured;
    std::vector<uint64_t> vrfWriteVisible;
    std::vector<uint64_t> debugTid;
    std::vector<uint64_t> debugSeqNum;
    std::vector<uint64_t> debugTokenBits;
    std::vector<uint64_t> debugDescriptorId;
    std::vector<uint64_t> debugModuleId;
    std::vector<uint64_t> seqNum;

    paramIn(cp, "regGroupLockCount", regGroupLockCount);
    arrayParamIn(cp, "regGroupLockToken", tokenBits);
    arrayParamIn(cp, "regGroupLockOp", op);
    arrayParamIn(cp, "regGroupLockState", state);
    arrayParamIn(cp, "regGroupLockCoverage", coverage);
    arrayParamIn(cp, "regGroupLockSourceCaptured", sourceCaptured);
    arrayParamIn(cp, "regGroupLockVrfWriteVisible", vrfWriteVisible);
    arrayParamIn(cp, "regGroupLockDebugTid", debugTid);
    arrayParamIn(cp, "regGroupLockDebugSeqNum", debugSeqNum);
    arrayParamIn(cp, "regGroupLockDebugTokenBits", debugTokenBits);
    arrayParamIn(cp, "regGroupLockDebugDescriptorId", debugDescriptorId);
    arrayParamIn(cp, "regGroupLockDebugModuleId", debugModuleId);
    arrayParamIn(cp, "regGroupLockSeqNum", seqNum);

    fatal_if(tokenBits.size() != regGroupLockCount ||
             op.size() != regGroupLockCount ||
             state.size() != regGroupLockCount ||
             coverage.size() != regGroupLockCount ||
             sourceCaptured.size() != regGroupLockCount ||
             vrfWriteVisible.size() != regGroupLockCount ||
             debugTid.size() != regGroupLockCount ||
             debugSeqNum.size() != regGroupLockCount ||
             debugTokenBits.size() != regGroupLockCount ||
             debugDescriptorId.size() != regGroupLockCount ||
             debugModuleId.size() != regGroupLockCount ||
             seqNum.size() != regGroupLockCount,
             "%s checkpoint RegGroup vector length mismatch\n",
             scoreboardName.c_str());

    entries = {};
    activeLocks.clear();
    pendingReservations.clear();
    pendingCommit = CommitBundle{};
    for (std::size_t i = 0; i < regGroupLockCount; ++i) {
        RegGroupLock lock;
        lock.token.bits = tokenBits[i];
        lock.op = static_cast<RegGroupTensorOp>(op[i]);
        lock.state = static_cast<RegGroupState>(state[i]);
        lock.coverage.bits = coverage[i];
        lock.sourceCaptured = sourceCaptured[i] != 0;
        lock.vrfWriteVisible = vrfWriteVisible[i] != 0;
        lock.debugId.tid = debugTid[i];
        lock.debugId.seqNum = debugSeqNum[i];
        lock.debugId.tokenBits = debugTokenBits[i];
        lock.debugId.descriptorId = debugDescriptorId[i];
        lock.debugId.moduleId = debugModuleId[i];
        lock.seqNum = seqNum[i];
        fatal_if(!lock.token.validBits() || !validCoverage(lock.coverage),
                 "%s restored malformed RegGroup lock index %zu\n",
                 scoreboardName.c_str(), i);
        applyAcquire(lock);
    }
    refreshActiveLockStats();
}

} // namespace gem5::lpu
