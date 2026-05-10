#ifndef __LPU_STATE_RANGE_SCOREBOARD_HH__
#define __LPU_STATE_RANGE_SCOREBOARD_HH__

#include <cstdint>
#include <string>
#include <vector>

#include "base/statistics.hh"
#include "lpu/common/LpuClockedModule.hh"
#include "lpu/common/LpuTypes.hh"
#include "lpu/state/completion_table.hh"
#include "lpu/state/taddr_table.hh"
#include "lpu/state/token.hh"

namespace gem5::lpu
{

enum class TensorRangeSpace : uint8_t
{
    Smem,
    Tmem,
    Vrf,
    NumSpaces
};

enum class RangeAccess : uint8_t
{
    Read,
    Write,
    ReadWrite,
    AccumulateReadWrite
};

enum class RangeHazardKind : uint8_t
{
    None,
    RAW,
    WAR,
    WAW,
    SameOutputAccumulate,
    NumHazards
};

enum class RangeBypassKind : uint8_t
{
    None,
    StableDAccumulator,
    StableAccSram,
    VisibleReadBypass,
    NumBypassKinds
};

struct TensorRange
{
    TensorRangeSpace space = TensorRangeSpace::Smem;
    uint64_t base = 0;
    uint64_t sizeBytes = 0;
    TAddr taddr;
    uint16_t taddrSlot = 0;
    uint16_t taddrEpoch = 0;
    uint8_t vrfFirstReg = 0;
    uint8_t vrfRegCount = 0;
    const char *role = nullptr;
};

struct RangeConflict
{
    Token blockingToken;
    TensorRange blockingRange;
    TensorRange requestedRange;
    RangeHazardKind hazard = RangeHazardKind::None;
    RangeBypassKind bypassAvailable = RangeBypassKind::None;
    const char *stallReason = nullptr;
};

struct RangeReservation
{
    TfeAcceptId acceptId = 0;
    Token provisionalToken;
    std::vector<TensorRange> sources;
    std::vector<TensorRange> destinations;
    uint64_t rangeDigest = 0;
    bool accumulateDest = false;
    TfeReservationState state = TfeReservationState::None;
    DebugId debugId;
};

struct RangeAcquireReq
{
    LpuReqHeader header;
    TfeAcceptId acceptId = 0;
    Token provisionalToken;
    std::vector<TensorRange> sources;
    std::vector<TensorRange> destinations;
    bool accumulateDest = false;
    bool atomicWithTfeAccept = true;
    LpuPayload descriptorDigest;
};

struct RangeCommitAcceptReq
{
    LpuReqHeader header;
    TfeAcceptId acceptId = 0;
    Token provisionalToken;
    RangeReservation reservation;
};

struct RangeCommitAcceptResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Accept;
    LpuErrorCode error = LpuErrorCode::None;
    DebugId debugId;
};

struct RangeAbortAcceptReq
{
    LpuReqHeader header;
    TfeAcceptId acceptId = 0;
    Token provisionalToken;
    RangeReservation reservation;
    TfeReservationAbortReason reason = TfeReservationAbortReason::None;
};

struct RangeAbortAcceptResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Accept;
    LpuErrorCode error = LpuErrorCode::None;
    DebugId debugId;
};

struct RangeAcquireResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Reject;
    RangeReservation reservation;
    LpuErrorCode error = LpuErrorCode::None;
    Tick retryAfter = 0;
    std::vector<RangeConflict> conflicts;
    uint64_t rangeDigest = 0;
    DebugId debugId;
};

struct RangeReleaseReq
{
    LpuReqHeader header;
    Token token;
    bool tokenVisDone = false;
    bool terminalIsError = false;
};

struct RangeBypassReq
{
    LpuReqHeader header;
    Token producerToken;
    TensorRange range;
    RangeBypassKind kind = RangeBypassKind::None;
    const char *consumerClass = nullptr;
    bool stableUntilVisDone = false;
};

struct RangeQueryReq
{
    LpuReqHeader header;
    std::vector<TensorRange> ranges;
    std::vector<RangeAccess> accesses;
};

struct RangeReleaseResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Reject;
    LpuErrorCode error = LpuErrorCode::None;
    uint32_t releasedLocks = 0;
    Tick retryAfter = 0;
    DebugId debugId;
};

using RangeBypassResp = RangeReleaseResp;
using RangeQueryResp = RangeAcquireResp;

struct RangeLock
{
    Token token;
    TensorRange range;
    RangeAccess access = RangeAccess::Read;
    RangeHazardKind hazardClass = RangeHazardKind::None;
    RangeBypassKind bypassKind = RangeBypassKind::None;
    std::string bypassConsumerClass;
    bool bypassStableUntilVisDone = false;
    bool releasePending = false;
    DebugId debugId;
    InstSeqNum seqNum = 0;
};

class RangeScoreboard : public LpuClockedModule
{
  public:
    explicit RangeScoreboard(
        const std::string &name, statistics::Group *stats_parent);

    RangeAcquireResp tryAcquire(const RangeAcquireReq &req);
    RangeCommitAcceptResp commitAccept(const RangeCommitAcceptReq &req);
    RangeAbortAcceptResp abortAccept(const RangeAbortAcceptReq &req);
    RangeReleaseResp releaseOnVisDone(const RangeReleaseReq &req);
    RangeBypassResp markBypassVisible(const RangeBypassReq &req);
    RangeQueryResp queryConflicts(const RangeQueryReq &req) const;
    std::vector<RangeLock> peekLocks(TensorRangeSpace space) const;

    bool hasPendingCommit() const;
    bool hasSerializableLiveState() const;

    void evaluate() override;
    void commitTick() override;
    DrainState drain() override;
    void serialize(CheckpointOut &cp) const override;
    void unserialize(CheckpointIn &cp) override;

  private:
    struct PendingReservation
    {
        RangeReservation reservation;
        std::vector<RangeLock> locks;
    };

    struct CommitStatsDelta
    {
        uint64_t acquireAccepted = 0;
        uint64_t acquireStallRAW = 0;
        uint64_t acquireStallWAR = 0;
        uint64_t acquireStallWAW = 0;
        uint64_t acquireStallAccumulate = 0;
        uint64_t acquireReplayArb = 0;
        uint64_t rejectMalformed = 0;
        uint64_t releaseOnVisDone = 0;
        uint64_t bypassAccepted = 0;
        uint64_t bypassDenied = 0;
    };

    struct CommitBundle
    {
        bool active = false;
        std::vector<RangeLock> acquireLocks;
        std::vector<Token> abortTokens;
        std::vector<Token> releaseTokens;
        std::vector<RangeBypassReq> bypassMarks;
        CommitStatsDelta stats;
    };

    struct RangeStats : public statistics::Group
    {
        explicit RangeStats(statistics::Group *parent);

        statistics::Scalar acquireAccepted;
        statistics::Scalar acquireStallRAW;
        statistics::Scalar acquireStallWAR;
        statistics::Scalar acquireStallWAW;
        statistics::Scalar acquireStallAccumulate;
        statistics::Scalar acquireReplayArb;
        statistics::Scalar rejectMalformed;
        statistics::Scalar releaseOnVisDone;
        statistics::Scalar bypassAccepted;
        statistics::Scalar bypassDenied;
        statistics::Vector activeLocksBySpace;
        statistics::Vector waitCyclesByProducerEngine;
    };

    RangeAcquireResp makeAcquireResp(
        const RangeAcquireReq &req, LpuStatus status,
        LpuErrorCode error = LpuErrorCode::None) const;
    RangeCommitAcceptResp makeCommitResp(
        const RangeCommitAcceptReq &req, LpuStatus status,
        LpuErrorCode error = LpuErrorCode::None) const;
    RangeAbortAcceptResp makeAbortResp(
        const RangeAbortAcceptReq &req, LpuStatus status,
        LpuErrorCode error = LpuErrorCode::None) const;
    RangeReleaseResp makeReleaseResp(
        const LpuReqHeader &header, LpuStatus status,
        LpuErrorCode error = LpuErrorCode::None) const;
    bool validRange(const TensorRange &range) const;
    bool overlaps(const TensorRange &a, const TensorRange &b) const;
    bool writes(RangeAccess access) const;
    bool reads(RangeAccess access) const;
    bool rangeCovers(
        const TensorRange &covering, const TensorRange &candidate) const;
    RangeHazardKind classifyHazard(
        const RangeLock &lock, const TensorRange &range,
        RangeAccess candidate_access, bool accumulate_dest) const;
    bool bypassAllows(
        const RangeLock &lock, const TensorRange &range,
        RangeAccess candidate_access, bool accumulate_dest) const;
    void appendConflicts(
        const TensorRange &range, RangeAccess access, bool accumulate_dest,
        std::vector<RangeConflict> &conflicts) const;
    void appendConflictsAgainstLocks(
        const TensorRange &range, RangeAccess access, bool accumulate_dest,
        const std::vector<RangeLock> &locks,
        std::vector<RangeConflict> &conflicts) const;
    RangeAccess destinationAccess(bool accumulate_dest) const;
    std::vector<RangeLock> makeLocks(
        const RangeAcquireReq &req, uint64_t digest) const;
    uint64_t computeDigest(
        const std::vector<TensorRange> &sources,
        const std::vector<TensorRange> &destinations,
        bool accumulate_dest) const;
    void ensureCommitBundle();
    void applyStatsDelta(const CommitStatsDelta &delta);
    void refreshActiveLockStats();
    uint32_t releaseToken(Token token);
    PendingReservation *findReservation(
        TfeAcceptId accept_id, Token token);
    const PendingReservation *findReservation(
        TfeAcceptId accept_id, Token token) const;

    std::string scoreboardName;
    std::vector<RangeLock> activeLocks;
    std::vector<PendingReservation> pendingReservations;
    CommitBundle pendingCommit;
    RangeStats stats;
};

} // namespace gem5::lpu

#endif // __LPU_STATE_RANGE_SCOREBOARD_HH__
