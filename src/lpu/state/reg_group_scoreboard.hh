#ifndef __LPU_STATE_REG_GROUP_SCOREBOARD_HH__
#define __LPU_STATE_REG_GROUP_SCOREBOARD_HH__

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "base/statistics.hh"
#include "lpu/common/LpuClockedModule.hh"
#include "lpu/common/LpuTypes.hh"
#include "lpu/common/lpu_stats.hh"
#include "lpu/state/completion_table.hh"
#include "lpu/state/token.hh"

namespace gem5::lpu
{

enum class RegGroupState : uint8_t
{
    Idle,
    PendingTensorDst,
    PendingTensorSrc,
    TensorSrcCaptured,
    NumStates
};

enum class RegGroupTensorOp : uint8_t
{
    Tld,
    Tst
};

enum class RvvAccessKind : uint8_t
{
    Read,
    Write,
    ReadWrite
};

struct RegGroupMask
{
    uint32_t bits = 0;
};

struct TensorLdstRegSpec
{
    uint8_t vbase = 0;
    uint32_t elemCount = 0;
    uint8_t elemBytes = 0;
    uint8_t laneOrder = 0;
    uint32_t vlenBytes = 0;
    bool packOrUnpackExpandsCoverage = false;
};

struct RvvRegOperand
{
    uint8_t vreg = 0;
    RvvAccessKind access = RvvAccessKind::Read;
    bool isMaskOperand = false;
};

struct RvvRegAccessSpec
{
    std::vector<RvvRegOperand> operands;
    int8_t vlmul = 0;
    bool vm = true;
    bool writesMask = false;
    uint32_t vlenBytes = 0;
};

struct RegGroupReservation
{
    TfeAcceptId acceptId = 0;
    Token provisionalToken;
    RegGroupTensorOp op = RegGroupTensorOp::Tld;
    RegGroupMask coverage;
    TfeReservationState state = TfeReservationState::None;
    DebugId debugId;
};

struct RegGroupAcquireReq
{
    LpuReqHeader header;
    TfeAcceptId acceptId = 0;
    Token provisionalToken;
    RegGroupTensorOp op = RegGroupTensorOp::Tld;
    TensorLdstRegSpec regSpec;
    RegGroupMask coverage;
    bool atomicWithTfeAccept = true;
    LpuPayload descriptorDigest;
};

struct RegGroupCommitAcceptReq
{
    LpuReqHeader header;
    TfeAcceptId acceptId = 0;
    Token provisionalToken;
    RegGroupReservation reservation;
};

struct RegGroupCommitAcceptResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Accept;
    LpuErrorCode error = LpuErrorCode::None;
    DebugId debugId;
};

struct RegGroupAbortAcceptReq
{
    LpuReqHeader header;
    TfeAcceptId acceptId = 0;
    Token provisionalToken;
    RegGroupReservation reservation;
    TfeReservationAbortReason reason = TfeReservationAbortReason::None;
};

struct RegGroupAbortAcceptResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Accept;
    LpuErrorCode error = LpuErrorCode::None;
    DebugId debugId;
};

struct RvvIssueCheckReq
{
    LpuReqHeader header;
    RvvRegAccessSpec regSpec;
    InstSeqNum rvvSeqNum = 0;
};

struct RegGroupConflict
{
    Token blockingToken;
    RegGroupMask overlap;
    RegGroupState blockingState = RegGroupState::Idle;
    const char *stallReason = nullptr;
};

struct RegGroupAcquireResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Reject;
    RegGroupReservation reservation;
    LpuErrorCode error = LpuErrorCode::None;
    RegGroupMask coverage;
    std::vector<RegGroupConflict> conflicts;
    Tick retryAfter = 0;
    DebugId debugId;
};

using RegGroupIssueResp = RegGroupAcquireResp;

struct RegGroupReleaseReq
{
    LpuReqHeader header;
    Token token;
    RegGroupTensorOp op = RegGroupTensorOp::Tld;
    RegGroupMask coverage;
    bool errorState = false;
    DebugId debugId;
};

struct RegGroupReleaseResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Reject;
    LpuErrorCode error = LpuErrorCode::None;
    RegGroupMask released;
    Tick retryAfter = 0;
    DebugId debugId;
};

struct RegGroupLock
{
    Token token;
    RegGroupTensorOp op = RegGroupTensorOp::Tld;
    RegGroupState state = RegGroupState::Idle;
    RegGroupMask coverage;
    bool sourceCaptured = false;
    bool vrfWriteVisible = false;
    DebugId debugId;
    InstSeqNum seqNum = 0;
};

class RegGroupScoreboard : public LpuClockedModule
{
  public:
    explicit RegGroupScoreboard(
        const std::string &name, statistics::Group *stats_parent);

    void setSharedStats(LpuStatsRoot *stats_root);
    RegGroupAcquireResp tryAcquireTensor(const RegGroupAcquireReq &req);
    RegGroupCommitAcceptResp commitAccept(
        const RegGroupCommitAcceptReq &req);
    RegGroupAbortAcceptResp abortAccept(
        const RegGroupAbortAcceptReq &req);
    RegGroupIssueResp checkRvvIssue(const RvvIssueCheckReq &req) const;
    RegGroupReleaseResp notifySourceCaptured(
        const RegGroupReleaseReq &req);
    RegGroupReleaseResp notifyVrfWriteVisible(
        const RegGroupReleaseReq &req);
    RegGroupReleaseResp releaseOnLdstVisDone(
        const RegGroupReleaseReq &req);
    RegGroupMask computeTensorCoverage(const TensorLdstRegSpec &spec) const;
    RegGroupMask computeRvvCoverage(const RvvRegAccessSpec &spec) const;
    std::vector<RegGroupLock> activeLockSnapshot() const;

    bool hasPendingCommit() const;
    bool hasSerializableLiveState() const;

    void evaluate() override;
    void commitTick() override;
    DrainState drain() override;
    void serialize(CheckpointOut &cp) const override;
    void unserialize(CheckpointIn &cp) override;

  private:
    struct RegGroupEntry
    {
        RegGroupState state = RegGroupState::Idle;
        Token token;
        RegGroupMask coverage;
        RegGroupTensorOp op = RegGroupTensorOp::Tld;
        bool sourceCaptured = false;
        bool vrfWriteVisible = false;
        DebugId debugId;
        InstSeqNum seqNum = 0;
    };

    struct PendingReservation
    {
        RegGroupReservation reservation;
        RegGroupLock lock;
    };

    struct CommitStatsDelta
    {
        uint64_t sourceCaptureMarked = 0;
        uint64_t ldstVisDoneRelease = 0;
    };

    struct CommitBundle
    {
        bool active = false;
        std::vector<RegGroupLock> acquireLocks;
        std::vector<RegGroupReleaseReq> sourceCaptured;
        std::vector<RegGroupReleaseReq> vrfWriteVisible;
        std::vector<RegGroupReleaseReq> releases;
        CommitStatsDelta stats;
    };

    struct RegGroupStats : public statistics::Group
    {
        explicit RegGroupStats(statistics::Group *parent);

        statistics::Scalar tensorAcquireAccepted;
        statistics::Scalar tensorAcquireStallDst;
        statistics::Scalar tensorAcquireStallSrc;
        statistics::Scalar rvvIssueStallDst;
        statistics::Scalar rvvIssueStallSrc;
        statistics::Scalar rvvIssueStallMask;
        statistics::Scalar rvvIssueStallLmul;
        statistics::Scalar sourceCaptureMarked;
        statistics::Scalar ldstVisDoneRelease;
        statistics::Scalar rejectMalformedCoverage;
        statistics::Vector activeLocks;
    };

    RegGroupAcquireResp makeAcquireResp(
        const RegGroupAcquireReq &req, LpuStatus status,
        LpuErrorCode error = LpuErrorCode::None) const;
    RegGroupCommitAcceptResp makeCommitResp(
        const RegGroupCommitAcceptReq &req, LpuStatus status,
        LpuErrorCode error = LpuErrorCode::None) const;
    RegGroupAbortAcceptResp makeAbortResp(
        const RegGroupAbortAcceptReq &req, LpuStatus status,
        LpuErrorCode error = LpuErrorCode::None) const;
    RegGroupReleaseResp makeReleaseResp(
        const RegGroupReleaseReq &req, LpuStatus status,
        LpuErrorCode error = LpuErrorCode::None) const;
    RegGroupMask normalizeCoverage(
        RegGroupMask supplied, const TensorLdstRegSpec &spec) const;
    bool validCoverage(RegGroupMask coverage) const;
    bool coverageAligned(uint8_t vbase, unsigned regs) const;
    unsigned lmulRegs(int8_t vlmul) const;
    RegGroupMask operandCoverage(uint8_t vreg, unsigned regs) const;
    void collectConflicts(
        RegGroupMask coverage, std::vector<RegGroupConflict> &conflicts,
        bool include_pending_reservations) const;
    const PendingReservation *findReservation(
        TfeAcceptId accept_id, Token token) const;
    PendingReservation *findReservation(TfeAcceptId accept_id, Token token);
    RegGroupLock *findLock(Token token, RegGroupMask coverage);
    const RegGroupLock *findLock(Token token, RegGroupMask coverage) const;
    void ensureCommitBundle();
    void applyAcquire(const RegGroupLock &lock);
    RegGroupMask releaseLock(Token token, RegGroupMask coverage);
    void applyStatsDelta(const CommitStatsDelta &delta);
    void refreshActiveLockStats();

    std::string scoreboardName;
    std::array<RegGroupEntry, 32> entries;
    std::vector<RegGroupLock> activeLocks;
    std::vector<PendingReservation> pendingReservations;
    CommitBundle pendingCommit;
    RegGroupStats stats;
    LpuStatsRoot *sharedStats = nullptr;
};

} // namespace gem5::lpu

#endif // __LPU_STATE_REG_GROUP_SCOREBOARD_HH__
