#ifndef __LPU_SCHED_TENSOR_SCHEDULER_HH__
#define __LPU_SCHED_TENSOR_SCHEDULER_HH__

#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "base/statistics.hh"
#include "lpu/backend/tensor_dtype.hh"
#include "lpu/common/LpuClockedModule.hh"
#include "lpu/common/LpuTypes.hh"
#include "lpu/ldst/vrf_access_if.hh"
#include "lpu/mem/SmemSubsystem.hh"
#include "lpu/state/completion_table.hh"
#include "lpu/state/reg_group_scoreboard.hh"
#include "lpu/state/taddr_table.hh"
#include "lpu/state/token.hh"

namespace gem5::lpu
{

using DescriptorId = uint64_t;
using RangeDigest = uint64_t;
using RegGroupSet = uint64_t;

enum class TensorUopClass : uint8_t
{
    Dma,
    Tcp,
    Ldst,
    Mma,
    DescriptorFetch,
    VisibilityDrain,
    ScalarLocal,
    NumClasses
};

enum class GrantClass : uint8_t
{
    MmaArray,
    ResultSubphase,
    OperandRefill,
    DmaIssue,
    TcpIssue,
    LdstIssue,
    DescriptorFetch,
    VisibilityDrain,
    NumGrantClasses
};

enum class SchedulerBlockReason : uint8_t
{
    None,
    QueueCredit,
    EngineBusy,
    RangeHazard,
    RegGroupHazard,
    SmemBankCredit,
    TmemDecodedGroupCredit,
    ResultSubphase,
    ABufUnavailable,
    BBufUnavailable,
    DBankUnavailable,
    IssueOrder,
    VisibilityFirst,
    DescriptorFence,
    ReplayBackoff,
    FairnessThrottle,
    NumReasons
};

struct DmaQueueEntry
{
    enum class Direction : uint8_t
    {
        GmemToSmem,
        SmemToGmem
    };

    struct GbarTuple
    {
        uint16_t group = 0;
        uint16_t member = 0;
    };

    struct IssueOrderTuple
    {
        uint16_t group = 0;
        uint16_t phase = 0;
    };

    struct DescriptorSnapshot
    {
        std::array<uint8_t, 64> rawDescExtBytes = {};
        Direction dir = Direction::GmemToSmem;
        Addr gaddr = 0;
        uint32_t saddr = 0;
        uint16_t xCount = 0;
        uint16_t yCount = 0;
        uint32_t gStride = 0;
        uint32_t sStride = 0;
        LayoutRow layoutRow;
        SwizzleMode swizzleMode = SwizzleMode::Linear;
        bool gbarEnabled = false;
        GbarTuple gbar;
        bool issueOrderEnabled = false;
        IssueOrderTuple issueOrder;
        LpuErrorCode acceptedFault = LpuErrorCode::None;
    };

    DmaQueueEntry() = default;
    explicit DmaQueueEntry(uint64_t digest)
        : descriptorId(digest), descriptorDigest(digest)
    {
    }

    LpuReqHeader header;
    Token token;
    DescriptorId descriptorId = 0;
    DescriptorSnapshot desc;
    PayloadOwnership ownership = PayloadOwnership::CopiedBytes;
    uint64_t descriptorDigest = 0;
};

enum class TcpDirection : uint8_t
{
    SmemToTmem,
    TmemToSmem
};

enum class TcpDType : uint8_t
{
    U8,
    U16,
    U32,
    U64
};

enum class TcpPackMode : uint8_t
{
    None,
    Pack2x16To32,
    Unpack32To2x16
};

struct TcpDescriptorSnapshot
{
    std::array<uint8_t, 32> rawDesc = {};
    TcpDirection dir = TcpDirection::SmemToTmem;
    uint32_t saddr = 0;
    TAddr taddr;
    uint32_t tOffset = 0;
    uint16_t elemCount = 0;
    TcpDType dtype = TcpDType::U8;
    LayoutKind layoutKind = LayoutKind::Normal;
    SwizzleMode swizzleMode = SwizzleMode::Linear;
    PacketMode packetMode = PacketMode::Linear;
    uint16_t atomSizeBytes = 1;
    PacketPhaseMode packetPhaseMode = PacketPhaseMode::None;
    TcpPackMode packMode = TcpPackMode::None;
    bool transposeEnable = false;
    bool splitEnable = false;
    uint16_t halfSplitOffset = 0;
    uint16_t repeatCount = 1;
    uint32_t sStride = 0;
    LayoutRow smemLayoutRow;
    LayoutRow tmemLayoutRow;
    LpuErrorCode acceptedFault = LpuErrorCode::None;
};

struct TcpQueueEntry
{
    TcpQueueEntry() = default;
    explicit TcpQueueEntry(uint64_t digest)
        : descriptorId(digest), descriptorDigest(digest)
    {
    }

    LpuReqHeader header;
    Token token;
    DescriptorId descriptorId = 0;
    TcpDescriptorSnapshot desc;
    RangeDigest sourceRange = 0;
    RangeDigest destRange = 0;
    PayloadOwnership ownership = PayloadOwnership::CopiedBytes;
    uint64_t descriptorDigest = 0;
};

struct LdstQueueEntry
{
    struct DescriptorSnapshot
    {
        std::array<uint8_t, 32> rawDesc = {};
        LdstDirection dir = LdstDirection::TmemToVrf;
        LdstRedOp redop = LdstRedOp::None;
        LdstPackMode packMode = LdstPackMode::None;
        bool splitEnable = false;
        uint16_t halfSplitOffset = 0;
        TAddr taddr;
        uint32_t tOffset = 0;
        uint16_t elemCount = 0;
        LdstDType dtype = LdstDType::U8;
        LdstLaneOrder laneOrder = LdstLaneOrder::Linear;
        uint16_t elemStride = 1;
        uint32_t debugField = 0;
    };

    LpuReqHeader header;
    Token token;
    DescriptorId descriptorId = 0;
    DescriptorSnapshot desc;
    VrfPayloadSchema vrfSchema;
    RegGroupReservation reservation;
    RangeDigest tmemRange = 0;
};

enum class MmaTemplateClass : uint8_t
{
    ResidentBPeak,
    ResidentBExtended,
    ResidentBCompact,
    AttentionPvResident,
    LongKStreaming
};

enum class TensorSpace : uint8_t
{
    Smem,
    Tmem
};

struct MmaDescriptorSnapshot
{
    std::array<uint8_t, 96> rawDesc = {};
    uint16_t shapeId = 0;
    DotKind dotKind = DotKind::BF16;
    MmaAccMode accMode = MmaAccMode::Overwrite;
    TensorSpace aSource = TensorSpace::Smem;
    TensorSpace bSource = TensorSpace::Smem;
    uint32_t aSaddr = 0;
    TAddr aTaddr;
    uint32_t aOffset = 0;
    uint32_t bSaddr = 0;
    TAddr dTaddr;
    uint32_t dOffset = 0;
    uint32_t strideA = 0;
    uint32_t strideB = 0;
    uint32_t strideD = 0;
    LayoutRow layoutA;
    LayoutRow layoutB;
    LayoutRow layoutD;
    uint32_t rowScalePtr = 0;
    uint32_t aScaleDesc = 0;
    uint32_t bScaleDesc = 0;
    LpuErrorCode acceptedFault = LpuErrorCode::None;
};

struct MmaQueueEntry
{
    MmaQueueEntry() = default;
    explicit MmaQueueEntry(uint64_t digest)
        : descriptorId(digest), descriptorDigest(digest)
    {
    }

    LpuReqHeader header;
    Token token;
    DescriptorId descriptorId = 0;
    MmaDescriptorSnapshot desc;
    RangeDigest sourceRanges = 0;
    RangeDigest destRange = 0;
    PayloadOwnership ownership = PayloadOwnership::CopiedBytes;
    uint64_t descriptorDigest = 0;
};

struct DescriptorFetchWork
{
    Addr descriptorAddr = 0;
    uint32_t bytes = 0;
};

struct VisibilityWork
{
    Token token;
    RangeDigest rangeDigest = 0;
    bool doneErr = false;
};

struct MmaArrayReq
{
    Token token;
    uint64_t microtileId = 0;
    MmaQueueEntry entry;
};

struct ResultPathReq
{
    Token token;
    uint8_t decodedGroup = 0;
};

struct OperandRefillReq
{
    Token token;
    uint8_t operand = 0;
};

using TensorUopPayload = std::variant<
    DmaQueueEntry, TcpQueueEntry, LdstQueueEntry, MmaQueueEntry,
    DescriptorFetchWork>;

using SchedulerGrantPayload = std::variant<
    MmaArrayReq, ResultPathReq, OperandRefillReq, DmaQueueEntry,
    TcpQueueEntry, LdstQueueEntry, DescriptorFetchWork, VisibilityWork>;

struct NormalizedTensorUop
{
    LpuReqHeader header;
    Token token;
    DescriptorId descriptorId = 0;
    TensorUopClass uopClass = TensorUopClass::ScalarLocal;
    GrantClass preferredGrant = GrantClass::DmaIssue;
    TensorUopPayload payload;
    RangeDigest sourceRanges = 0;
    RangeDigest destRanges = 0;
    RegGroupSet regGroups = 0;
    bool ready = true;
    SchedulerBlockReason notReadyReason = SchedulerBlockReason::None;
    DebugId debugId;
};

struct QueueReservation
{
    TfeAcceptId acceptId = 0;
    Token provisionalToken;
    TensorUopClass queueClass = TensorUopClass::ScalarLocal;
    uint16_t queueSlot = 0;
    bool creditHeld = false;
    TfeReservationState state = TfeReservationState::None;
    DebugId debugId;
};

struct ReplayRecord
{
    uint64_t attemptId = 0;
    Token token;
    GrantClass grantClass = GrantClass::DmaIssue;
    SchedulerBlockReason reason = SchedulerBlockReason::None;
    Tick firstReplayTick = 0;
    uint32_t replayCount = 0;
    DebugId debugId;
};

struct SchedulerGrant
{
    LpuRespHeader header;
    bool valid = false;
    GrantClass grantClass = GrantClass::DmaIssue;
    uint64_t attemptId = 0;
    Token token;
    PayloadOwnership ownership = PayloadOwnership::CopiedBytes;
    SchedulerGrantPayload payload;
    DebugId debugId;
};

struct SchedulerQueueReserveReq
{
    LpuReqHeader header;
    TfeAcceptId acceptId = 0;
    Token provisionalToken;
    TensorUopClass queueClass = TensorUopClass::ScalarLocal;
    DebugId debugId;
};

struct SchedulerQueueReserveResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Stall;
    QueueReservation reservation;
    LpuErrorCode error = LpuErrorCode::None;
    DebugId debugId;
};

struct SchedulerCommitAcceptReq
{
    LpuReqHeader header;
    QueueReservation reservation;
    NormalizedTensorUop uop;
    DebugId debugId;
};

struct SchedulerCommitAcceptResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Reject;
    LpuErrorCode error = LpuErrorCode::None;
    DebugId debugId;
};

struct SchedulerReleaseAfterPublishReq
{
    LpuReqHeader header;
    QueueReservation reservation;
    Token publishedToken;
    DebugId debugId;
};

struct SchedulerReleaseAfterPublishResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Accept;
    LpuErrorCode error = LpuErrorCode::None;
    DebugId debugId;
};

struct SchedulerAbortAcceptReq
{
    LpuReqHeader header;
    QueueReservation reservation;
    TfeReservationAbortReason reason = TfeReservationAbortReason::None;
    DebugId debugId;
};

struct SchedulerAbortAcceptResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Accept;
    LpuErrorCode error = LpuErrorCode::None;
    DebugId debugId;
};

struct ReplayEvent
{
    LpuReqHeader header;
    uint64_t attemptId = 0;
    Token token;
    GrantClass grantClass = GrantClass::DmaIssue;
    LpuErrorCode error = LpuErrorCode::None;
    uint16_t replayReason = 0;
    Tick retryAfter = 0;
    SchedulerBlockReason reason = SchedulerBlockReason::None;
    DebugId debugId;
};

struct EngineDoneEvent
{
    LpuReqHeader header;
    uint64_t attemptId = 0;
    Token token;
    bool execDone = false;
    bool visDone = false;
    bool doneErr = false;
    LpuErrorCode error = LpuErrorCode::None;
    RangeDigest rangeDigest = 0;
    DebugId debugId;
};

struct SchedulerGrantResult
{
    LpuReqHeader header;
    uint64_t attemptId = 0;
    Token token;
    GrantClass grantClass = GrantClass::DmaIssue;
    LpuStatus status = LpuStatus::Accept;
    SchedulerBlockReason reason = SchedulerBlockReason::None;
    LpuErrorCode error = LpuErrorCode::None;
    DebugId debugId;
};

class TensorScheduler : public LpuClockedModule
{
  public:
    TensorScheduler(
        const std::string &name, uint64_t dma_queue_entries,
        uint64_t tcp_queue_entries, uint64_t ldst_queue_entries,
        uint64_t mma_queue_entries, statistics::Group *stats_parent);

    SchedulerQueueReserveResp reserveQueue(
        const SchedulerQueueReserveReq &req);
    SchedulerCommitAcceptResp commitAccept(
        const SchedulerCommitAcceptReq &req);
    SchedulerReleaseAfterPublishResp releaseAfterTokenPublish(
        const SchedulerReleaseAfterPublishReq &req);
    SchedulerAbortAcceptResp abortAccept(const SchedulerAbortAcceptReq &req);
    LpuStatus enqueue(const NormalizedTensorUop &uop);
    void reportReplay(const ReplayEvent &event);
    void reportEngineDone(const EngineDoneEvent &event);
    void reportGrantResult(const SchedulerGrantResult &result);
    SchedulerGrant grantsForThisCycle() const;
    std::size_t queueDepth(TensorUopClass queue_class) const;
    std::size_t replayDepth(GrantClass grant_class) const;
    uint64_t stateDigest() const;
    bool hasPendingCommit() const;
    bool hasSerializableLiveState() const;

    void evaluate() override;
    void commitTick() override;
    DrainState drain() override;
    void serialize(CheckpointOut &cp) const override;
    void unserialize(CheckpointIn &cp) override;

  private:
    static constexpr unsigned numClasses =
        static_cast<unsigned>(TensorUopClass::NumClasses);
    static constexpr unsigned numGrantClasses =
        static_cast<unsigned>(GrantClass::NumGrantClasses);
    static constexpr unsigned numBlockReasons =
        static_cast<unsigned>(SchedulerBlockReason::NumReasons);

    struct QueueRecord
    {
        QueueReservation reservation;
        NormalizedTensorUop uop;
        bool visible = false;
        uint64_t attemptId = 0;
        uint32_t fairnessAge = 0;
    };

    struct CommitStatsDelta
    {
        uint64_t visibilityDrainGrants = 0;
        uint64_t mmaArrayGrants = 0;
        uint64_t resultSubphaseGrants = 0;
        uint64_t abRefillGrants = 0;
        uint64_t dmaTcpLdstGrants = 0;
        uint64_t descriptorFetchGrants = 0;
        uint64_t deadlockWatchdogResets = 0;
    };

    struct CommitBundle
    {
        bool active = false;
        std::vector<ReplayEvent> replayEvents;
        std::vector<EngineDoneEvent> doneEvents;
        std::vector<SchedulerGrantResult> grantResults;
        CommitStatsDelta stats;
    };

    struct SchedulerStats : public statistics::Group
    {
        explicit SchedulerStats(statistics::Group *parent);

        statistics::Vector queueDepthByClass;
        statistics::Vector grantsByClass;
        statistics::Vector firstCycleStallByReason;
        statistics::Vector blockedCyclesByReason;
        statistics::Vector replayByReason;
        statistics::Scalar visibilityDrainGrants;
        statistics::Scalar mmaArrayGrants;
        statistics::Scalar resultSubphaseGrants;
        statistics::Scalar abRefillGrants;
        statistics::Scalar dmaTcpLdstGrants;
        statistics::Scalar descriptorFetchGrants;
        statistics::Scalar fairnessAgeMax;
        statistics::Scalar deadlockWatchdogResets;
    };

    SchedulerQueueReserveResp makeReserveResp(
        const SchedulerQueueReserveReq &req, LpuStatus status,
        LpuErrorCode error = LpuErrorCode::None) const;
    SchedulerCommitAcceptResp makeCommitResp(
        const SchedulerCommitAcceptReq &req, LpuStatus status,
        LpuErrorCode error = LpuErrorCode::None) const;
    SchedulerReleaseAfterPublishResp makePublishResp(
        const SchedulerReleaseAfterPublishReq &req, LpuStatus status,
        LpuErrorCode error = LpuErrorCode::None) const;
    SchedulerAbortAcceptResp makeAbortResp(
        const SchedulerAbortAcceptReq &req, LpuStatus status,
        LpuErrorCode error = LpuErrorCode::None) const;
    bool validQueueClass(TensorUopClass queue_class) const;
    bool validGrantClass(GrantClass grant_class) const;
    unsigned queueIndex(TensorUopClass queue_class) const;
    unsigned grantIndex(GrantClass grant_class) const;
    GrantClass grantClassFor(const NormalizedTensorUop &uop) const;
    TensorUopClass queueClassFor(GrantClass grant_class) const;
    SchedulerGrant makeGrant(
        const QueueRecord &record, GrantClass grant_class,
        uint64_t attempt_id) const;
    SchedulerGrant makeVisibilityGrant(const VisibilityWork &work) const;
    SchedulerGrantPayload grantPayloadFor(
        const NormalizedTensorUop &uop, GrantClass grant_class) const;
    QueueRecord *findRecord(Token token, uint64_t attempt_id);
    const QueueRecord *findRecord(Token token, uint64_t attempt_id) const;
    QueueRecord *findRecord(const QueueReservation &reservation);
    const QueueRecord *findRecord(const QueueReservation &reservation) const;
    QueueReservation *findReservation(const QueueReservation &reservation);
    std::size_t reservedCredits(TensorUopClass queue_class) const;
    std::size_t committedCredits(TensorUopClass queue_class) const;
    bool hasQueueCredit(TensorUopClass queue_class) const;
    void eraseRecord(Token token, uint64_t attempt_id);
    void eraseReplay(GrantClass grant_class, uint64_t attempt_id);
    void ensureCommitBundle();
    void applyStatsDelta(const CommitStatsDelta &delta);
    void refreshQueueDepthStats();
    void noteGrantStats(GrantClass grant_class);
    void noteBlockReason(SchedulerBlockReason reason);
    void noteReplayReason(SchedulerBlockReason reason);
    void updateAgingAndWatchdog(bool progress);
    uint64_t digestUpdate(uint64_t digest, uint64_t value) const;

    std::string schedulerName;
    std::array<std::deque<QueueRecord>, numClasses> queues;
    std::array<std::deque<ReplayRecord>, numGrantClasses> replayQueues;
    std::deque<VisibilityWork> visibilityQueue;
    std::vector<QueueReservation> pendingReservations;
    std::array<uint64_t, numClasses> queueCapacity = {};
    uint64_t nextQueueSlot = 1;
    uint64_t nextAttemptId = 1;
    uint64_t deadlockWatchdog = 0;
    CommitBundle pendingCommit;
    SchedulerStats stats;
};

} // namespace gem5::lpu

#endif // __LPU_SCHED_TENSOR_SCHEDULER_HH__
