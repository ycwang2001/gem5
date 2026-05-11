#ifndef __LPU_STATE_COMPLETION_TABLE_HH__
#define __LPU_STATE_COMPLETION_TABLE_HH__

#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include "base/statistics.hh"
#include "lpu/common/LpuClockedModule.hh"
#include "lpu/common/LpuTypes.hh"
#include "lpu/common/lpu_stats.hh"
#include "lpu/state/token.hh"

namespace gem5::lpu
{

using TfeAcceptId = uint64_t;

enum class TfeReservationState : uint8_t
{
    None,
    Reserved,
    Committed,
    Aborted
};

enum class TfeReservationAbortReason : uint8_t
{
    None,
    Stall,
    Replay,
    Reject,
    Squash,
    Drain
};

enum class ReleaseGateClass : uint8_t
{
    Visibility,
    Reuse
};

struct ResourceReleaseRecord
{
    std::string ownerModule;
    uint64_t releaseMask = 0;
    ReleaseGateClass gateClass = ReleaseGateClass::Reuse;
};

struct CompletionReservation
{
    TfeAcceptId acceptId = 0;
    Token provisionalToken;
    uint16_t slot = 0;
    uint16_t epoch = 0;
    CompletionEngine engine = CompletionEngine::Other;
    uint64_t resourceMask = 0;
    uint64_t visibilityReleaseMask = 0;
    uint64_t reuseReleaseMask = 0;
    std::vector<ResourceReleaseRecord> releaseRecords;
    uint64_t rangeDigest = 0;
    TfeReservationState state = TfeReservationState::None;
    DebugId debugId;
};

struct CompletionReserveReq
{
    LpuReqHeader header;
    TfeAcceptId acceptId = 0;
    RobKey robKey;
    CompletionEngine engine = CompletionEngine::Other;
    uint8_t tokenFlags = 0;
    uint64_t resourceMask = 0;
    uint64_t visibilityReleaseMask = 0;
    uint64_t reuseReleaseMask = 0;
    uint64_t rangeDigest = 0;
    LpuPayload descriptorSnapshotRef;
};

struct CompletionReserveResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Reject;
    CompletionReservation reservation;
    LpuErrorCode error = LpuErrorCode::None;
    Tick retryAfter = 0;
    DebugId debugId;
};

struct CompletionCommitAcceptReq
{
    LpuReqHeader header;
    TfeAcceptId acceptId = 0;
    RobKey robKey;
    Token provisionalToken;
    CompletionReservation reservation;
    bool downstreamReservationsCommitted = false;
    DebugId debugId;
};

struct CompletionCommitAcceptResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Reject;
    Token publishedToken;
    LpuErrorCode error = LpuErrorCode::None;
    DebugId debugId;
};

struct CompletionAbortAcceptReq
{
    LpuReqHeader header;
    TfeAcceptId acceptId = 0;
    RobKey robKey;
    Token provisionalToken;
    CompletionReservation reservation;
    TfeReservationAbortReason reason = TfeReservationAbortReason::None;
    DebugId debugId;
};

struct CompletionAbortAcceptResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Accept;
    uint16_t returnedSlot = 0;
    LpuErrorCode error = LpuErrorCode::None;
    DebugId debugId;
};

enum class CompletionUpdateKind : uint8_t
{
    ExecDone,
    VisDoneOk,
    RuntimeErrorPendingVis,
    VisDoneErr,
    ReleaseAck
};

struct CompletionUpdateReq
{
    LpuReqHeader header;
    Token token;
    CompletionUpdateKind kind = CompletionUpdateKind::ExecDone;
    LpuErrorCode errcode = LpuErrorCode::None;
    uint64_t releaseMask = 0;
    uint64_t visibilityReleaseMask = 0;
    uint64_t reuseReleaseMask = 0;
    LpuPayload resultPayloadDigest;
};

struct CompletionUpdateResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Reject;
    LpuErrorCode error = LpuErrorCode::None;
    Tick retryAfter = 0;
    DebugId debugId;
};

struct CompletionQueryReq
{
    LpuReqHeader header;
    Token token;
    bool observeTerminal = true;
};

struct CompletionQueryResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Reject;
    uint8_t isaStateBits = 0;
    LpuErrorCode errcode = LpuErrorCode::None;
    bool terminalVisible = false;
    bool observedThisCycle = false;
    Tick retryAfter = 0;
    DebugId debugId;
};

using CompletionObserveReq = CompletionQueryReq;

struct CompletionRecycleResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Reject;
    uint16_t recycledSlot = 0;
    LpuErrorCode error = LpuErrorCode::None;
    DebugId debugId;
};

struct CompletionWaitReq
{
    LpuReqHeader header;
    Token token;
};

using CompletionWaitResp = CompletionQueryResp;

struct CompletionTokenSnapshot
{
    bool valid = false;
    uint16_t slot = 0;
    uint16_t epoch = 0;
    uint8_t state = 0;
    CompletionEngine engine = CompletionEngine::Invalid;
    LpuErrorCode errcode = LpuErrorCode::None;
    DebugId debugId;
};

class CompletionTable : public LpuClockedModule
{
  public:
    CompletionTable(
        const std::string &name, uint64_t entries,
        statistics::Group *stats_parent);

    CompletionReserveResp reserveAccept(const CompletionReserveReq &req);
    CompletionCommitAcceptResp commitAccept(
        const CompletionCommitAcceptReq &req);
    CompletionAbortAcceptResp abortAccept(
        const CompletionAbortAcceptReq &req);
    CompletionUpdateResp tryUpdate(const CompletionUpdateReq &req);
    CompletionQueryResp query(const CompletionQueryReq &req);
    CompletionWaitResp wait(const CompletionWaitReq &req);
    CompletionRecycleResp tryRecycleObserved(const Token &token);
    CompletionTokenSnapshot peekToken(const Token &token) const;
    void setSharedStats(LpuStatsRoot *stats_root);
    bool hasPendingCommit() const;
    bool hasSerializableLiveState() const;
    bool hasTerrMirrorEventForThread(ThreadID tid) const;
    bool hasTerrStickyForThread(ThreadID tid) const;

    void evaluate() override;
    void commitTick() override;
    DrainState drain() override;
    void serialize(CheckpointOut &cp) const override;
    void unserialize(CheckpointIn &cp) override;

  private:
    enum class SlotState : uint8_t
    {
        Free,
        ReservedNonVisible,
        AllocatedBusy,
        ExecDone,
        VisDoneDoneOk,
        VisDoneDoneErr,
        Observed,
        Reusable
    };

    struct CompletionSlot
    {
        SlotState state = SlotState::Free;
        uint16_t epoch = 0;
        CompletionEngine engine = CompletionEngine::Invalid;
        uint8_t flags = 0;
        TfeAcceptId acceptId = 0;
        RobKey robKey;
        ContextID contextId = InvalidContextID;
        bool valid = false;
        bool observed = false;
        LpuErrorCode errcode = LpuErrorCode::None;
        uint64_t resourceMask = 0;
        uint64_t visibilityReleaseMask = 0;
        uint64_t reuseReleaseMask = 0;
        std::vector<ResourceReleaseRecord> releaseRecords;
        uint64_t rangeDigest = 0;
        Tick allocateTick = 0;
        Tick execDoneTick = 0;
        Tick visDoneTick = 0;
        Tick observedTick = 0;
        DebugId debugId;
    };

    struct TerrMirrorEvent
    {
        ThreadID tid = InvalidThreadID;
        Token token;
        LpuErrorCode errcode = LpuErrorCode::None;
        DebugId debugId;
        Tick cycle = 0;
    };

    struct CommitStatsDelta
    {
        struct TokenLifecycleStat
        {
            Token token;
            LpuTokenTransition transition = LpuTokenTransition::Allocated;
            Tick latency = 0;
            DebugId debugId;
            Tick cycle = 0;
            LpuErrorCode error = LpuErrorCode::None;
        };

        struct AsyncFaultStat
        {
            LpuAsyncFaultModule module = LpuAsyncFaultModule::Completion;
            Token token;
            DebugId debugId;
            Tick cycle = 0;
            LpuErrorCode error = LpuErrorCode::AsyncRuntimeFault;
        };

        uint64_t reserveAccepted = 0;
        uint64_t tokensCommitted = 0;
        uint64_t aborts = 0;
        uint64_t queryBusy = 0;
        uint64_t queryDoneOk = 0;
        uint64_t queryDoneErr = 0;
        uint64_t waitBusy = 0;
        uint64_t staleTokenRejects = 0;
        uint64_t terrMirrorEvents = 0;
        uint64_t terrMirrorSuppressed = 0;
        std::vector<TokenLifecycleStat> tokenLifecycle;
        std::vector<AsyncFaultStat> asyncFaults;
    };

    struct ReserveIntent
    {
        CompletionReserveReq req;
        CompletionReservation reservation;
    };

    struct CommitAcceptIntent
    {
        CompletionCommitAcceptReq req;
    };

    struct AbortAcceptIntent
    {
        CompletionAbortAcceptReq req;
    };

    struct UpdateIntent
    {
        CompletionUpdateReq req;
    };

    struct ObserveIntent
    {
        Token token;
    };

    struct RecycleIntent
    {
        Token token;
    };

    struct WorkingState
    {
        std::vector<CompletionSlot> slots;
        std::deque<uint16_t> freeFifo;
        std::deque<TerrMirrorEvent> terrMirrorQueue;
        bool terrStickyPending = false;
        std::vector<ThreadID> terrStickyTids;
        bool epochWrapBlocked = false;
    };

    struct CommitBundle
    {
        bool active = false;
        bool evaluated = false;
        std::vector<ReserveIntent> reserveIntents;
        std::vector<AbortAcceptIntent> abortIntents;
        std::vector<CommitAcceptIntent> commitIntents;
        std::vector<UpdateIntent> updateIntents;
        std::vector<ObserveIntent> observeIntents;
        std::vector<RecycleIntent> recycleIntents;
        CommitStatsDelta stats;
    };

    struct CompletionStats : public statistics::Group
    {
        explicit CompletionStats(statistics::Group *parent);

        statistics::Scalar reserveAccepted;
        statistics::Scalar tokensCommitted;
        statistics::Scalar aborts;
        statistics::Scalar queryBusy;
        statistics::Scalar queryDoneOk;
        statistics::Scalar queryDoneErr;
        statistics::Scalar waitBusy;
        statistics::Scalar staleTokenRejects;
        statistics::Scalar terrMirrorEvents;
        statistics::Scalar terrMirrorSuppressed;
    };

    CompletionReserveResp rejectReserve(
        const CompletionReserveReq &req, LpuErrorCode error) const;
    CompletionCommitAcceptResp rejectCommit(
        const CompletionCommitAcceptReq &req, LpuErrorCode error) const;
    CompletionAbortAcceptResp rejectAbort(
        const CompletionAbortAcceptReq &req, LpuErrorCode error) const;
    CompletionUpdateResp rejectUpdate(
        const CompletionUpdateReq &req, LpuErrorCode error) const;
    CompletionQueryResp rejectToken(
        const LpuReqHeader &header, Token token) const;
    CompletionSlot *findLiveSlot(Token token);
    const CompletionSlot *findLiveSlot(Token token) const;
    CompletionSlot *findSlot(
        std::vector<CompletionSlot> &slot_state, Token token);
    const CompletionSlot *findSlot(
        const std::vector<CompletionSlot> &slot_state, Token token) const;
    bool tokenMatchesHeader(
        const CompletionSlot &slot, const LpuReqHeader &header) const;
    CompletionReservation makeReservation(
        uint16_t slot) const;
    CompletionReservation makeReservation(
        const std::vector<CompletionSlot> &slot_state,
        uint16_t slot) const;
    bool reserveRequestMatchesSlot(
        const CompletionSlot &slot, const CompletionReserveReq &req) const;
    bool reservationMatches(
        const CompletionSlot &slot,
        const CompletionReservation &reservation) const;
    bool bumpSlotEpoch(CompletionSlot &slot);
    void returnSlotToFree(uint16_t slot);
    void returnSlotToFree(
        std::vector<CompletionSlot> &slot_state,
        std::deque<uint16_t> &free_fifo,
        bool &epoch_wrap_blocked,
        uint16_t slot);
    void markObserved(
        Token token, const CompletionSlot &slot, CompletionQueryResp &resp);
    void ensureCommitBundle();
    WorkingState buildWorkingState() const;
    void applyReserveIntent(
        WorkingState &state, const ReserveIntent &intent) const;
    void applyAbortIntent(
        WorkingState &state, const AbortAcceptIntent &intent);
    void applyCommitIntent(
        WorkingState &state, const CommitAcceptIntent &intent,
        bool count_stats);
    void applyUpdateIntents(WorkingState &state, bool count_stats);
    void applyUpdateIntent(
        WorkingState &state, const UpdateIntent &intent, bool count_stats);
    void applyObserveIntent(
        WorkingState &state, const ObserveIntent &intent, bool count_stats);
    void applyRecycleIntent(
        WorkingState &state, const RecycleIntent &intent, bool count_stats);
    bool terrStickyForTid(
        const WorkingState &state, ThreadID tid) const;
    void setTerrStickyForTid(
        WorkingState &state, ThreadID tid) const;
    bool hasPendingCommitAccept(
        const CompletionReservation &reservation) const;
    bool hasPendingAbortAccept(
        const CompletionReservation &reservation) const;
    bool hasPendingObserve(Token token) const;
    bool hasPendingRecycle(Token token) const;
    void applyStatsDelta(const CommitStatsDelta &delta);
    LpuAsyncFaultModule asyncModuleForEngine(CompletionEngine engine) const;
    void rebuildFreeFifo();
    bool canApplyUpdate(
        const CompletionSlot &slot, const CompletionUpdateReq &req) const;
    uint64_t initialVisibilityReleaseMask(
        const CompletionReserveReq &req) const;
    uint64_t initialReuseReleaseMask(const CompletionReserveReq &req) const;
    uint64_t initialResourceMask(const CompletionReserveReq &req) const;
    std::vector<ResourceReleaseRecord> initialReleaseRecords(
        const CompletionReserveReq &req) const;
    std::string releaseOwnerModule(const LpuReqHeader &header) const;
    uint64_t visibilityReleaseMaskForReq(
        const CompletionUpdateReq &req) const;
    uint64_t reuseReleaseMaskForReq(const CompletionUpdateReq &req) const;
    uint64_t releaseMaskForGate(
        const std::vector<ResourceReleaseRecord> &records,
        ReleaseGateClass gate_class) const;
    uint64_t aggregateReleaseMask(
        const std::vector<ResourceReleaseRecord> &records) const;
    void refreshReleaseMaskCaches(CompletionSlot &slot) const;
    void refreshReleaseMaskCaches(CompletionReservation &reservation) const;
    bool releaseRecordsMatch(
        const std::vector<ResourceReleaseRecord> &lhs,
        const std::vector<ResourceReleaseRecord> &rhs) const;
    bool releaseRecordsCover(
        const std::vector<ResourceReleaseRecord> &records,
        const std::string &owner_module, ReleaseGateClass gate_class,
        uint64_t mask) const;
    void clearReleaseRecords(
        std::vector<ResourceReleaseRecord> &records,
        const std::string &owner_module, ReleaseGateClass gate_class,
        uint64_t mask) const;
    bool validReleaseGateClass(ReleaseGateClass gate_class) const;
    bool hasVisibilityReleaseBlockers(const CompletionSlot &slot) const;
    bool hasReuseReleaseBlockers(const CompletionSlot &slot) const;

    std::string tableName;
    std::vector<CompletionSlot> slots;
    std::deque<uint16_t> freeFifo;
    std::deque<TerrMirrorEvent> terrMirrorQueue;
    bool terrStickyPending = false;
    std::vector<ThreadID> terrStickyTids;
    bool epochWrapBlocked = false;
    CommitBundle pendingCommit;
    CompletionStats stats;
    LpuStatsRoot *sharedStats = nullptr;
};

} // namespace gem5::lpu

#endif // __LPU_STATE_COMPLETION_TABLE_HH__
