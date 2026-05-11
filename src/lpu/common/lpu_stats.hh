#ifndef __LPU_COMMON_LPU_STATS_HH__
#define __LPU_COMMON_LPU_STATS_HH__

#include <cstdint>

#include "base/statistics.hh"
#include "lpu/common/LpuTypes.hh"
#include "lpu/common/lpu_trace.hh"
#include "lpu/state/token.hh"
#include "lpu/Xtm.hh"

namespace gem5::lpu
{

struct DescriptorSnapshot;
struct NormalizedTensorUop;

enum class LpuO3CommitStallReason : uint16_t
{
    None,
    TfeCredit,
    DescriptorMiss,
    TokenFreeListEmpty,
    TAddrRefcnt,
    RangeHazard,
    RegGroupHazard,
    SchedulerQueueFull,
    TwaitNotVisible,
    TqueryBusy,
    DrainBarrier,
    GmemRetry,
    InternalInvariant,
    NumReasons
};

enum class LpuTokenTransition : uint8_t
{
    Allocated,
    ExecDone,
    VisDone,
    DoneErr,
    Observed,
    Reusable
};

enum class LpuSramSpace : uint8_t
{
    Smem,
    Tmem
};

enum class LpuRegGroupStallReason : uint16_t
{
    PendingTensorDst,
    PendingTensorSrc,
    MaskOverlap,
    LmulOverlap,
    NumReasons
};

enum class LpuEngineKind : uint8_t
{
    Dma,
    Tcp,
    Ldst,
    NumEngines
};

enum class LpuEngineDirection : uint8_t
{
    Dir0,
    Dir1,
    NumDirections
};

enum class LpuAsyncFaultModule : uint8_t
{
    Dma,
    Tcp,
    Ldst,
    Mma,
    Completion,
    NumModules
};

enum class LpuM64SlipReason : uint8_t
{
    None,
    SmemRefill,
    TmemResultGroup,
    OperandBuffer,
    DBank,
    RangeScoreboard,
    RegGroupScoreboard,
    Gmem,
    SchedulerFairness,
    NumReasons
};

struct LpuO3Stats : public statistics::Group
{
    explicit LpuO3Stats(statistics::Group *parent);

    statistics::Scalar xtmIssued;
    statistics::Scalar xtmRobHeadRetries;
    statistics::Vector syncRejectByOpcode;
    statistics::Scalar xtmSquashedBeforeAccept;
    statistics::Scalar xtmAccepted;
    statistics::Scalar commitStallAccept;
    statistics::Scalar commitStallTwait;
    statistics::Scalar tqueryBusy;
    statistics::Scalar tqueryTerminalObserve;
    statistics::Scalar squashedPreAcceptXtm;
    statistics::Scalar rejectedWrongPathSideEffects;
    statistics::Scalar tokenAllocAtAccept;
    statistics::Scalar tokenStaleEpochReject;
    statistics::Scalar regGroupScoreboardStalls;
    statistics::Scalar asyncFaultsNoSquash;
};

struct LpuTokenStats : public statistics::Group
{
    explicit LpuTokenStats(statistics::Group *parent);

    statistics::Scalar allocated;
    statistics::Scalar execDone;
    statistics::Scalar visDone;
    statistics::Scalar doneErr;
    statistics::Scalar observed;
    statistics::Scalar reusable;
    statistics::Histogram execToVisLatency;
};

struct LpuSramStats : public statistics::Group
{
    LpuSramStats(statistics::Group *parent, const char *name);

    statistics::Vector bytesByClient;
    statistics::Vector replayByReason;
    statistics::Vector stallByReason;
    statistics::Vector rejectByReason;
    statistics::Scalar dualLaneGrants;
};

struct LpuTmemStats : public LpuSramStats
{
    explicit LpuTmemStats(statistics::Group *parent);

    statistics::Vector bytesByGroupDirection;
};

struct LpuRegGroupStats : public statistics::Group
{
    explicit LpuRegGroupStats(statistics::Group *parent);

    statistics::Vector stallByReason;
};

struct LpuEngineStats : public statistics::Group
{
    LpuEngineStats(statistics::Group *parent, const char *name);

    statistics::Vector bytesByDirection;
    statistics::Scalar gmemRetries;
};

struct LpuMmaStats : public statistics::Group
{
    explicit LpuMmaStats(statistics::Group *parent);

    statistics::Scalar microtilesIssued;
    statistics::Histogram m64ActiveStartIntervalHist;
    statistics::Vector m64WindowSlipByReason;
};

struct LpuDrainStats : public statistics::Group
{
    explicit LpuDrainStats(statistics::Group *parent);

    statistics::Scalar requests;
};

struct LpuCheckpointStats : public statistics::Group
{
    explicit LpuCheckpointStats(statistics::Group *parent);

    statistics::Scalar serializeCount;
    statistics::Scalar unserializeCount;
    statistics::Scalar restoreValidationFailures;
};

struct LpuTraceStats : public statistics::Group
{
    explicit LpuTraceStats(statistics::Group *parent);

    statistics::Scalar recordsEmitted;
    statistics::Scalar recordsDropped;
};

struct LpuStatsRoot
{
    explicit LpuStatsRoot(statistics::Group *parent);

    void regStats();
    void setTraceSink(LpuTraceSink *sink);
    void recordO3CommitAttempt(const XtmO3Command &cmd);
    void recordRobHeadRetry(
        const XtmO3Command &cmd, XtmCommitStallReason reason);
    void recordO3Accept(const XtmO3Command &cmd, Token token = {});
    void recordSyncReject(const XtmO3Command &cmd);
    void recordPreAcceptSquash(uint64_t count = 1);
    void recordPreAcceptSquash(const XtmO3Command &cmd);
    void recordTokenLifecycle(
        Token token, LpuTokenTransition transition, Tick latency = 0,
        DebugId debug_id = {}, Tick cycle = 0,
        LpuErrorCode error = LpuErrorCode::None);
    void recordSramAdmission(
        LpuSramSpace space, uint16_t client, LpuStatus status,
        uint16_t reason, uint64_t bytes);
    void recordSramAdmission(
        LpuSramSpace space, uint16_t client, LpuStatus status,
        uint16_t reason, uint64_t bytes, DebugId debug_id,
        Tick cycle = 0);
    void recordTmemGroupDirectionBytes(
        uint8_t decoded_group, LpuEngineDirection direction, uint64_t bytes);
    void recordDescriptorSnapshot(
        const DescriptorSnapshot &snapshot, Tick cycle = 0,
        bool cache_hit = false);
    void recordUopAccept(
        const NormalizedTensorUop &uop, uint32_t queue_depth,
        Tick cycle = 0);
    void recordRegGroupStall(uint16_t reason, bool count_o3 = true);
    void recordRegGroupStall(
        uint16_t reason, DebugId debug_id, bool count_o3 = true,
        Tick cycle = 0);
    void recordEngineBytes(
        LpuEngineKind engine, LpuEngineDirection direction, uint64_t bytes);
    void recordEngineBytes(
        LpuEngineKind engine, LpuEngineDirection direction, uint64_t bytes,
        DebugId debug_id, Tick cycle = 0);
    void recordGmemRetry();
    void recordMmaMicrotileIssue();
    void recordMmaMicrotileIssue(
        DebugId debug_id, Tick cycle = 0, uint64_t payload_bytes = 0);
    void recordM64ActiveStart(
        Tick cycle, LpuM64SlipReason slip = LpuM64SlipReason::None);
    void recordM64ActiveStart(
        Tick cycle, DebugId debug_id,
        LpuM64SlipReason slip = LpuM64SlipReason::None);
    void recordAsyncFault(
        LpuAsyncFaultModule module, Token token = {}, DebugId debug_id = {},
        Tick cycle = 0,
        LpuErrorCode error = LpuErrorCode::AsyncRuntimeFault);
    void recordCheckpointSerialize();
    void recordCheckpointUnserialize();
    void recordCheckpointRestoreValidationFailure();
    void recordTraceResult(const LpuTraceSinkResp &resp);

    LpuO3Stats o3;
    LpuTokenStats token;
    LpuSramStats smem;
    LpuTmemStats tmem;
    LpuRegGroupStats reggroup;
    LpuEngineStats dma;
    LpuEngineStats tcp;
    LpuEngineStats ldst;
    LpuMmaStats mma;
    LpuDrainStats drain;
    LpuCheckpointStats checkpoint;
    LpuTraceStats trace;
    statistics::Vector asyncFaultsByModule;

  private:
    void emitO3Trace(
        const XtmO3Command &cmd, const char *event, LpuStatus status,
        LpuErrorCode error, Token token, uint16_t retry_reason,
        uint16_t stall_reason);
    void emitModuleTrace(
        const char *module, const char *event, const char *policy,
        DebugId debug_id, Tick cycle, LpuStatus status, LpuErrorCode error,
        uint64_t payload_bytes = 0, uint16_t retry_reason = 0,
        uint16_t stall_reason = 0, uint64_t payload_digest = 0,
        uint32_t queue_depth = 0);
    bool recordM64ActiveStartSample(
        Tick cycle, LpuM64SlipReason slip, Tick &interval);

    LpuTraceSink *traceSink = nullptr;
    bool hasLastM64Start = false;
    Tick lastM64Start = 0;
};

LpuO3CommitStallReason mapXtmStallReason(XtmCommitStallReason reason);
unsigned xtmOpcodeIndex(XtmOpcode opcode);

} // namespace gem5::lpu

#endif // __LPU_COMMON_LPU_STATS_HH__
