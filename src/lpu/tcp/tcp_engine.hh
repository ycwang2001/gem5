#ifndef __LPU_TCP_TCP_ENGINE_HH__
#define __LPU_TCP_TCP_ENGINE_HH__

#include <cstdint>
#include <array>
#include <deque>
#include <functional>
#include <optional>
#include <string>

#include "base/statistics.hh"
#include "lpu/common/LpuClockedModule.hh"
#include "lpu/common/lpu_stats.hh"
#include "lpu/mem/SmemSubsystem.hh"
#include "lpu/mem/TmemSubsystem.hh"
#include "lpu/sched/TensorScheduler.hh"
#include "lpu/state/completion_table.hh"
#include "lpu/tcp/tcp_transform.hh"
#include "sim/drain.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

enum class TcpReplayReason : uint8_t
{
    None,
    SourceReplay,
    SourceStall,
    DestReplay,
    DestStall,
    TransformError,
    ReplayLimit,
    NumReasons
};

struct TcpFaultRecord
{
    LpuErrorCode error = LpuErrorCode::None;
    bool latched = false;
};

struct TcpVisibilityState
{
    bool execDone = false;
    bool visDone = false;
    bool destVisiblePending = false;
};

class TcpEngine : public LpuClockedModule
{
  public:
    TcpEngine(
        const std::string &name, SmemSubsystem &smem, TmemSubsystem &tmem,
        CompletionTable &completion, statistics::Group *stats_parent);
    TcpEngine(
        const std::string &name, SmemSubsystem &smem, TmemSubsystem &tmem,
        std::function<CompletionUpdateResp(const CompletionUpdateReq &)>
            completion_update,
        statistics::Group *stats_parent);

    LpuStatus tryAccept(const TcpQueueEntry &entry);
    LpuStatus tryAcceptGrant(const SchedulerGrant &grant);
    void setSharedStats(LpuStatsRoot *stats_root);

    bool busy() const;
    bool hasSerializableLiveState() const;
    Token activeToken() const;
    TcpFaultRecord activeFault() const;
    TcpVisibilityState activeVisibility() const;
    std::size_t sourceQueueDepth() const;
    std::size_t destQueueDepth() const;

    void evaluate() override;
    void commitTick() override;
    DrainState drain() override;
    void serialize(CheckpointOut &cp) const override;
    void unserialize(CheckpointIn &cp) override;

  private:
    enum class Stage : uint8_t
    {
        Idle,
        SourceIssue,
        Transform,
        DestIssue,
        Visible,
        Terminal
    };

    struct WorkItem
    {
        TcpQueueEntry entry;
        Stage stage = Stage::Idle;
        uint64_t attemptId = 0;
        TcpBeat beat;
        TcpFaultRecord fault;
        TcpVisibilityState visibility;
    };

    struct CommitDelta
    {
        uint64_t accepted = 0;
        uint64_t s2tBytes = 0;
        uint64_t t2sBytes = 0;
        uint64_t sourceReplay = 0;
        uint64_t destReplay = 0;
        uint64_t transformError = 0;
        uint64_t transformCalls = 0;
        uint64_t packTransforms = 0;
        uint64_t unpackTransforms = 0;
        uint64_t transposeTransforms = 0;
        uint64_t splitTransforms = 0;
        uint64_t asyncFaults = 0;
        std::array<uint64_t, 16> asyncFaultByCode = {};
        DebugId debugId;
        bool hasDebugId = false;
    };

    struct PendingCommit
    {
        bool active = false;
        CommitDelta stats;
    };

    struct TcpStats : public statistics::Group
    {
        explicit TcpStats(statistics::Group *parent);

        statistics::Scalar accepted;
        statistics::Scalar s2tBytes;
        statistics::Scalar t2sBytes;
        statistics::Vector replayByReason;
        statistics::Scalar transformCalls;
        statistics::Scalar packTransforms;
        statistics::Scalar unpackTransforms;
        statistics::Scalar transposeTransforms;
        statistics::Scalar splitTransforms;
        statistics::Vector asyncFaultByCode;
    };

    static constexpr uint16_t defaultReplayLimit = 64;

    static bool validEntry(const TcpQueueEntry &entry);
    static uint16_t sourceBytes(const TcpQueueEntry &entry);
    static uint16_t destBytes(const TcpQueueEntry &entry);

    void ensureCommitBundle();
    void applyStats(const CommitDelta &delta);
    void latchFault(LpuErrorCode error);
    LpuReqHeader engineHeader(const char *dest) const;
    SramPortReq makeSmemReq(const TcpBeat &beat, SramOp op) const;
    TmemAccessReq makeTmemReq(const TcpBeat &beat, TmemOp op) const;
    CompletionUpdateReq makeCompletionUpdateReq(
        CompletionUpdateKind kind, LpuErrorCode error) const;
    bool markCompletionExecDone();
    bool markCompletionVisDone();
    void finishIfTerminalReady();
    bool issueSourceBeat();
    bool runTransform();
    bool issueDestBeat();
    bool destinationVisible() const;
    void finishVisibleIfDestinationComplete();
    void seedBeat(WorkItem &work);
    void reportMoveBytes(uint16_t bytes);

    std::string engineName;
    SmemSubsystem &smem;
    TmemSubsystem &tmem;
    std::function<CompletionUpdateResp(const CompletionUpdateReq &)>
        completionUpdate;
    TcpTransformUnit transformUnit;
    std::optional<WorkItem> active;
    uint64_t nextBeatId = 1;
    PendingCommit pendingCommit;
    TcpStats stats;
    LpuStatsRoot *sharedStats = nullptr;
};

} // namespace gem5::lpu

#endif // __LPU_TCP_TCP_ENGINE_HH__
