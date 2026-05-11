#ifndef __LPU_DMA_DMA_ENGINE_HH__
#define __LPU_DMA_DMA_ENGINE_HH__

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>

#include "base/statistics.hh"
#include "lpu/common/LpuClockedModule.hh"
#include "lpu/common/lpu_stats.hh"
#include "lpu/dma/dma_request_port.hh"
#include "lpu/mem/SmemSubsystem.hh"
#include "lpu/sched/TensorScheduler.hh"
#include "lpu/state/completion_table.hh"
#include "lpu/state/token.hh"
#include "mem/request.hh"
#include "sim/drain.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

enum class DmaBeatKind : uint8_t
{
    GmemRead,
    GmemWrite,
    SmemRead,
    SmemWrite
};

enum class DmaRetryReason : uint8_t
{
    None,
    GmemSendBlocked,
    GmemRetryPending,
    OutstandingLimit,
    SmemReplay,
    SmemStall,
    IssueOrderBlocked,
    GbarWait,
    ReplayLimit
};

struct DmaBeat
{
    uint64_t beatId = 0;
    Token token;
    DmaBeatKind kind = DmaBeatKind::GmemRead;
    Addr gmemAddr = 0;
    uint32_t smemAddr = 0;
    uint16_t bytes = 0;
    uint16_t row = 0;
    uint16_t rowOffset = 0;
    LayoutRow layoutRow;
    BytePayload256 payload;
    uint64_t attempt = 0;
    DebugId debugId;
};

struct DmaGmemTxn
{
    uint64_t requestId = 0;
    DmaBeat beat;
    PacketPtr pkt = nullptr;
    Tick firstIssueTick = 0;
    bool timingAccepted = false;
};

struct DmaGmemResp
{
    LpuRespHeader header;
    uint64_t requestId = 0;
    LpuStatus status = LpuStatus::DoneOk;
    LpuErrorCode error = LpuErrorCode::None;
    DmaBeat beat;
    BytePayload256 payload;
    uint16_t bytes = 0;
    DebugId debugId;
};

struct DmaFaultRecord
{
    LpuErrorCode error = LpuErrorCode::None;
    bool latched = false;
};

class DmaEngine : public LpuClockedModule
{
  public:
    DmaEngine(
        const std::string &name, SmemSubsystem &smem,
        CompletionTable &completion, RequestorID requestor_id,
        uint16_t max_outstanding_gmem, statistics::Group *stats_parent);
    DmaEngine(
        const std::string &name, SmemSubsystem &smem,
        std::function<CompletionUpdateResp(const CompletionUpdateReq &)>
            completion_update,
        RequestorID requestor_id, uint16_t max_outstanding_gmem,
        statistics::Group *stats_parent);
    ~DmaEngine() override;

    Port &getGmemPort();
    void setSharedStats(LpuStatsRoot *stats_root);
    LpuStatus tryAccept(const DmaQueueEntry &entry);
    LpuStatus tryAcceptGrant(const SchedulerGrant &grant);
    void recvTimingResp(PacketPtr pkt);
    void recvReqRetry();

    bool busy() const;
    bool hasSerializableLiveState() const;
    bool hasPeerOwnedTimingPackets() const;
    std::size_t outstandingGmemCount() const;
    std::size_t beatPlanDepth() const;
    bool retryPending() const;
    Token activeToken() const;
    DmaFaultRecord activeFault() const;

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
        DrainResponses,
        Terminal
    };

    struct WorkItem
    {
        DmaQueueEntry entry;
        Stage stage = Stage::Idle;
        uint64_t attemptId = 0;
        std::deque<DmaBeat> beatPlan;
        std::deque<DmaBeat> smemWrites;
        std::deque<DmaBeat> s2gWriteBeats;
        DmaFaultRecord fault;
        bool allSourceIssued = false;
        bool execDone = false;
        bool visDone = false;
    };

    struct RetryShadow
    {
        uint64_t requestId = 0;
        DmaBeat beat;
        PacketPtr pkt = nullptr;
        Tick firstIssueTick = 0;
        bool retryReady = false;
    };

    struct DmaSenderState : public Packet::SenderState
    {
        uint64_t requestId = 0;
        DmaSenderState() = default;
        explicit DmaSenderState(uint64_t request_id)
            : requestId(request_id)
        {
        }
    };

    struct CommitDelta
    {
        uint64_t accepted = 0;
        uint64_t g2sBytes = 0;
        uint64_t s2gBytes = 0;
        uint64_t gmemPacketsIssued = 0;
        uint64_t gmemSendBlocked = 0;
        uint64_t recvReqRetry = 0;
        uint64_t smemReplay = 0;
        uint64_t asyncFaults = 0;
        DebugId debugId;
        bool hasDebugId = false;
    };

    struct PendingCommit
    {
        bool active = false;
        CommitDelta stats;
    };

    struct DmaStats : public statistics::Group
    {
        explicit DmaStats(statistics::Group *parent);

        statistics::Scalar accepted;
        statistics::Scalar g2sBytes;
        statistics::Scalar s2gBytes;
        statistics::Scalar gmemPacketsIssued;
        statistics::Scalar gmemOutstandingCycles;
        statistics::Scalar gmemSendBlocked;
        statistics::Scalar recvReqRetry;
        statistics::Vector smemReplayByReason;
        statistics::Scalar issueOrderBlockedCycles;
        statistics::Scalar gbarWaitCycles;
        statistics::Scalar execToVisLatency;
        statistics::Vector asyncFaultByCode;
    };

    static constexpr uint16_t maxBeatBytes = 256;
    static constexpr uint16_t defaultReplayLimit = 64;

    static bool validEntry(const DmaQueueEntry &entry);
    static uint32_t totalBytes(const DmaQueueEntry &entry);
    static bool isG2S(const DmaQueueEntry &entry);
    static LpuErrorCode packetError(PacketPtr pkt);

    void ensureCommitBundle();
    void applyStats(const CommitDelta &delta);
    void buildBeatPlan(WorkItem &work) const;
    void latchFault(LpuErrorCode error);
    LpuReqHeader engineHeader(const char *dest) const;
    SramPortReq makeSmemReq(const DmaBeat &beat, SramOp op) const;
    CompletionUpdateReq makeCompletionUpdateReq(
        CompletionUpdateKind kind, LpuErrorCode error) const;
    bool markCompletionExecDone();
    bool markCompletionVisDone();
    void finishIfTerminalReady();
    void evaluateG2S();
    void evaluateS2G();
    bool tryIssueGmemRead(DmaBeat &beat);
    bool tryIssueGmemWrite(DmaBeat &beat);
    bool tryIssueRetryShadow();
    bool materializeNextSmemWrite();
    bool issueNextS2GWrite();
    void enqueueS2GWriteFromSmemResp(const SramPortResp &resp);
    DmaGmemTxn buildGmemTxn(const DmaBeat &beat, MemCmd cmd);
    bool sendGmemTxn(DmaGmemTxn &txn);
    void destroyPacket(PacketPtr pkt) const;

    std::string engineName;
    SmemSubsystem &smem;
    std::function<CompletionUpdateResp(const CompletionUpdateReq &)>
        completionUpdate;
    RequestorID requestorId = Request::invldRequestorId;
    uint16_t maxOutstandingGmem = 0;
    DmaRequestPort gmemPort;
    std::optional<WorkItem> active;
    std::map<uint64_t, DmaGmemTxn> outstandingGmem;
    std::optional<RetryShadow> retryShadow;
    std::deque<DmaGmemResp> gmemResponses;
    uint64_t nextBeatId = 1;
    uint64_t nextRequestId = 1;
    PendingCommit pendingCommit;
    DmaStats stats;
    LpuStatsRoot *sharedStats = nullptr;
};

} // namespace gem5::lpu

#endif // __LPU_DMA_DMA_ENGINE_HH__
