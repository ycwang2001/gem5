#ifndef __LPU_FRONTEND_TENSOR_FRONTEND_HH__
#define __LPU_FRONTEND_TENSOR_FRONTEND_HH__

#include <deque>
#include <unordered_map>
#include <string>

#include "lpu/common/LpuTypes.hh"
#include "lpu/frontend/DescriptorBuffer.hh"
#include "lpu/sched/TensorScheduler.hh"
#include "lpu/state/completion_table.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

class SmemSubsystem;
class TensorScheduler;
struct LpuStatsRoot;

struct TensorFrontEndTcpReq
{
    struct O3Payload
    {
        RegVal descriptorWord = 0;
        RegVal rs2 = 0;
        RegVal rs3 = 0;
        RegVal rawInst = 0;
        Addr pc = 0;
        ContextID contextId = InvalidContextID;
    };

    LpuReqHeader header;
    RobKey robKey;
    CompletionEngine engine = CompletionEngine::Tcp;
    uint64_t resourceMask = 0;
    uint64_t visibilityReleaseMask = 0;
    uint64_t reuseReleaseMask = 0;
    LpuPayload descriptorSnapshotRef;
    O3Payload o3;
};

struct TensorFrontEndMmaReq
{
    struct O3Payload
    {
        RegVal descriptorWord = 0;
        RegVal rs2 = 0;
        RegVal rs3 = 0;
        RegVal rawInst = 0;
        Addr pc = 0;
        ContextID contextId = InvalidContextID;
    };

    LpuReqHeader header;
    RobKey robKey;
    CompletionEngine engine = CompletionEngine::Mma;
    uint64_t resourceMask = 0;
    uint64_t visibilityReleaseMask = 0;
    uint64_t reuseReleaseMask = 0;
    LpuPayload descriptorSnapshotRef;
    O3Payload o3;
};

struct TensorFrontEndAcceptResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Reject;
    Token publishedToken;
    LpuErrorCode error = LpuErrorCode::None;
    Tick retryAfter = 0;
    DebugId debugId;
};

struct TensorFrontEndFenceReq
{
    LpuReqHeader header;
    RobKey robKey;
};

class TensorFrontEnd
{
  public:
    TensorFrontEnd(
        const std::string &name, CompletionTable &completion_table,
        TensorScheduler &tensor_scheduler, SmemSubsystem &smem_subsystem,
        uint64_t tcp_queue_entries);

    TensorFrontEndAcceptResp acceptTcp(const TensorFrontEndTcpReq &req);
    TensorFrontEndAcceptResp acceptMma(const TensorFrontEndMmaReq &req);
    TensorFrontEndAcceptResp acceptTfenceDesc(
        const TensorFrontEndFenceReq &req);
    TensorFrontEndAcceptResp finalizePublishedTcp(
        const TensorFrontEndTcpReq &req, Token published_token);
    TensorFrontEndAcceptResp finalizePublishedMma(
        const TensorFrontEndMmaReq &req, Token published_token);
    void setSharedStats(LpuStatsRoot *stats_root);
    uint64_t lastAcceptedDescriptorDigest() const;
    bool hasSerializableState() const;
    void serialize(CheckpointOut &cp) const;
    void unserialize(CheckpointIn &cp);

  private:
    enum class DownstreamReservationKind : uint8_t
    {
        None,
        TcpQueue,
        MmaQueue
    };

    struct TcpQueueReservation
    {
        DownstreamReservationKind kind = DownstreamReservationKind::TcpQueue;
        TfeAcceptId acceptId = 0;
        RobKey robKey;
        Token provisionalToken;
        uint16_t queueSlot = 0;
        bool creditHeld = false;
        TfeReservationState state = TfeReservationState::None;
        DebugId debugId;
    };

    struct TfeAcceptBundle
    {
        TfeAcceptId acceptId = 0;
        RobKey robKey;
        CompletionReservation completion;
        TcpQueueReservation tcpQueue;
        DescriptorSnapshot descriptorSnapshot;

        bool downstreamReservationsCommitted() const
        {
            return tcpQueue.creditHeld &&
                tcpQueue.state == TfeReservationState::Committed;
        }
    };

    TfeAcceptId acceptIdFor(const RobKey &rob_key) const;
    CompletionReserveReq makeReserveReq(
        const TensorFrontEndTcpReq &req, TfeAcceptId accept_id,
        const DescriptorSnapshot &snapshot) const;
    CompletionReserveReq makeReserveReq(
        const TensorFrontEndMmaReq &req, TfeAcceptId accept_id,
        const DescriptorSnapshot &snapshot) const;
    CompletionCommitAcceptReq makeCommitReq(
        const TensorFrontEndTcpReq &req,
        const TfeAcceptBundle &bundle) const;
    CompletionCommitAcceptReq makeCommitReq(
        const TensorFrontEndMmaReq &req,
        const TfeAcceptBundle &bundle) const;
    CompletionAbortAcceptReq makeAbortReq(
        const TensorFrontEndTcpReq &req,
        const TfeAcceptBundle &bundle,
        TfeReservationAbortReason reason) const;
    CompletionAbortAcceptReq makeAbortReq(
        const TensorFrontEndMmaReq &req,
        const TfeAcceptBundle &bundle,
        TfeReservationAbortReason reason) const;
    TcpQueueReservation reserveTcpQueue(
        const TensorFrontEndTcpReq &req,
        const CompletionReservation &reservation);
    TcpQueueReservation reserveMmaQueue(
        const TensorFrontEndMmaReq &req,
        const CompletionReservation &reservation);
    bool commitTcpQueueReservation(TfeAcceptBundle &bundle) const;
    void releaseTcpQueueReservation(
        TcpQueueReservation &reservation, Token published_token);
    void abortTcpQueueReservation(
        TcpQueueReservation &reservation,
        TfeReservationAbortReason reason);
    NormalizedTensorUop makeTcpUop(
        const TensorFrontEndTcpReq &req,
        const TfeAcceptBundle &bundle) const;
    NormalizedTensorUop makeMmaUop(
        const TensorFrontEndMmaReq &req,
        const TfeAcceptBundle &bundle) const;
    TcpQueueEntry makeTcpQueueEntry(
        const TensorFrontEndTcpReq &req,
        const TfeAcceptBundle &bundle) const;
    MmaQueueEntry makeMmaQueueEntry(
        const TensorFrontEndMmaReq &req,
        const TfeAcceptBundle &bundle) const;
    bool enqueueTcpSchedulerReservation(
        const TensorFrontEndTcpReq &req, TfeAcceptBundle &bundle);
    bool enqueueMmaSchedulerReservation(
        const TensorFrontEndMmaReq &req, TfeAcceptBundle &bundle);
    bool publishTcpSchedulerReservation(
        const TensorFrontEndTcpReq &req,
        const TfeAcceptBundle &bundle, Token published_token);
    bool publishMmaSchedulerReservation(
        const TensorFrontEndMmaReq &req,
        const TfeAcceptBundle &bundle, Token published_token);
    LpuStatus makeTcpDescriptorSnapshot(
        const TensorFrontEndTcpReq &req, DescriptorSnapshot &snapshot,
        LpuErrorCode &error);
    LpuStatus makeMmaDescriptorSnapshot(
        const TensorFrontEndMmaReq &req, DescriptorSnapshot &snapshot,
        LpuErrorCode &error);
    bool parseTcpDescriptor(
        const std::vector<uint8_t> &bytes, ParsedTensorDescriptor &parsed,
        LpuErrorCode &error) const;
    bool parseMmaDescriptor(
        const std::vector<uint8_t> &bytes, MmaDescriptorSnapshot &parsed,
        LpuErrorCode &error) const;
    uint64_t currentDescriptorEpoch(ContextID context_id) const;
    TensorFrontEndAcceptResp reject(
        const TensorFrontEndTcpReq &req, LpuErrorCode error) const;
    TensorFrontEndAcceptResp reject(
        const TensorFrontEndMmaReq &req, LpuErrorCode error) const;
    TensorFrontEndAcceptResp rejectFence(
        const TensorFrontEndFenceReq &req, LpuErrorCode error) const;
    TensorFrontEndAcceptResp stall(
        const TensorFrontEndTcpReq &req, Tick retry_after,
        LpuBackpressureClass backpressure) const;
    TensorFrontEndAcceptResp stall(
        const TensorFrontEndMmaReq &req, Tick retry_after,
        LpuBackpressureClass backpressure) const;
    TensorFrontEndAcceptResp stallFence(
        const TensorFrontEndFenceReq &req, Tick retry_after,
        LpuBackpressureClass backpressure) const;
    TfeAcceptBundle *findPendingTcpBundle(const RobKey &rob_key);
    TfeAcceptBundle *findPendingMmaBundle(const RobKey &rob_key);

    std::string frontendName;
    CompletionTable &completionTable;
    TensorScheduler &scheduler;
    SmemSubsystem &smem;
    LpuStatsRoot *sharedStats = nullptr;
    DescriptorBuffer descriptorBuffer;
    std::unordered_map<ContextID, uint64_t> descriptorEpochs;
    std::deque<uint16_t> freeTcpQueueSlots;
    std::deque<TfeAcceptBundle> pendingTcpPublishes;
    uint64_t acceptedUopSeq = 0;
    uint64_t lastDescriptorDigest = 0;
    uint64_t descriptorFetches = 0;
    uint64_t descriptorBufferHits = 0;
    uint64_t descriptorBufferFills = 0;
    uint64_t tfenceDescAccepts = 0;
};

} // namespace gem5::lpu

#endif // __LPU_FRONTEND_TENSOR_FRONTEND_HH__
