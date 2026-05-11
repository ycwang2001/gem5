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
class RegGroupScoreboard;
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

struct TensorFrontEndDmaReq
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
    CompletionEngine engine = CompletionEngine::Dma;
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

struct TensorFrontEndLdstReq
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
    XtmOpcode opcode = XtmOpcode::Tld;
    CompletionEngine engine = CompletionEngine::Ldst;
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
        RegGroupScoreboard &reg_group_scoreboard,
        uint64_t tcp_queue_entries);

    TensorFrontEndAcceptResp acceptDma(const TensorFrontEndDmaReq &req);
    TensorFrontEndAcceptResp acceptTcp(const TensorFrontEndTcpReq &req);
    TensorFrontEndAcceptResp acceptMma(const TensorFrontEndMmaReq &req);
    TensorFrontEndAcceptResp acceptLdst(const TensorFrontEndLdstReq &req);
    TensorFrontEndAcceptResp acceptTfenceDesc(
        const TensorFrontEndFenceReq &req);
    TensorFrontEndAcceptResp finalizePublishedDma(
        const TensorFrontEndDmaReq &req, Token published_token);
    TensorFrontEndAcceptResp finalizePublishedTcp(
        const TensorFrontEndTcpReq &req, Token published_token);
    TensorFrontEndAcceptResp finalizePublishedMma(
        const TensorFrontEndMmaReq &req, Token published_token);
    TensorFrontEndAcceptResp finalizePublishedLdst(
        const TensorFrontEndLdstReq &req, Token published_token);
    void setSharedStats(LpuStatsRoot *stats_root);
    uint64_t lastAcceptedDescriptorDigest() const;
    bool hasSerializableState() const;
    void serialize(CheckpointOut &cp) const;
    void unserialize(CheckpointIn &cp);

  private:
    enum class DownstreamReservationKind : uint8_t
    {
        None = 0,
        TcpQueue = 1,
        MmaQueue = 2,
        DmaQueue = 3,
        LdstQueue = 4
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
        RegGroupReservation regGroup;
        DescriptorSnapshot descriptorSnapshot;

        bool downstreamReservationsCommitted() const
        {
            const bool reg_group_done =
                tcpQueue.kind != DownstreamReservationKind::LdstQueue ||
                regGroup.state == TfeReservationState::Committed;
            return tcpQueue.creditHeld &&
                tcpQueue.state == TfeReservationState::Committed &&
                reg_group_done;
        }
    };

    TfeAcceptId acceptIdFor(const RobKey &rob_key) const;
    CompletionReserveReq makeReserveReq(
        const TensorFrontEndDmaReq &req, TfeAcceptId accept_id,
        const DescriptorSnapshot &snapshot) const;
    CompletionReserveReq makeReserveReq(
        const TensorFrontEndTcpReq &req, TfeAcceptId accept_id,
        const DescriptorSnapshot &snapshot) const;
    CompletionReserveReq makeReserveReq(
        const TensorFrontEndMmaReq &req, TfeAcceptId accept_id,
        const DescriptorSnapshot &snapshot) const;
    CompletionReserveReq makeReserveReq(
        const TensorFrontEndLdstReq &req, TfeAcceptId accept_id,
        const DescriptorSnapshot &snapshot) const;
    CompletionCommitAcceptReq makeCommitReq(
        const TensorFrontEndDmaReq &req,
        const TfeAcceptBundle &bundle) const;
    CompletionCommitAcceptReq makeCommitReq(
        const TensorFrontEndTcpReq &req,
        const TfeAcceptBundle &bundle) const;
    CompletionCommitAcceptReq makeCommitReq(
        const TensorFrontEndMmaReq &req,
        const TfeAcceptBundle &bundle) const;
    CompletionCommitAcceptReq makeCommitReq(
        const TensorFrontEndLdstReq &req,
        const TfeAcceptBundle &bundle) const;
    CompletionAbortAcceptReq makeAbortReq(
        const TensorFrontEndDmaReq &req,
        const TfeAcceptBundle &bundle,
        TfeReservationAbortReason reason) const;
    CompletionAbortAcceptReq makeAbortReq(
        const TensorFrontEndTcpReq &req,
        const TfeAcceptBundle &bundle,
        TfeReservationAbortReason reason) const;
    CompletionAbortAcceptReq makeAbortReq(
        const TensorFrontEndMmaReq &req,
        const TfeAcceptBundle &bundle,
        TfeReservationAbortReason reason) const;
    CompletionAbortAcceptReq makeAbortReq(
        const TensorFrontEndLdstReq &req,
        const TfeAcceptBundle &bundle,
        TfeReservationAbortReason reason) const;
    TcpQueueReservation reserveDmaQueue(
        const TensorFrontEndDmaReq &req,
        const CompletionReservation &reservation);
    TcpQueueReservation reserveTcpQueue(
        const TensorFrontEndTcpReq &req,
        const CompletionReservation &reservation);
    TcpQueueReservation reserveMmaQueue(
        const TensorFrontEndMmaReq &req,
        const CompletionReservation &reservation);
    TcpQueueReservation reserveLdstQueue(
        const TensorFrontEndLdstReq &req,
        const CompletionReservation &reservation);
    bool commitTcpQueueReservation(TfeAcceptBundle &bundle) const;
    bool acquireLdstRegGroup(
        const TensorFrontEndLdstReq &req, TfeAcceptBundle &bundle,
        LpuErrorCode &error, LpuStatus &status);
    bool commitLdstRegGroupReservation(TfeAcceptBundle &bundle) const;
    void abortLdstRegGroupReservation(
        RegGroupReservation &reservation,
        TfeReservationAbortReason reason);
    void releaseTcpQueueReservation(
        TcpQueueReservation &reservation, Token published_token);
    void abortTcpQueueReservation(
        TcpQueueReservation &reservation,
        TfeReservationAbortReason reason);
    NormalizedTensorUop makeDmaUop(
        const TensorFrontEndDmaReq &req,
        const TfeAcceptBundle &bundle) const;
    NormalizedTensorUop makeTcpUop(
        const TensorFrontEndTcpReq &req,
        const TfeAcceptBundle &bundle) const;
    NormalizedTensorUop makeMmaUop(
        const TensorFrontEndMmaReq &req,
        const TfeAcceptBundle &bundle) const;
    NormalizedTensorUop makeLdstUop(
        const TensorFrontEndLdstReq &req,
        const TfeAcceptBundle &bundle) const;
    DmaQueueEntry makeDmaQueueEntry(
        const TensorFrontEndDmaReq &req,
        const TfeAcceptBundle &bundle) const;
    TcpQueueEntry makeTcpQueueEntry(
        const TensorFrontEndTcpReq &req,
        const TfeAcceptBundle &bundle) const;
    MmaQueueEntry makeMmaQueueEntry(
        const TensorFrontEndMmaReq &req,
        const TfeAcceptBundle &bundle) const;
    LdstQueueEntry makeLdstQueueEntry(
        const TensorFrontEndLdstReq &req,
        const TfeAcceptBundle &bundle) const;
    bool enqueueDmaSchedulerReservation(
        const TensorFrontEndDmaReq &req, TfeAcceptBundle &bundle);
    bool enqueueTcpSchedulerReservation(
        const TensorFrontEndTcpReq &req, TfeAcceptBundle &bundle);
    bool enqueueMmaSchedulerReservation(
        const TensorFrontEndMmaReq &req, TfeAcceptBundle &bundle);
    bool enqueueLdstSchedulerReservation(
        const TensorFrontEndLdstReq &req, TfeAcceptBundle &bundle);
    bool publishDmaSchedulerReservation(
        const TensorFrontEndDmaReq &req,
        const TfeAcceptBundle &bundle, Token published_token);
    bool publishTcpSchedulerReservation(
        const TensorFrontEndTcpReq &req,
        const TfeAcceptBundle &bundle, Token published_token);
    bool publishMmaSchedulerReservation(
        const TensorFrontEndMmaReq &req,
        const TfeAcceptBundle &bundle, Token published_token);
    bool publishLdstSchedulerReservation(
        const TensorFrontEndLdstReq &req,
        const TfeAcceptBundle &bundle, Token published_token);
    LpuStatus makeDmaDescriptorSnapshot(
        const TensorFrontEndDmaReq &req, DescriptorSnapshot &snapshot,
        LpuErrorCode &error);
    LpuStatus makeTcpDescriptorSnapshot(
        const TensorFrontEndTcpReq &req, DescriptorSnapshot &snapshot,
        LpuErrorCode &error);
    LpuStatus makeMmaDescriptorSnapshot(
        const TensorFrontEndMmaReq &req, DescriptorSnapshot &snapshot,
        LpuErrorCode &error);
    LpuStatus makeLdstDescriptorSnapshot(
        const TensorFrontEndLdstReq &req, DescriptorSnapshot &snapshot,
        LpuErrorCode &error);
    bool parseDmaDescriptor(
        const std::vector<uint8_t> &bytes,
        DmaQueueEntry::DescriptorSnapshot &parsed,
        LpuErrorCode &error) const;
    bool parseTcpDescriptor(
        const std::vector<uint8_t> &bytes, ParsedTensorDescriptor &parsed,
        LpuErrorCode &error) const;
    bool parseMmaDescriptor(
        const std::vector<uint8_t> &bytes, MmaDescriptorSnapshot &parsed,
        LpuErrorCode &error) const;
    bool parseLdstDescriptor(
        const std::vector<uint8_t> &bytes,
        LdstQueueEntry::DescriptorSnapshot &parsed,
        LpuErrorCode &error) const;
    bool makeLdstVrfSchema(
        const TensorFrontEndLdstReq &req,
        const LdstQueueEntry::DescriptorSnapshot &desc,
        VrfPayloadSchema &schema, TensorLdstRegSpec &reg_spec,
        LpuErrorCode &error) const;
    uint64_t currentDescriptorEpoch(ContextID context_id) const;
    TensorFrontEndAcceptResp reject(
        const TensorFrontEndDmaReq &req, LpuErrorCode error) const;
    TensorFrontEndAcceptResp reject(
        const TensorFrontEndTcpReq &req, LpuErrorCode error) const;
    TensorFrontEndAcceptResp reject(
        const TensorFrontEndMmaReq &req, LpuErrorCode error) const;
    TensorFrontEndAcceptResp reject(
        const TensorFrontEndLdstReq &req, LpuErrorCode error) const;
    TensorFrontEndAcceptResp rejectFence(
        const TensorFrontEndFenceReq &req, LpuErrorCode error) const;
    TensorFrontEndAcceptResp stall(
        const TensorFrontEndDmaReq &req, Tick retry_after,
        LpuBackpressureClass backpressure) const;
    TensorFrontEndAcceptResp stall(
        const TensorFrontEndTcpReq &req, Tick retry_after,
        LpuBackpressureClass backpressure) const;
    TensorFrontEndAcceptResp stall(
        const TensorFrontEndMmaReq &req, Tick retry_after,
        LpuBackpressureClass backpressure) const;
    TensorFrontEndAcceptResp stall(
        const TensorFrontEndLdstReq &req, Tick retry_after,
        LpuBackpressureClass backpressure) const;
    TensorFrontEndAcceptResp stallFence(
        const TensorFrontEndFenceReq &req, Tick retry_after,
        LpuBackpressureClass backpressure) const;
    TfeAcceptBundle *findPendingDmaBundle(const RobKey &rob_key);
    TfeAcceptBundle *findPendingTcpBundle(const RobKey &rob_key);
    TfeAcceptBundle *findPendingMmaBundle(const RobKey &rob_key);
    TfeAcceptBundle *findPendingLdstBundle(
        const RobKey &rob_key, XtmOpcode opcode);

    std::string frontendName;
    CompletionTable &completionTable;
    TensorScheduler &scheduler;
    SmemSubsystem &smem;
    RegGroupScoreboard &regGroups;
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
