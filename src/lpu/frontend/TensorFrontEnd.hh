#ifndef __LPU_FRONTEND_TENSOR_FRONTEND_HH__
#define __LPU_FRONTEND_TENSOR_FRONTEND_HH__

#include <deque>
#include <string>

#include "lpu/common/LpuTypes.hh"
#include "lpu/state/completion_table.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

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

struct TensorFrontEndAcceptResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Reject;
    Token publishedToken;
    LpuErrorCode error = LpuErrorCode::None;
    Tick retryAfter = 0;
    DebugId debugId;
};

class TensorFrontEnd
{
  public:
    TensorFrontEnd(
        const std::string &name, CompletionTable &completion_table,
        uint64_t tcp_queue_entries);

    TensorFrontEndAcceptResp acceptTcp(const TensorFrontEndTcpReq &req);
    TensorFrontEndAcceptResp finalizePublishedTcp(
        const TensorFrontEndTcpReq &req, Token published_token);
    bool hasSerializableState() const;
    void serialize(CheckpointOut &cp) const;
    void unserialize(CheckpointIn &cp);

  private:
    enum class DownstreamReservationKind : uint8_t
    {
        None,
        TcpQueue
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

        bool downstreamReservationsCommitted() const
        {
            return tcpQueue.creditHeld &&
                tcpQueue.state == TfeReservationState::Committed;
        }
    };

    TfeAcceptId acceptIdFor(const RobKey &rob_key) const;
    CompletionReserveReq makeReserveReq(
        const TensorFrontEndTcpReq &req, TfeAcceptId accept_id) const;
    CompletionCommitAcceptReq makeCommitReq(
        const TensorFrontEndTcpReq &req,
        const TfeAcceptBundle &bundle) const;
    CompletionAbortAcceptReq makeAbortReq(
        const TensorFrontEndTcpReq &req,
        const TfeAcceptBundle &bundle,
        TfeReservationAbortReason reason) const;
    TcpQueueReservation reserveTcpQueue(
        const TensorFrontEndTcpReq &req,
        const CompletionReservation &reservation);
    bool commitTcpQueueReservation(TfeAcceptBundle &bundle) const;
    void releaseTcpQueueReservation(
        TcpQueueReservation &reservation, Token published_token);
    void abortTcpQueueReservation(
        TcpQueueReservation &reservation,
        TfeReservationAbortReason reason);
    TensorFrontEndAcceptResp reject(
        const TensorFrontEndTcpReq &req, LpuErrorCode error) const;
    TensorFrontEndAcceptResp stall(
        const TensorFrontEndTcpReq &req, Tick retry_after,
        LpuBackpressureClass backpressure) const;
    TfeAcceptBundle *findPendingTcpBundle(const RobKey &rob_key);

    std::string frontendName;
    CompletionTable &completionTable;
    std::deque<uint16_t> freeTcpQueueSlots;
    std::deque<TfeAcceptBundle> pendingTcpPublishes;
};

} // namespace gem5::lpu

#endif // __LPU_FRONTEND_TENSOR_FRONTEND_HH__
