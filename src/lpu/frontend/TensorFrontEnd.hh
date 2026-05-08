#ifndef __LPU_FRONTEND_TENSOR_FRONTEND_HH__
#define __LPU_FRONTEND_TENSOR_FRONTEND_HH__

#include <string>

#include "lpu/common/LpuTypes.hh"
#include "lpu/state/completion_table.hh"

namespace gem5::lpu
{

struct TensorFrontEndTcpReq
{
    LpuReqHeader header;
    RobKey robKey;
    CompletionEngine engine = CompletionEngine::Tcp;
    uint64_t resourceMask = 0;
    LpuPayload descriptorSnapshotRef;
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
        const std::string &name, CompletionTable &completion_table);

    TensorFrontEndAcceptResp acceptTcp(const TensorFrontEndTcpReq &req);

  private:
    struct TcpQueueReservation
    {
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
        const CompletionReservation &reservation) const;
    bool commitTcpQueueReservation(TfeAcceptBundle &bundle) const;
    void releaseTcpQueueReservation(
        TcpQueueReservation &reservation, Token published_token) const;
    void abortTcpQueueReservation(
        TcpQueueReservation &reservation,
        TfeReservationAbortReason reason) const;
    TensorFrontEndAcceptResp reject(
        const TensorFrontEndTcpReq &req, LpuErrorCode error) const;

    std::string frontendName;
    CompletionTable &completionTable;
};

} // namespace gem5::lpu

#endif // __LPU_FRONTEND_TENSOR_FRONTEND_HH__
