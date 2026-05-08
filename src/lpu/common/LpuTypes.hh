#ifndef __LPU_COMMON_LPU_TYPES_HH__
#define __LPU_COMMON_LPU_TYPES_HH__

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "base/types.hh"
#include "cpu/inst_seq.hh"

namespace gem5::lpu
{

enum class LpuTickPhase : uint8_t
{
    Evaluate,
    CommitTick
};

enum class LpuStatus : uint8_t
{
    Accept,
    Stall,
    Replay,
    Reject,
    DoneOk,
    DoneErr
};

enum class PayloadOwnership : uint8_t
{
    BorrowedReadOnly,
    CopiedBytes,
    MovedBytes,
    SharedStableHandle
};

enum class PayloadLifetime : uint8_t
{
    EvaluateOnly,
    UntilAcceptCommit,
    UntilTerminal,
    CheckpointStable
};

enum class LpuBackpressureClass : uint8_t
{
    None,
    QueueFull,
    CreditUnavailable,
    ArbitrationLost,
    RetryAfterTick,
    DrainBlocked,
    PeerPortBlocked
};

enum class LpuErrorCode : uint8_t
{
    None,
    InvalidDescriptor,
    UnsupportedOpcode,
    UnsupportedShape,
    StaleToken,
    StaleTAddr,
    ProtectionFault,
    BoundsFault,
    AsyncRuntimeFault,
    InternalInvariant
};

struct DebugId
{
    ThreadID tid = InvalidThreadID;
    InstSeqNum seqNum = 0;
    uint64_t tokenBits = 0;
    uint64_t descriptorId = 0;
    uint32_t moduleId = 0;
};

struct RobKey
{
    ThreadID tid = InvalidThreadID;
    InstSeqNum seqNum = 0;

    bool operator==(const RobKey &that) const
    {
        return tid == that.tid && seqNum == that.seqNum;
    }
};

struct RobKeyHash
{
    std::size_t operator()(const RobKey &key) const
    {
        const auto tid_hash = std::hash<ThreadID>{}(key.tid);
        const auto seq_hash = std::hash<InstSeqNum>{}(key.seqNum);
        return tid_hash ^ (seq_hash + 0x9e3779b9 + (tid_hash << 6) +
                           (tid_hash >> 2));
    }
};

struct LpuReqHeader
{
    const char *sourceModule = nullptr;
    const char *destModule = nullptr;
    PayloadLifetime lifetime = PayloadLifetime::EvaluateOnly;
    PayloadOwnership ownership = PayloadOwnership::BorrowedReadOnly;
    const char *copyMovePolicy = "borrow";
    Tick readyTick = 0;
    Tick deadlineTick = 0;
    ThreadID tid = InvalidThreadID;
    ContextID contextId = InvalidContextID;
    InstSeqNum seqNum = 0;
    DebugId debugId;
    LpuBackpressureClass backpressure = LpuBackpressureClass::None;
};

struct LpuByteView
{
    const uint8_t *data = nullptr;
    std::size_t size = 0;
};

struct LpuPayload
{
    LpuByteView borrowedBytes;
    std::vector<uint8_t> ownedBytes;
    uint64_t typedHandle = 0;
    uint32_t typedPayloadKind = 0;
};

struct LpuRespHeader
{
    const char *sourceModule = nullptr;
    const char *destModule = nullptr;
    PayloadLifetime lifetime = PayloadLifetime::EvaluateOnly;
    PayloadOwnership ownership = PayloadOwnership::BorrowedReadOnly;
    const char *copyMovePolicy = "borrow";
    Tick readyTick = 0;
    Tick retryAfter = 0;
    ThreadID tid = InvalidThreadID;
    ContextID contextId = InvalidContextID;
    InstSeqNum seqNum = 0;
    DebugId debugId;
    LpuStatus status = LpuStatus::Reject;
    LpuErrorCode error = LpuErrorCode::None;
    LpuBackpressureClass backpressure = LpuBackpressureClass::None;
};

struct LpuReq
{
    LpuReqHeader header;
    LpuPayload payload;
};

struct LpuResp
{
    LpuRespHeader header;
    LpuPayload payload;
};

} // namespace gem5::lpu

#endif // __LPU_COMMON_LPU_TYPES_HH__
