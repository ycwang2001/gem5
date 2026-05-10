#ifndef __LPU_TCP_TCP_TRANSFORM_HH__
#define __LPU_TCP_TCP_TRANSFORM_HH__

#include <array>
#include <cstdint>

#include "lpu/common/LpuTypes.hh"
#include "lpu/mem/SmemSubsystem.hh"
#include "lpu/sched/TensorScheduler.hh"

namespace gem5::lpu
{

struct TcpBeat
{
    uint64_t beatId = 0;
    Token token;
    TcpDirection dir = TcpDirection::SmemToTmem;
    uint32_t smemAddr = 0;
    TAddr taddr;
    uint32_t tmemOffset = 0;
    uint16_t elements = 0;
    uint16_t sourceBytes = 0;
    uint16_t destBytes = 0;
    LayoutRow sourceLayoutRow;
    LayoutRow destLayoutRow;
    std::array<uint8_t, 512> sourcePayload = {};
    std::array<uint8_t, 512> destPayload = {};
    DebugId debugId;
    uint32_t attempt = 0;
};

struct TcpTransformRequest
{
    LpuReqHeader header;
    TcpDescriptorSnapshot desc;
    TcpBeat beat;
    PayloadOwnership ownership = PayloadOwnership::CopiedBytes;
};

struct TcpTransformResponse
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::DoneOk;
    LpuErrorCode error = LpuErrorCode::None;
    uint16_t destBytes = 0;
    std::array<uint8_t, 512> destPayload = {};
};

class TcpTransformUnit
{
  public:
    LpuStatus transform(const TcpTransformRequest &req,
                        TcpTransformResponse &resp) const;

    static uint16_t bytesPerElement(TcpDType dtype);
    static bool packModeLegal(TcpDirection dir, TcpPackMode mode);
    static bool descriptorTupleLegal(const TcpDescriptorSnapshot &desc);
    static uint32_t totalSourceBytes(const TcpDescriptorSnapshot &desc);
    static uint32_t totalDestBytes(const TcpDescriptorSnapshot &desc);
};

} // namespace gem5::lpu

#endif // __LPU_TCP_TCP_TRANSFORM_HH__
