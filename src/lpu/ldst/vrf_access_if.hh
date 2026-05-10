#ifndef __LPU_LDST_VRF_ACCESS_IF_HH__
#define __LPU_LDST_VRF_ACCESS_IF_HH__

#include <cstdint>
#include <map>
#include <vector>

#include "base/types.hh"
#include "lpu/common/LpuTypes.hh"
#include "lpu/state/reg_group_scoreboard.hh"
#include "lpu/state/token.hh"

namespace gem5::lpu
{

enum class LdstDirection : uint8_t
{
    TmemToVrf,
    VrfToTmem
};

enum class LdstRedOp : uint8_t
{
    None,
    Min,
    Max
};

enum class LdstPackMode : uint8_t
{
    None,
    Pack2x16To32,
    Unpack32To2x16
};

enum class LdstDType : uint8_t
{
    U8,
    U16,
    U32,
    U64
};

enum class LdstLaneOrder : uint8_t
{
    Linear,
    Reverse
};

struct VrfPayloadSchema
{
    uint16_t vbase = 0;
    uint16_t firstReg = 0;
    uint16_t regCount = 0;
    uint16_t elemCount = 0;
    LdstDType dtype = LdstDType::U8;
    LdstLaneOrder laneOrder = LdstLaneOrder::Linear;
    uint16_t bytesPerElement = 1;
    uint16_t vlenBytes = 0;
    bool zeroFillInactiveTail = true;
};

struct VrfReadPayload
{
    VrfPayloadSchema schema;
    std::vector<uint8_t> bytes;
    PayloadOwnership ownership = PayloadOwnership::CopiedBytes;
    DebugId debugId;
};

struct VrfWritePayload
{
    VrfPayloadSchema schema;
    std::vector<uint8_t> bytes;
    std::vector<bool> elementValid;
    PayloadOwnership ownership = PayloadOwnership::CopiedBytes;
    DebugId debugId;
};

struct VrfReadReq
{
    LpuReqHeader header;
    Token token;
    VrfPayloadSchema schema;
    RegGroupReservation reservation;
    DebugId debugId;
};

struct VrfWriteReq
{
    LpuReqHeader header;
    Token token;
    VrfPayloadSchema schema;
    RegGroupReservation reservation;
    DebugId debugId;
};

struct VrfWriteToken
{
    LpuReqHeader header;
    Token token;
    RegGroupReservation reservation;
    uint64_t writeSeq = 0;
    DebugId debugId;
};

class VrfAccessIf
{
  public:
    virtual ~VrfAccessIf();

    virtual LpuStatus readGroup(
        const VrfReadReq &req, VrfReadPayload &payload) = 0;
    virtual LpuStatus writeGroup(
        const VrfWriteReq &req, const VrfWritePayload &payload,
        VrfWriteToken &write_token) = 0;
    virtual bool writeVisible(const VrfWriteToken &token) const = 0;
};

class SimpleVrfAccess : public VrfAccessIf
{
  public:
    explicit SimpleVrfAccess(uint16_t default_vlen_bytes);

    LpuStatus readGroup(
        const VrfReadReq &req, VrfReadPayload &payload) override;
    LpuStatus writeGroup(
        const VrfWriteReq &req, const VrfWritePayload &payload,
        VrfWriteToken &write_token) override;
    bool writeVisible(const VrfWriteToken &token) const override;

    void setRegBytes(uint16_t reg, const std::vector<uint8_t> &bytes);
    std::vector<uint8_t> regBytes(uint16_t reg) const;
    uint64_t writeCount() const { return nextWriteSeq - 1; }

  private:
    uint16_t vlenBytesFor(const VrfPayloadSchema &schema) const;
    static bool validSchema(const VrfPayloadSchema &schema);

    uint16_t defaultVlenBytes;
    std::map<uint16_t, std::vector<uint8_t>> regs;
    uint64_t nextWriteSeq = 1;
};

uint16_t ldstBytesPerElement(LdstDType dtype);
std::size_t vrfPayloadBytes(const VrfPayloadSchema &schema);

} // namespace gem5::lpu

#endif // __LPU_LDST_VRF_ACCESS_IF_HH__
