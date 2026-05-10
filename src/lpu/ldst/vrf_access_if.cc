#include "lpu/ldst/vrf_access_if.hh"

#include <algorithm>

namespace gem5::lpu
{

VrfAccessIf::~VrfAccessIf() = default;

uint16_t
ldstBytesPerElement(LdstDType dtype)
{
    switch (dtype) {
      case LdstDType::U8:
        return 1;
      case LdstDType::U16:
        return 2;
      case LdstDType::U32:
        return 4;
      case LdstDType::U64:
        return 8;
    }
    return 0;
}

std::size_t
vrfPayloadBytes(const VrfPayloadSchema &schema)
{
    return static_cast<std::size_t>(schema.regCount) *
        static_cast<std::size_t>(schema.vlenBytes);
}

SimpleVrfAccess::SimpleVrfAccess(uint16_t default_vlen_bytes)
    : defaultVlenBytes(default_vlen_bytes)
{
}

bool
SimpleVrfAccess::validSchema(const VrfPayloadSchema &schema)
{
    return schema.firstReg < 32 && schema.regCount != 0 &&
        schema.firstReg + schema.regCount <= 32 &&
        schema.bytesPerElement != 0 && schema.vlenBytes != 0;
}

uint16_t
SimpleVrfAccess::vlenBytesFor(const VrfPayloadSchema &schema) const
{
    return schema.vlenBytes == 0 ? defaultVlenBytes : schema.vlenBytes;
}

void
SimpleVrfAccess::setRegBytes(uint16_t reg, const std::vector<uint8_t> &bytes)
{
    regs[reg] = bytes;
}

std::vector<uint8_t>
SimpleVrfAccess::regBytes(uint16_t reg) const
{
    const auto it = regs.find(reg);
    if (it == regs.end()) {
        return std::vector<uint8_t>(defaultVlenBytes, 0);
    }
    return it->second;
}

LpuStatus
SimpleVrfAccess::readGroup(const VrfReadReq &req, VrfReadPayload &payload)
{
    auto schema = req.schema;
    schema.vlenBytes = vlenBytesFor(schema);
    if (!validSchema(schema)) {
        return LpuStatus::Reject;
    }

    payload = VrfReadPayload{};
    payload.schema = schema;
    payload.debugId = req.debugId;
    payload.bytes.resize(vrfPayloadBytes(schema), 0);

    for (uint16_t r = 0; r < schema.regCount; ++r) {
        const uint16_t reg = schema.firstReg + r;
        auto src = regBytes(reg);
        if (src.size() < schema.vlenBytes) {
            src.resize(schema.vlenBytes, 0);
        }
        std::copy_n(
            src.begin(), schema.vlenBytes,
            payload.bytes.begin() +
                static_cast<std::size_t>(r) * schema.vlenBytes);
    }
    return LpuStatus::Accept;
}

LpuStatus
SimpleVrfAccess::writeGroup(
    const VrfWriteReq &req, const VrfWritePayload &payload,
    VrfWriteToken &write_token)
{
    auto schema = req.schema;
    schema.vlenBytes = vlenBytesFor(schema);
    if (!validSchema(schema) || payload.bytes.size() < vrfPayloadBytes(schema)) {
        return LpuStatus::Reject;
    }

    for (uint16_t r = 0; r < schema.regCount; ++r) {
        const auto offset = static_cast<std::size_t>(r) * schema.vlenBytes;
        std::vector<uint8_t> bytes(
            payload.bytes.begin() + offset,
            payload.bytes.begin() + offset + schema.vlenBytes);
        regs[schema.firstReg + r] = std::move(bytes);
    }

    write_token.header = req.header;
    write_token.token = req.token;
    write_token.reservation = req.reservation;
    write_token.writeSeq = nextWriteSeq++;
    write_token.debugId = req.debugId;
    return LpuStatus::Accept;
}

bool
SimpleVrfAccess::writeVisible(const VrfWriteToken &token) const
{
    return token.writeSeq != 0 && token.writeSeq < nextWriteSeq;
}

} // namespace gem5::lpu
