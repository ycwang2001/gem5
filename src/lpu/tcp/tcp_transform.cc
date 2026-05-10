#include "lpu/tcp/tcp_transform.hh"

#include <algorithm>

namespace gem5::lpu
{

namespace
{

constexpr uint16_t maxPayloadBytes = 512;

uint16_t
logicalLane(
    const TcpDescriptorSnapshot &desc, uint16_t elem, uint16_t elem_bytes)
{
    if (desc.swizzleMode == SwizzleMode::Power2Xor16 && elem_bytes != 0) {
        const uint16_t elems_per_atom = std::max<uint16_t>(
            1, desc.atomSizeBytes / elem_bytes);
        const uint16_t atom = elem / elems_per_atom;
        const uint16_t lane = elem % elems_per_atom;
        return atom * elems_per_atom + (lane ^ 1U);
    }
    if (desc.swizzleMode == SwizzleMode::ChunkPhase12) {
        return (elem % 2) == 0 ? elem / 2 :
            static_cast<uint16_t>((desc.elemCount + 1) / 2 + elem / 2);
    }
    return elem;
}

uint16_t
transposeLane(const TcpDescriptorSnapshot &desc, uint16_t elem)
{
    if (!desc.transposeEnable || desc.halfSplitOffset == 0 ||
        desc.halfSplitOffset >= desc.elemCount ||
        (desc.elemCount % desc.halfSplitOffset) != 0) {
        return elem;
    }
    const uint16_t cols = desc.halfSplitOffset;
    const uint16_t rows = desc.elemCount / cols;
    return static_cast<uint16_t>((elem % cols) * rows + elem / cols);
}

} // namespace

uint16_t
TcpTransformUnit::bytesPerElement(TcpDType dtype)
{
    switch (dtype) {
      case TcpDType::U8:
        return 1;
      case TcpDType::U16:
        return 2;
      case TcpDType::U32:
        return 4;
      case TcpDType::U64:
        return 8;
    }
    return 0;
}

bool
TcpTransformUnit::packModeLegal(TcpDirection dir, TcpPackMode mode)
{
    switch (mode) {
      case TcpPackMode::None:
        return true;
      case TcpPackMode::Pack2x16To32:
        return dir == TcpDirection::SmemToTmem;
      case TcpPackMode::Unpack32To2x16:
        return dir == TcpDirection::TmemToSmem;
    }
    return false;
}

uint32_t
TcpTransformUnit::totalSourceBytes(const TcpDescriptorSnapshot &desc)
{
    const auto elem_bytes = bytesPerElement(desc.dtype);
    const uint32_t elems = desc.elemCount;
    if (desc.packMode == TcpPackMode::Unpack32To2x16) {
        return (elems / 2U) * 4U;
    }
    return elems * elem_bytes;
}

uint32_t
TcpTransformUnit::totalDestBytes(const TcpDescriptorSnapshot &desc)
{
    const auto elem_bytes = bytesPerElement(desc.dtype);
    const uint32_t elems = desc.elemCount;
    if (desc.packMode == TcpPackMode::Pack2x16To32) {
        return (elems / 2U) * 4U;
    }
    if (desc.packMode == TcpPackMode::Unpack32To2x16) {
        return elems * 2U;
    }
    return elems * elem_bytes;
}

bool
TcpTransformUnit::descriptorTupleLegal(const TcpDescriptorSnapshot &desc)
{
    const uint16_t elem_bytes = bytesPerElement(desc.dtype);
    if (elem_bytes == 0 || desc.elemCount == 0 || desc.repeatCount != 1 ||
        desc.elemCount > 256 || desc.atomSizeBytes == 0 ||
        !packModeLegal(desc.dir, desc.packMode) ||
        totalSourceBytes(desc) > maxPayloadBytes ||
        totalDestBytes(desc) > maxPayloadBytes) {
        return false;
    }
    if (desc.packMode == TcpPackMode::Pack2x16To32 &&
        (desc.dtype != TcpDType::U16 || (desc.elemCount % 2) != 0)) {
        return false;
    }
    if (desc.packMode == TcpPackMode::Unpack32To2x16 &&
        (desc.dtype != TcpDType::U16 || (desc.elemCount % 2) != 0)) {
        return false;
    }
    if (desc.splitEnable) {
        return false;
    }
    if (desc.transposeEnable &&
        (desc.halfSplitOffset == 0 ||
         desc.halfSplitOffset >= desc.elemCount ||
         (desc.elemCount % desc.halfSplitOffset) != 0)) {
        return false;
    }
    if (desc.layoutKind != LayoutKind::Normal &&
        desc.layoutKind != LayoutKind::RightRowChunkSwizzled) {
        return false;
    }
    if (desc.packetMode != PacketMode::Linear &&
        desc.packetMode != PacketMode::Packet256B &&
        desc.packetMode != PacketMode::Packet192B) {
        return false;
    }
    return true;
}

LpuStatus
TcpTransformUnit::transform(
    const TcpTransformRequest &req, TcpTransformResponse &resp) const
{
    resp = TcpTransformResponse{};
    resp.header.sourceModule = "TcpTransformUnit";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::DoneOk;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.header.ownership = PayloadOwnership::CopiedBytes;
    resp.header.lifetime = PayloadLifetime::UntilTerminal;

    if (!descriptorTupleLegal(req.desc)) {
        resp.status = LpuStatus::DoneErr;
        resp.header.status = LpuStatus::DoneErr;
        resp.error = LpuErrorCode::UnsupportedShape;
        resp.header.error = resp.error;
        return resp.status;
    }

    const uint16_t elem_bytes = bytesPerElement(req.desc.dtype);
    resp.destBytes = static_cast<uint16_t>(totalDestBytes(req.desc));

    if (req.desc.packMode == TcpPackMode::Pack2x16To32) {
        for (uint16_t elem = 0; elem < req.desc.elemCount; elem += 2) {
            const uint16_t first = transposeLane(
                req.desc, logicalLane(req.desc, elem, elem_bytes));
            const uint16_t second = transposeLane(
                req.desc, logicalLane(req.desc, elem + 1, elem_bytes));
            const uint16_t src0 = first * elem_bytes;
            const uint16_t src1 = second * elem_bytes;
            const uint16_t dst = (elem / 2) * 4;
            std::copy_n(&req.beat.sourcePayload[src0], 2,
                        &resp.destPayload[dst]);
            std::copy_n(&req.beat.sourcePayload[src1], 2,
                        &resp.destPayload[dst + 2]);
        }
        return resp.status;
    }

    if (req.desc.packMode == TcpPackMode::Unpack32To2x16) {
        for (uint16_t elem = 0; elem < req.desc.elemCount; elem += 2) {
            const uint16_t group = elem / 2;
            const uint16_t logical = transposeLane(
                req.desc, logicalLane(req.desc, group, elem_bytes));
            const uint16_t src = logical * 4;
            const uint16_t dst = elem * 2;
            std::copy_n(&req.beat.sourcePayload[src], 4,
                        &resp.destPayload[dst]);
        }
        return resp.status;
    }

    for (uint16_t elem = 0; elem < req.desc.elemCount; ++elem) {
        const uint16_t logical = transposeLane(
            req.desc, logicalLane(req.desc, elem, elem_bytes));
        const uint16_t src = logical * elem_bytes;
        const uint16_t dst = elem * elem_bytes;
        std::copy_n(&req.beat.sourcePayload[src], elem_bytes,
                    &resp.destPayload[dst]);
    }
    return resp.status;
}

} // namespace gem5::lpu
