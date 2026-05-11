#include "lpu/mem/SmemSubsystem.hh"

#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/LpuSMEM.hh"
#include "sim/core.hh"

namespace gem5::lpu
{

namespace
{

constexpr uint64_t
bitFor(unsigned index)
{
    return 1ULL << index;
}

uint64_t
layoutRowToInt(LayoutRowId row)
{
    return static_cast<uint64_t>(row);
}

LayoutRowId
layoutRowFromInt(uint64_t value)
{
    switch (value) {
      case static_cast<uint64_t>(LayoutRowId::TdmaG2SLinear):
        return LayoutRowId::TdmaG2SLinear;
      case static_cast<uint64_t>(LayoutRowId::TdmaG2SPower2Xor16):
        return LayoutRowId::TdmaG2SPower2Xor16;
      case static_cast<uint64_t>(LayoutRowId::TdmaG2SChunkPhase12):
        return LayoutRowId::TdmaG2SChunkPhase12;
      default:
        return LayoutRowId::Invalid;
    }
}

const char *
clientName(SramClientId client)
{
    switch (client) {
      case SramClientId::CpuLoadStore:
        return "CpuLoadStore";
      case SramClientId::DescriptorFetch:
        return "DescriptorFetch";
      case SramClientId::DmaEngine:
        return "DmaEngine";
      case SramClientId::TcpEngine:
        return "TcpEngine";
      case SramClientId::MmaARefill:
        return "MmaARefill";
      case SramClientId::MmaBRefill:
        return "MmaBRefill";
      case SramClientId::BackendUnitTest:
        return "BackendUnitTest";
      case SramClientId::NumClients:
        break;
    }
    return "Invalid";
}

const char *
rejectReasonName(SramRejectReason reason)
{
    switch (reason) {
      case SramRejectReason::None:
        return "None";
      case SramRejectReason::LayoutInvalid:
        return "LayoutInvalid";
      case SramRejectReason::BoundsFault:
        return "BoundsFault";
      case SramRejectReason::ProtectionFault:
        return "ProtectionFault";
      case SramRejectReason::UnsupportedCpuPacket:
        return "UnsupportedCpuPacket";
      case SramRejectReason::InternalInvariant:
        return "InternalInvariant";
      case SramRejectReason::NumReasons:
        break;
    }
    return "Invalid";
}

const char *
replayReasonName(SramReplayReason reason)
{
    switch (reason) {
      case SramReplayReason::None:
        return "None";
      case SramReplayReason::SameCycleSameBankGroup:
        return "SameCycleSameBankGroup";
      case SramReplayReason::BankPhaseConflict:
        return "BankPhaseConflict";
      case SramReplayReason::PartialWriteMaskConflict:
        return "PartialWriteMaskConflict";
      case SramReplayReason::NumReasons:
        break;
    }
    return "Invalid";
}

const char *
stallReasonName(SramStallReason reason)
{
    switch (reason) {
      case SramStallReason::None:
        return "None";
      case SramStallReason::IngressWindowClosed:
        return "IngressWindowClosed";
      case SramStallReason::BankGroupFifoFull:
        return "BankGroupFifoFull";
      case SramStallReason::DescriptorFenceDrainActive:
        return "DescriptorFenceDrainActive";
      case SramStallReason::CpuRetryBlocked:
        return "CpuRetryBlocked";
      case SramStallReason::DrainInProgress:
        return "DrainInProgress";
      case SramStallReason::NumReasons:
        break;
    }
    return "Invalid";
}

} // namespace

LayoutRow
smemLinearLayoutRow()
{
    LayoutRow row;
    row.layoutRowId = LayoutRowId::TdmaG2SLinear;
    row.layoutKind = LayoutKind::Normal;
    row.swizzleMode = SwizzleMode::Linear;
    row.packetMode = PacketMode::Linear;
    row.packetPhaseMode = PacketPhaseMode::None;
    row.schedulePhase = 0;
    row.atomSizeBytes = 1;
    row.rowBytes = 256;
    row.rowStride = 256;
    row.panelStride = 0;
    row.affectsSourceContract = false;
    row.affectsBeatization = false;
    row.affectsSinkLayout = true;
    return row;
}

LayoutRow
smemPower2Xor16LayoutRow(uint16_t row_bytes, uint32_t row_stride)
{
    LayoutRow row;
    row.layoutRowId = LayoutRowId::TdmaG2SPower2Xor16;
    row.layoutKind = LayoutKind::RightRowChunkSwizzled;
    row.swizzleMode = SwizzleMode::Power2Xor16;
    row.packetMode = PacketMode::Packet256B;
    row.packetPhaseMode = PacketPhaseMode::None;
    row.schedulePhase = 0;
    row.atomSizeBytes = 16;
    row.rowBytes = row_bytes;
    row.rowStride = row_stride;
    row.panelStride = 0;
    row.affectsSourceContract = true;
    row.affectsBeatization = true;
    row.affectsSinkLayout = true;
    return row;
}

LayoutRow
smemChunkPhase12LayoutRow(uint16_t row_bytes, uint32_t row_stride)
{
    LayoutRow row;
    row.layoutRowId = LayoutRowId::TdmaG2SChunkPhase12;
    row.layoutKind = LayoutKind::RightRowChunkSwizzled;
    row.swizzleMode = SwizzleMode::ChunkPhase12;
    row.packetMode = PacketMode::Packet192B;
    row.packetPhaseMode = PacketPhaseMode::Phase12;
    row.schedulePhase = 0;
    row.atomSizeBytes = 16;
    row.rowBytes = row_bytes;
    row.rowStride = row_stride;
    row.panelStride = 0;
    row.affectsSourceContract = true;
    row.affectsBeatization = true;
    row.affectsSinkLayout = true;
    return row;
}

SmemSubsystem::SmemStats::SmemStats(statistics::Group *parent)
    : statistics::Group(parent, "smemLocal"),
      ADD_STAT(reqAccepts, statistics::units::Count::get(),
               "Accepted SMEM SRAM requests"),
      reqRejectsByReason(this, "reqRejectsByReason",
                         statistics::units::Count::get(),
                         "SMEM request-entry rejects by reason"),
      reqReplaysByReason(this, "reqReplaysByReason",
                         statistics::units::Count::get(),
                         "SMEM request replays by reason"),
      reqStallsByReason(this, "reqStallsByReason",
                        statistics::units::Count::get(),
                        "SMEM request stalls by reason"),
      ADD_STAT(respDoneOk, statistics::units::Count::get(),
               "SMEM response completions with DoneOk"),
      ADD_STAT(respDoneErr, statistics::units::Count::get(),
               "SMEM response completions with DoneErr"),
      bytesReadByClient(this, "bytesReadByClient",
                        statistics::units::Byte::get(),
                        "SMEM read payload bytes by client"),
      bytesWrittenByClient(this, "bytesWrittenByClient",
                           statistics::units::Byte::get(),
                           "SMEM committed write payload bytes by client"),
      ADD_STAT(cpuLoadBytes, statistics::units::Byte::get(),
               "CPU port read bytes accepted"),
      ADD_STAT(cpuStoreBytes, statistics::units::Byte::get(),
               "CPU port write bytes committed"),
      ADD_STAT(descriptorFetchBytes, statistics::units::Byte::get(),
               "Descriptor fetch bytes completed from canonical SMEM bytes"),
      ADD_STAT(tfenceDescDrains, statistics::units::Count::get(),
               "tfence.desc drain operations completed"),
      ADD_STAT(peakCleanAccepts, statistics::units::Count::get(),
               "Accepted SMEM requests classified as peak clean"),
      ADD_STAT(slowPathAccepts, statistics::units::Count::get(),
               "Accepted legal SMEM requests classified as slow path")
{
    reqRejectsByReason.init(numRejectReasons);
    reqRejectsByReason.subname(
        static_cast<unsigned>(SramRejectReason::None), "None");
    reqRejectsByReason.subname(
        static_cast<unsigned>(SramRejectReason::LayoutInvalid),
        "LayoutInvalid");
    reqRejectsByReason.subname(
        static_cast<unsigned>(SramRejectReason::BoundsFault), "BoundsFault");
    reqRejectsByReason.subname(
        static_cast<unsigned>(SramRejectReason::ProtectionFault),
        "ProtectionFault");
    reqRejectsByReason.subname(
        static_cast<unsigned>(SramRejectReason::UnsupportedCpuPacket),
        "UnsupportedCpuPacket");
    reqRejectsByReason.subname(
        static_cast<unsigned>(SramRejectReason::InternalInvariant),
        "InternalInvariant");

    reqReplaysByReason.init(numReplayReasons);
    reqReplaysByReason.subname(
        static_cast<unsigned>(SramReplayReason::None), "None");
    reqReplaysByReason.subname(
        static_cast<unsigned>(SramReplayReason::SameCycleSameBankGroup),
        "SameCycleSameBankGroup");
    reqReplaysByReason.subname(
        static_cast<unsigned>(SramReplayReason::BankPhaseConflict),
        "BankPhaseConflict");
    reqReplaysByReason.subname(
        static_cast<unsigned>(SramReplayReason::PartialWriteMaskConflict),
        "PartialWriteMaskConflict");

    reqStallsByReason.init(numStallReasons);
    reqStallsByReason.subname(
        static_cast<unsigned>(SramStallReason::None), "None");
    reqStallsByReason.subname(
        static_cast<unsigned>(SramStallReason::IngressWindowClosed),
        "IngressWindowClosed");
    reqStallsByReason.subname(
        static_cast<unsigned>(SramStallReason::BankGroupFifoFull),
        "BankGroupFifoFull");
    reqStallsByReason.subname(
        static_cast<unsigned>(SramStallReason::DescriptorFenceDrainActive),
        "DescriptorFenceDrainActive");
    reqStallsByReason.subname(
        static_cast<unsigned>(SramStallReason::CpuRetryBlocked),
        "CpuRetryBlocked");
    reqStallsByReason.subname(
        static_cast<unsigned>(SramStallReason::DrainInProgress),
        "DrainInProgress");

    bytesReadByClient.init(numClients);
    bytesWrittenByClient.init(numClients);
    for (unsigned i = 0; i < numClients; ++i) {
        const auto client = static_cast<SramClientId>(i);
        bytesReadByClient.subname(i, clientName(client));
        bytesWrittenByClient.subname(i, clientName(client));
    }
}

SmemSubsystem::SmemSubsystem(
    const std::string &name, Addr base, uint64_t size,
    statistics::Group *stats_parent)
    : subsystemName(name),
      smemBase(base),
      smemSize(size),
      bytes(size, 0),
      stats(stats_parent)
{
    fatal_if(size != capacityBytes,
             "%s requires 256KiB SMEM size, got %llu\n",
             subsystemName.c_str(), static_cast<unsigned long long>(size));
}

AddrRange
SmemSubsystem::addrRange() const
{
    return RangeSize(smemBase, smemSize);
}

void
SmemSubsystem::setSharedStats(LpuStatsRoot *stats_root)
{
    sharedStats = stats_root;
}

bool
SmemSubsystem::contains(Addr addr, uint64_t size) const
{
    if (size == 0 || addr < smemBase) {
        return false;
    }

    const Addr offset = addr - smemBase;
    return offset <= smemSize && size <= smemSize - offset;
}

bool
SmemSubsystem::containsLocal(Addr local_addr, uint64_t size) const
{
    return size != 0 && local_addr <= smemSize &&
        size <= smemSize - local_addr;
}

Addr
SmemSubsystem::localOffset(Addr addr) const
{
    return addr - smemBase;
}

uint64_t
SmemSubsystem::clientIndex(SramClientId client) const
{
    const auto index = static_cast<uint64_t>(client);
    fatal_if(index >= numClients, "%s invalid SMEM client id %llu\n",
             subsystemName.c_str(), static_cast<unsigned long long>(index));
    return index;
}

bool
SmemSubsystem::layoutSupported(const LayoutRow &row) const
{
    const auto linear = smemLinearLayoutRow();
    if (row.layoutRowId == LayoutRowId::TdmaG2SLinear) {
        return row.layoutKind == linear.layoutKind &&
            row.swizzleMode == linear.swizzleMode &&
            row.packetMode == linear.packetMode &&
            row.packetPhaseMode == linear.packetPhaseMode &&
            row.schedulePhase == linear.schedulePhase &&
            row.atomSizeBytes == linear.atomSizeBytes &&
            row.rowBytes == linear.rowBytes &&
            row.rowStride == linear.rowStride &&
            row.panelStride == linear.panelStride &&
            row.affectsSourceContract == linear.affectsSourceContract &&
            row.affectsBeatization == linear.affectsBeatization &&
            row.affectsSinkLayout == linear.affectsSinkLayout;
    }

    if (row.layoutRowId == LayoutRowId::TdmaG2SPower2Xor16) {
        return row.layoutKind == LayoutKind::RightRowChunkSwizzled &&
            row.swizzleMode == SwizzleMode::Power2Xor16 &&
            row.packetMode == PacketMode::Packet256B &&
            row.packetPhaseMode == PacketPhaseMode::None &&
            row.atomSizeBytes == bankWordBytes &&
            row.rowBytes >= bankWordBytes &&
            row.rowBytes <= maxRequestBytes &&
            row.rowStride >= row.rowBytes &&
            row.rowStride != 0 &&
            (row.rowBytes % bankWordBytes) == 0 &&
            (16 % (row.rowBytes / bankWordBytes)) == 0 &&
            row.panelStride == 0 &&
            row.affectsSourceContract &&
            row.affectsBeatization &&
            row.affectsSinkLayout;
    }

    if (row.layoutRowId == LayoutRowId::TdmaG2SChunkPhase12) {
        return row.layoutKind == LayoutKind::RightRowChunkSwizzled &&
            row.swizzleMode == SwizzleMode::ChunkPhase12 &&
            row.packetMode == PacketMode::Packet192B &&
            row.packetPhaseMode == PacketPhaseMode::Phase12 &&
            row.atomSizeBytes == bankWordBytes &&
            row.rowBytes >= bankWordBytes &&
            row.rowBytes <= 192 &&
            row.rowStride >= row.rowBytes &&
            row.rowStride != 0 &&
            (row.rowBytes % bankWordBytes) == 0 &&
            row.panelStride == 0 &&
            row.affectsSourceContract &&
            row.affectsBeatization &&
            row.affectsSinkLayout;
    }

    return false;
}

bool
SmemSubsystem::projectByte(
    const LayoutRow &row, Addr base_addr, uint16_t logical_byte,
    SramSpanByte &span_byte) const
{
    uint64_t normalized = 0;
    uint8_t container_lane = 0;

    if (row.layoutRowId == LayoutRowId::TdmaG2SLinear) {
        if (base_addr > std::numeric_limits<Addr>::max() - logical_byte) {
            return false;
        }
        normalized = base_addr + logical_byte;
        container_lane = normalized & 0xff;
    } else {
        if (base_addr > std::numeric_limits<Addr>::max() - logical_byte) {
            return false;
        }
        const uint64_t logical_offset = base_addr + logical_byte;
        const uint64_t group_base =
            (logical_offset / bankGroupBytes) * bankGroupBytes;
        if (logical_offset < group_base) {
            return false;
        }

        const uint64_t group_local_offset = logical_offset - group_base;
        const uint64_t row_index = group_local_offset / row.rowStride;
        const uint64_t row_byte = group_local_offset % row.rowStride;
        if (row_byte >= row.rowBytes) {
            return false;
        }

        const uint64_t col_chunk = row_byte / bankWordBytes;
        const uint64_t word_byte = row_byte % bankWordBytes;
        const uint64_t bank_row = group_local_offset / maxRequestBytes;
        const uint64_t row16 = row_index % banksPerGroup;
        uint64_t physical_bank = 0;

        if (row.layoutRowId == LayoutRowId::TdmaG2SPower2Xor16) {
            const uint64_t chunks = row.rowBytes / bankWordBytes;
            if (chunks == 0 || 16 % chunks != 0) {
                return false;
            }
            const uint64_t rotate = 16 / chunks;
            physical_bank = (row16 ^ (col_chunk * rotate)) % banksPerGroup;
        } else if (row.layoutRowId == LayoutRowId::TdmaG2SChunkPhase12) {
            const uint64_t row_phase_12 = ((row16 & 0x3) << 2) | (row16 >> 2);
            const uint64_t chunk_phase_12 = (3 * col_chunk) % banksPerGroup;
            physical_bank = (row_phase_12 + chunk_phase_12) % banksPerGroup;
        } else {
            return false;
        }

        normalized = group_base + bank_row * maxRequestBytes +
            physical_bank * bankWordBytes + word_byte;
        container_lane = logical_byte;
    }

    if (!containsLocal(normalized, 1)) {
        return false;
    }

    const uint64_t group = (normalized >> 17) & 0x1;
    const uint64_t group_offset = normalized & (bankGroupBytes - 1);
    const uint64_t bank = (group_offset >> 4) & 0xf;
    span_byte.containerLane = container_lane;
    span_byte.normalizedAddr = normalized;
    span_byte.bankGroupId = group;
    span_byte.bankInGroup = bank;
    return true;
}

bool
SmemSubsystem::projectRequest(
    const SramPortReq &req, SramSpanProjection &projection) const
{
    if (req.bytes == 0 || req.bytes > maxRequestBytes ||
        !layoutSupported(req.layoutRow)) {
        return false;
    }

    std::array<bool, maxRequestBytes> lanes = {};
    uint8_t bg_mask = 0;
    projection = SramSpanProjection{};
    projection.layoutEntry = req.layoutRow.layoutRowId;
    projection.bytes = req.bytes;

    for (uint16_t i = 0; i < req.bytes; ++i) {
        SramSpanByte span_byte;
        if (!projectByte(req.layoutRow, req.addr, i, span_byte)) {
            return false;
        }
        if (span_byte.containerLane >= maxRequestBytes ||
            lanes[span_byte.containerLane]) {
            return false;
        }
        lanes[span_byte.containerLane] = true;
        projection.byteMap[i] = span_byte;
        bg_mask |= 1 << span_byte.bankGroupId;
    }

    projection.homeBankGroupId = projection.byteMap[0].bankGroupId;
    projection.touchedBankGroupMask = bg_mask;
    projection.singleBankGroup = (bg_mask & (bg_mask - 1)) == 0;
    projection.peakClean = projection.singleBankGroup &&
        req.bytes == maxRequestBytes &&
        req.layoutRow.layoutRowId == LayoutRowId::TdmaG2SLinear &&
        (req.addr % maxRequestBytes) == 0;
    return true;
}

SramAdmission
SmemSubsystem::rejectAdmission(
    const SramPortReq &req, SramRejectReason reason,
    LpuErrorCode error) const
{
    SramAdmission admission;
    admission.header.sourceModule = "SmemSubsystem";
    admission.header.destModule = req.header.sourceModule;
    admission.header.status = LpuStatus::Reject;
    admission.header.error = error;
    admission.header.tid = req.header.tid;
    admission.header.contextId = req.header.contextId;
    admission.header.seqNum = req.header.seqNum;
    admission.header.debugId = req.debugId;
    admission.status = LpuStatus::Reject;
    admission.error = error;
    admission.rejectReason = reason;
    admission.debugId = req.debugId;
    return admission;
}

void
SmemSubsystem::applyRejectStat(SramRejectReason reason)
{
    stats.reqRejectsByReason[static_cast<unsigned>(reason)]++;
}

void
SmemSubsystem::applyReplayStat(SramReplayReason reason)
{
    stats.reqReplaysByReason[static_cast<unsigned>(reason)]++;
}

void
SmemSubsystem::applyStallStat(SramStallReason reason)
{
    stats.reqStallsByReason[static_cast<unsigned>(reason)]++;
}

void
SmemSubsystem::recordSharedAdmission(
    const SramPortReq &req, LpuStatus status, uint16_t reason)
{
    if (sharedStats == nullptr) {
        return;
    }
    sharedStats->recordSramAdmission(
        LpuSramSpace::Smem, static_cast<uint16_t>(req.clientId), status,
        reason, req.bytes, req.debugId, curTick());
}

void
SmemSubsystem::commitCpuSynchronousWrite()
{
    fatal_if(!pendingWrite.valid,
             "%s expected a pending synchronous CPU write\n",
             subsystemName.c_str());
    commitWrite(pendingWrite.req, pendingWrite.projection);
    pendingWrite = PendingWrite{};
    acceptedBankGroupMaskThisTick = 0;
}

SramAdmission
SmemSubsystem::tryAcceptInternal(const SramPortReq &req)
{
    SramSpanProjection projection;
    if (req.bytes == 0 || req.bytes > maxRequestBytes ||
        !layoutSupported(req.layoutRow)) {
        applyRejectStat(SramRejectReason::LayoutInvalid);
        recordSharedAdmission(
            req, LpuStatus::Reject,
            static_cast<uint16_t>(SramRejectReason::LayoutInvalid));
        DPRINTF(LpuSMEM,
                "%s rejects SMEM request layout/shape client=%s addr=%#llx "
                "bytes=%u reason=%s\n",
                subsystemName.c_str(), clientName(req.clientId),
                static_cast<unsigned long long>(req.addr), req.bytes,
                rejectReasonName(SramRejectReason::LayoutInvalid));
        return rejectAdmission(
            req, SramRejectReason::LayoutInvalid,
            LpuErrorCode::InvalidDescriptor);
    }

    if (!projectRequest(req, projection)) {
        applyRejectStat(SramRejectReason::BoundsFault);
        recordSharedAdmission(
            req, LpuStatus::Reject,
            static_cast<uint16_t>(SramRejectReason::BoundsFault));
        DPRINTF(LpuSMEM,
                "%s rejects SMEM request projection client=%s addr=%#llx "
                "bytes=%u reason=%s\n",
                subsystemName.c_str(), clientName(req.clientId),
                static_cast<unsigned long long>(req.addr), req.bytes,
                rejectReasonName(SramRejectReason::BoundsFault));
        return rejectAdmission(
            req, SramRejectReason::BoundsFault, LpuErrorCode::BoundsFault);
    }

    if (acceptedBankGroupMaskThisTick &
        (1 << projection.homeBankGroupId)) {
        applyReplayStat(SramReplayReason::SameCycleSameBankGroup);
        recordSharedAdmission(
            req, LpuStatus::Replay,
            static_cast<uint16_t>(
                SramReplayReason::SameCycleSameBankGroup));
        SramAdmission admission;
        admission.header.sourceModule = "SmemSubsystem";
        admission.header.destModule = req.header.sourceModule;
        admission.header.status = LpuStatus::Replay;
        admission.header.tid = req.header.tid;
        admission.header.contextId = req.header.contextId;
        admission.header.seqNum = req.header.seqNum;
        admission.header.debugId = req.debugId;
        admission.status = LpuStatus::Replay;
        admission.replayReason = SramReplayReason::SameCycleSameBankGroup;
        admission.debugId = req.debugId;
        DPRINTF(LpuSMEM,
                "%s replays SMEM request client=%s addr=%#llx bytes=%u "
                "reason=%s\n",
                subsystemName.c_str(), clientName(req.clientId),
                static_cast<unsigned long long>(req.addr), req.bytes,
                replayReasonName(admission.replayReason));
        return admission;
    }

    if (pendingWrite.valid && req.op == SramOp::Write) {
        applyStallStat(SramStallReason::IngressWindowClosed);
        recordSharedAdmission(
            req, LpuStatus::Stall,
            static_cast<uint16_t>(
                SramStallReason::IngressWindowClosed));
        SramAdmission admission;
        admission.header.sourceModule = "SmemSubsystem";
        admission.header.destModule = req.header.sourceModule;
        admission.header.status = LpuStatus::Stall;
        admission.header.tid = req.header.tid;
        admission.header.contextId = req.header.contextId;
        admission.header.seqNum = req.header.seqNum;
        admission.header.debugId = req.debugId;
        admission.status = LpuStatus::Stall;
        admission.stallReason = SramStallReason::IngressWindowClosed;
        admission.debugId = req.debugId;
        DPRINTF(LpuSMEM,
                "%s stalls SMEM request client=%s addr=%#llx bytes=%u "
                "reason=%s\n",
                subsystemName.c_str(), clientName(req.clientId),
                static_cast<unsigned long long>(req.addr), req.bytes,
                stallReasonName(admission.stallReason));
        return admission;
    }

    acceptedBankGroupMaskThisTick |= 1 << projection.homeBankGroupId;

    SramAdmission admission;
    admission.header.sourceModule = "SmemSubsystem";
    admission.header.destModule = req.header.sourceModule;
    admission.header.status = LpuStatus::Accept;
    admission.header.tid = req.header.tid;
    admission.header.contextId = req.header.contextId;
    admission.header.seqNum = req.header.seqNum;
    admission.header.debugId = req.debugId;
    admission.status = LpuStatus::Accept;
    admission.token.value = nextToken++;
    admission.debugId = req.debugId;

    ++stats.reqAccepts;
    recordSharedAdmission(
        req, LpuStatus::Accept,
        static_cast<uint16_t>(SramRejectReason::None));
    if (projection.peakClean) {
        ++stats.peakCleanAccepts;
    } else {
        ++stats.slowPathAccepts;
    }

    if (req.op == SramOp::Read) {
        enqueueResp(makeResponse(req, projection));
    } else {
        pendingWrite.valid = true;
        pendingWrite.req = req;
        pendingWrite.projection = projection;
    }

    DPRINTF(LpuSMEM,
            "%s accepts SMEM request client=%s op=%s addr=%#llx bytes=%u "
            "home_bg=%u peak_clean=%d token=%llu\n",
            subsystemName.c_str(), clientName(req.clientId),
            req.op == SramOp::Read ? "read" : "write",
            static_cast<unsigned long long>(req.addr), req.bytes,
            projection.homeBankGroupId, projection.peakClean,
            static_cast<unsigned long long>(admission.token.value));
    return admission;
}

SramPortResp
SmemSubsystem::makeResponse(
    const SramPortReq &req, const SramSpanProjection &projection) const
{
    SramPortResp resp;
    resp.header.sourceModule = "SmemSubsystem";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::DoneOk;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.debugId;
    resp.status = LpuStatus::DoneOk;
    resp.bytes = req.bytes;
    resp.clientId = req.clientId;
    resp.projection = projection;
    resp.debugId = req.debugId;

    for (uint16_t i = 0; i < projection.bytes; ++i) {
        const auto &span_byte = projection.byteMap[i];
        resp.readData.data[span_byte.containerLane] =
            bytes[span_byte.normalizedAddr];
    }

    return resp;
}

void
SmemSubsystem::commitWrite(
    const SramPortReq &req, const SramSpanProjection &projection)
{
    for (uint16_t i = 0; i < projection.bytes; ++i) {
        const auto &span_byte = projection.byteMap[i];
        bytes[span_byte.normalizedAddr] =
            req.writeData.data[span_byte.containerLane];
    }

    stats.bytesWrittenByClient[clientIndex(req.clientId)] += req.bytes;
    if (req.clientId == SramClientId::CpuLoadStore) {
        stats.cpuStoreBytes += req.bytes;
    }

    ++traceSeq;
    DPRINTF(LpuSMEM,
            "%s committed SMEM write client=%s addr=%#llx bytes=%u "
            "trace_seq=%llu\n",
            subsystemName.c_str(), clientName(req.clientId),
            static_cast<unsigned long long>(req.addr), req.bytes,
            static_cast<unsigned long long>(traceSeq));
}

void
SmemSubsystem::enqueueResp(SramPortResp &&resp)
{
    const auto client = clientIndex(resp.clientId);
    respFifos[client].push_back(std::move(resp));
    ++stats.respDoneOk;
    stats.bytesReadByClient[client] += respFifos[client].back().bytes;
    if (respFifos[client].back().clientId == SramClientId::CpuLoadStore) {
        stats.cpuLoadBytes += respFifos[client].back().bytes;
    } else if (respFifos[client].back().clientId ==
               SramClientId::DescriptorFetch) {
        stats.descriptorFetchBytes += respFifos[client].back().bytes;
    }
}

bool
SmemSubsystem::respReady(SramClientId client) const
{
    const auto index = static_cast<unsigned>(client);
    return index < numClients && !respFifos[index].empty();
}

std::optional<SramPortResp>
SmemSubsystem::takeResp(SramClientId client)
{
    const auto index = static_cast<unsigned>(client);
    if (index >= numClients || respFifos[index].empty()) {
        return std::nullopt;
    }

    SramPortResp resp = respFifos[index].front();
    respFifos[index].pop_front();
    return resp;
}

SmemSubsystem::PacketAccessResult
SmemSubsystem::serviceCpuRead(PacketPtr pkt)
{
    const auto size = pkt->getSize();
    std::vector<uint8_t> packet_data(size, 0);
    Addr local_addr = localOffset(pkt->getAddr());
    uint32_t copied = 0;

    while (copied < size) {
        const uint32_t lane_window_remaining =
            maxRequestBytes - ((local_addr + copied) & (maxRequestBytes - 1));
        const uint16_t chunk = std::min<uint32_t>(
            std::min<uint32_t>(maxRequestBytes, lane_window_remaining),
            size - copied);
        SramPortReq req;
        req.header.sourceModule = "CpuLoadStore";
        req.header.destModule = "SmemSubsystem";
        req.op = SramOp::Read;
        req.addr = local_addr + copied;
        req.bytes = chunk;
        req.layoutRow = smemLinearLayoutRow();
        req.clientId = SramClientId::CpuLoadStore;

        auto admission = tryAcceptInternal(req);
        if (admission.status != LpuStatus::Accept) {
            return admission.rejectReason == SramRejectReason::BoundsFault ?
                PacketAccessResult::BadAddress :
                PacketAccessResult::BadCommand;
        }
        auto resp = takeResp(SramClientId::CpuLoadStore);
        if (!resp || resp->status != LpuStatus::DoneOk) {
            return PacketAccessResult::BadCommand;
        }

        for (uint16_t i = 0; i < resp->projection.bytes; ++i) {
            const auto &span_byte = resp->projection.byteMap[i];
            packet_data[copied + i] =
                resp->readData.data[span_byte.containerLane];
        }
        copied += chunk;
        acceptedBankGroupMaskThisTick = 0;
    }

    pkt->setData(packet_data.data());
    ++traceSeq;
    return PacketAccessResult::Ok;
}

SmemSubsystem::PacketAccessResult
SmemSubsystem::serviceCpuWrite(PacketPtr pkt)
{
    const auto size = pkt->getSize();
    const uint8_t *packet_data = pkt->getConstPtr<uint8_t>();
    Addr local_addr = localOffset(pkt->getAddr());
    uint32_t copied = 0;

    while (copied < size) {
        const uint32_t lane_window_remaining =
            maxRequestBytes - ((local_addr + copied) & (maxRequestBytes - 1));
        const uint16_t chunk = std::min<uint32_t>(
            std::min<uint32_t>(maxRequestBytes, lane_window_remaining),
            size - copied);
        SramPortReq req;
        req.header.sourceModule = "CpuLoadStore";
        req.header.destModule = "SmemSubsystem";
        req.op = SramOp::Write;
        req.addr = local_addr + copied;
        req.bytes = chunk;
        req.layoutRow = smemLinearLayoutRow();
        req.clientId = SramClientId::CpuLoadStore;
        SramSpanProjection projection;
        if (!projectRequest(req, projection)) {
            return PacketAccessResult::BadAddress;
        }
        for (uint16_t i = 0; i < projection.bytes; ++i) {
            const auto &span_byte = projection.byteMap[i];
            req.writeData.data[span_byte.containerLane] =
                packet_data[copied + i];
        }

        auto admission = tryAcceptInternal(req);
        if (admission.status != LpuStatus::Accept) {
            return admission.rejectReason == SramRejectReason::BoundsFault ?
                PacketAccessResult::BadAddress :
                PacketAccessResult::BadCommand;
        }
        commitCpuSynchronousWrite();
        copied += chunk;
    }

    ++traceSeq;
    return PacketAccessResult::Ok;
}

SmemSubsystem::PacketAccessResult
SmemSubsystem::servicePacket(PacketPtr pkt)
{
    const auto size = pkt->getSize();
    if (!contains(pkt->getAddr(), size)) {
        DPRINTF(LpuSMEM,
                "%s rejects out-of-range CPU packet: %s\n",
                subsystemName.c_str(), pkt->print().c_str());
        return PacketAccessResult::BadAddress;
    }

    if (pkt->isAtomicOp() || pkt->isLLSC() || pkt->isLockedRMW()) {
        DPRINTF(LpuSMEM,
                "%s rejects unsupported atomic/LLSC CPU packet: %s\n",
                subsystemName.c_str(), pkt->print().c_str());
        return PacketAccessResult::BadCommand;
    }

    if (pkt->isRead()) {
        auto result = serviceCpuRead(pkt);
        if (result != PacketAccessResult::Ok) {
            return result;
        }
    } else if (pkt->isWrite()) {
        if (pkt->isMaskedWrite()) {
            DPRINTF(LpuSMEM,
                    "%s rejects masked CPU packet: %s\n",
                    subsystemName.c_str(), pkt->print().c_str());
            return PacketAccessResult::BadCommand;
        }
        auto result = serviceCpuWrite(pkt);
        if (result != PacketAccessResult::Ok) {
            return result;
        }
    } else if (pkt->isClean() || pkt->isInvalidate()) {
        DPRINTF(LpuSMEM, "%s accepts cache-maintenance packet: %s\n",
                subsystemName.c_str(), pkt->print().c_str());
    } else {
        DPRINTF(LpuSMEM,
                "%s rejects unsupported CPU packet: %s\n",
                subsystemName.c_str(), pkt->print().c_str());
        return PacketAccessResult::BadCommand;
    }

    DPRINTF(LpuSMEM, "%s serviced CPU packet bytes=%u addr=%#llx\n",
            subsystemName.c_str(), size,
            static_cast<unsigned long long>(pkt->getAddr()));
    return PacketAccessResult::Ok;
}

void
SmemSubsystem::makeErrorResponse(
    PacketPtr pkt, PacketAccessResult result) const
{
    if (!pkt->needsResponse()) {
        return;
    }

    pkt->makeResponse();
    if (result == PacketAccessResult::BadAddress) {
        pkt->setBadAddress();
    } else if (result == PacketAccessResult::BadCommand) {
        pkt->setBadCommand();
    }
}

Tick
SmemSubsystem::accessCpuPacket(PacketPtr pkt)
{
    const auto result = servicePacket(pkt);
    if (result == PacketAccessResult::Ok) {
        if (pkt->needsResponse()) {
            pkt->makeResponse();
        }
    } else {
        makeErrorResponse(pkt, result);
    }
    return 0;
}

void
SmemSubsystem::accessFunctional(PacketPtr pkt)
{
    const auto result = servicePacket(pkt);
    if (result == PacketAccessResult::Ok) {
        if (pkt->needsResponse()) {
            pkt->makeResponse();
        }
    } else {
        pkt->setFunctionalResponseStatus(false);
    }
}

LpuStatus
SmemSubsystem::readDescriptor(
    Addr desc_addr, std::size_t size, std::vector<uint8_t> &out,
    LpuErrorCode &error, const DebugId &debug_id)
{
    if (size == 0 || size > maxRequestBytes) {
        DPRINTF(LpuSMEM,
                "%s rejects descriptor fetch size=%zu [tid:%u] [sn:%llu]\n",
                subsystemName.c_str(), size, debug_id.tid, debug_id.seqNum);
        error = LpuErrorCode::InvalidDescriptor;
        out.clear();
        return LpuStatus::Reject;
    }

    SramPortReq req;
    req.header.sourceModule = "TensorFrontEnd";
    req.header.destModule = "SmemSubsystem";
    req.header.tid = debug_id.tid;
    req.header.seqNum = debug_id.seqNum;
    req.header.debugId = debug_id;
    req.op = SramOp::Read;
    req.addr = localOffset(desc_addr);
    req.bytes = size;
    req.layoutRow = smemLinearLayoutRow();
    req.clientId = SramClientId::DescriptorFetch;
    req.debugId = debug_id;

    if (!contains(desc_addr, size)) {
        DPRINTF(LpuSMEM,
                "%s rejects descriptor fetch addr=%#llx size=%zu "
                "[tid:%u] [sn:%llu]\n",
                subsystemName.c_str(),
                static_cast<unsigned long long>(desc_addr), size,
                debug_id.tid, debug_id.seqNum);
        error = LpuErrorCode::BoundsFault;
        out.clear();
        return LpuStatus::Reject;
    }

    auto admission = tryAcceptInternal(req);
    if (admission.status != LpuStatus::Accept) {
        error = admission.error;
        out.clear();
        return admission.status;
    }

    auto resp = takeResp(SramClientId::DescriptorFetch);
    fatal_if(!resp || resp->status != LpuStatus::DoneOk,
             "%s accepted descriptor fetch without a DoneOk response\n",
             subsystemName.c_str());

    out.assign(size, 0);
    for (uint16_t i = 0; i < resp->projection.bytes; ++i) {
        const auto &span_byte = resp->projection.byteMap[i];
        out[i] = resp->readData.data[span_byte.containerLane];
    }

    DPRINTF(LpuSMEM,
            "%s descriptor fetch addr=%#llx size=%zu [tid:%u] [sn:%llu]\n",
            subsystemName.c_str(),
            static_cast<unsigned long long>(desc_addr), size,
            debug_id.tid, debug_id.seqNum);
    error = LpuErrorCode::None;
    return LpuStatus::Accept;
}

LpuStatus
SmemSubsystem::beginTfenceDesc(const LpuReqHeader &header)
{
    DPRINTF(LpuSMEM,
            "%s accepts tfence.desc drain marker [tid:%u] [sn:%llu]\n",
            subsystemName.c_str(), header.tid, header.seqNum);
    ++stats.tfenceDescDrains;
    ++traceSeq;
    return LpuStatus::Accept;
}

bool
SmemSubsystem::hasPendingCommit() const
{
    return pendingWrite.valid;
}

void
SmemSubsystem::evaluate()
{
}

void
SmemSubsystem::commitTick()
{
    if (pendingWrite.valid) {
        commitWrite(pendingWrite.req, pendingWrite.projection);
        pendingWrite = PendingWrite{};
    }
    acceptedBankGroupMaskThisTick = 0;
}

DrainState
SmemSubsystem::drain() const
{
    if (pendingWrite.valid) {
        return DrainState::Draining;
    }
    return DrainState::Drained;
}

void
SmemSubsystem::serialize(CheckpointOut &cp) const
{
    paramOut(cp, "smemByteCount", smemSize);
    SERIALIZE_CONTAINER(bytes);
    SERIALIZE_SCALAR(nextToken);
    SERIALIZE_SCALAR(traceSeq);
    uint8_t hasPendingWrite = pendingWrite.valid ? 1 : 0;
    SERIALIZE_SCALAR(hasPendingWrite);
    fatal_if(pendingWrite.valid,
             "%s checkpoint with in-cycle pending SMEM write is not stable\n",
             subsystemName.c_str());

    std::vector<uint64_t> respClientIds;
    std::vector<uint64_t> respStatuses;
    std::vector<uint64_t> respErrors;
    std::vector<uint64_t> respBytes;
    std::vector<uint64_t> respLayoutRows;
    std::vector<uint64_t> respHomeBgs;
    std::vector<uint64_t> respTouchedMasks;
    std::vector<uint64_t> respPeakClean;
    std::vector<uint64_t> respDebugTid;
    std::vector<uint64_t> respDebugSeqNum;
    std::vector<uint64_t> respDebugTokenBits;
    std::vector<uint64_t> respDebugDescriptorIds;
    std::vector<uint64_t> respDebugModuleIds;
    std::vector<uint8_t> respPayloads;
    std::vector<uint64_t> respProjectionAddrs;
    std::vector<uint64_t> respProjectionLanes;
    std::vector<uint64_t> respProjectionBgs;
    std::vector<uint64_t> respProjectionBanks;

    for (unsigned client = 0; client < numClients; ++client) {
        for (const auto &resp : respFifos[client]) {
            respClientIds.push_back(client);
            respStatuses.push_back(static_cast<uint64_t>(resp.status));
            respErrors.push_back(static_cast<uint64_t>(resp.error));
            respBytes.push_back(resp.bytes);
            respLayoutRows.push_back(layoutRowToInt(resp.projection.layoutEntry));
            respHomeBgs.push_back(resp.projection.homeBankGroupId);
            respTouchedMasks.push_back(resp.projection.touchedBankGroupMask);
            respPeakClean.push_back(resp.projection.peakClean ? 1 : 0);
            respDebugTid.push_back(resp.debugId.tid);
            respDebugSeqNum.push_back(resp.debugId.seqNum);
            respDebugTokenBits.push_back(resp.debugId.tokenBits);
            respDebugDescriptorIds.push_back(resp.debugId.descriptorId);
            respDebugModuleIds.push_back(resp.debugId.moduleId);
            respPayloads.insert(respPayloads.end(), resp.readData.data.begin(),
                                resp.readData.data.end());
            for (uint16_t i = 0; i < resp.projection.bytes; ++i) {
                const auto &span_byte = resp.projection.byteMap[i];
                respProjectionAddrs.push_back(span_byte.normalizedAddr);
                respProjectionLanes.push_back(span_byte.containerLane);
                respProjectionBgs.push_back(span_byte.bankGroupId);
                respProjectionBanks.push_back(span_byte.bankInGroup);
            }
        }
    }

    const uint64_t respCount = respClientIds.size();
    paramOut(cp, "smemRespCount", respCount);
    arrayParamOut(cp, "smemRespClientId", respClientIds);
    arrayParamOut(cp, "smemRespStatus", respStatuses);
    arrayParamOut(cp, "smemRespError", respErrors);
    arrayParamOut(cp, "smemRespBytes", respBytes);
    arrayParamOut(cp, "smemRespLayoutRow", respLayoutRows);
    arrayParamOut(cp, "smemRespHomeBg", respHomeBgs);
    arrayParamOut(cp, "smemRespTouchedMask", respTouchedMasks);
    arrayParamOut(cp, "smemRespPeakClean", respPeakClean);
    arrayParamOut(cp, "smemRespDebugTid", respDebugTid);
    arrayParamOut(cp, "smemRespDebugSeqNum", respDebugSeqNum);
    arrayParamOut(cp, "smemRespDebugTokenBits", respDebugTokenBits);
    arrayParamOut(cp, "smemRespDebugDescriptorId", respDebugDescriptorIds);
    arrayParamOut(cp, "smemRespDebugModuleId", respDebugModuleIds);
    arrayParamOut(cp, "smemRespPayload", respPayloads);
    arrayParamOut(cp, "smemRespProjectionAddr", respProjectionAddrs);
    arrayParamOut(cp, "smemRespProjectionLane", respProjectionLanes);
    arrayParamOut(cp, "smemRespProjectionBg", respProjectionBgs);
    arrayParamOut(cp, "smemRespProjectionBank", respProjectionBanks);
}

void
SmemSubsystem::unserialize(CheckpointIn &cp)
{
    uint64_t restored_size = 0;
    paramIn(cp, "smemByteCount", restored_size);
    fatal_if(restored_size != smemSize,
             "%s checkpoint SMEM size mismatch: got %llu expected %llu\n",
             subsystemName.c_str(),
             static_cast<unsigned long long>(restored_size),
             static_cast<unsigned long long>(smemSize));

    UNSERIALIZE_CONTAINER(bytes);
    fatal_if(bytes.size() != smemSize,
             "%s checkpoint SMEM byte array has %zu bytes, expected %llu\n",
             subsystemName.c_str(), bytes.size(),
             static_cast<unsigned long long>(smemSize));
    UNSERIALIZE_SCALAR(nextToken);
    UNSERIALIZE_SCALAR(traceSeq);
    uint8_t hasPendingWrite = 0;
    UNSERIALIZE_SCALAR(hasPendingWrite);
    fatal_if(hasPendingWrite != 0,
             "%s checkpoint restored unstable pending SMEM write\n",
             subsystemName.c_str());

    uint64_t respCount = 0;
    std::vector<uint64_t> respClientIds;
    std::vector<uint64_t> respStatuses;
    std::vector<uint64_t> respErrors;
    std::vector<uint64_t> respBytes;
    std::vector<uint64_t> respLayoutRows;
    std::vector<uint64_t> respHomeBgs;
    std::vector<uint64_t> respTouchedMasks;
    std::vector<uint64_t> respPeakClean;
    std::vector<uint64_t> respDebugTid;
    std::vector<uint64_t> respDebugSeqNum;
    std::vector<uint64_t> respDebugTokenBits;
    std::vector<uint64_t> respDebugDescriptorIds;
    std::vector<uint64_t> respDebugModuleIds;
    std::vector<uint8_t> respPayloads;
    std::vector<uint64_t> respProjectionAddrs;
    std::vector<uint64_t> respProjectionLanes;
    std::vector<uint64_t> respProjectionBgs;
    std::vector<uint64_t> respProjectionBanks;

    paramIn(cp, "smemRespCount", respCount);
    arrayParamIn(cp, "smemRespClientId", respClientIds);
    arrayParamIn(cp, "smemRespStatus", respStatuses);
    arrayParamIn(cp, "smemRespError", respErrors);
    arrayParamIn(cp, "smemRespBytes", respBytes);
    arrayParamIn(cp, "smemRespLayoutRow", respLayoutRows);
    arrayParamIn(cp, "smemRespHomeBg", respHomeBgs);
    arrayParamIn(cp, "smemRespTouchedMask", respTouchedMasks);
    arrayParamIn(cp, "smemRespPeakClean", respPeakClean);
    arrayParamIn(cp, "smemRespDebugTid", respDebugTid);
    arrayParamIn(cp, "smemRespDebugSeqNum", respDebugSeqNum);
    arrayParamIn(cp, "smemRespDebugTokenBits", respDebugTokenBits);
    arrayParamIn(cp, "smemRespDebugDescriptorId", respDebugDescriptorIds);
    arrayParamIn(cp, "smemRespDebugModuleId", respDebugModuleIds);
    arrayParamIn(cp, "smemRespPayload", respPayloads);
    arrayParamIn(cp, "smemRespProjectionAddr", respProjectionAddrs);
    arrayParamIn(cp, "smemRespProjectionLane", respProjectionLanes);
    arrayParamIn(cp, "smemRespProjectionBg", respProjectionBgs);
    arrayParamIn(cp, "smemRespProjectionBank", respProjectionBanks);

    fatal_if(respClientIds.size() != respCount ||
             respStatuses.size() != respCount ||
             respErrors.size() != respCount ||
             respBytes.size() != respCount ||
             respLayoutRows.size() != respCount ||
             respHomeBgs.size() != respCount ||
             respTouchedMasks.size() != respCount ||
             respPeakClean.size() != respCount ||
             respDebugTid.size() != respCount ||
             respDebugSeqNum.size() != respCount ||
             respDebugTokenBits.size() != respCount ||
             respDebugDescriptorIds.size() != respCount ||
             respDebugModuleIds.size() != respCount ||
             respPayloads.size() != respCount * maxRequestBytes,
             "%s checkpoint SMEM response arrays are inconsistent\n",
             subsystemName.c_str());

    uint64_t projection_index = 0;
    for (auto &fifo : respFifos) {
        fifo.clear();
    }
    for (uint64_t i = 0; i < respCount; ++i) {
        fatal_if(respClientIds[i] >= numClients,
                 "%s checkpoint SMEM response has invalid client %llu\n",
                 subsystemName.c_str(),
                 static_cast<unsigned long long>(respClientIds[i]));
        fatal_if(respBytes[i] == 0 || respBytes[i] > maxRequestBytes,
                 "%s checkpoint SMEM response has invalid byte count %llu\n",
                 subsystemName.c_str(),
                 static_cast<unsigned long long>(respBytes[i]));

        SramPortResp resp;
        resp.clientId = static_cast<SramClientId>(respClientIds[i]);
        resp.status = static_cast<LpuStatus>(respStatuses[i]);
        resp.error = static_cast<LpuErrorCode>(respErrors[i]);
        resp.bytes = respBytes[i];
        resp.projection.layoutEntry = layoutRowFromInt(respLayoutRows[i]);
        resp.projection.bytes = resp.bytes;
        resp.projection.homeBankGroupId = respHomeBgs[i];
        resp.projection.touchedBankGroupMask = respTouchedMasks[i];
        resp.projection.singleBankGroup =
            (resp.projection.touchedBankGroupMask &
             (resp.projection.touchedBankGroupMask - 1)) == 0;
        resp.projection.peakClean = respPeakClean[i] != 0;
        resp.debugId.tid = static_cast<ThreadID>(respDebugTid[i]);
        resp.debugId.seqNum =
            static_cast<InstSeqNum>(respDebugSeqNum[i]);
        resp.debugId.tokenBits = respDebugTokenBits[i];
        resp.debugId.descriptorId = respDebugDescriptorIds[i];
        resp.debugId.moduleId = respDebugModuleIds[i];
        std::copy_n(
            respPayloads.begin() + i * maxRequestBytes, maxRequestBytes,
            resp.readData.data.begin());

        for (uint16_t byte = 0; byte < resp.bytes; ++byte) {
            fatal_if(projection_index >= respProjectionAddrs.size() ||
                     projection_index >= respProjectionLanes.size() ||
                     projection_index >= respProjectionBgs.size() ||
                     projection_index >= respProjectionBanks.size(),
                     "%s checkpoint SMEM projection arrays ended early\n",
                     subsystemName.c_str());
            auto &span_byte = resp.projection.byteMap[byte];
            span_byte.normalizedAddr = respProjectionAddrs[projection_index];
            span_byte.containerLane = respProjectionLanes[projection_index];
            span_byte.bankGroupId = respProjectionBgs[projection_index];
            span_byte.bankInGroup = respProjectionBanks[projection_index];
            fatal_if(!containsLocal(span_byte.normalizedAddr, 1) ||
                     span_byte.containerLane >= maxRequestBytes ||
                     span_byte.bankGroupId >= bankGroups ||
                     span_byte.bankInGroup >= banksPerGroup,
                     "%s checkpoint SMEM projection entry is invalid\n",
                     subsystemName.c_str());
            ++projection_index;
        }

        respFifos[respClientIds[i]].push_back(resp);
    }

    fatal_if(projection_index != respProjectionAddrs.size() ||
             projection_index != respProjectionLanes.size() ||
             projection_index != respProjectionBgs.size() ||
             projection_index != respProjectionBanks.size(),
             "%s checkpoint SMEM projection arrays have trailing data\n",
             subsystemName.c_str());
}

} // namespace gem5::lpu
