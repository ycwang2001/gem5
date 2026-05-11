#include "lpu/mem/TmemSubsystem.hh"

#include <algorithm>
#include <limits>
#include <utility>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/LpuTMEM.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

namespace
{

const char *
clientName(TmemClientId client)
{
    switch (client) {
      case TmemClientId::TcpEngine:
        return "TcpEngine";
      case TmemClientId::LdstEngine:
        return "LdstEngine";
      case TmemClientId::MmaARefill:
        return "MmaARefill";
      case TmemClientId::MmaCFill:
        return "MmaCFill";
      case TmemClientId::MmaDDrain:
        return "MmaDDrain";
      case TmemClientId::BackendUnitTest:
        return "BackendUnitTest";
      case TmemClientId::NumClients:
        break;
    }
    return "Invalid";
}

const char *
replayReasonName(TmemReplayReason reason)
{
    switch (reason) {
      case TmemReplayReason::None:
        return "None";
      case TmemReplayReason::SameDecodedGroupConflict:
        return "SameDecodedGroupConflict";
      case TmemReplayReason::DirectionMismatch:
        return "DirectionMismatch";
      case TmemReplayReason::SchedulePhaseMismatch:
        return "SchedulePhaseMismatch";
      case TmemReplayReason::LocalBankOverlap:
        return "LocalBankOverlap";
      case TmemReplayReason::ReadWriteSubphaseConflict:
        return "ReadWriteSubphaseConflict";
      case TmemReplayReason::ResultSubphaseBusy:
        return "ResultSubphaseBusy";
      case TmemReplayReason::NumReasons:
        break;
    }
    return "Invalid";
}

const char *
stallReasonName(TmemStallReason reason)
{
    switch (reason) {
      case TmemStallReason::None:
        return "None";
      case TmemStallReason::TaddrLookupBusy:
        return "TaddrLookupBusy";
      case TmemStallReason::TaddrRefUnavailable:
        return "TaddrRefUnavailable";
      case TmemStallReason::IngressWindowClosed:
        return "IngressWindowClosed";
      case TmemStallReason::DecodedGroupFifoFull:
        return "DecodedGroupFifoFull";
      case TmemStallReason::ResultReservationFull:
        return "ResultReservationFull";
      case TmemStallReason::DrainInProgress:
        return "DrainInProgress";
      case TmemStallReason::NumReasons:
        break;
    }
    return "Invalid";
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
      case static_cast<uint64_t>(LayoutRowId::TmemLinear):
        return LayoutRowId::TmemLinear;
      case static_cast<uint64_t>(LayoutRowId::TmemResultCDLinear):
        return LayoutRowId::TmemResultCDLinear;
      default:
        return LayoutRowId::Invalid;
    }
}

} // namespace

LayoutRow
tmemLinearLayoutRow(uint8_t schedule_phase)
{
    LayoutRow row;
    row.layoutRowId = LayoutRowId::TmemLinear;
    row.layoutKind = LayoutKind::Normal;
    row.swizzleMode = SwizzleMode::Linear;
    row.packetMode = PacketMode::Linear;
    row.packetPhaseMode = PacketPhaseMode::None;
    row.schedulePhase = schedule_phase;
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
tmemResultCDLinearLayoutRow(uint8_t schedule_phase)
{
    LayoutRow row = tmemLinearLayoutRow(schedule_phase);
    row.layoutRowId = LayoutRowId::TmemResultCDLinear;
    return row;
}

TmemSubsystem::TmemStats::TmemStats(statistics::Group *parent)
    : statistics::Group(parent, "tmemLocal"),
      ADD_STAT(reqAccepts, statistics::units::Count::get(),
               "Accepted TMEM requests and reservations"),
      reqRejectsByReason(this, "reqRejectsByReason",
                         statistics::units::Count::get(),
                         "TMEM request-entry rejects by reason"),
      reqReplaysByReason(this, "reqReplaysByReason",
                         statistics::units::Count::get(),
                         "TMEM request replays by reason"),
      reqStallsByReason(this, "reqStallsByReason",
                        statistics::units::Count::get(),
                        "TMEM request stalls by reason"),
      ADD_STAT(respDoneOk, statistics::units::Count::get(),
               "TMEM response completions with DoneOk"),
      ADD_STAT(respDoneErr, statistics::units::Count::get(),
               "TMEM response completions with DoneErr"),
      bytesReadByClient(this, "bytesReadByClient",
                        statistics::units::Byte::get(),
                        "TMEM read payload bytes by client"),
      bytesWrittenByClient(this, "bytesWrittenByClient",
                           statistics::units::Byte::get(),
                           "TMEM committed write payload bytes by client"),
      bytesByGroupDirection(this, "bytesByGroupDirection",
                            statistics::units::Byte::get(),
                            "TMEM bytes by decoded group and direction"),
      ADD_STAT(dualLaneGrants, statistics::units::Count::get(),
               "Cycles with two same-group TMEM 256B grants"),
      ADD_STAT(singleLaneGrants, statistics::units::Count::get(),
               "Cycles with one same-group TMEM 256B grant"),
      ADD_STAT(cFillBytes, statistics::units::Byte::get(),
               "MMA C-fill read bytes completed from TMEM"),
      ADD_STAT(dDrainBytes, statistics::units::Byte::get(),
               "MMA D-drain write bytes committed to TMEM")
{
    reqRejectsByReason.init(numRejectReasons);
    reqRejectsByReason.subname(
        static_cast<unsigned>(TmemRejectReason::None), "None");
    reqRejectsByReason.subname(
        static_cast<unsigned>(TmemRejectReason::LayoutInvalid),
        "LayoutInvalid");
    reqRejectsByReason.subname(
        static_cast<unsigned>(TmemRejectReason::StaleTAddr), "StaleTAddr");
    reqRejectsByReason.subname(
        static_cast<unsigned>(TmemRejectReason::BoundsFault), "BoundsFault");
    reqRejectsByReason.subname(
        static_cast<unsigned>(TmemRejectReason::ProtectionFault),
        "ProtectionFault");
    reqRejectsByReason.subname(
        static_cast<unsigned>(TmemRejectReason::UnsupportedClass),
        "UnsupportedClass");
    reqRejectsByReason.subname(
        static_cast<unsigned>(TmemRejectReason::UnsupportedAccessKind),
        "UnsupportedAccessKind");
    reqRejectsByReason.subname(
        static_cast<unsigned>(TmemRejectReason::InternalInvariant),
        "InternalInvariant");

    reqReplaysByReason.init(numReplayReasons);
    reqReplaysByReason.subname(
        static_cast<unsigned>(TmemReplayReason::None), "None");
    reqReplaysByReason.subname(
        static_cast<unsigned>(TmemReplayReason::SameDecodedGroupConflict),
        "SameDecodedGroupConflict");
    reqReplaysByReason.subname(
        static_cast<unsigned>(TmemReplayReason::DirectionMismatch),
        "DirectionMismatch");
    reqReplaysByReason.subname(
        static_cast<unsigned>(TmemReplayReason::SchedulePhaseMismatch),
        "SchedulePhaseMismatch");
    reqReplaysByReason.subname(
        static_cast<unsigned>(TmemReplayReason::LocalBankOverlap),
        "LocalBankOverlap");
    reqReplaysByReason.subname(
        static_cast<unsigned>(TmemReplayReason::ReadWriteSubphaseConflict),
        "ReadWriteSubphaseConflict");
    reqReplaysByReason.subname(
        static_cast<unsigned>(TmemReplayReason::ResultSubphaseBusy),
        "ResultSubphaseBusy");

    reqStallsByReason.init(numStallReasons);
    reqStallsByReason.subname(
        static_cast<unsigned>(TmemStallReason::None), "None");
    reqStallsByReason.subname(
        static_cast<unsigned>(TmemStallReason::TaddrLookupBusy),
        "TaddrLookupBusy");
    reqStallsByReason.subname(
        static_cast<unsigned>(TmemStallReason::TaddrRefUnavailable),
        "TaddrRefUnavailable");
    reqStallsByReason.subname(
        static_cast<unsigned>(TmemStallReason::IngressWindowClosed),
        "IngressWindowClosed");
    reqStallsByReason.subname(
        static_cast<unsigned>(TmemStallReason::DecodedGroupFifoFull),
        "DecodedGroupFifoFull");
    reqStallsByReason.subname(
        static_cast<unsigned>(TmemStallReason::ResultReservationFull),
        "ResultReservationFull");
    reqStallsByReason.subname(
        static_cast<unsigned>(TmemStallReason::DrainInProgress),
        "DrainInProgress");

    bytesReadByClient.init(numClients);
    bytesWrittenByClient.init(numClients);
    for (unsigned i = 0; i < numClients; ++i) {
        const auto client = static_cast<TmemClientId>(i);
        bytesReadByClient.subname(i, clientName(client));
        bytesWrittenByClient.subname(i, clientName(client));
    }

    bytesByGroupDirection.init(decodedGroups * 2);
    for (unsigned group = 0; group < decodedGroups; ++group) {
        bytesByGroupDirection.subname(group * 2, "BG" + std::to_string(group) +
                                      "Read");
        bytesByGroupDirection.subname(group * 2 + 1,
                                      "BG" + std::to_string(group) + "Write");
    }
}

TmemSubsystem::TmemSubsystem(
    const std::string &name, uint64_t size, TAddrTable *taddr_table,
    statistics::Group *stats_parent)
    : subsystemName(name),
      tmemSize(size),
      taddrTable(taddr_table),
      bytes(size, 0),
      stats(stats_parent)
{
    fatal_if(size != capacityBytes,
             "%s requires 256KiB TMEM size, got %llu\n",
             subsystemName.c_str(), static_cast<unsigned long long>(size));
}

bool
TmemSubsystem::containsNormalized(Addr normalized_addr, uint64_t size) const
{
    return size != 0 && normalized_addr <= tmemSize &&
        size <= tmemSize - normalized_addr;
}

void
TmemSubsystem::setSharedStats(LpuStatsRoot *stats_root)
{
    sharedStats = stats_root;
}

uint64_t
TmemSubsystem::clientIndex(TmemClientId client) const
{
    const auto index = static_cast<uint64_t>(client);
    fatal_if(index >= numClients, "%s invalid TMEM client id %llu\n",
             subsystemName.c_str(), static_cast<unsigned long long>(index));
    return index;
}

TAddrClass
TmemSubsystem::requiredClass(TmemAccessKind access_kind) const
{
    if (access_kind == TmemAccessKind::TcpRead) {
        return TAddrClass::Data;
    }
    if (access_kind == TmemAccessKind::MmaCRead ||
        access_kind == TmemAccessKind::MmaDWrite) {
        return TAddrClass::Acc;
    }
    return TAddrClass::Data;
}

bool
TmemSubsystem::accessKindAllowed(
    TmemAccessKind access_kind, TmemOp op, TAddrClass alloc_class) const
{
    switch (access_kind) {
      case TmemAccessKind::TcpRead:
        return op == TmemOp::Read &&
            (alloc_class == TAddrClass::Data || alloc_class == TAddrClass::Acc);
      case TmemAccessKind::TldRead:
      case TmemAccessKind::MmaARead:
        return op == TmemOp::Read && alloc_class == TAddrClass::Data;
      case TmemAccessKind::TcpWrite:
      case TmemAccessKind::TstWrite:
        return op == TmemOp::Write && alloc_class == TAddrClass::Data;
      case TmemAccessKind::MmaCRead:
        return op == TmemOp::Read && alloc_class == TAddrClass::Acc;
      case TmemAccessKind::MmaDWrite:
        return op == TmemOp::Write && alloc_class == TAddrClass::Acc;
      case TmemAccessKind::BackendUnitTest:
        return alloc_class == TAddrClass::Data || alloc_class == TAddrClass::Acc;
    }
    return false;
}

bool
TmemSubsystem::layoutSupported(const LayoutRow &row) const
{
    if (row.layoutRowId != LayoutRowId::TmemLinear &&
        row.layoutRowId != LayoutRowId::TmemResultCDLinear) {
        return false;
    }

    auto expected = row.layoutRowId == LayoutRowId::TmemLinear ?
        tmemLinearLayoutRow(row.schedulePhase) :
        tmemResultCDLinearLayoutRow(row.schedulePhase);
    return row.layoutKind == expected.layoutKind &&
        row.swizzleMode == expected.swizzleMode &&
        row.packetMode == expected.packetMode &&
        row.packetPhaseMode == expected.packetPhaseMode &&
        row.atomSizeBytes == expected.atomSizeBytes &&
        row.rowBytes == expected.rowBytes &&
        row.rowStride == expected.rowStride &&
        row.panelStride == expected.panelStride &&
        row.affectsSourceContract == expected.affectsSourceContract &&
        row.affectsBeatization == expected.affectsBeatization &&
        row.affectsSinkLayout == expected.affectsSinkLayout;
}

void
TmemSubsystem::decodeByte(Addr normalized_addr, TmemSpanByte &span_byte) const
{
    static_assert(bankWordBytes == 32);
    const uint8_t group = (normalized_addr >> 16) & 0x3;
    const uint32_t group_offset = normalized_addr - group * decodedGroupBytes;
    span_byte.normalizedAddr = normalized_addr;
    span_byte.containerLane = normalized_addr & 0xff;
    span_byte.decodedGroup = group;
    span_byte.lane256 = (group_offset >> 8) & 0x1;
    span_byte.bankInGroup = (group_offset >> 5) & 0xf;
}

bool
TmemSubsystem::projectRequest(
    Addr normalized_base, const LayoutRow &row, uint16_t req_bytes,
    TmemSpanProjection &projection) const
{
    if (req_bytes == 0 || req_bytes > maxRequestBytes ||
        !layoutSupported(row)) {
        return false;
    }
    if (normalized_base > std::numeric_limits<Addr>::max() - req_bytes) {
        return false;
    }
    if (!containsNormalized(normalized_base, req_bytes)) {
        return false;
    }

    std::array<bool, maxRequestBytes> lanes = {};
    projection = TmemSpanProjection{};
    projection.layoutEntry = row.layoutRowId;
    projection.bytes = req_bytes;
    projection.schedulePhase = row.schedulePhase;

    uint8_t group_mask = 0;
    for (uint16_t i = 0; i < req_bytes; ++i) {
        TmemSpanByte span_byte;
        decodeByte(normalized_base + i, span_byte);
        if (span_byte.containerLane >= maxRequestBytes ||
            lanes[span_byte.containerLane]) {
            return false;
        }
        lanes[span_byte.containerLane] = true;
        projection.byteMap[i] = span_byte;
        projection.bankMask |= 1U << span_byte.bankInGroup;
        group_mask |= 1U << span_byte.decodedGroup;
    }

    projection.decodedGroup = projection.byteMap[0].decodedGroup;
    projection.lane256 = projection.byteMap[0].lane256;
    projection.singleDecodedGroup = (group_mask & (group_mask - 1)) == 0;
    projection.peakClean = projection.singleDecodedGroup &&
        req_bytes == maxRequestBytes &&
        (row.layoutRowId == LayoutRowId::TmemLinear ||
         row.layoutRowId == LayoutRowId::TmemResultCDLinear) &&
        (normalized_base % maxRequestBytes) == 0;
    return true;
}

void
TmemSubsystem::applyRejectStat(TmemRejectReason reason)
{
    stats.reqRejectsByReason[static_cast<unsigned>(reason)]++;
}

void
TmemSubsystem::applyReplayStat(TmemReplayReason reason)
{
    stats.reqReplaysByReason[static_cast<unsigned>(reason)]++;
}

void
TmemSubsystem::applyStallStat(TmemStallReason reason)
{
    stats.reqStallsByReason[static_cast<unsigned>(reason)]++;
}

void
TmemSubsystem::recordSharedAdmission(
    const TmemResolvedReq &req, LpuStatus status, uint16_t reason)
{
    if (sharedStats == nullptr) {
        return;
    }
    sharedStats->recordSramAdmission(
        LpuSramSpace::Tmem, static_cast<uint16_t>(req.clientId), status,
        reason, req.bytes, req.debugId);
}

TmemAdmission
TmemSubsystem::rejectAdmission(
    const TmemResolvedReq &req, TmemRejectReason reason,
    LpuErrorCode error) const
{
    TmemAdmission admission;
    admission.header.sourceModule = "TmemSubsystem";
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

TmemAdmission
TmemSubsystem::replayAdmission(
    const TmemResolvedReq &req, TmemReplayReason reason) const
{
    TmemAdmission admission;
    admission.header.sourceModule = "TmemSubsystem";
    admission.header.destModule = req.header.sourceModule;
    admission.header.status = LpuStatus::Replay;
    admission.header.tid = req.header.tid;
    admission.header.contextId = req.header.contextId;
    admission.header.seqNum = req.header.seqNum;
    admission.header.debugId = req.debugId;
    admission.status = LpuStatus::Replay;
    admission.replayReason = reason;
    admission.debugId = req.debugId;
    return admission;
}

TmemAdmission
TmemSubsystem::stallAdmission(
    const LpuReqHeader &header, TmemClientId client, TmemStallReason reason,
    const DebugId &debug_id) const
{
    TmemAdmission admission;
    admission.header.sourceModule = "TmemSubsystem";
    admission.header.destModule = header.sourceModule;
    admission.header.status = LpuStatus::Stall;
    admission.header.tid = header.tid;
    admission.header.contextId = header.contextId;
    admission.header.seqNum = header.seqNum;
    admission.header.debugId = debug_id;
    admission.status = LpuStatus::Stall;
    admission.stallReason = reason;
    admission.debugId = debug_id;
    DPRINTF(LpuTMEM, "%s stalls TMEM request client=%s reason=%s\n",
            subsystemName.c_str(), clientName(client), stallReasonName(reason));
    return admission;
}

TmemAdmission
TmemSubsystem::tryAccept(const TmemAccessReq &req)
{
    if (taddrTable == nullptr) {
        applyStallStat(TmemStallReason::TaddrLookupBusy);
        TmemResolvedReq marker;
        marker.header = req.header;
        marker.clientId = req.clientId;
        marker.bytes = req.bytes;
        recordSharedAdmission(
            marker, LpuStatus::Stall,
            static_cast<uint16_t>(TmemStallReason::TaddrLookupBusy));
        return stallAdmission(
            req.header, req.clientId, TmemStallReason::TaddrLookupBusy,
            req.debugId);
    }

    TAddrLookupReq lookup;
    lookup.header = req.header;
    lookup.access.taddr = req.taddr;
    lookup.access.offset = req.tOffset;
    lookup.access.sizeBytes = req.bytes;
    lookup.access.requiredClass =
        req.accessKind == TmemAccessKind::TcpRead ?
        decodeTAddr(req.taddr).classTag : requiredClass(req.accessKind);
    lookup.access.accessKind = req.op == TmemOp::Read ?
        TAddrAccessKind::Read : TAddrAccessKind::Write;

    const auto lookup_resp = taddrTable->lookup(lookup);
    if (lookup_resp.status != LpuStatus::Accept) {
        TmemResolvedReq rejected;
        rejected.header = req.header;
        rejected.clientId = req.clientId;
        rejected.bytes = req.bytes;
        rejected.debugId = req.debugId;

        TmemRejectReason reason = TmemRejectReason::InternalInvariant;
        if (lookup_resp.error == LpuErrorCode::StaleTAddr) {
            reason = TmemRejectReason::StaleTAddr;
        } else if (lookup_resp.error == LpuErrorCode::BoundsFault) {
            reason = TmemRejectReason::BoundsFault;
        } else if (lookup_resp.error == LpuErrorCode::ProtectionFault) {
            reason = TmemRejectReason::ProtectionFault;
        }
        applyRejectStat(reason);
        recordSharedAdmission(
            rejected, LpuStatus::Reject, static_cast<uint16_t>(reason));
        return rejectAdmission(rejected, reason, lookup_resp.error);
    }

    TmemResolvedReq resolved;
    resolved.header = req.header;
    resolved.op = req.op;
    resolved.accessKind = req.accessKind;
    resolved.range.taddr = req.taddr;
    resolved.range.epoch = decodeTAddr(req.taddr).epoch;
    resolved.range.ownerCtx = req.header.contextId;
    resolved.range.allocClass = lookup_resp.allocClass;
    resolved.range.baseWindow = lookup_resp.baseWindow;
    resolved.range.baseOffset = lookup_resp.baseOffset;
    resolved.range.sizeBytes = lookup_resp.sizeBytes;
    resolved.range.roleHint = lookup_resp.roleHint;
    resolved.range.setId = lookup_resp.setId;
    resolved.range.preferredGroup = lookup_resp.preferredGroup;
    resolved.range.groupMask = lookup_resp.groupMask;
    resolved.tOffset = req.tOffset;
    resolved.bytes = req.bytes;
    resolved.layoutRow = req.layoutRow;
    resolved.writeData = req.writeData;
    resolved.linearWriteData = req.linearWriteData;
    resolved.clientId = req.clientId;
    resolved.acceptedFault = req.acceptedFault;
    resolved.debugId = req.debugId;
    return tryAcceptResolved(resolved);
}

TmemAdmission
TmemSubsystem::tryAcceptResolved(const TmemResolvedReq &req)
{
    if (req.range.allocClass != TAddrClass::Data &&
        req.range.allocClass != TAddrClass::Acc) {
        applyRejectStat(TmemRejectReason::UnsupportedClass);
        recordSharedAdmission(
            req, LpuStatus::Reject,
            static_cast<uint16_t>(TmemRejectReason::UnsupportedClass));
        return rejectAdmission(
            req, TmemRejectReason::UnsupportedClass,
            LpuErrorCode::InvalidDescriptor);
    }
    if (!accessKindAllowed(req.accessKind, req.op, req.range.allocClass)) {
        applyRejectStat(TmemRejectReason::ProtectionFault);
        recordSharedAdmission(
            req, LpuStatus::Reject,
            static_cast<uint16_t>(TmemRejectReason::ProtectionFault));
        return rejectAdmission(
            req, TmemRejectReason::ProtectionFault,
            LpuErrorCode::ProtectionFault);
    }
    if (req.bytes == 0 || req.bytes > maxRequestBytes ||
        !layoutSupported(req.layoutRow)) {
        applyRejectStat(TmemRejectReason::LayoutInvalid);
        recordSharedAdmission(
            req, LpuStatus::Reject,
            static_cast<uint16_t>(TmemRejectReason::LayoutInvalid));
        return rejectAdmission(
            req, TmemRejectReason::LayoutInvalid,
            LpuErrorCode::InvalidDescriptor);
    }

    const uint64_t access_end =
        static_cast<uint64_t>(req.tOffset) + req.bytes;
    if (access_end < req.tOffset || access_end > req.range.sizeBytes) {
        applyRejectStat(TmemRejectReason::BoundsFault);
        recordSharedAdmission(
            req, LpuStatus::Reject,
            static_cast<uint16_t>(TmemRejectReason::BoundsFault));
        return rejectAdmission(
            req, TmemRejectReason::BoundsFault, LpuErrorCode::BoundsFault);
    }

    const uint64_t range_base =
        static_cast<uint64_t>(req.range.baseWindow) * decodedGroupBytes +
        req.range.baseOffset;
    if (range_base > tmemSize || req.tOffset > tmemSize ||
        range_base > std::numeric_limits<uint64_t>::max() - req.tOffset) {
        applyRejectStat(TmemRejectReason::BoundsFault);
        recordSharedAdmission(
            req, LpuStatus::Reject,
            static_cast<uint16_t>(TmemRejectReason::BoundsFault));
        return rejectAdmission(
            req, TmemRejectReason::BoundsFault, LpuErrorCode::BoundsFault);
    }

    const Addr normalized_base = range_base + req.tOffset;
    if (!containsNormalized(normalized_base, req.bytes)) {
        applyRejectStat(TmemRejectReason::BoundsFault);
        recordSharedAdmission(
            req, LpuStatus::Reject,
            static_cast<uint16_t>(TmemRejectReason::BoundsFault));
        return rejectAdmission(
            req, TmemRejectReason::BoundsFault, LpuErrorCode::BoundsFault);
    }

    TmemSpanProjection projection;
    if (!projectRequest(
            normalized_base, req.layoutRow, req.bytes, projection)) {
        applyRejectStat(TmemRejectReason::BoundsFault);
        recordSharedAdmission(
            req, LpuStatus::Reject,
            static_cast<uint16_t>(TmemRejectReason::BoundsFault));
        return rejectAdmission(
            req, TmemRejectReason::BoundsFault, LpuErrorCode::BoundsFault);
    }

    if (projection.decodedGroup >= decodedGroups) {
        applyRejectStat(TmemRejectReason::InternalInvariant);
        recordSharedAdmission(
            req, LpuStatus::Reject,
            static_cast<uint16_t>(TmemRejectReason::InternalInvariant));
        return rejectAdmission(
            req, TmemRejectReason::InternalInvariant,
            LpuErrorCode::InternalInvariant);
    }

    const auto &subphase = resultSubphases[projection.decodedGroup];
    if (subphase.valid &&
        (subphase.op != req.op ||
         subphase.schedulePhase != projection.schedulePhase)) {
        applyReplayStat(TmemReplayReason::ResultSubphaseBusy);
        recordSharedAdmission(
            req, LpuStatus::Replay,
            static_cast<uint16_t>(TmemReplayReason::ResultSubphaseBusy));
        DPRINTF(LpuTMEM,
                "%s replays TMEM request client=%s reason=%s\n",
                subsystemName.c_str(), clientName(req.clientId),
                replayReasonName(TmemReplayReason::ResultSubphaseBusy));
        return replayAdmission(req, TmemReplayReason::ResultSubphaseBusy);
    }

    auto &grant = grantsThisTick[projection.decodedGroup];
    if (grant.valid) {
        if (!projection.peakClean || grant.acceptedCount >= 2) {
            applyReplayStat(TmemReplayReason::SameDecodedGroupConflict);
            recordSharedAdmission(
                req, LpuStatus::Replay,
                static_cast<uint16_t>(
                    TmemReplayReason::SameDecodedGroupConflict));
            DPRINTF(LpuTMEM,
                    "%s replays TMEM request client=%s reason=%s\n",
                    subsystemName.c_str(), clientName(req.clientId),
                    replayReasonName(
                        TmemReplayReason::SameDecodedGroupConflict));
            return replayAdmission(
                req, TmemReplayReason::SameDecodedGroupConflict);
        }
        if (grant.op != req.op) {
            applyReplayStat(TmemReplayReason::ReadWriteSubphaseConflict);
            recordSharedAdmission(
                req, LpuStatus::Replay,
                static_cast<uint16_t>(
                    TmemReplayReason::ReadWriteSubphaseConflict));
            DPRINTF(LpuTMEM,
                    "%s replays TMEM request client=%s reason=%s\n",
                    subsystemName.c_str(), clientName(req.clientId),
                    replayReasonName(
                        TmemReplayReason::ReadWriteSubphaseConflict));
            return replayAdmission(
                req, TmemReplayReason::ReadWriteSubphaseConflict);
        }
        if (grant.schedulePhase != projection.schedulePhase) {
            applyReplayStat(TmemReplayReason::SchedulePhaseMismatch);
            recordSharedAdmission(
                req, LpuStatus::Replay,
                static_cast<uint16_t>(
                    TmemReplayReason::SchedulePhaseMismatch));
            DPRINTF(LpuTMEM,
                    "%s replays TMEM request client=%s reason=%s\n",
                    subsystemName.c_str(), clientName(req.clientId),
                    replayReasonName(TmemReplayReason::SchedulePhaseMismatch));
            return replayAdmission(
                req, TmemReplayReason::SchedulePhaseMismatch);
        }
        if ((grant.bankMask & projection.bankMask) != 0) {
            applyReplayStat(TmemReplayReason::LocalBankOverlap);
            recordSharedAdmission(
                req, LpuStatus::Replay,
                static_cast<uint16_t>(
                    TmemReplayReason::LocalBankOverlap));
            DPRINTF(LpuTMEM,
                    "%s replays TMEM request client=%s reason=%s\n",
                    subsystemName.c_str(), clientName(req.clientId),
                    replayReasonName(TmemReplayReason::LocalBankOverlap));
            return replayAdmission(req, TmemReplayReason::LocalBankOverlap);
        }

        grant.bankMask |= projection.bankMask;
        ++grant.acceptedCount;
    } else {
        grant.valid = true;
        grant.op = req.op;
        grant.schedulePhase = projection.schedulePhase;
        grant.bankMask = projection.bankMask;
        grant.acceptedCount = 1;
    }

    TmemAdmission admission;
    admission.header.sourceModule = "TmemSubsystem";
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
        static_cast<uint16_t>(TmemRejectReason::None));

    if (req.acceptedFault != LpuErrorCode::None) {
        enqueueResp(makeErrorResponse(req, projection));
    } else if (req.op == TmemOp::Read) {
        enqueueResp(makeResponse(req, projection));
    } else {
        PendingWrite write;
        write.req = req;
        write.projection = projection;
        pendingWrites.push_back(write);
    }

    DPRINTF(LpuTMEM,
            "%s accepts TMEM request client=%s op=%s normalized=%#llx "
            "bytes=%u group=%u lane256=%u mask=%#x phase=%u token=%llu\n",
            subsystemName.c_str(), clientName(req.clientId),
            req.op == TmemOp::Read ? "read" : "write",
            static_cast<unsigned long long>(normalized_base), req.bytes,
            projection.decodedGroup, projection.lane256, projection.bankMask,
            projection.schedulePhase,
            static_cast<unsigned long long>(admission.token.value));
    return admission;
}

TmemAdmission
TmemSubsystem::reserveResultSubphase(const TmemResultSubphaseReq &req)
{
    TmemResolvedReq marker;
    marker.header = req.header;
    marker.debugId = req.debugId;
    marker.accessKind = req.accessKind;
    marker.clientId = req.accessKind == TmemAccessKind::MmaDWrite ?
        TmemClientId::MmaDDrain : TmemClientId::MmaCFill;

    if (req.decodedGroup >= decodedGroups || req.cycles == 0) {
        applyRejectStat(TmemRejectReason::InternalInvariant);
        recordSharedAdmission(
            marker, LpuStatus::Reject,
            static_cast<uint16_t>(TmemRejectReason::InternalInvariant));
        return rejectAdmission(
            marker, TmemRejectReason::InternalInvariant,
            LpuErrorCode::InvalidDescriptor);
    }

    TmemOp op;
    if (req.accessKind == TmemAccessKind::MmaCRead) {
        op = TmemOp::Read;
    } else if (req.accessKind == TmemAccessKind::MmaDWrite) {
        op = TmemOp::Write;
    } else {
        applyRejectStat(TmemRejectReason::UnsupportedAccessKind);
        recordSharedAdmission(
            marker, LpuStatus::Reject,
            static_cast<uint16_t>(TmemRejectReason::UnsupportedAccessKind));
        return rejectAdmission(
            marker, TmemRejectReason::UnsupportedAccessKind,
            LpuErrorCode::InvalidDescriptor);
    }

    auto &subphase = resultSubphases[req.decodedGroup];
    if (subphase.valid) {
        applyReplayStat(TmemReplayReason::ResultSubphaseBusy);
        recordSharedAdmission(
            marker, LpuStatus::Replay,
            static_cast<uint16_t>(TmemReplayReason::ResultSubphaseBusy));
        DPRINTF(LpuTMEM,
                "%s replays TMEM result subphase reason=%s\n",
                subsystemName.c_str(),
                replayReasonName(TmemReplayReason::ResultSubphaseBusy));
        return replayAdmission(marker, TmemReplayReason::ResultSubphaseBusy);
    }

    subphase.valid = true;
    subphase.op = op;
    subphase.schedulePhase = req.schedulePhase;
    subphase.remainingCycles = req.cycles;
    ++stats.reqAccepts;

    TmemAdmission admission;
    admission.header.sourceModule = "TmemSubsystem";
    admission.header.destModule = req.header.sourceModule;
    admission.header.status = LpuStatus::Accept;
    admission.header.tid = req.header.tid;
    admission.header.contextId = req.header.contextId;
    admission.header.seqNum = req.header.seqNum;
    admission.header.debugId = req.debugId;
    admission.status = LpuStatus::Accept;
    admission.debugId = req.debugId;
    return admission;
}

TmemAccessResp
TmemSubsystem::makeResponse(
    const TmemResolvedReq &req, const TmemSpanProjection &projection) const
{
    TmemAccessResp resp;
    resp.header.sourceModule = "TmemSubsystem";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::DoneOk;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.debugId;
    resp.status = LpuStatus::DoneOk;
    resp.bytes = req.bytes;
    resp.clientId = req.clientId;
    resp.layoutRow = req.layoutRow;
    resp.projection = projection;
    resp.decode.normalizedAddr = projection.byteMap[0].normalizedAddr;
    resp.decode.decodedGroup = projection.decodedGroup;
    resp.decode.groupOffset = projection.byteMap[0].normalizedAddr -
        projection.decodedGroup * decodedGroupBytes;
    resp.decode.bankInGroup = projection.byteMap[0].bankInGroup;
    resp.decode.lane256 = projection.lane256;
    resp.decode.bankMask = projection.bankMask;
    resp.debugId = req.debugId;

    for (uint16_t i = 0; i < projection.bytes; ++i) {
        const auto &span_byte = projection.byteMap[i];
        resp.readData.data[span_byte.containerLane] =
            bytes[span_byte.normalizedAddr];
    }

    return resp;
}

TmemAccessResp
TmemSubsystem::makeErrorResponse(
    const TmemResolvedReq &req, const TmemSpanProjection &projection) const
{
    TmemAccessResp resp = makeResponse(req, projection);
    resp.header.status = LpuStatus::DoneErr;
    resp.header.error = req.acceptedFault;
    resp.status = LpuStatus::DoneErr;
    resp.error = req.acceptedFault;
    resp.readData = BytePayload256{};
    return resp;
}

void
TmemSubsystem::commitWrite(
    const TmemResolvedReq &req, const TmemSpanProjection &projection)
{
    for (uint16_t i = 0; i < projection.bytes; ++i) {
        const auto &span_byte = projection.byteMap[i];
        const uint16_t source_lane =
            req.linearWriteData ? i : span_byte.containerLane;
        bytes[span_byte.normalizedAddr] =
            req.writeData.data[source_lane];
    }

    const auto client = clientIndex(req.clientId);
    stats.bytesWrittenByClient[client] += req.bytes;
    stats.bytesByGroupDirection[projection.decodedGroup * 2 + 1] +=
        req.bytes;
    if (sharedStats != nullptr) {
        sharedStats->recordTmemGroupDirectionBytes(
            projection.decodedGroup, LpuEngineDirection::Dir1, req.bytes);
    }
    if (req.accessKind == TmemAccessKind::MmaDWrite) {
        stats.dDrainBytes += req.bytes;
    }

    ++traceSeq;
    DPRINTF(LpuTMEM,
            "%s committed TMEM write client=%s bytes=%u group=%u "
            "trace_seq=%llu\n",
            subsystemName.c_str(), clientName(req.clientId), req.bytes,
            projection.decodedGroup,
            static_cast<unsigned long long>(traceSeq));
}

void
TmemSubsystem::enqueueResp(TmemAccessResp &&resp)
{
    const auto client = clientIndex(resp.clientId);
    const auto group = resp.projection.decodedGroup;
    respFifos[client].push_back(std::move(resp));
    const auto &queued = respFifos[client].back();
    if (queued.status == LpuStatus::DoneErr) {
        ++stats.respDoneErr;
        return;
    }

    ++stats.respDoneOk;
    stats.bytesReadByClient[client] += queued.bytes;
    stats.bytesByGroupDirection[group * 2] += queued.bytes;
    if (sharedStats != nullptr) {
        sharedStats->recordTmemGroupDirectionBytes(
            group, LpuEngineDirection::Dir0, queued.bytes);
    }
    if (queued.clientId == TmemClientId::MmaCFill) {
        stats.cFillBytes += queued.bytes;
    }
}

bool
TmemSubsystem::respReady(TmemClientId client) const
{
    const auto index = static_cast<unsigned>(client);
    return index < numClients && !respFifos[index].empty();
}

std::optional<TmemAccessResp>
TmemSubsystem::takeResp(TmemClientId client)
{
    const auto index = static_cast<unsigned>(client);
    if (index >= numClients || respFifos[index].empty()) {
        return std::nullopt;
    }

    auto resp = respFifos[index].front();
    respFifos[index].pop_front();
    return resp;
}

bool
TmemSubsystem::hasPendingCommit() const
{
    if (!pendingWrites.empty()) {
        return true;
    }
    for (const auto &grant : grantsThisTick) {
        if (grant.valid) {
            return true;
        }
    }
    for (const auto &subphase : resultSubphases) {
        if (subphase.valid) {
            return true;
        }
    }
    return false;
}

void
TmemSubsystem::evaluate()
{
}

void
TmemSubsystem::commitTick()
{
    for (const auto &write : pendingWrites) {
        commitWrite(write.req, write.projection);
    }
    pendingWrites.clear();

    for (auto &grant : grantsThisTick) {
        if (grant.valid) {
            if (grant.acceptedCount == serviceLanesPerGroup) {
                ++stats.dualLaneGrants;
                if (sharedStats != nullptr) {
                    ++sharedStats->tmem.dualLaneGrants;
                }
            } else {
                ++stats.singleLaneGrants;
            }
        }
        grant = GrantState{};
    }
    for (auto &subphase : resultSubphases) {
        if (!subphase.valid) {
            continue;
        }
        if (subphase.remainingCycles > 1) {
            --subphase.remainingCycles;
        } else {
            subphase = ResultSubphaseState{};
        }
    }
}

DrainState
TmemSubsystem::drain() const
{
    return hasPendingCommit() ? DrainState::Draining : DrainState::Drained;
}

void
TmemSubsystem::serialize(CheckpointOut &cp) const
{
    fatal_if(hasPendingCommit(),
             "%s checkpoint with in-cycle TMEM commit state is not stable\n",
             subsystemName.c_str());

    paramOut(cp, "tmemByteCount", tmemSize);
    SERIALIZE_CONTAINER(bytes);
    SERIALIZE_SCALAR(nextToken);
    SERIALIZE_SCALAR(traceSeq);

    std::vector<uint64_t> respClientIds;
    std::vector<uint64_t> respStatuses;
    std::vector<uint64_t> respErrors;
    std::vector<uint64_t> respBytes;
    std::vector<uint64_t> respLayoutRows;
    std::vector<uint64_t> respDecodedGroups;
    std::vector<uint64_t> respLane256;
    std::vector<uint64_t> respBankMasks;
    std::vector<uint64_t> respSchedulePhases;
    std::vector<uint64_t> respPeakClean;
    std::vector<uint64_t> respDebugTid;
    std::vector<uint64_t> respDebugSeqNum;
    std::vector<uint64_t> respDebugTokenBits;
    std::vector<uint64_t> respDebugDescriptorIds;
    std::vector<uint64_t> respDebugModuleIds;
    std::vector<uint8_t> respPayloads;
    std::vector<uint64_t> respProjectionAddrs;
    std::vector<uint64_t> respProjectionLanes;
    std::vector<uint64_t> respProjectionGroups;
    std::vector<uint64_t> respProjectionLane256;
    std::vector<uint64_t> respProjectionBanks;

    for (unsigned client = 0; client < numClients; ++client) {
        for (const auto &resp : respFifos[client]) {
            respClientIds.push_back(client);
            respStatuses.push_back(static_cast<uint64_t>(resp.status));
            respErrors.push_back(static_cast<uint64_t>(resp.error));
            respBytes.push_back(resp.bytes);
            respLayoutRows.push_back(
                layoutRowToInt(resp.projection.layoutEntry));
            respDecodedGroups.push_back(resp.projection.decodedGroup);
            respLane256.push_back(resp.projection.lane256);
            respBankMasks.push_back(resp.projection.bankMask);
            respSchedulePhases.push_back(resp.projection.schedulePhase);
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
                respProjectionGroups.push_back(span_byte.decodedGroup);
                respProjectionLane256.push_back(span_byte.lane256);
                respProjectionBanks.push_back(span_byte.bankInGroup);
            }
        }
    }

    const uint64_t respCount = respClientIds.size();
    paramOut(cp, "tmemRespCount", respCount);
    arrayParamOut(cp, "tmemRespClientId", respClientIds);
    arrayParamOut(cp, "tmemRespStatus", respStatuses);
    arrayParamOut(cp, "tmemRespError", respErrors);
    arrayParamOut(cp, "tmemRespBytes", respBytes);
    arrayParamOut(cp, "tmemRespLayoutRow", respLayoutRows);
    arrayParamOut(cp, "tmemRespDecodedGroup", respDecodedGroups);
    arrayParamOut(cp, "tmemRespLane256", respLane256);
    arrayParamOut(cp, "tmemRespBankMask", respBankMasks);
    arrayParamOut(cp, "tmemRespSchedulePhase", respSchedulePhases);
    arrayParamOut(cp, "tmemRespPeakClean", respPeakClean);
    arrayParamOut(cp, "tmemRespDebugTid", respDebugTid);
    arrayParamOut(cp, "tmemRespDebugSeqNum", respDebugSeqNum);
    arrayParamOut(cp, "tmemRespDebugTokenBits", respDebugTokenBits);
    arrayParamOut(cp, "tmemRespDebugDescriptorId", respDebugDescriptorIds);
    arrayParamOut(cp, "tmemRespDebugModuleId", respDebugModuleIds);
    arrayParamOut(cp, "tmemRespPayload", respPayloads);
    arrayParamOut(cp, "tmemRespProjectionAddr", respProjectionAddrs);
    arrayParamOut(cp, "tmemRespProjectionLane", respProjectionLanes);
    arrayParamOut(cp, "tmemRespProjectionGroup", respProjectionGroups);
    arrayParamOut(cp, "tmemRespProjectionLane256", respProjectionLane256);
    arrayParamOut(cp, "tmemRespProjectionBank", respProjectionBanks);
}

void
TmemSubsystem::unserialize(CheckpointIn &cp)
{
    uint64_t restored_size = 0;
    paramIn(cp, "tmemByteCount", restored_size);
    fatal_if(restored_size != tmemSize,
             "%s checkpoint TMEM size mismatch: got %llu expected %llu\n",
             subsystemName.c_str(),
             static_cast<unsigned long long>(restored_size),
             static_cast<unsigned long long>(tmemSize));

    UNSERIALIZE_CONTAINER(bytes);
    fatal_if(bytes.size() != tmemSize,
             "%s checkpoint TMEM byte array has %zu bytes, expected %llu\n",
             subsystemName.c_str(), bytes.size(),
             static_cast<unsigned long long>(tmemSize));
    UNSERIALIZE_SCALAR(nextToken);
    UNSERIALIZE_SCALAR(traceSeq);

    uint64_t respCount = 0;
    std::vector<uint64_t> respClientIds;
    std::vector<uint64_t> respStatuses;
    std::vector<uint64_t> respErrors;
    std::vector<uint64_t> respBytes;
    std::vector<uint64_t> respLayoutRows;
    std::vector<uint64_t> respDecodedGroups;
    std::vector<uint64_t> respLane256;
    std::vector<uint64_t> respBankMasks;
    std::vector<uint64_t> respSchedulePhases;
    std::vector<uint64_t> respPeakClean;
    std::vector<uint64_t> respDebugTid;
    std::vector<uint64_t> respDebugSeqNum;
    std::vector<uint64_t> respDebugTokenBits;
    std::vector<uint64_t> respDebugDescriptorIds;
    std::vector<uint64_t> respDebugModuleIds;
    std::vector<uint8_t> respPayloads;
    std::vector<uint64_t> respProjectionAddrs;
    std::vector<uint64_t> respProjectionLanes;
    std::vector<uint64_t> respProjectionGroups;
    std::vector<uint64_t> respProjectionLane256;
    std::vector<uint64_t> respProjectionBanks;

    paramIn(cp, "tmemRespCount", respCount);
    arrayParamIn(cp, "tmemRespClientId", respClientIds);
    arrayParamIn(cp, "tmemRespStatus", respStatuses);
    arrayParamIn(cp, "tmemRespError", respErrors);
    arrayParamIn(cp, "tmemRespBytes", respBytes);
    arrayParamIn(cp, "tmemRespLayoutRow", respLayoutRows);
    arrayParamIn(cp, "tmemRespDecodedGroup", respDecodedGroups);
    arrayParamIn(cp, "tmemRespLane256", respLane256);
    arrayParamIn(cp, "tmemRespBankMask", respBankMasks);
    arrayParamIn(cp, "tmemRespSchedulePhase", respSchedulePhases);
    arrayParamIn(cp, "tmemRespPeakClean", respPeakClean);
    arrayParamIn(cp, "tmemRespDebugTid", respDebugTid);
    arrayParamIn(cp, "tmemRespDebugSeqNum", respDebugSeqNum);
    arrayParamIn(cp, "tmemRespDebugTokenBits", respDebugTokenBits);
    arrayParamIn(cp, "tmemRespDebugDescriptorId", respDebugDescriptorIds);
    arrayParamIn(cp, "tmemRespDebugModuleId", respDebugModuleIds);
    arrayParamIn(cp, "tmemRespPayload", respPayloads);
    arrayParamIn(cp, "tmemRespProjectionAddr", respProjectionAddrs);
    arrayParamIn(cp, "tmemRespProjectionLane", respProjectionLanes);
    arrayParamIn(cp, "tmemRespProjectionGroup", respProjectionGroups);
    arrayParamIn(cp, "tmemRespProjectionLane256", respProjectionLane256);
    arrayParamIn(cp, "tmemRespProjectionBank", respProjectionBanks);

    fatal_if(respClientIds.size() != respCount ||
             respStatuses.size() != respCount ||
             respErrors.size() != respCount ||
             respBytes.size() != respCount ||
             respLayoutRows.size() != respCount ||
             respDecodedGroups.size() != respCount ||
             respLane256.size() != respCount ||
             respBankMasks.size() != respCount ||
             respSchedulePhases.size() != respCount ||
             respPeakClean.size() != respCount ||
             respDebugTid.size() != respCount ||
             respDebugSeqNum.size() != respCount ||
             respDebugTokenBits.size() != respCount ||
             respDebugDescriptorIds.size() != respCount ||
             respDebugModuleIds.size() != respCount ||
             respPayloads.size() != respCount * maxRequestBytes,
             "%s checkpoint TMEM response arrays are inconsistent\n",
             subsystemName.c_str());

    uint64_t projection_index = 0;
    for (uint64_t resp_index = 0; resp_index < respCount; ++resp_index) {
        const auto client = respClientIds[resp_index];
        const auto bytes_count = respBytes[resp_index];
        fatal_if(client >= numClients || bytes_count == 0 ||
                 bytes_count > maxRequestBytes ||
                 respDecodedGroups[resp_index] >= decodedGroups,
                 "%s checkpoint TMEM response metadata invalid\n",
                 subsystemName.c_str());

        TmemAccessResp resp;
        resp.header.sourceModule = "TmemSubsystem";
        resp.header.status = static_cast<LpuStatus>(respStatuses[resp_index]);
        resp.header.error = static_cast<LpuErrorCode>(respErrors[resp_index]);
        resp.status = static_cast<LpuStatus>(respStatuses[resp_index]);
        resp.error = static_cast<LpuErrorCode>(respErrors[resp_index]);
        resp.bytes = bytes_count;
        resp.clientId = static_cast<TmemClientId>(client);
        resp.projection.layoutEntry =
            layoutRowFromInt(respLayoutRows[resp_index]);
        resp.projection.bytes = bytes_count;
        resp.projection.decodedGroup = respDecodedGroups[resp_index];
        resp.projection.lane256 = respLane256[resp_index];
        resp.projection.bankMask = respBankMasks[resp_index];
        resp.projection.schedulePhase = respSchedulePhases[resp_index];
        resp.projection.peakClean = respPeakClean[resp_index] != 0;
        resp.projection.singleDecodedGroup = true;
        resp.debugId.tid = respDebugTid[resp_index];
        resp.debugId.seqNum = respDebugSeqNum[resp_index];
        resp.debugId.tokenBits = respDebugTokenBits[resp_index];
        resp.debugId.descriptorId = respDebugDescriptorIds[resp_index];
        resp.debugId.moduleId = respDebugModuleIds[resp_index];
        std::copy_n(respPayloads.begin() + resp_index * maxRequestBytes,
                    maxRequestBytes, resp.readData.data.begin());

        for (uint16_t i = 0; i < resp.bytes; ++i) {
            fatal_if(projection_index >= respProjectionAddrs.size() ||
                     projection_index >= respProjectionLanes.size() ||
                     projection_index >= respProjectionGroups.size() ||
                     projection_index >= respProjectionLane256.size() ||
                     projection_index >= respProjectionBanks.size(),
                     "%s checkpoint TMEM projection arrays ended early\n",
                     subsystemName.c_str());
            const Addr normalized = respProjectionAddrs[projection_index];
            fatal_if(!containsNormalized(normalized, 1) ||
                     respProjectionLanes[projection_index] >=
                     maxRequestBytes ||
                     respProjectionGroups[projection_index] >=
                     decodedGroups ||
                     respProjectionBanks[projection_index] >= banksPerGroup,
                     "%s checkpoint TMEM projection entry is invalid\n",
                     subsystemName.c_str());
            auto &span_byte = resp.projection.byteMap[i];
            span_byte.normalizedAddr = normalized;
            span_byte.containerLane = respProjectionLanes[projection_index];
            span_byte.decodedGroup = respProjectionGroups[projection_index];
            span_byte.lane256 = respProjectionLane256[projection_index];
            span_byte.bankInGroup = respProjectionBanks[projection_index];
            ++projection_index;
        }

        resp.decode.normalizedAddr = resp.projection.byteMap[0].normalizedAddr;
        resp.decode.decodedGroup = resp.projection.decodedGroup;
        resp.decode.groupOffset = resp.decode.normalizedAddr -
            resp.decode.decodedGroup * decodedGroupBytes;
        resp.decode.bankInGroup = resp.projection.byteMap[0].bankInGroup;
        resp.decode.lane256 = resp.projection.lane256;
        resp.decode.bankMask = resp.projection.bankMask;
        respFifos[client].push_back(resp);
    }

    fatal_if(projection_index != respProjectionAddrs.size() ||
             projection_index != respProjectionLanes.size() ||
             projection_index != respProjectionGroups.size() ||
             projection_index != respProjectionLane256.size() ||
             projection_index != respProjectionBanks.size(),
             "%s checkpoint TMEM projection arrays have trailing data\n",
             subsystemName.c_str());
}

} // namespace gem5::lpu
