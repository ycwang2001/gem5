#include "lpu/tcp/tcp_engine.hh"

#include <algorithm>
#include <string>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/LpuTCP.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

namespace
{

uint64_t
errorIndex(LpuErrorCode error)
{
    return static_cast<uint64_t>(error);
}

const char *
dirName(TcpDirection dir)
{
    return dir == TcpDirection::SmemToTmem ? "s2t" : "t2s";
}

void
serializeDebugId(CheckpointOut &cp, const std::string &prefix,
                 const DebugId &debug_id)
{
    paramOut(cp, prefix + "Tid", debug_id.tid);
    paramOut(cp, prefix + "SeqNum", debug_id.seqNum);
    paramOut(cp, prefix + "TokenBits", debug_id.tokenBits);
    paramOut(cp, prefix + "DescriptorId", debug_id.descriptorId);
    paramOut(cp, prefix + "ModuleId", debug_id.moduleId);
}

DebugId
unserializeDebugId(CheckpointIn &cp, const std::string &prefix)
{
    DebugId debug_id;
    paramIn(cp, prefix + "Tid", debug_id.tid);
    paramIn(cp, prefix + "SeqNum", debug_id.seqNum);
    paramIn(cp, prefix + "TokenBits", debug_id.tokenBits);
    paramIn(cp, prefix + "DescriptorId", debug_id.descriptorId);
    paramIn(cp, prefix + "ModuleId", debug_id.moduleId);
    return debug_id;
}

void
serializeHeader(CheckpointOut &cp, const std::string &prefix,
                const LpuReqHeader &header)
{
    const uint64_t lifetime = static_cast<uint64_t>(header.lifetime);
    const uint64_t ownership = static_cast<uint64_t>(header.ownership);
    const uint64_t backpressure = static_cast<uint64_t>(
        header.backpressure);
    paramOut(cp, prefix + "Lifetime", lifetime);
    paramOut(cp, prefix + "Ownership", ownership);
    paramOut(cp, prefix + "ReadyTick", header.readyTick);
    paramOut(cp, prefix + "DeadlineTick", header.deadlineTick);
    paramOut(cp, prefix + "Tid", header.tid);
    paramOut(cp, prefix + "ContextId", header.contextId);
    paramOut(cp, prefix + "SeqNum", header.seqNum);
    paramOut(cp, prefix + "Backpressure", backpressure);
    serializeDebugId(cp, prefix + "Debug", header.debugId);
}

LpuReqHeader
unserializeHeader(CheckpointIn &cp, const std::string &prefix)
{
    LpuReqHeader header;
    uint64_t lifetime = 0;
    uint64_t ownership = 0;
    uint64_t backpressure = 0;
    paramIn(cp, prefix + "Lifetime", lifetime);
    paramIn(cp, prefix + "Ownership", ownership);
    paramIn(cp, prefix + "ReadyTick", header.readyTick);
    paramIn(cp, prefix + "DeadlineTick", header.deadlineTick);
    paramIn(cp, prefix + "Tid", header.tid);
    paramIn(cp, prefix + "ContextId", header.contextId);
    paramIn(cp, prefix + "SeqNum", header.seqNum);
    paramIn(cp, prefix + "Backpressure", backpressure);
    header.debugId = unserializeDebugId(cp, prefix + "Debug");
    header.sourceModule = "TcpEngineCheckpoint";
    header.destModule = "TcpEngine";
    header.lifetime = static_cast<PayloadLifetime>(lifetime);
    header.ownership = static_cast<PayloadOwnership>(ownership);
    header.copyMovePolicy = "restore-tcp-payload";
    header.backpressure = static_cast<LpuBackpressureClass>(backpressure);
    return header;
}

void
serializeLayoutRow(CheckpointOut &cp, const std::string &prefix,
                   const LayoutRow &row)
{
    const uint64_t layout_row_id = static_cast<uint64_t>(row.layoutRowId);
    const uint64_t layout_kind = static_cast<uint64_t>(row.layoutKind);
    const uint64_t swizzle_mode = static_cast<uint64_t>(row.swizzleMode);
    const uint64_t packet_mode = static_cast<uint64_t>(row.packetMode);
    const uint64_t packet_phase_mode =
        static_cast<uint64_t>(row.packetPhaseMode);
    paramOut(cp, prefix + "LayoutRowId", layout_row_id);
    paramOut(cp, prefix + "LayoutKind", layout_kind);
    paramOut(cp, prefix + "SwizzleMode", swizzle_mode);
    paramOut(cp, prefix + "PacketMode", packet_mode);
    paramOut(cp, prefix + "PacketPhaseMode", packet_phase_mode);
    paramOut(cp, prefix + "SchedulePhase", row.schedulePhase);
    paramOut(cp, prefix + "AtomSizeBytes", row.atomSizeBytes);
    paramOut(cp, prefix + "RowBytes", row.rowBytes);
    paramOut(cp, prefix + "RowStride", row.rowStride);
    paramOut(cp, prefix + "PanelStride", row.panelStride);
    paramOut(cp, prefix + "AffectsSourceContract",
             row.affectsSourceContract);
    paramOut(cp, prefix + "AffectsBeatization", row.affectsBeatization);
    paramOut(cp, prefix + "AffectsSinkLayout", row.affectsSinkLayout);
}

LayoutRow
unserializeLayoutRow(CheckpointIn &cp, const std::string &prefix)
{
    LayoutRow row;
    uint64_t layout_row_id = 0;
    uint64_t layout_kind = 0;
    uint64_t swizzle_mode = 0;
    uint64_t packet_mode = 0;
    uint64_t packet_phase_mode = 0;
    paramIn(cp, prefix + "LayoutRowId", layout_row_id);
    paramIn(cp, prefix + "LayoutKind", layout_kind);
    paramIn(cp, prefix + "SwizzleMode", swizzle_mode);
    paramIn(cp, prefix + "PacketMode", packet_mode);
    paramIn(cp, prefix + "PacketPhaseMode", packet_phase_mode);
    paramIn(cp, prefix + "SchedulePhase", row.schedulePhase);
    paramIn(cp, prefix + "AtomSizeBytes", row.atomSizeBytes);
    paramIn(cp, prefix + "RowBytes", row.rowBytes);
    paramIn(cp, prefix + "RowStride", row.rowStride);
    paramIn(cp, prefix + "PanelStride", row.panelStride);
    paramIn(cp, prefix + "AffectsSourceContract",
            row.affectsSourceContract);
    paramIn(cp, prefix + "AffectsBeatization", row.affectsBeatization);
    paramIn(cp, prefix + "AffectsSinkLayout", row.affectsSinkLayout);
    row.layoutRowId = static_cast<LayoutRowId>(layout_row_id);
    row.layoutKind = static_cast<LayoutKind>(layout_kind);
    row.swizzleMode = static_cast<SwizzleMode>(swizzle_mode);
    row.packetMode = static_cast<PacketMode>(packet_mode);
    row.packetPhaseMode = static_cast<PacketPhaseMode>(packet_phase_mode);
    return row;
}

void
serializeTcpDescriptor(CheckpointOut &cp, const std::string &prefix,
                       const TcpDescriptorSnapshot &desc)
{
    const uint64_t dir = static_cast<uint64_t>(desc.dir);
    const uint64_t dtype = static_cast<uint64_t>(desc.dtype);
    const uint64_t layout_kind = static_cast<uint64_t>(desc.layoutKind);
    const uint64_t swizzle_mode = static_cast<uint64_t>(desc.swizzleMode);
    const uint64_t packet_mode = static_cast<uint64_t>(desc.packetMode);
    const uint64_t packet_phase_mode =
        static_cast<uint64_t>(desc.packetPhaseMode);
    const uint64_t pack_mode = static_cast<uint64_t>(desc.packMode);
    const uint64_t accepted_fault = static_cast<uint64_t>(
        desc.acceptedFault);
    arrayParamOut(cp, prefix + "RawDesc", desc.rawDesc);
    paramOut(cp, prefix + "Dir", dir);
    paramOut(cp, prefix + "Saddr", desc.saddr);
    paramOut(cp, prefix + "Taddr", desc.taddr.bits);
    paramOut(cp, prefix + "TOffset", desc.tOffset);
    paramOut(cp, prefix + "ElemCount", desc.elemCount);
    paramOut(cp, prefix + "Dtype", dtype);
    paramOut(cp, prefix + "LayoutKind", layout_kind);
    paramOut(cp, prefix + "SwizzleMode", swizzle_mode);
    paramOut(cp, prefix + "PacketMode", packet_mode);
    paramOut(cp, prefix + "AtomSizeBytes", desc.atomSizeBytes);
    paramOut(cp, prefix + "PacketPhaseMode", packet_phase_mode);
    paramOut(cp, prefix + "PackMode", pack_mode);
    paramOut(cp, prefix + "TransposeEnable", desc.transposeEnable);
    paramOut(cp, prefix + "SplitEnable", desc.splitEnable);
    paramOut(cp, prefix + "HalfSplitOffset", desc.halfSplitOffset);
    paramOut(cp, prefix + "RepeatCount", desc.repeatCount);
    paramOut(cp, prefix + "SStride", desc.sStride);
    serializeLayoutRow(cp, prefix + "Smem", desc.smemLayoutRow);
    serializeLayoutRow(cp, prefix + "Tmem", desc.tmemLayoutRow);
    paramOut(cp, prefix + "AcceptedFault", accepted_fault);
}

TcpDescriptorSnapshot
unserializeTcpDescriptor(CheckpointIn &cp, const std::string &prefix)
{
    TcpDescriptorSnapshot desc;
    uint64_t dir = 0;
    uint64_t dtype = 0;
    uint64_t layout_kind = 0;
    uint64_t swizzle_mode = 0;
    uint64_t packet_mode = 0;
    uint64_t packet_phase_mode = 0;
    uint64_t pack_mode = 0;
    uint64_t accepted_fault = 0;
    arrayParamIn(cp, prefix + "RawDesc", desc.rawDesc.data(),
                 desc.rawDesc.size());
    paramIn(cp, prefix + "Dir", dir);
    paramIn(cp, prefix + "Saddr", desc.saddr);
    paramIn(cp, prefix + "Taddr", desc.taddr.bits);
    paramIn(cp, prefix + "TOffset", desc.tOffset);
    paramIn(cp, prefix + "ElemCount", desc.elemCount);
    paramIn(cp, prefix + "Dtype", dtype);
    paramIn(cp, prefix + "LayoutKind", layout_kind);
    paramIn(cp, prefix + "SwizzleMode", swizzle_mode);
    paramIn(cp, prefix + "PacketMode", packet_mode);
    paramIn(cp, prefix + "AtomSizeBytes", desc.atomSizeBytes);
    paramIn(cp, prefix + "PacketPhaseMode", packet_phase_mode);
    paramIn(cp, prefix + "PackMode", pack_mode);
    paramIn(cp, prefix + "TransposeEnable", desc.transposeEnable);
    paramIn(cp, prefix + "SplitEnable", desc.splitEnable);
    paramIn(cp, prefix + "HalfSplitOffset", desc.halfSplitOffset);
    paramIn(cp, prefix + "RepeatCount", desc.repeatCount);
    paramIn(cp, prefix + "SStride", desc.sStride);
    desc.smemLayoutRow = unserializeLayoutRow(cp, prefix + "Smem");
    desc.tmemLayoutRow = unserializeLayoutRow(cp, prefix + "Tmem");
    paramIn(cp, prefix + "AcceptedFault", accepted_fault);
    desc.dir = static_cast<TcpDirection>(dir);
    desc.dtype = static_cast<TcpDType>(dtype);
    desc.layoutKind = static_cast<LayoutKind>(layout_kind);
    desc.swizzleMode = static_cast<SwizzleMode>(swizzle_mode);
    desc.packetMode = static_cast<PacketMode>(packet_mode);
    desc.packetPhaseMode = static_cast<PacketPhaseMode>(packet_phase_mode);
    desc.packMode = static_cast<TcpPackMode>(pack_mode);
    desc.acceptedFault = static_cast<LpuErrorCode>(accepted_fault);
    return desc;
}

void
serializeTcpEntry(CheckpointOut &cp, const std::string &prefix,
                  const TcpQueueEntry &entry)
{
    const uint64_t ownership = static_cast<uint64_t>(entry.ownership);
    serializeHeader(cp, prefix + "Header", entry.header);
    paramOut(cp, prefix + "Token", entry.token.bits);
    paramOut(cp, prefix + "DescriptorId", entry.descriptorId);
    serializeTcpDescriptor(cp, prefix + "Desc", entry.desc);
    paramOut(cp, prefix + "SourceRange", entry.sourceRange);
    paramOut(cp, prefix + "DestRange", entry.destRange);
    paramOut(cp, prefix + "Ownership", ownership);
    paramOut(cp, prefix + "DescriptorDigest", entry.descriptorDigest);
}

TcpQueueEntry
unserializeTcpEntry(CheckpointIn &cp, const std::string &prefix)
{
    TcpQueueEntry entry;
    uint64_t ownership = 0;
    entry.header = unserializeHeader(cp, prefix + "Header");
    paramIn(cp, prefix + "Token", entry.token.bits);
    paramIn(cp, prefix + "DescriptorId", entry.descriptorId);
    entry.desc = unserializeTcpDescriptor(cp, prefix + "Desc");
    paramIn(cp, prefix + "SourceRange", entry.sourceRange);
    paramIn(cp, prefix + "DestRange", entry.destRange);
    paramIn(cp, prefix + "Ownership", ownership);
    paramIn(cp, prefix + "DescriptorDigest", entry.descriptorDigest);
    entry.ownership = static_cast<PayloadOwnership>(ownership);
    return entry;
}

void
serializeTcpBeat(CheckpointOut &cp, const std::string &prefix,
                 const TcpBeat &beat)
{
    const uint64_t dir = static_cast<uint64_t>(beat.dir);
    paramOut(cp, prefix + "BeatId", beat.beatId);
    paramOut(cp, prefix + "Token", beat.token.bits);
    paramOut(cp, prefix + "Dir", dir);
    paramOut(cp, prefix + "SmemAddr", beat.smemAddr);
    paramOut(cp, prefix + "Taddr", beat.taddr.bits);
    paramOut(cp, prefix + "TmemOffset", beat.tmemOffset);
    paramOut(cp, prefix + "Elements", beat.elements);
    paramOut(cp, prefix + "SourceBytes", beat.sourceBytes);
    paramOut(cp, prefix + "DestBytes", beat.destBytes);
    serializeLayoutRow(cp, prefix + "Source", beat.sourceLayoutRow);
    serializeLayoutRow(cp, prefix + "Dest", beat.destLayoutRow);
    arrayParamOut(cp, prefix + "SourcePayload", beat.sourcePayload);
    arrayParamOut(cp, prefix + "DestPayload", beat.destPayload);
    serializeDebugId(cp, prefix + "Debug", beat.debugId);
    paramOut(cp, prefix + "Attempt", beat.attempt);
}

TcpBeat
unserializeTcpBeat(CheckpointIn &cp, const std::string &prefix)
{
    TcpBeat beat;
    uint64_t dir = 0;
    paramIn(cp, prefix + "BeatId", beat.beatId);
    paramIn(cp, prefix + "Token", beat.token.bits);
    paramIn(cp, prefix + "Dir", dir);
    paramIn(cp, prefix + "SmemAddr", beat.smemAddr);
    paramIn(cp, prefix + "Taddr", beat.taddr.bits);
    paramIn(cp, prefix + "TmemOffset", beat.tmemOffset);
    paramIn(cp, prefix + "Elements", beat.elements);
    paramIn(cp, prefix + "SourceBytes", beat.sourceBytes);
    paramIn(cp, prefix + "DestBytes", beat.destBytes);
    beat.sourceLayoutRow = unserializeLayoutRow(cp, prefix + "Source");
    beat.destLayoutRow = unserializeLayoutRow(cp, prefix + "Dest");
    arrayParamIn(cp, prefix + "SourcePayload", beat.sourcePayload.data(),
                 beat.sourcePayload.size());
    arrayParamIn(cp, prefix + "DestPayload", beat.destPayload.data(),
                 beat.destPayload.size());
    beat.debugId = unserializeDebugId(cp, prefix + "Debug");
    paramIn(cp, prefix + "Attempt", beat.attempt);
    beat.dir = static_cast<TcpDirection>(dir);
    return beat;
}

} // namespace

TcpEngine::TcpStats::TcpStats(statistics::Group *parent)
    : statistics::Group(parent, "tcpLocal"),
      ADD_STAT(accepted, statistics::units::Count::get(),
               "Accepted TCP operations"),
      ADD_STAT(s2tBytes, statistics::units::Byte::get(),
               "TCP bytes moved from SMEM to TMEM"),
      ADD_STAT(t2sBytes, statistics::units::Byte::get(),
               "TCP bytes moved from TMEM to SMEM"),
      replayByReason(this, "replayByReason", statistics::units::Count::get(),
                     "TCP source and destination replay or stall events"),
      ADD_STAT(transformCalls, statistics::units::Count::get(),
               "TCP transform unit invocations"),
      ADD_STAT(packTransforms, statistics::units::Count::get(),
               "TCP pack2x16_to32 transforms"),
      ADD_STAT(unpackTransforms, statistics::units::Count::get(),
               "TCP unpack32_to2x16 transforms"),
      ADD_STAT(transposeTransforms, statistics::units::Count::get(),
               "TCP transpose transforms"),
      ADD_STAT(splitTransforms, statistics::units::Count::get(),
               "TCP split descriptors rejected or transformed"),
      asyncFaultByCode(this, "asyncFaultByCode",
                       statistics::units::Count::get(),
                       "TCP async faults by LPU error code")
{
    replayByReason.init(static_cast<unsigned>(TcpReplayReason::NumReasons));
    replayByReason.subname(static_cast<unsigned>(TcpReplayReason::None),
                           "None");
    replayByReason.subname(static_cast<unsigned>(TcpReplayReason::SourceReplay),
                           "SourceReplay");
    replayByReason.subname(static_cast<unsigned>(TcpReplayReason::SourceStall),
                           "SourceStall");
    replayByReason.subname(static_cast<unsigned>(TcpReplayReason::DestReplay),
                           "DestReplay");
    replayByReason.subname(static_cast<unsigned>(TcpReplayReason::DestStall),
                           "DestStall");
    replayByReason.subname(static_cast<unsigned>(TcpReplayReason::TransformError),
                           "TransformError");
    replayByReason.subname(static_cast<unsigned>(TcpReplayReason::ReplayLimit),
                           "ReplayLimit");
    asyncFaultByCode.init(16);
}

TcpEngine::TcpEngine(
    const std::string &name, SmemSubsystem &smem_subsystem,
    TmemSubsystem &tmem_subsystem, CompletionTable &completion_table,
    statistics::Group *stats_parent)
    : TcpEngine(
          name, smem_subsystem, tmem_subsystem,
          [&completion_table](const CompletionUpdateReq &req) {
              return completion_table.tryUpdate(req);
          },
          stats_parent)
{
}

TcpEngine::TcpEngine(
    const std::string &name, SmemSubsystem &smem_subsystem,
    TmemSubsystem &tmem_subsystem,
    std::function<CompletionUpdateResp(const CompletionUpdateReq &)>
        completion_update,
    statistics::Group *stats_parent)
    : engineName(name),
      smem(smem_subsystem),
      tmem(tmem_subsystem),
      completionUpdate(std::move(completion_update)),
      stats(stats_parent)
{
}

void
TcpEngine::setSharedStats(LpuStatsRoot *stats_root)
{
    sharedStats = stats_root;
}

bool
TcpEngine::validEntry(const TcpQueueEntry &entry)
{
    const auto src_bytes = sourceBytes(entry);
    const auto dst_bytes = destBytes(entry);
    return entry.token.validBits() &&
        TcpTransformUnit::descriptorTupleLegal(entry.desc) &&
        src_bytes != 0 && src_bytes <= 256 &&
        dst_bytes != 0 && dst_bytes <= 256 &&
        entry.desc.smemLayoutRow.layoutRowId != LayoutRowId::Invalid &&
        entry.desc.tmemLayoutRow.layoutRowId != LayoutRowId::Invalid;
}

uint16_t
TcpEngine::sourceBytes(const TcpQueueEntry &entry)
{
    return static_cast<uint16_t>(
        TcpTransformUnit::totalSourceBytes(entry.desc));
}

uint16_t
TcpEngine::destBytes(const TcpQueueEntry &entry)
{
    return static_cast<uint16_t>(
        TcpTransformUnit::totalDestBytes(entry.desc));
}

void
TcpEngine::seedBeat(WorkItem &work)
{
    auto &beat = work.beat;
    beat.beatId = nextBeatId++;
    beat.token = work.entry.token;
    beat.dir = work.entry.desc.dir;
    beat.smemAddr = work.entry.desc.saddr;
    beat.taddr = work.entry.desc.taddr;
    beat.tmemOffset = work.entry.desc.tOffset;
    beat.elements = work.entry.desc.elemCount;
    beat.sourceBytes = sourceBytes(work.entry);
    beat.destBytes = destBytes(work.entry);
    beat.sourceLayoutRow = work.entry.desc.dir == TcpDirection::SmemToTmem ?
        work.entry.desc.smemLayoutRow : work.entry.desc.tmemLayoutRow;
    beat.destLayoutRow = work.entry.desc.dir == TcpDirection::SmemToTmem ?
        work.entry.desc.tmemLayoutRow : work.entry.desc.smemLayoutRow;
    beat.debugId = work.entry.header.debugId;
    beat.debugId.tokenBits = work.entry.token.bits;
    beat.debugId.descriptorId = work.entry.descriptorId;
}

LpuStatus
TcpEngine::tryAccept(const TcpQueueEntry &entry)
{
    if (!validEntry(entry)) {
        return LpuStatus::Reject;
    }
    if (active) {
        return LpuStatus::Stall;
    }

    WorkItem work;
    work.entry = entry;
    work.entry.header.sourceModule =
        work.entry.header.sourceModule == nullptr ?
        "TensorScheduler" : work.entry.header.sourceModule;
    work.entry.header.destModule = "TcpEngine";
    work.entry.header.lifetime = PayloadLifetime::UntilTerminal;
    work.entry.header.ownership = PayloadOwnership::CopiedBytes;
    work.entry.header.copyMovePolicy = "copy-tcp-grant";
    if (work.entry.descriptorId == 0) {
        work.entry.descriptorId = work.entry.descriptorDigest;
    }
    work.stage = entry.desc.acceptedFault == LpuErrorCode::None ?
        Stage::SourceIssue : Stage::Terminal;
    if (entry.desc.acceptedFault != LpuErrorCode::None) {
        work.fault.latched = true;
        work.fault.error = entry.desc.acceptedFault;
    }
    seedBeat(work);
    active = std::move(work);

    ensureCommitBundle();
    ++pendingCommit.stats.accepted;
    if (active->fault.latched) {
        ++pendingCommit.stats.asyncFaults;
        pendingCommit.stats.asyncFaultByCode[
            errorIndex(active->fault.error)]++;
    }

    DPRINTF(LpuTCP, "%s tcp_accept token=%#llx desc=%llu dir=%s "
            "src_bytes=%u dst_bytes=%u\n",
            engineName.c_str(),
            static_cast<unsigned long long>(entry.token.bits),
            static_cast<unsigned long long>(entry.descriptorId),
            dirName(entry.desc.dir), sourceBytes(entry), destBytes(entry));
    return LpuStatus::Accept;
}

LpuStatus
TcpEngine::tryAcceptGrant(const SchedulerGrant &grant)
{
    if (!grant.valid || grant.grantClass != GrantClass::TcpIssue ||
        !std::holds_alternative<TcpQueueEntry>(grant.payload)) {
        return LpuStatus::Reject;
    }
    auto entry = std::get<TcpQueueEntry>(grant.payload);
    entry.token = grant.token;
    entry.header.sourceModule = "TensorScheduler";
    entry.header.destModule = "TcpEngine";
    entry.header.readyTick = grant.header.readyTick;
    entry.header.tid = grant.header.tid;
    entry.header.contextId = grant.header.contextId;
    entry.header.seqNum = grant.header.seqNum;
    entry.header.debugId = grant.debugId;
    entry.header.debugId.tokenBits = grant.token.bits;
    entry.ownership = PayloadOwnership::CopiedBytes;
    const auto status = tryAccept(entry);
    if (status == LpuStatus::Accept && active) {
        active->attemptId = grant.attemptId;
    }
    return status;
}

bool
TcpEngine::busy() const
{
    return active.has_value();
}

bool
TcpEngine::hasSerializableLiveState() const
{
    return active.has_value();
}

Token
TcpEngine::activeToken() const
{
    return active ? active->entry.token : Token{};
}

TcpFaultRecord
TcpEngine::activeFault() const
{
    return active ? active->fault : TcpFaultRecord{};
}

TcpVisibilityState
TcpEngine::activeVisibility() const
{
    return active ? active->visibility : TcpVisibilityState{};
}

std::size_t
TcpEngine::sourceQueueDepth() const
{
    return active && active->stage == Stage::SourceIssue ? 1 : 0;
}

std::size_t
TcpEngine::destQueueDepth() const
{
    return active && active->stage == Stage::DestIssue ? 1 : 0;
}

void
TcpEngine::ensureCommitBundle()
{
    if (!pendingCommit.active) {
        pendingCommit = PendingCommit{};
        pendingCommit.active = true;
    }
    if (active && !pendingCommit.stats.hasDebugId) {
        auto debug_id = active->entry.header.debugId;
        debug_id.tokenBits = active->entry.token.bits;
        debug_id.descriptorId = active->entry.descriptorId;
        pendingCommit.stats.debugId = debug_id;
        pendingCommit.stats.hasDebugId = true;
    }
}

void
TcpEngine::applyStats(const CommitDelta &delta)
{
    stats.accepted += delta.accepted;
    stats.s2tBytes += delta.s2tBytes;
    stats.t2sBytes += delta.t2sBytes;
    stats.replayByReason[static_cast<unsigned>(
        TcpReplayReason::SourceReplay)] += delta.sourceReplay;
    stats.replayByReason[static_cast<unsigned>(
        TcpReplayReason::DestReplay)] += delta.destReplay;
    stats.replayByReason[static_cast<unsigned>(
        TcpReplayReason::TransformError)] += delta.transformError;
    stats.transformCalls += delta.transformCalls;
    stats.packTransforms += delta.packTransforms;
    stats.unpackTransforms += delta.unpackTransforms;
    stats.transposeTransforms += delta.transposeTransforms;
    stats.splitTransforms += delta.splitTransforms;
    for (std::size_t i = 0; i < delta.asyncFaultByCode.size(); ++i) {
        stats.asyncFaultByCode[i] += delta.asyncFaultByCode[i];
    }
    if (sharedStats != nullptr) {
        if (delta.s2tBytes != 0) {
            if (delta.hasDebugId) {
                sharedStats->recordEngineBytes(
                    LpuEngineKind::Tcp, LpuEngineDirection::Dir0,
                    delta.s2tBytes, delta.debugId);
            } else {
                sharedStats->recordEngineBytes(
                    LpuEngineKind::Tcp, LpuEngineDirection::Dir0,
                    delta.s2tBytes);
            }
        }
        if (delta.t2sBytes != 0) {
            if (delta.hasDebugId) {
                sharedStats->recordEngineBytes(
                    LpuEngineKind::Tcp, LpuEngineDirection::Dir1,
                    delta.t2sBytes, delta.debugId);
            } else {
                sharedStats->recordEngineBytes(
                    LpuEngineKind::Tcp, LpuEngineDirection::Dir1,
                    delta.t2sBytes);
            }
        }
    }
}

void
TcpEngine::latchFault(LpuErrorCode error)
{
    if (!active || active->fault.latched) {
        return;
    }
    active->fault.latched = true;
    active->fault.error = error == LpuErrorCode::None ?
        LpuErrorCode::AsyncRuntimeFault : error;
    ensureCommitBundle();
    ++pendingCommit.stats.asyncFaults;
    pendingCommit.stats.asyncFaultByCode[errorIndex(active->fault.error)]++;
}

LpuReqHeader
TcpEngine::engineHeader(const char *dest) const
{
    LpuReqHeader header;
    if (active) {
        header = active->entry.header;
    }
    header.sourceModule = "TcpEngine";
    header.destModule = dest;
    header.lifetime = PayloadLifetime::UntilTerminal;
    header.ownership = PayloadOwnership::CopiedBytes;
    header.copyMovePolicy = "copy-tcp-payload";
    if (active) {
        header.debugId = active->entry.header.debugId;
        header.debugId.tokenBits = active->entry.token.bits;
    }
    return header;
}

SramPortReq
TcpEngine::makeSmemReq(const TcpBeat &beat, SramOp op) const
{
    SramPortReq req;
    req.header = engineHeader("SmemSubsystem");
    req.op = op;
    req.addr = beat.smemAddr;
    req.bytes = op == SramOp::Read ? beat.sourceBytes : beat.destBytes;
    req.layoutRow = op == SramOp::Read ?
        active->entry.desc.smemLayoutRow : active->entry.desc.smemLayoutRow;
    if (op == SramOp::Write) {
        for (uint16_t i = 0; i < req.bytes; ++i) {
            req.writeData.data[(req.addr + i) & 0xff] =
                beat.destPayload[i];
        }
    }
    req.clientId = SramClientId::TcpEngine;
    req.debugId = beat.debugId;
    return req;
}

TmemAccessReq
TcpEngine::makeTmemReq(const TcpBeat &beat, TmemOp op) const
{
    TmemAccessReq req;
    req.header = engineHeader("TmemSubsystem");
    req.op = op;
    req.accessKind = op == TmemOp::Read ?
        TmemAccessKind::TcpRead : TmemAccessKind::TcpWrite;
    req.taddr = beat.taddr;
    req.tOffset = beat.tmemOffset;
    req.bytes = op == TmemOp::Read ? beat.sourceBytes : beat.destBytes;
    req.layoutRow = active->entry.desc.tmemLayoutRow;
    if (op == TmemOp::Write) {
        for (uint16_t i = 0; i < req.bytes; ++i) {
            req.writeData.data[i & 0xff] = beat.destPayload[i];
        }
    }
    req.clientId = TmemClientId::TcpEngine;
    req.acceptedFault = active->entry.desc.acceptedFault;
    req.debugId = beat.debugId;
    return req;
}

CompletionUpdateReq
TcpEngine::makeCompletionUpdateReq(
    CompletionUpdateKind kind, LpuErrorCode error) const
{
    CompletionUpdateReq req;
    req.header = engineHeader("CompletionTable");
    req.token = active->entry.token;
    req.kind = kind;
    req.errcode = error;
    return req;
}

bool
TcpEngine::markCompletionExecDone()
{
    if (!active || active->visibility.execDone) {
        return true;
    }
    const auto kind = active->fault.latched ?
        CompletionUpdateKind::RuntimeErrorPendingVis :
        CompletionUpdateKind::ExecDone;
    const auto resp = completionUpdate(
        makeCompletionUpdateReq(kind, active->fault.error));
    if (resp.status != LpuStatus::Accept) {
        return false;
    }
    active->visibility.execDone = true;
    return true;
}

bool
TcpEngine::markCompletionVisDone()
{
    if (!active || active->visibility.visDone) {
        return true;
    }
    const auto kind = active->fault.latched ?
        CompletionUpdateKind::VisDoneErr : CompletionUpdateKind::VisDoneOk;
    const auto resp = completionUpdate(
        makeCompletionUpdateReq(kind, active->fault.error));
    if (resp.status != LpuStatus::Accept) {
        return false;
    }
    active->visibility.visDone = true;
    return true;
}

void
TcpEngine::finishIfTerminalReady()
{
    if (!active || active->stage != Stage::Terminal) {
        return;
    }
    if (!markCompletionExecDone()) {
        return;
    }
    if (!markCompletionVisDone()) {
        return;
    }
    DPRINTF(LpuTCP, "%s tcp_done token=%#llx error=%u\n",
            engineName.c_str(),
            static_cast<unsigned long long>(active->entry.token.bits),
            static_cast<unsigned>(active->fault.error));
    active.reset();
}

bool
TcpEngine::issueSourceBeat()
{
    if (!active || active->stage != Stage::SourceIssue) {
        return false;
    }

    auto &beat = active->beat;
    if (active->entry.desc.dir == TcpDirection::SmemToTmem) {
        const auto admission = smem.tryAcceptInternal(
            makeSmemReq(beat, SramOp::Read));
        if (admission.status == LpuStatus::Replay ||
            admission.status == LpuStatus::Stall) {
            ++beat.attempt;
            ensureCommitBundle();
            ++pendingCommit.stats.sourceReplay;
            if (beat.attempt > defaultReplayLimit) {
                latchFault(LpuErrorCode::AsyncRuntimeFault);
                active->stage = Stage::Terminal;
            }
            return false;
        }
        if (admission.status != LpuStatus::Accept) {
            latchFault(admission.error);
            active->stage = Stage::Terminal;
            return false;
        }
        auto resp = smem.takeResp(SramClientId::TcpEngine);
        if (!resp) {
            return false;
        }
        if (resp->status == LpuStatus::DoneErr) {
            latchFault(resp->error);
            active->stage = Stage::Terminal;
            return false;
        }
        for (uint16_t i = 0; i < resp->projection.bytes; ++i) {
            const auto &span = resp->projection.byteMap[i];
            beat.sourcePayload[i] = resp->readData.data[span.containerLane];
        }
    } else {
        const auto admission = tmem.tryAccept(
            makeTmemReq(beat, TmemOp::Read));
        if (admission.status == LpuStatus::Replay ||
            admission.status == LpuStatus::Stall) {
            ++beat.attempt;
            ensureCommitBundle();
            ++pendingCommit.stats.sourceReplay;
            if (beat.attempt > defaultReplayLimit) {
                latchFault(LpuErrorCode::AsyncRuntimeFault);
                active->stage = Stage::Terminal;
            }
            return false;
        }
        if (admission.status != LpuStatus::Accept) {
            latchFault(admission.error);
            active->stage = Stage::Terminal;
            return false;
        }
        auto resp = tmem.takeResp(TmemClientId::TcpEngine);
        if (!resp) {
            return false;
        }
        if (resp->status == LpuStatus::DoneErr) {
            latchFault(resp->error);
            active->stage = Stage::Terminal;
            return false;
        }
        for (uint16_t i = 0; i < resp->projection.bytes; ++i) {
            const auto &span = resp->projection.byteMap[i];
            beat.sourcePayload[i] = resp->readData.data[span.containerLane];
        }
    }

    beat.attempt = 0;
    active->stage = Stage::Transform;
    return true;
}

bool
TcpEngine::runTransform()
{
    if (!active || active->stage != Stage::Transform) {
        return false;
    }
    TcpTransformRequest req;
    req.header = engineHeader("TcpTransformUnit");
    req.desc = active->entry.desc;
    req.beat = active->beat;
    req.ownership = PayloadOwnership::CopiedBytes;
    TcpTransformResponse resp;
    const auto status = transformUnit.transform(req, resp);
    ensureCommitBundle();
    ++pendingCommit.stats.transformCalls;
    if (active->entry.desc.packMode == TcpPackMode::Pack2x16To32) {
        ++pendingCommit.stats.packTransforms;
    } else if (active->entry.desc.packMode == TcpPackMode::Unpack32To2x16) {
        ++pendingCommit.stats.unpackTransforms;
    }
    if (active->entry.desc.transposeEnable) {
        ++pendingCommit.stats.transposeTransforms;
    }
    if (active->entry.desc.splitEnable) {
        ++pendingCommit.stats.splitTransforms;
    }
    if (status != LpuStatus::DoneOk) {
        latchFault(resp.error);
        ++pendingCommit.stats.transformError;
        active->stage = Stage::Terminal;
        return false;
    }
    active->beat.destBytes = resp.destBytes;
    active->beat.destPayload = resp.destPayload;
    active->stage = Stage::DestIssue;
    return true;
}

void
TcpEngine::reportMoveBytes(uint16_t bytes)
{
    ensureCommitBundle();
    if (active->entry.desc.dir == TcpDirection::SmemToTmem) {
        pendingCommit.stats.s2tBytes += bytes;
    } else {
        pendingCommit.stats.t2sBytes += bytes;
    }
}

bool
TcpEngine::issueDestBeat()
{
    if (!active || active->stage != Stage::DestIssue) {
        return false;
    }

    auto &beat = active->beat;
    if (active->entry.desc.dir == TcpDirection::SmemToTmem) {
        const auto admission = tmem.tryAccept(
            makeTmemReq(beat, TmemOp::Write));
        if (admission.status == LpuStatus::Replay ||
            admission.status == LpuStatus::Stall) {
            ++beat.attempt;
            ensureCommitBundle();
            ++pendingCommit.stats.destReplay;
            if (beat.attempt > defaultReplayLimit) {
                latchFault(LpuErrorCode::AsyncRuntimeFault);
                active->stage = Stage::Terminal;
            }
            return false;
        }
        if (admission.status != LpuStatus::Accept) {
            latchFault(admission.error);
            active->stage = Stage::Terminal;
            return false;
        }
    } else {
        const auto admission = smem.tryAcceptInternal(
            makeSmemReq(beat, SramOp::Write));
        if (admission.status == LpuStatus::Replay ||
            admission.status == LpuStatus::Stall) {
            ++beat.attempt;
            ensureCommitBundle();
            ++pendingCommit.stats.destReplay;
            if (beat.attempt > defaultReplayLimit) {
                latchFault(LpuErrorCode::AsyncRuntimeFault);
                active->stage = Stage::Terminal;
            }
            return false;
        }
        if (admission.status != LpuStatus::Accept) {
            latchFault(admission.error);
            active->stage = Stage::Terminal;
            return false;
        }
    }

    reportMoveBytes(beat.destBytes);
    active->visibility.destVisiblePending = true;
    active->stage = Stage::Visible;
    return true;
}

bool
TcpEngine::destinationVisible() const
{
    if (!active) {
        return true;
    }
    return active->entry.desc.dir == TcpDirection::SmemToTmem ?
        !tmem.hasPendingCommit() : !smem.hasPendingCommit();
}

void
TcpEngine::finishVisibleIfDestinationComplete()
{
    if (!active || active->stage != Stage::Visible) {
        return;
    }
    if (!destinationVisible()) {
        return;
    }
    active->visibility.destVisiblePending = false;
    active->stage = Stage::Terminal;
}

void
TcpEngine::evaluate()
{
    if (!active) {
        return;
    }
    if (active->fault.latched) {
        active->stage = Stage::Terminal;
        finishIfTerminalReady();
        return;
    }

    issueSourceBeat();
    runTransform();
    issueDestBeat();
    finishVisibleIfDestinationComplete();
    finishIfTerminalReady();
}

void
TcpEngine::commitTick()
{
    if (!pendingCommit.active) {
        return;
    }
    applyStats(pendingCommit.stats);
    pendingCommit = PendingCommit{};
}

DrainState
TcpEngine::drain()
{
    if (pendingCommit.active) {
        return DrainState::Draining;
    }
    if (active && active->visibility.destVisiblePending &&
        !destinationVisible()) {
        return DrainState::Draining;
    }
    return DrainState::Drained;
}

void
TcpEngine::serialize(CheckpointOut &cp) const
{
    fatal_if(pendingCommit.active,
             "%s cannot serialize uncommitted TCP stats state\n",
             engineName.c_str());
    paramOut(cp, "tcpNextBeatId", nextBeatId);
    const bool hasActive = active.has_value();
    paramOut(cp, "tcpHasActive", hasActive);
    if (!hasActive) {
        return;
    }

    const uint64_t stage = static_cast<uint64_t>(active->stage);
    const uint64_t fault_error = static_cast<uint64_t>(active->fault.error);
    paramOut(cp, "tcpActiveStage", stage);
    paramOut(cp, "tcpActiveAttemptId", active->attemptId);
    serializeTcpEntry(cp, "tcpActiveEntry", active->entry);
    serializeTcpBeat(cp, "tcpActiveBeat", active->beat);
    paramOut(cp, "tcpActiveFaultError", fault_error);
    paramOut(cp, "tcpActiveFaultLatched", active->fault.latched);
    paramOut(cp, "tcpActiveExecDone", active->visibility.execDone);
    paramOut(cp, "tcpActiveVisDone", active->visibility.visDone);
    paramOut(cp, "tcpActiveDestVisiblePending",
             active->visibility.destVisiblePending);
}

void
TcpEngine::unserialize(CheckpointIn &cp)
{
    bool hasActive = false;
    paramIn(cp, "tcpHasActive", hasActive);
    uint64_t restored_next_beat_id = 1;
    optParamIn(cp, "tcpNextBeatId", restored_next_beat_id, false);
    nextBeatId = restored_next_beat_id;
    active.reset();
    pendingCommit = PendingCommit{};
    if (!hasActive) {
        return;
    }

    WorkItem work;
    uint64_t stage = 0;
    uint64_t fault_error = 0;
    paramIn(cp, "tcpActiveStage", stage);
    paramIn(cp, "tcpActiveAttemptId", work.attemptId);
    work.entry = unserializeTcpEntry(cp, "tcpActiveEntry");
    work.beat = unserializeTcpBeat(cp, "tcpActiveBeat");
    paramIn(cp, "tcpActiveFaultError", fault_error);
    paramIn(cp, "tcpActiveFaultLatched", work.fault.latched);
    paramIn(cp, "tcpActiveExecDone", work.visibility.execDone);
    paramIn(cp, "tcpActiveVisDone", work.visibility.visDone);
    paramIn(cp, "tcpActiveDestVisiblePending",
            work.visibility.destVisiblePending);

    fatal_if(stage == static_cast<uint64_t>(Stage::Idle) ||
             stage > static_cast<uint64_t>(Stage::Terminal),
             "%s restored checkpoint contains invalid active TCP stage %llu\n",
             engineName.c_str(), static_cast<unsigned long long>(stage));
    work.stage = static_cast<Stage>(stage);
    work.fault.error = static_cast<LpuErrorCode>(fault_error);
    work.entry.header.sourceModule = "TcpEngineCheckpoint";
    work.entry.header.destModule = "TcpEngine";
    work.entry.header.lifetime = PayloadLifetime::UntilTerminal;
    work.entry.header.ownership = PayloadOwnership::CopiedBytes;
    work.entry.header.copyMovePolicy = "restore-tcp-payload";

    fatal_if(!validEntry(work.entry),
             "%s restored checkpoint contains invalid active TCP entry\n",
             engineName.c_str());
    fatal_if(work.beat.sourceBytes > work.beat.sourcePayload.size() ||
             work.beat.destBytes > work.beat.destPayload.size(),
             "%s restored checkpoint contains oversized active TCP beat\n",
             engineName.c_str());
    if (nextBeatId <= work.beat.beatId) {
        nextBeatId = work.beat.beatId + 1;
    }
    active = std::move(work);
}

} // namespace gem5::lpu
