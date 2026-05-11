#include "lpu/dma/dma_engine.hh"

#include <algorithm>
#include <limits>
#include <string>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/LpuDMA.hh"
#include "mem/packet.hh"
#include "sim/core.hh"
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
    header.sourceModule = "DmaEngineCheckpoint";
    header.destModule = "DmaEngine";
    header.lifetime = static_cast<PayloadLifetime>(lifetime);
    header.ownership = static_cast<PayloadOwnership>(ownership);
    header.copyMovePolicy = "restore-dma-payload";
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
serializeDmaDescriptor(CheckpointOut &cp, const std::string &prefix,
                       const DmaQueueEntry::DescriptorSnapshot &desc)
{
    const uint64_t dir = static_cast<uint64_t>(desc.dir);
    const uint64_t swizzle_mode = static_cast<uint64_t>(desc.swizzleMode);
    const uint64_t accepted_fault = static_cast<uint64_t>(
        desc.acceptedFault);
    arrayParamOut(cp, prefix + "RawDescExtBytes", desc.rawDescExtBytes);
    paramOut(cp, prefix + "Dir", dir);
    paramOut(cp, prefix + "Gaddr", desc.gaddr);
    paramOut(cp, prefix + "Saddr", desc.saddr);
    paramOut(cp, prefix + "XCount", desc.xCount);
    paramOut(cp, prefix + "YCount", desc.yCount);
    paramOut(cp, prefix + "GStride", desc.gStride);
    paramOut(cp, prefix + "SStride", desc.sStride);
    serializeLayoutRow(cp, prefix + "Layout", desc.layoutRow);
    paramOut(cp, prefix + "SwizzleMode", swizzle_mode);
    paramOut(cp, prefix + "GbarEnabled", desc.gbarEnabled);
    paramOut(cp, prefix + "GbarGroup", desc.gbar.group);
    paramOut(cp, prefix + "GbarMember", desc.gbar.member);
    paramOut(cp, prefix + "IssueOrderEnabled", desc.issueOrderEnabled);
    paramOut(cp, prefix + "IssueOrderGroup", desc.issueOrder.group);
    paramOut(cp, prefix + "IssueOrderPhase", desc.issueOrder.phase);
    paramOut(cp, prefix + "AcceptedFault", accepted_fault);
}

DmaQueueEntry::DescriptorSnapshot
unserializeDmaDescriptor(CheckpointIn &cp, const std::string &prefix)
{
    DmaQueueEntry::DescriptorSnapshot desc;
    uint64_t dir = 0;
    uint64_t swizzle_mode = 0;
    uint64_t accepted_fault = 0;
    arrayParamIn(cp, prefix + "RawDescExtBytes",
                 desc.rawDescExtBytes.data(), desc.rawDescExtBytes.size());
    paramIn(cp, prefix + "Dir", dir);
    paramIn(cp, prefix + "Gaddr", desc.gaddr);
    paramIn(cp, prefix + "Saddr", desc.saddr);
    paramIn(cp, prefix + "XCount", desc.xCount);
    paramIn(cp, prefix + "YCount", desc.yCount);
    paramIn(cp, prefix + "GStride", desc.gStride);
    paramIn(cp, prefix + "SStride", desc.sStride);
    desc.layoutRow = unserializeLayoutRow(cp, prefix + "Layout");
    paramIn(cp, prefix + "SwizzleMode", swizzle_mode);
    paramIn(cp, prefix + "GbarEnabled", desc.gbarEnabled);
    paramIn(cp, prefix + "GbarGroup", desc.gbar.group);
    paramIn(cp, prefix + "GbarMember", desc.gbar.member);
    paramIn(cp, prefix + "IssueOrderEnabled", desc.issueOrderEnabled);
    paramIn(cp, prefix + "IssueOrderGroup", desc.issueOrder.group);
    paramIn(cp, prefix + "IssueOrderPhase", desc.issueOrder.phase);
    paramIn(cp, prefix + "AcceptedFault", accepted_fault);
    desc.dir = static_cast<DmaQueueEntry::Direction>(dir);
    desc.swizzleMode = static_cast<SwizzleMode>(swizzle_mode);
    desc.acceptedFault = static_cast<LpuErrorCode>(accepted_fault);
    return desc;
}

void
serializeDmaEntry(CheckpointOut &cp, const std::string &prefix,
                  const DmaQueueEntry &entry)
{
    const uint64_t ownership = static_cast<uint64_t>(entry.ownership);
    serializeHeader(cp, prefix + "Header", entry.header);
    paramOut(cp, prefix + "Token", entry.token.bits);
    paramOut(cp, prefix + "DescriptorId", entry.descriptorId);
    serializeDmaDescriptor(cp, prefix + "Desc", entry.desc);
    paramOut(cp, prefix + "Ownership", ownership);
    paramOut(cp, prefix + "DescriptorDigest", entry.descriptorDigest);
}

DmaQueueEntry
unserializeDmaEntry(CheckpointIn &cp, const std::string &prefix)
{
    DmaQueueEntry entry;
    uint64_t ownership = 0;
    entry.header = unserializeHeader(cp, prefix + "Header");
    paramIn(cp, prefix + "Token", entry.token.bits);
    paramIn(cp, prefix + "DescriptorId", entry.descriptorId);
    entry.desc = unserializeDmaDescriptor(cp, prefix + "Desc");
    paramIn(cp, prefix + "Ownership", ownership);
    paramIn(cp, prefix + "DescriptorDigest", entry.descriptorDigest);
    entry.ownership = static_cast<PayloadOwnership>(ownership);
    return entry;
}

void
serializeDmaBeat(CheckpointOut &cp, const std::string &prefix,
                 const DmaBeat &beat)
{
    const uint64_t kind = static_cast<uint64_t>(beat.kind);
    paramOut(cp, prefix + "BeatId", beat.beatId);
    paramOut(cp, prefix + "Token", beat.token.bits);
    paramOut(cp, prefix + "Kind", kind);
    paramOut(cp, prefix + "GmemAddr", beat.gmemAddr);
    paramOut(cp, prefix + "SmemAddr", beat.smemAddr);
    paramOut(cp, prefix + "Bytes", beat.bytes);
    paramOut(cp, prefix + "Row", beat.row);
    paramOut(cp, prefix + "RowOffset", beat.rowOffset);
    serializeLayoutRow(cp, prefix + "Layout", beat.layoutRow);
    arrayParamOut(cp, prefix + "Payload", beat.payload.data);
    paramOut(cp, prefix + "Attempt", beat.attempt);
    serializeDebugId(cp, prefix + "Debug", beat.debugId);
}

DmaBeat
unserializeDmaBeat(CheckpointIn &cp, const std::string &prefix)
{
    DmaBeat beat;
    uint64_t kind = 0;
    paramIn(cp, prefix + "BeatId", beat.beatId);
    paramIn(cp, prefix + "Token", beat.token.bits);
    paramIn(cp, prefix + "Kind", kind);
    paramIn(cp, prefix + "GmemAddr", beat.gmemAddr);
    paramIn(cp, prefix + "SmemAddr", beat.smemAddr);
    paramIn(cp, prefix + "Bytes", beat.bytes);
    paramIn(cp, prefix + "Row", beat.row);
    paramIn(cp, prefix + "RowOffset", beat.rowOffset);
    beat.layoutRow = unserializeLayoutRow(cp, prefix + "Layout");
    arrayParamIn(cp, prefix + "Payload", beat.payload.data.data(),
                 beat.payload.data.size());
    paramIn(cp, prefix + "Attempt", beat.attempt);
    beat.debugId = unserializeDebugId(cp, prefix + "Debug");
    beat.kind = static_cast<DmaBeatKind>(kind);
    return beat;
}

void
serializeDmaBeatDeque(CheckpointOut &cp, const std::string &prefix,
                      const std::deque<DmaBeat> &beats)
{
    const uint64_t count = beats.size();
    paramOut(cp, prefix + "Count", count);
    for (std::size_t i = 0; i < beats.size(); ++i) {
        serializeDmaBeat(cp, prefix + std::to_string(i), beats[i]);
    }
}

std::deque<DmaBeat>
unserializeDmaBeatDeque(CheckpointIn &cp, const std::string &prefix)
{
    uint64_t count = 0;
    paramIn(cp, prefix + "Count", count);
    std::deque<DmaBeat> beats;
    for (uint64_t i = 0; i < count; ++i) {
        beats.push_back(unserializeDmaBeat(
            cp, prefix + std::to_string(i)));
    }
    return beats;
}

void
serializeDmaGmemResp(CheckpointOut &cp, const std::string &prefix,
                     const DmaGmemResp &resp)
{
    const uint64_t status = static_cast<uint64_t>(resp.status);
    const uint64_t error = static_cast<uint64_t>(resp.error);
    paramOut(cp, prefix + "RequestId", resp.requestId);
    paramOut(cp, prefix + "Status", status);
    paramOut(cp, prefix + "Error", error);
    serializeDmaBeat(cp, prefix + "Beat", resp.beat);
    arrayParamOut(cp, prefix + "Payload", resp.payload.data);
    paramOut(cp, prefix + "Bytes", resp.bytes);
    serializeDebugId(cp, prefix + "Debug", resp.debugId);
}

DmaGmemResp
unserializeDmaGmemResp(CheckpointIn &cp, const std::string &prefix)
{
    DmaGmemResp resp;
    uint64_t status = 0;
    uint64_t error = 0;
    paramIn(cp, prefix + "RequestId", resp.requestId);
    paramIn(cp, prefix + "Status", status);
    paramIn(cp, prefix + "Error", error);
    resp.beat = unserializeDmaBeat(cp, prefix + "Beat");
    arrayParamIn(cp, prefix + "Payload", resp.payload.data.data(),
                 resp.payload.data.size());
    paramIn(cp, prefix + "Bytes", resp.bytes);
    resp.debugId = unserializeDebugId(cp, prefix + "Debug");
    resp.status = static_cast<LpuStatus>(status);
    resp.error = static_cast<LpuErrorCode>(error);
    resp.header.sourceModule = "DmaEngineCheckpoint";
    resp.header.destModule = "DmaEngine";
    resp.header.status = resp.status;
    resp.header.debugId = resp.debugId;
    return resp;
}

void
serializeDmaRespDeque(CheckpointOut &cp, const std::string &prefix,
                      const std::deque<DmaGmemResp> &responses)
{
    const uint64_t count = responses.size();
    paramOut(cp, prefix + "Count", count);
    for (std::size_t i = 0; i < responses.size(); ++i) {
        serializeDmaGmemResp(cp, prefix + std::to_string(i),
                             responses[i]);
    }
}

std::deque<DmaGmemResp>
unserializeDmaRespDeque(CheckpointIn &cp, const std::string &prefix)
{
    uint64_t count = 0;
    if (!optParamIn(cp, prefix + "Count", count, false)) {
        return {};
    }
    std::deque<DmaGmemResp> responses;
    for (uint64_t i = 0; i < count; ++i) {
        responses.push_back(unserializeDmaGmemResp(
            cp, prefix + std::to_string(i)));
    }
    return responses;
}

} // namespace

DmaEngine::DmaStats::DmaStats(statistics::Group *parent)
    : statistics::Group(parent, "dmaLocal"),
      ADD_STAT(accepted, statistics::units::Count::get(),
               "Accepted DMA operations"),
      ADD_STAT(g2sBytes, statistics::units::Byte::get(),
               "DMA bytes moved from GMEM to SMEM"),
      ADD_STAT(s2gBytes, statistics::units::Byte::get(),
               "DMA bytes moved from SMEM to GMEM"),
      ADD_STAT(gmemPacketsIssued, statistics::units::Count::get(),
               "GMEM timing packets accepted by the memory system"),
      ADD_STAT(gmemOutstandingCycles, statistics::units::Cycle::get(),
               "Cycles with at least one outstanding GMEM timing packet"),
      ADD_STAT(gmemSendBlocked, statistics::units::Count::get(),
               "GMEM sendTimingReq false responses"),
      ADD_STAT(recvReqRetry, statistics::units::Count::get(),
               "GMEM recvReqRetry callbacks"),
      smemReplayByReason(this, "smemReplayByReason",
                         statistics::units::Count::get(),
                         "DMA SMEM replays by SRAM reason"),
      ADD_STAT(issueOrderBlockedCycles, statistics::units::Cycle::get(),
               "DMA issue-order blocked cycles"),
      ADD_STAT(gbarWaitCycles, statistics::units::Cycle::get(),
               "DMA multicast gbar wait cycles"),
      ADD_STAT(execToVisLatency, statistics::units::Cycle::get(),
               "DMA cycles between exec_done and vis_done"),
      asyncFaultByCode(this, "asyncFaultByCode",
                       statistics::units::Count::get(),
                       "DMA async faults by LPU error code")
{
    smemReplayByReason.init(static_cast<unsigned>(SramReplayReason::NumReasons));
    asyncFaultByCode.init(16);
}

DmaEngine::DmaEngine(
    const std::string &name, SmemSubsystem &smem_subsystem,
    CompletionTable &completion_table, RequestorID requestor_id,
    uint16_t max_outstanding_gmem, statistics::Group *stats_parent)
    : DmaEngine(
          name, smem_subsystem,
          [&completion_table](const CompletionUpdateReq &req) {
              return completion_table.tryUpdate(req);
          },
          requestor_id, max_outstanding_gmem, stats_parent)
{
}

DmaEngine::DmaEngine(
    const std::string &name, SmemSubsystem &smem_subsystem,
    std::function<CompletionUpdateResp(const CompletionUpdateReq &)>
        completion_update,
    RequestorID requestor_id, uint16_t max_outstanding_gmem,
    statistics::Group *stats_parent)
    : engineName(name),
      smem(smem_subsystem),
      completionUpdate(std::move(completion_update)),
      requestorId(requestor_id),
      maxOutstandingGmem(max_outstanding_gmem),
      gmemPort(name + ".gmem", *this),
      stats(stats_parent)
{
    fatal_if(maxOutstandingGmem == 0,
             "%s requires non-zero GMEM outstanding credits\n",
             engineName.c_str());
}

DmaEngine::~DmaEngine()
{
    if (retryShadow) {
        destroyPacket(retryShadow->pkt);
    }
    for (auto &entry : outstandingGmem) {
        destroyPacket(entry.second.pkt);
    }
}

Port &
DmaEngine::getGmemPort()
{
    return gmemPort;
}

void
DmaEngine::setSharedStats(LpuStatsRoot *stats_root)
{
    sharedStats = stats_root;
}

bool
DmaEngine::isG2S(const DmaQueueEntry &entry)
{
    return entry.desc.dir == DmaQueueEntry::Direction::GmemToSmem;
}

uint32_t
DmaEngine::totalBytes(const DmaQueueEntry &entry)
{
    return static_cast<uint32_t>(entry.desc.xCount) *
        static_cast<uint32_t>(entry.desc.yCount);
}

bool
DmaEngine::validEntry(const DmaQueueEntry &entry)
{
    return entry.token.validBits() && entry.desc.xCount != 0 &&
        entry.desc.yCount != 0 && totalBytes(entry) != 0 &&
        entry.desc.layoutRow.layoutRowId != LayoutRowId::Invalid &&
        (!entry.desc.issueOrderEnabled || isG2S(entry)) &&
        (!entry.desc.gbarEnabled || isG2S(entry));
}

LpuErrorCode
DmaEngine::packetError(PacketPtr pkt)
{
    if (pkt == nullptr || !pkt->isError()) {
        return LpuErrorCode::None;
    }
    return pkt->cmd.toInt() == MemCmd::BadAddressError ?
        LpuErrorCode::BoundsFault : LpuErrorCode::AsyncRuntimeFault;
}

void
DmaEngine::ensureCommitBundle()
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
DmaEngine::applyStats(const CommitDelta &delta)
{
    stats.accepted += delta.accepted;
    stats.g2sBytes += delta.g2sBytes;
    stats.s2gBytes += delta.s2gBytes;
    stats.gmemPacketsIssued += delta.gmemPacketsIssued;
    stats.gmemSendBlocked += delta.gmemSendBlocked;
    stats.recvReqRetry += delta.recvReqRetry;
    stats.smemReplayByReason[
        static_cast<unsigned>(SramReplayReason::SameCycleSameBankGroup)] +=
        delta.smemReplay;
    if (delta.asyncFaults != 0) {
        stats.asyncFaultByCode[errorIndex(LpuErrorCode::AsyncRuntimeFault)] +=
            delta.asyncFaults;
    }
    if (sharedStats != nullptr) {
        if (delta.g2sBytes != 0) {
            if (delta.hasDebugId) {
                sharedStats->recordEngineBytes(
                    LpuEngineKind::Dma, LpuEngineDirection::Dir0,
                    delta.g2sBytes, delta.debugId);
            } else {
                sharedStats->recordEngineBytes(
                    LpuEngineKind::Dma, LpuEngineDirection::Dir0,
                    delta.g2sBytes);
            }
        }
        if (delta.s2gBytes != 0) {
            if (delta.hasDebugId) {
                sharedStats->recordEngineBytes(
                    LpuEngineKind::Dma, LpuEngineDirection::Dir1,
                    delta.s2gBytes, delta.debugId);
            } else {
                sharedStats->recordEngineBytes(
                    LpuEngineKind::Dma, LpuEngineDirection::Dir1,
                    delta.s2gBytes);
            }
        }
        for (uint64_t i = 0; i < delta.gmemSendBlocked + delta.recvReqRetry;
             ++i) {
            sharedStats->recordGmemRetry();
        }
    }
}

void
DmaEngine::buildBeatPlan(WorkItem &work) const
{
    uint64_t next_id = nextBeatId;
    for (uint16_t row = 0; row < work.entry.desc.yCount; ++row) {
        uint32_t row_remaining = work.entry.desc.xCount;
        uint32_t row_offset = 0;
        while (row_remaining != 0) {
            const auto chunk =
                static_cast<uint16_t>(std::min<uint32_t>(
                    row_remaining, maxBeatBytes));
            DmaBeat beat;
            beat.beatId = next_id++;
            beat.token = work.entry.token;
            beat.kind = isG2S(work.entry) ?
                DmaBeatKind::GmemRead : DmaBeatKind::SmemRead;
            beat.gmemAddr = work.entry.desc.gaddr +
                static_cast<Addr>(row) * work.entry.desc.gStride +
                row_offset;
            beat.smemAddr = work.entry.desc.saddr +
                static_cast<uint32_t>(row) * work.entry.desc.sStride +
                row_offset;
            beat.bytes = chunk;
            beat.row = row;
            beat.rowOffset = row_offset;
            beat.layoutRow = work.entry.desc.layoutRow;
            beat.debugId = work.entry.header.debugId;
            beat.debugId.tokenBits = work.entry.token.bits;
            beat.debugId.descriptorId = work.entry.descriptorId;
            work.beatPlan.push_back(beat);
            row_remaining -= chunk;
            row_offset += chunk;
        }
    }
}

LpuStatus
DmaEngine::tryAccept(const DmaQueueEntry &entry)
{
    if (!validEntry(entry)) {
        return LpuStatus::Reject;
    }
    if (active) {
        return LpuStatus::Stall;
    }

    WorkItem work;
    work.entry = entry;
    work.stage = Stage::SourceIssue;
    work.entry.header.sourceModule =
        work.entry.header.sourceModule == nullptr ?
        "TensorScheduler" : work.entry.header.sourceModule;
    work.entry.header.destModule = "DmaEngine";
    work.entry.header.lifetime = PayloadLifetime::UntilTerminal;
    work.entry.header.ownership = PayloadOwnership::CopiedBytes;
    work.entry.header.copyMovePolicy = "copy-dma-grant";
    if (work.entry.descriptorId == 0) {
        work.entry.descriptorId = work.entry.descriptorDigest;
    }
    work.entry.desc.swizzleMode = work.entry.desc.layoutRow.swizzleMode;
    if (entry.desc.acceptedFault != LpuErrorCode::None) {
        work.fault.latched = true;
        work.fault.error = entry.desc.acceptedFault;
    }
    buildBeatPlan(work);
    nextBeatId += work.beatPlan.size();
    active = std::move(work);

    ensureCommitBundle();
    ++pendingCommit.stats.accepted;
    if (active->fault.latched) {
        ++pendingCommit.stats.asyncFaults;
        active->stage = Stage::Terminal;
    }

    DPRINTF(LpuDMA, "%s dma_accept token=%#llx desc=%llu dir=%u bytes=%u\n",
            engineName.c_str(),
            static_cast<unsigned long long>(entry.token.bits),
            static_cast<unsigned long long>(entry.descriptorId),
            static_cast<unsigned>(entry.desc.dir), totalBytes(entry));
    return LpuStatus::Accept;
}

LpuStatus
DmaEngine::tryAcceptGrant(const SchedulerGrant &grant)
{
    if (!grant.valid || grant.grantClass != GrantClass::DmaIssue ||
        !std::holds_alternative<DmaQueueEntry>(grant.payload)) {
        return LpuStatus::Reject;
    }
    auto entry = std::get<DmaQueueEntry>(grant.payload);
    entry.token = grant.token;
    entry.header.sourceModule = "TensorScheduler";
    entry.header.destModule = "DmaEngine";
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
DmaEngine::busy() const
{
    return active.has_value();
}

bool
DmaEngine::hasPeerOwnedTimingPackets() const
{
    return !outstandingGmem.empty();
}

bool
DmaEngine::hasSerializableLiveState() const
{
    return active.has_value() || retryShadow.has_value() ||
        !gmemResponses.empty();
}

std::size_t
DmaEngine::outstandingGmemCount() const
{
    return outstandingGmem.size();
}

std::size_t
DmaEngine::beatPlanDepth() const
{
    return active ? active->beatPlan.size() : 0;
}

bool
DmaEngine::retryPending() const
{
    return retryShadow.has_value();
}

Token
DmaEngine::activeToken() const
{
    return active ? active->entry.token : Token{};
}

DmaFaultRecord
DmaEngine::activeFault() const
{
    return active ? active->fault : DmaFaultRecord{};
}

LpuReqHeader
DmaEngine::engineHeader(const char *dest) const
{
    LpuReqHeader header;
    if (active) {
        header = active->entry.header;
    }
    header.sourceModule = "DmaEngine";
    header.destModule = dest;
    header.lifetime = PayloadLifetime::UntilTerminal;
    header.ownership = PayloadOwnership::CopiedBytes;
    header.copyMovePolicy = "copy-dma-payload";
    if (active) {
        header.debugId = active->entry.header.debugId;
        header.debugId.tokenBits = active->entry.token.bits;
    }
    return header;
}

SramPortReq
DmaEngine::makeSmemReq(const DmaBeat &beat, SramOp op) const
{
    SramPortReq req;
    req.header = engineHeader("SmemSubsystem");
    req.op = op;
    req.addr = beat.smemAddr;
    req.bytes = beat.bytes;
    req.layoutRow = beat.layoutRow;
    if (op == SramOp::Write) {
        for (uint16_t i = 0; i < beat.bytes; ++i) {
            const auto lane = beat.layoutRow.layoutRowId ==
                    LayoutRowId::TdmaG2SLinear ?
                static_cast<uint8_t>((beat.smemAddr + i) & 0xff) :
                static_cast<uint8_t>(i);
            req.writeData.data[lane] = beat.payload.data[i];
        }
    }
    req.clientId = SramClientId::DmaEngine;
    req.debugId = beat.debugId;
    return req;
}

CompletionUpdateReq
DmaEngine::makeCompletionUpdateReq(
    CompletionUpdateKind kind, LpuErrorCode error) const
{
    CompletionUpdateReq req;
    req.header = engineHeader("CompletionTable");
    req.token = active->entry.token;
    req.kind = kind;
    req.errcode = error;
    return req;
}

void
DmaEngine::latchFault(LpuErrorCode error)
{
    if (!active || active->fault.latched) {
        return;
    }
    active->fault.latched = true;
    active->fault.error = error == LpuErrorCode::None ?
        LpuErrorCode::AsyncRuntimeFault : error;
    ensureCommitBundle();
    ++pendingCommit.stats.asyncFaults;
}

bool
DmaEngine::markCompletionExecDone()
{
    if (!active || active->execDone) {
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
    active->execDone = true;
    return true;
}

bool
DmaEngine::markCompletionVisDone()
{
    if (!active || active->visDone) {
        return true;
    }
    const auto kind = active->fault.latched ?
        CompletionUpdateKind::VisDoneErr : CompletionUpdateKind::VisDoneOk;
    const auto resp = completionUpdate(
        makeCompletionUpdateReq(kind, active->fault.error));
    if (resp.status != LpuStatus::Accept) {
        return false;
    }
    active->visDone = true;
    return true;
}

void
DmaEngine::finishIfTerminalReady()
{
    if (!active || active->stage != Stage::Terminal ||
        !outstandingGmem.empty()) {
        return;
    }
    if (!markCompletionExecDone()) {
        return;
    }
    if (!markCompletionVisDone()) {
        return;
    }
    DPRINTF(LpuDMA, "%s dma_done token=%#llx error=%u\n",
            engineName.c_str(),
            static_cast<unsigned long long>(active->entry.token.bits),
            static_cast<unsigned>(active->fault.error));
    active.reset();
}

DmaGmemTxn
DmaEngine::buildGmemTxn(const DmaBeat &beat, MemCmd cmd)
{
    DmaGmemTxn txn;
    txn.requestId = nextRequestId++;
    txn.beat = beat;
    auto req = std::make_shared<Request>(
        beat.gmemAddr, beat.bytes, Request::UNCACHEABLE, requestorId);
    req->taskId(context_switch_task_id::DMA);
    txn.pkt = new Packet(req, cmd);
    txn.pkt->allocate();
    if (cmd == MemCmd::WriteReq) {
        txn.pkt->setData(beat.payload.data.data());
    }
    auto *sender = new DmaSenderState(txn.requestId);
    txn.pkt->pushSenderState(sender);
    txn.firstIssueTick = curTick();
    return txn;
}

bool
DmaEngine::sendGmemTxn(DmaGmemTxn &txn)
{
    if (outstandingGmem.size() >= maxOutstandingGmem) {
        return false;
    }
    if (!gmemPort.sendBeat(txn)) {
        retryShadow = RetryShadow{
            txn.requestId, txn.beat, txn.pkt, txn.firstIssueTick};
        txn.pkt = nullptr;
        ensureCommitBundle();
        ++pendingCommit.stats.gmemSendBlocked;
        DPRINTF(LpuDMA,
                "%s dma_gmem_retry request=%llu reason=send-blocked\n",
                engineName.c_str(),
                static_cast<unsigned long long>(retryShadow->requestId));
        return false;
    }
    txn.timingAccepted = true;
    outstandingGmem.emplace(txn.requestId, txn);
    txn.pkt = nullptr;
    ensureCommitBundle();
    ++pendingCommit.stats.gmemPacketsIssued;
    DPRINTF(LpuDMA,
            "%s dma_beat_issue_gmem beat=%llu request=%llu addr=%#llx "
            "bytes=%u outstanding=%zu\n",
            engineName.c_str(),
            static_cast<unsigned long long>(txn.beat.beatId),
            static_cast<unsigned long long>(txn.requestId),
            static_cast<unsigned long long>(txn.beat.gmemAddr),
            txn.beat.bytes, outstandingGmem.size());
    return true;
}

bool
DmaEngine::tryIssueRetryShadow()
{
    if (!retryShadow || !retryShadow->retryReady ||
        outstandingGmem.size() >= maxOutstandingGmem) {
        return false;
    }
    DmaGmemTxn txn;
    txn.requestId = retryShadow->requestId;
    txn.beat = retryShadow->beat;
    txn.pkt = retryShadow->pkt;
    txn.firstIssueTick = retryShadow->firstIssueTick;
    if (!gmemPort.sendBeat(txn)) {
        return false;
    }
    txn.timingAccepted = true;
    fatal_if(!active, "%s accepted retry without active DMA work\n",
             engineName.c_str());
    if (txn.beat.kind == DmaBeatKind::GmemRead) {
        fatal_if(active->beatPlan.empty() ||
                 active->beatPlan.front().beatId != txn.beat.beatId,
                 "%s accepted retry read beat=%llu that does not match "
                 "the source queue\n",
                 engineName.c_str(),
                 static_cast<unsigned long long>(txn.beat.beatId));
        active->beatPlan.pop_front();
        active->allSourceIssued = active->beatPlan.empty();
    } else {
        fatal_if(txn.beat.kind != DmaBeatKind::GmemWrite,
                 "%s accepted retry for non-GMEM beat=%llu\n",
                 engineName.c_str(),
                 static_cast<unsigned long long>(txn.beat.beatId));
        fatal_if(active->s2gWriteBeats.empty() ||
                 active->s2gWriteBeats.front().beatId != txn.beat.beatId,
                 "%s accepted retry write beat=%llu that does not match "
                 "the S2G write queue\n",
                 engineName.c_str(),
                 static_cast<unsigned long long>(txn.beat.beatId));
        active->s2gWriteBeats.pop_front();
        ensureCommitBundle();
        pendingCommit.stats.s2gBytes += txn.beat.bytes;
    }
    retryShadow->pkt = nullptr;
    retryShadow.reset();
    outstandingGmem.emplace(txn.requestId, txn);
    ensureCommitBundle();
    ++pendingCommit.stats.gmemPacketsIssued;
    return true;
}

bool
DmaEngine::tryIssueGmemRead(DmaBeat &beat)
{
    DmaGmemTxn txn = buildGmemTxn(beat, MemCmd::ReadReq);
    const bool accepted = sendGmemTxn(txn);
    if (!accepted && txn.pkt != nullptr) {
        destroyPacket(txn.pkt);
    }
    return accepted;
}

bool
DmaEngine::tryIssueGmemWrite(DmaBeat &beat)
{
    DmaGmemTxn txn = buildGmemTxn(beat, MemCmd::WriteReq);
    const bool accepted = sendGmemTxn(txn);
    if (!accepted && txn.pkt != nullptr) {
        destroyPacket(txn.pkt);
    }
    return accepted;
}

void
DmaEngine::destroyPacket(PacketPtr pkt) const
{
    if (pkt == nullptr) {
        return;
    }
    if (auto *sender = dynamic_cast<DmaSenderState *>(pkt->senderState)) {
        pkt->senderState = sender->predecessor;
        delete sender;
    }
    delete pkt;
}

void
DmaEngine::recvTimingResp(PacketPtr pkt)
{
    auto *sender = pkt->findNextSenderState<DmaSenderState>();
    fatal_if(sender == nullptr,
             "%s received GMEM timing response without DMA sender state\n",
             engineName.c_str());
    const uint64_t request_id = sender->requestId;
    auto it = outstandingGmem.find(request_id);
    fatal_if(it == outstandingGmem.end(),
             "%s received unknown GMEM response request=%llu\n",
             engineName.c_str(),
             static_cast<unsigned long long>(request_id));
    DmaGmemResp resp;
    resp.header.sourceModule = "GmemTiming";
    resp.header.destModule = "DmaEngine";
    resp.header.status = pkt->isError() ? LpuStatus::DoneErr :
        LpuStatus::DoneOk;
    resp.header.debugId = it->second.beat.debugId;
    resp.requestId = request_id;
    resp.status = resp.header.status;
    resp.error = packetError(pkt);
    resp.beat = it->second.beat;
    resp.bytes = it->second.beat.bytes;
    resp.debugId = it->second.beat.debugId;
    if (!pkt->isError() && it->second.beat.kind == DmaBeatKind::GmemRead) {
        const uint8_t *data = pkt->getConstPtr<uint8_t>();
        std::copy_n(data, resp.bytes, resp.payload.data.begin());
    }
    gmemResponses.push_back(resp);
    outstandingGmem.erase(it);
    destroyPacket(pkt);
}

void
DmaEngine::recvReqRetry()
{
    ensureCommitBundle();
    ++pendingCommit.stats.recvReqRetry;
    if (retryShadow) {
        retryShadow->retryReady = true;
    }
    DPRINTF(LpuDMA, "%s dma_gmem_retry release\n", engineName.c_str());
}

void
DmaEngine::evaluateG2S()
{
    if (!active || active->stage != Stage::SourceIssue) {
        return;
    }
    if (retryShadow) {
        tryIssueRetryShadow();
        return;
    }
    while (!active->beatPlan.empty() && !active->fault.latched) {
        if (outstandingGmem.size() >= maxOutstandingGmem) {
            break;
        }
        auto beat = active->beatPlan.front();
        if (!tryIssueGmemRead(beat)) {
            break;
        }
        active->beatPlan.pop_front();
    }
    active->allSourceIssued = active->beatPlan.empty();
}

bool
DmaEngine::materializeNextSmemWrite()
{
    if (!active || active->smemWrites.empty()) {
        return false;
    }
    auto ordered = std::min_element(
        active->smemWrites.begin(), active->smemWrites.end(),
        [](const DmaBeat &lhs, const DmaBeat &rhs) {
            return lhs.beatId < rhs.beatId;
        });
    auto beat = *ordered;
    const auto admission = smem.tryAcceptInternal(
        makeSmemReq(beat, SramOp::Write));
    if (admission.status == LpuStatus::Replay) {
        ++ordered->attempt;
        ensureCommitBundle();
        ++pendingCommit.stats.smemReplay;
        if (ordered->attempt > defaultReplayLimit) {
            latchFault(LpuErrorCode::AsyncRuntimeFault);
            active->stage = Stage::Terminal;
        }
        return false;
    }
    if (admission.status == LpuStatus::Stall) {
        return false;
    }
    if (admission.status != LpuStatus::Accept) {
        latchFault(admission.error);
        active->stage = Stage::Terminal;
        return false;
    }
    ensureCommitBundle();
    pendingCommit.stats.g2sBytes += beat.bytes;
    DPRINTF(LpuDMA, "%s dma_smem_materialize beat=%llu addr=%#x bytes=%u\n",
            engineName.c_str(),
            static_cast<unsigned long long>(beat.beatId), beat.smemAddr,
            beat.bytes);
    active->smemWrites.erase(ordered);
    return true;
}

void
DmaEngine::evaluateS2G()
{
    if (!active || active->stage != Stage::SourceIssue) {
        return;
    }
    if (retryShadow) {
        tryIssueRetryShadow();
        return;
    }
    while (!active->beatPlan.empty() && !active->fault.latched) {
        auto &beat = active->beatPlan.front();
        const auto admission = smem.tryAcceptInternal(
            makeSmemReq(beat, SramOp::Read));
        if (admission.status == LpuStatus::Replay) {
            ++beat.attempt;
            ensureCommitBundle();
            ++pendingCommit.stats.smemReplay;
            if (beat.attempt > defaultReplayLimit) {
                latchFault(LpuErrorCode::AsyncRuntimeFault);
                active->stage = Stage::Terminal;
            }
            break;
        }
        if (admission.status == LpuStatus::Stall) {
            break;
        }
        if (admission.status != LpuStatus::Accept) {
            latchFault(admission.error);
            active->stage = Stage::Terminal;
            break;
        }
        auto resp = smem.takeResp(SramClientId::DmaEngine);
        if (!resp) {
            break;
        }
        if (resp->status == LpuStatus::DoneErr) {
            latchFault(resp->error);
            active->stage = Stage::Terminal;
            break;
        }
        enqueueS2GWriteFromSmemResp(*resp);
        active->beatPlan.pop_front();
    }
    active->allSourceIssued = active->beatPlan.empty();
}

void
DmaEngine::enqueueS2GWriteFromSmemResp(const SramPortResp &resp)
{
    if (!active) {
        return;
    }
    DmaBeat beat;
    beat.beatId = nextBeatId++;
    beat.token = active->entry.token;
    beat.kind = DmaBeatKind::GmemWrite;
    beat.gmemAddr = active->entry.desc.gaddr +
        static_cast<Addr>(resp.debugId.moduleId);
    beat.smemAddr = 0;
    beat.bytes = resp.bytes;
    beat.layoutRow = active->entry.desc.layoutRow;
    beat.debugId = resp.debugId;
    for (uint16_t i = 0; i < resp.projection.bytes; ++i) {
        const auto &span_byte = resp.projection.byteMap[i];
        beat.payload.data[i] = resp.readData.data[span_byte.containerLane];
    }

    if (!active->beatPlan.empty()) {
        const auto &source = active->beatPlan.front();
        beat.beatId = source.beatId;
        beat.gmemAddr = source.gmemAddr;
        beat.smemAddr = source.smemAddr;
        beat.row = source.row;
        beat.rowOffset = source.rowOffset;
        beat.debugId = source.debugId;
    }
    active->s2gWriteBeats.push_back(beat);
}

bool
DmaEngine::issueNextS2GWrite()
{
    if (!active || active->s2gWriteBeats.empty() || retryShadow ||
        outstandingGmem.size() >= maxOutstandingGmem) {
        return false;
    }
    auto beat = active->s2gWriteBeats.front();
    if (!tryIssueGmemWrite(beat)) {
        return false;
    }
    active->s2gWriteBeats.pop_front();
    ensureCommitBundle();
    pendingCommit.stats.s2gBytes += beat.bytes;
    return true;
}

void
DmaEngine::evaluate()
{
    if (!active) {
        return;
    }

    if (active->fault.latched) {
        active->stage = Stage::Terminal;
        finishIfTerminalReady();
        return;
    }

    if (isG2S(active->entry)) {
        evaluateG2S();
    } else {
        evaluateS2G();
        while (issueNextS2GWrite()) {
        }
    }

    while (!gmemResponses.empty()) {
        auto resp = gmemResponses.front();
        gmemResponses.pop_front();
        if (resp.status == LpuStatus::DoneErr) {
            latchFault(resp.error);
            active->stage = Stage::Terminal;
            continue;
        }
        if (isG2S(active->entry)) {
            DmaBeat beat = resp.beat;
            beat.token = active->entry.token;
            beat.kind = DmaBeatKind::SmemWrite;
            beat.bytes = resp.bytes;
            beat.payload = resp.payload;
            beat.debugId = resp.debugId;
            active->smemWrites.push_back(beat);
        }
    }

    while (materializeNextSmemWrite()) {
    }

    const bool destinations_empty =
        active->smemWrites.empty() && active->s2gWriteBeats.empty();
    if ((active->fault.latched ||
         (active->allSourceIssued && destinations_empty &&
          outstandingGmem.empty() && !retryShadow)) &&
        !smem.hasPendingCommit()) {
        active->stage = Stage::Terminal;
    }
    finishIfTerminalReady();
}

void
DmaEngine::commitTick()
{
    if (!pendingCommit.active) {
        if (!outstandingGmem.empty()) {
            ++stats.gmemOutstandingCycles;
        }
        return;
    }
    applyStats(pendingCommit.stats);
    pendingCommit = PendingCommit{};
    if (!outstandingGmem.empty()) {
        ++stats.gmemOutstandingCycles;
    }
}

DrainState
DmaEngine::drain()
{
    if (pendingCommit.active || hasPeerOwnedTimingPackets() ||
        retryShadow || smem.hasPendingCommit()) {
        return DrainState::Draining;
    }
    return DrainState::Drained;
}

void
DmaEngine::serialize(CheckpointOut &cp) const
{
    fatal_if(pendingCommit.active,
             "%s cannot serialize uncommitted DMA stats state\n",
             engineName.c_str());
    const bool hasActive = active.has_value();
    const bool hasRetry = retryShadow.has_value();
    const uint64_t outstanding = outstandingGmem.size();
    paramOut(cp, "dmaNextBeatId", nextBeatId);
    paramOut(cp, "dmaNextRequestId", nextRequestId);
    paramOut(cp, "dmaHasActive", hasActive);
    paramOut(cp, "dmaHasRetryShadow", hasRetry);
    paramOut(cp, "dmaOutstandingGmem", outstanding);
    fatal_if(hasRetry || outstanding != 0,
             "%s cannot serialize peer-owned DMA timing state\n",
             engineName.c_str());
    fatal_if(smem.hasPendingCommit(),
             "%s cannot serialize DMA while SMEM has a pending commit\n",
             engineName.c_str());
    serializeDmaRespDeque(cp, "dmaGmemResp", gmemResponses);
    if (!hasActive) {
        return;
    }

    const uint64_t stage = static_cast<uint64_t>(active->stage);
    const uint64_t fault_error = static_cast<uint64_t>(active->fault.error);
    paramOut(cp, "dmaActiveStage", stage);
    paramOut(cp, "dmaActiveAttemptId", active->attemptId);
    serializeDmaEntry(cp, "dmaActiveEntry", active->entry);
    serializeDmaBeatDeque(cp, "dmaActiveBeatPlan", active->beatPlan);
    serializeDmaBeatDeque(cp, "dmaActiveSmemWrites", active->smemWrites);
    serializeDmaBeatDeque(cp, "dmaActiveS2gWriteBeats",
                          active->s2gWriteBeats);
    paramOut(cp, "dmaActiveFaultError", fault_error);
    paramOut(cp, "dmaActiveFaultLatched", active->fault.latched);
    paramOut(cp, "dmaActiveAllSourceIssued", active->allSourceIssued);
    paramOut(cp, "dmaActiveExecDone", active->execDone);
    paramOut(cp, "dmaActiveVisDone", active->visDone);
}

void
DmaEngine::unserialize(CheckpointIn &cp)
{
    bool hasActive = false;
    bool hasRetry = false;
    uint64_t outstanding = 0;
    uint64_t restored_next_beat_id = 1;
    uint64_t restored_next_request_id = 1;
    optParamIn(cp, "dmaNextBeatId", restored_next_beat_id, false);
    optParamIn(cp, "dmaNextRequestId", restored_next_request_id, false);
    paramIn(cp, "dmaHasActive", hasActive);
    paramIn(cp, "dmaHasRetryShadow", hasRetry);
    paramIn(cp, "dmaOutstandingGmem", outstanding);
    fatal_if(hasRetry || outstanding != 0,
             "%s restored checkpoint contains unsupported peer-owned DMA\n",
             engineName.c_str());
    if (retryShadow) {
        destroyPacket(retryShadow->pkt);
        retryShadow.reset();
    }
    for (auto &entry : outstandingGmem) {
        destroyPacket(entry.second.pkt);
    }
    outstandingGmem.clear();
    active.reset();
    pendingCommit = PendingCommit{};
    nextBeatId = restored_next_beat_id;
    nextRequestId = restored_next_request_id;
    gmemResponses = unserializeDmaRespDeque(cp, "dmaGmemResp");
    if (!hasActive) {
        fatal_if(!gmemResponses.empty(),
                 "%s restored DMA responses without active work\n",
                 engineName.c_str());
        return;
    }

    WorkItem work;
    uint64_t stage = 0;
    uint64_t fault_error = 0;
    paramIn(cp, "dmaActiveStage", stage);
    paramIn(cp, "dmaActiveAttemptId", work.attemptId);
    work.entry = unserializeDmaEntry(cp, "dmaActiveEntry");
    work.beatPlan = unserializeDmaBeatDeque(cp, "dmaActiveBeatPlan");
    work.smemWrites = unserializeDmaBeatDeque(cp, "dmaActiveSmemWrites");
    work.s2gWriteBeats = unserializeDmaBeatDeque(
        cp, "dmaActiveS2gWriteBeats");
    paramIn(cp, "dmaActiveFaultError", fault_error);
    paramIn(cp, "dmaActiveFaultLatched", work.fault.latched);
    paramIn(cp, "dmaActiveAllSourceIssued", work.allSourceIssued);
    paramIn(cp, "dmaActiveExecDone", work.execDone);
    paramIn(cp, "dmaActiveVisDone", work.visDone);

    fatal_if(stage == static_cast<uint64_t>(Stage::Idle) ||
             stage > static_cast<uint64_t>(Stage::Terminal),
             "%s restored checkpoint contains invalid active DMA stage %llu\n",
             engineName.c_str(), static_cast<unsigned long long>(stage));
    work.stage = static_cast<Stage>(stage);
    work.fault.error = static_cast<LpuErrorCode>(fault_error);
    work.entry.header.sourceModule = "DmaEngineCheckpoint";
    work.entry.header.destModule = "DmaEngine";
    work.entry.header.lifetime = PayloadLifetime::UntilTerminal;
    work.entry.header.ownership = PayloadOwnership::CopiedBytes;
    work.entry.header.copyMovePolicy = "restore-dma-payload";

    fatal_if(!validEntry(work.entry),
             "%s restored checkpoint contains invalid active DMA entry\n",
             engineName.c_str());
    active = std::move(work);
}

} // namespace gem5::lpu
