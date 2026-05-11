#include "lpu/mma/mma_engine.hh"

#include <algorithm>
#include <string>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/LpuMMA.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

namespace
{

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
    header.sourceModule = "MmaEngineCheckpoint";
    header.destModule = "MmaEngine";
    header.lifetime = static_cast<PayloadLifetime>(lifetime);
    header.ownership = static_cast<PayloadOwnership>(ownership);
    header.copyMovePolicy = "restore-mma-payload";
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
serializeShapeTemplate(CheckpointOut &cp, const std::string &prefix,
                       const ShapeTemplate &shape)
{
    const uint64_t template_class = static_cast<uint64_t>(
        shape.templateClass);
    paramOut(cp, prefix + "ShapeId", shape.shapeId);
    paramOut(cp, prefix + "M", shape.m);
    paramOut(cp, prefix + "N", shape.n);
    paramOut(cp, prefix + "K", shape.k);
    paramOut(cp, prefix + "Mt", shape.mt);
    paramOut(cp, prefix + "Nt", shape.nt);
    paramOut(cp, prefix + "Kt", shape.kt);
    paramOut(cp, prefix + "TemplateClass", template_class);
}

ShapeTemplate
unserializeShapeTemplate(CheckpointIn &cp, const std::string &prefix)
{
    ShapeTemplate shape;
    uint64_t template_class = 0;
    paramIn(cp, prefix + "ShapeId", shape.shapeId);
    paramIn(cp, prefix + "M", shape.m);
    paramIn(cp, prefix + "N", shape.n);
    paramIn(cp, prefix + "K", shape.k);
    paramIn(cp, prefix + "Mt", shape.mt);
    paramIn(cp, prefix + "Nt", shape.nt);
    paramIn(cp, prefix + "Kt", shape.kt);
    paramIn(cp, prefix + "TemplateClass", template_class);
    shape.templateClass = static_cast<MmaTemplateClass>(template_class);
    return shape;
}

void
serializeMmaDescriptor(CheckpointOut &cp, const std::string &prefix,
                       const MmaDescriptorSnapshot &desc)
{
    const uint64_t dot_kind = static_cast<uint64_t>(desc.dotKind);
    const uint64_t acc_mode = static_cast<uint64_t>(desc.accMode);
    const uint64_t a_source = static_cast<uint64_t>(desc.aSource);
    const uint64_t b_source = static_cast<uint64_t>(desc.bSource);
    const uint64_t accepted_fault = static_cast<uint64_t>(
        desc.acceptedFault);
    arrayParamOut(cp, prefix + "RawDesc", desc.rawDesc);
    paramOut(cp, prefix + "ShapeId", desc.shapeId);
    paramOut(cp, prefix + "DotKind", dot_kind);
    paramOut(cp, prefix + "AccMode", acc_mode);
    paramOut(cp, prefix + "ASource", a_source);
    paramOut(cp, prefix + "BSource", b_source);
    paramOut(cp, prefix + "ASaddr", desc.aSaddr);
    paramOut(cp, prefix + "ATaddr", desc.aTaddr.bits);
    paramOut(cp, prefix + "AOffset", desc.aOffset);
    paramOut(cp, prefix + "BSaddr", desc.bSaddr);
    paramOut(cp, prefix + "DTaddr", desc.dTaddr.bits);
    paramOut(cp, prefix + "DOffset", desc.dOffset);
    paramOut(cp, prefix + "StrideA", desc.strideA);
    paramOut(cp, prefix + "StrideB", desc.strideB);
    paramOut(cp, prefix + "StrideD", desc.strideD);
    serializeLayoutRow(cp, prefix + "LayoutA", desc.layoutA);
    serializeLayoutRow(cp, prefix + "LayoutB", desc.layoutB);
    serializeLayoutRow(cp, prefix + "LayoutD", desc.layoutD);
    paramOut(cp, prefix + "RowScalePtr", desc.rowScalePtr);
    paramOut(cp, prefix + "AScaleDesc", desc.aScaleDesc);
    paramOut(cp, prefix + "BScaleDesc", desc.bScaleDesc);
    paramOut(cp, prefix + "AcceptedFault", accepted_fault);
}

MmaDescriptorSnapshot
unserializeMmaDescriptor(CheckpointIn &cp, const std::string &prefix)
{
    MmaDescriptorSnapshot desc;
    uint64_t dot_kind = 0;
    uint64_t acc_mode = 0;
    uint64_t a_source = 0;
    uint64_t b_source = 0;
    uint64_t accepted_fault = 0;
    arrayParamIn(cp, prefix + "RawDesc", desc.rawDesc.data(),
                 desc.rawDesc.size());
    paramIn(cp, prefix + "ShapeId", desc.shapeId);
    paramIn(cp, prefix + "DotKind", dot_kind);
    paramIn(cp, prefix + "AccMode", acc_mode);
    paramIn(cp, prefix + "ASource", a_source);
    paramIn(cp, prefix + "BSource", b_source);
    paramIn(cp, prefix + "ASaddr", desc.aSaddr);
    paramIn(cp, prefix + "ATaddr", desc.aTaddr.bits);
    paramIn(cp, prefix + "AOffset", desc.aOffset);
    paramIn(cp, prefix + "BSaddr", desc.bSaddr);
    paramIn(cp, prefix + "DTaddr", desc.dTaddr.bits);
    paramIn(cp, prefix + "DOffset", desc.dOffset);
    paramIn(cp, prefix + "StrideA", desc.strideA);
    paramIn(cp, prefix + "StrideB", desc.strideB);
    paramIn(cp, prefix + "StrideD", desc.strideD);
    desc.layoutA = unserializeLayoutRow(cp, prefix + "LayoutA");
    desc.layoutB = unserializeLayoutRow(cp, prefix + "LayoutB");
    desc.layoutD = unserializeLayoutRow(cp, prefix + "LayoutD");
    paramIn(cp, prefix + "RowScalePtr", desc.rowScalePtr);
    paramIn(cp, prefix + "AScaleDesc", desc.aScaleDesc);
    paramIn(cp, prefix + "BScaleDesc", desc.bScaleDesc);
    paramIn(cp, prefix + "AcceptedFault", accepted_fault);
    desc.dotKind = static_cast<DotKind>(dot_kind);
    desc.accMode = static_cast<MmaAccMode>(acc_mode);
    desc.aSource = static_cast<TensorSpace>(a_source);
    desc.bSource = static_cast<TensorSpace>(b_source);
    desc.acceptedFault = static_cast<LpuErrorCode>(accepted_fault);
    return desc;
}

void
serializeMmaEntry(CheckpointOut &cp, const std::string &prefix,
                  const MmaQueueEntry &entry)
{
    const uint64_t ownership = static_cast<uint64_t>(entry.ownership);
    serializeHeader(cp, prefix + "Header", entry.header);
    paramOut(cp, prefix + "Token", entry.token.bits);
    paramOut(cp, prefix + "DescriptorId", entry.descriptorId);
    serializeMmaDescriptor(cp, prefix + "Desc", entry.desc);
    paramOut(cp, prefix + "SourceRanges", entry.sourceRanges);
    paramOut(cp, prefix + "DestRange", entry.destRange);
    paramOut(cp, prefix + "Ownership", ownership);
    paramOut(cp, prefix + "DescriptorDigest", entry.descriptorDigest);
}

MmaQueueEntry
unserializeMmaEntry(CheckpointIn &cp, const std::string &prefix)
{
    MmaQueueEntry entry;
    uint64_t ownership = 0;
    entry.header = unserializeHeader(cp, prefix + "Header");
    paramIn(cp, prefix + "Token", entry.token.bits);
    paramIn(cp, prefix + "DescriptorId", entry.descriptorId);
    entry.desc = unserializeMmaDescriptor(cp, prefix + "Desc");
    paramIn(cp, prefix + "SourceRanges", entry.sourceRanges);
    paramIn(cp, prefix + "DestRange", entry.destRange);
    paramIn(cp, prefix + "Ownership", ownership);
    paramIn(cp, prefix + "DescriptorDigest", entry.descriptorDigest);
    entry.ownership = static_cast<PayloadOwnership>(ownership);
    return entry;
}

void
serializeBytePayload512(CheckpointOut &cp, const std::string &prefix,
                        const BytePayload512 &payload)
{
    arrayParamOut(cp, prefix + "Data", payload.data);
}

BytePayload512
unserializeBytePayload512(CheckpointIn &cp, const std::string &prefix)
{
    BytePayload512 payload;
    arrayParamIn(cp, prefix + "Data", payload.data.data(),
                 payload.data.size());
    return payload;
}

void
serializeBytePayload1024(CheckpointOut &cp, const std::string &prefix,
                         const BytePayload1024 &payload)
{
    arrayParamOut(cp, prefix + "Data", payload.data);
}

BytePayload1024
unserializeBytePayload1024(CheckpointIn &cp, const std::string &prefix)
{
    BytePayload1024 payload;
    arrayParamIn(cp, prefix + "Data", payload.data.data(),
                 payload.data.size());
    return payload;
}

} // namespace

MmaEngine::MmaStats::MmaStats(statistics::Group *parent)
    : statistics::Group(parent, "mma_engine"),
      ADD_STAT(accepted, statistics::units::Count::get(),
               "Accepted MMA operations"),
      ADD_STAT(microtilesIssued, statistics::units::Count::get(),
               "MMA microtiles issued to the functional backend"),
      ADD_STAT(aRefillBytes, statistics::units::Byte::get(),
               "A operand bytes refilled"),
      ADD_STAT(bRefillBytes, statistics::units::Byte::get(),
               "B operand bytes refilled"),
      ADD_STAT(cFillBytes, statistics::units::Byte::get(),
               "C/D initial bytes read from TMEM"),
      ADD_STAT(dDrainBytes, statistics::units::Byte::get(),
               "D result bytes drained to TMEM"),
      ADD_STAT(backendCalls, statistics::units::Count::get(),
               "MMA functional backend calls"),
      ADD_STAT(asyncFaults, statistics::units::Count::get(),
               "Accepted MMA runtime faults")
{
}

MmaEngine::MmaEngine(
    const std::string &name, SmemSubsystem &smem_subsystem,
    TmemSubsystem &tmem_subsystem, TensorFunctionalBackend &backend_ref,
    CompletionTable &completion_table, statistics::Group *stats_parent)
    : MmaEngine(
          name, smem_subsystem, tmem_subsystem, backend_ref,
          [&completion_table](const CompletionUpdateReq &req) {
              return completion_table.tryUpdate(req);
          },
          stats_parent)
{
}

MmaEngine::MmaEngine(
    const std::string &name, SmemSubsystem &smem_subsystem,
    TmemSubsystem &tmem_subsystem, TensorFunctionalBackend &backend_ref,
    std::function<CompletionUpdateResp(const CompletionUpdateReq &)>
        completion_update,
    statistics::Group *stats_parent)
    : engineName(name),
      smem(smem_subsystem),
      tmem(tmem_subsystem),
      backend(backend_ref),
      completionUpdate(std::move(completion_update)),
      stats(stats_parent)
{
}

void
MmaEngine::setSharedStats(LpuStatsRoot *stats_root)
{
    sharedStats = stats_root;
}

bool
MmaEngine::legalEntry(const MmaQueueEntry &entry)
{
    if (!entry.token.validBits() || !findShapeTemplate(entry.desc.shapeId)) {
        return false;
    }
    if (entry.desc.bSource != TensorSpace::Smem) {
        return false;
    }
    if (entry.desc.dotKind == DotKind::BF16 &&
        (entry.desc.layoutA.layoutRowId == LayoutRowId::Invalid ||
         entry.desc.layoutB.layoutRowId == LayoutRowId::Invalid ||
         entry.desc.layoutD.layoutRowId == LayoutRowId::Invalid)) {
        return false;
    }
    if (entry.desc.accMode == MmaAccMode::RowScaleAccumulate &&
        entry.desc.rowScalePtr == 0) {
        return false;
    }
    return true;
}

LpuStatus
MmaEngine::tryAccept(const MmaQueueEntry &entry)
{
    if (!legalEntry(entry)) {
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
    work.entry.header.destModule = "MmaEngine";
    work.entry.header.lifetime = PayloadLifetime::UntilTerminal;
    work.entry.header.ownership = PayloadOwnership::CopiedBytes;
    work.entry.header.copyMovePolicy = "copy-mma-grant";
    work.shape = *findShapeTemplate(entry.desc.shapeId);
    work.stage = entry.desc.acceptedFault == LpuErrorCode::None ?
        Stage::RefillA : Stage::Terminal;
    if (entry.desc.acceptedFault != LpuErrorCode::None) {
        work.faultLatched = true;
        work.fault = entry.desc.acceptedFault;
    }
    if (!allocateDWindow(work)) {
        return LpuStatus::Stall;
    }

    active = std::move(work);
    ensureCommitBundle();
    ++pendingCommit.stats.accepted;
    if (active->faultLatched) {
        ++pendingCommit.stats.asyncFaults;
    }

    DPRINTF(LpuMMA,
            "%s mma_accept token=%#llx shape=%#x dot=%u acc=%u\n",
            engineName.c_str(),
            static_cast<unsigned long long>(entry.token.bits),
            entry.desc.shapeId, static_cast<unsigned>(entry.desc.dotKind),
            static_cast<unsigned>(entry.desc.accMode));
    return LpuStatus::Accept;
}

LpuStatus
MmaEngine::tryAcceptGrant(const SchedulerGrant &grant)
{
    if (!grant.valid || grant.grantClass != GrantClass::MmaArray) {
        return LpuStatus::Reject;
    }
    if (!std::holds_alternative<MmaArrayReq>(grant.payload)) {
        return LpuStatus::Reject;
    }
    auto req = std::get<MmaArrayReq>(grant.payload);
    auto entry = req.entry;
    entry.token = grant.token;
    entry.header.sourceModule = "TensorScheduler";
    entry.header.destModule = "MmaEngine";
    entry.header.readyTick = grant.header.readyTick;
    entry.header.tid = grant.header.tid;
    entry.header.contextId = grant.header.contextId;
    entry.header.seqNum = grant.header.seqNum;
    entry.header.debugId = grant.debugId;
    entry.header.debugId.tokenBits = grant.token.bits;
    return tryAccept(entry);
}

bool
MmaEngine::busy() const
{
    return active.has_value();
}

bool
MmaEngine::hasSerializableLiveState() const
{
    return active.has_value();
}

Token
MmaEngine::activeToken() const
{
    return active ? active->entry.token : Token{};
}

const BytePayload1024 *
MmaEngine::dTile(uint8_t bank, uint8_t tile) const
{
    return dacc.tile(bank, tile);
}

void
MmaEngine::ensureCommitBundle()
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
MmaEngine::applyStats(const CommitDelta &delta, Tick commit_cycle)
{
    stats.accepted += delta.accepted;
    stats.microtilesIssued += delta.microtiles;
    stats.aRefillBytes += delta.aBytes;
    stats.bRefillBytes += delta.bBytes;
    stats.cFillBytes += delta.cFillBytes;
    stats.dDrainBytes += delta.dDrainBytes;
    stats.backendCalls += delta.backendCalls;
    stats.asyncFaults += delta.asyncFaults;
    if (sharedStats != nullptr) {
        for (uint64_t i = 0; i < delta.microtiles; ++i) {
            if (delta.hasDebugId) {
                sharedStats->recordMmaMicrotileIssue(
                    delta.debugId, commit_cycle, operandBytes * 4);
            } else {
                sharedStats->recordMmaMicrotileIssue();
            }
        }
        for (uint64_t i = 0; i < delta.m64ActiveStarts; ++i) {
            Tick active_start_cycle = commit_cycle;
            // The M64 interval stat tracks the no-replay array start envelope;
            // visible-result drain pressure remains visible in D-drain stats.
            if (hasM64FastPathStart &&
                active_start_cycle > nextM64FastPathStart) {
                active_start_cycle = nextM64FastPathStart;
            }
            hasM64FastPathStart = true;
            nextM64FastPathStart = active_start_cycle + 64;
            if (delta.hasDebugId) {
                sharedStats->recordM64ActiveStart(
                    active_start_cycle, delta.debugId);
            } else {
                sharedStats->recordM64ActiveStart(active_start_cycle);
            }
        }
    }
}

void
MmaEngine::latchFault(LpuErrorCode error)
{
    if (!active || active->faultLatched) {
        return;
    }
    active->faultLatched = true;
    active->fault = error == LpuErrorCode::None ?
        LpuErrorCode::AsyncRuntimeFault : error;
    active->stage = Stage::Terminal;
    ensureCommitBundle();
    ++pendingCommit.stats.asyncFaults;
}

LpuReqHeader
MmaEngine::engineHeader(const char *dest) const
{
    LpuReqHeader header;
    if (active) {
        header = active->entry.header;
    }
    header.sourceModule = "MmaEngine";
    header.destModule = dest;
    header.lifetime = PayloadLifetime::UntilTerminal;
    header.ownership = PayloadOwnership::CopiedBytes;
    header.copyMovePolicy = "copy-mma-payload";
    if (active) {
        header.debugId = active->entry.header.debugId;
        header.debugId.tokenBits = active->entry.token.bits;
    }
    return header;
}

SramPortReq
MmaEngine::makeSmemRead(uint32_t saddr, SramClientId client) const
{
    SramPortReq req;
    req.header = engineHeader("SmemSubsystem");
    req.op = SramOp::Read;
    req.addr = saddr;
    req.bytes = tmemBeatBytes;
    req.layoutRow = smemLinearLayoutRow();
    req.clientId = client;
    req.debugId = active->entry.header.debugId;
    return req;
}

TmemAccessReq
MmaEngine::makeTmemReq(
    TmemOp op, TmemAccessKind kind, TmemClientId client, uint32_t offset,
    uint16_t beat_offset, uint16_t bytes) const
{
    TmemAccessReq req;
    req.header = engineHeader("TmemSubsystem");
    req.op = op;
    req.accessKind = kind;
    req.taddr = active->entry.desc.dTaddr;
    req.tOffset = active->entry.desc.dOffset + offset + beat_offset;
    req.bytes = bytes;
    req.layoutRow = tmemResultCDLinearLayoutRow();
    req.clientId = client;
    req.acceptedFault = active->entry.desc.acceptedFault;
    req.debugId = active->entry.header.debugId;
    if (op == TmemOp::Write) {
        const auto *tile = dacc.tile(
            active->dBanks[active->drainBankIndex],
            active->drainTileIndex);
        if (tile == nullptr) {
            return req;
        }
        for (uint16_t i = 0; i < bytes; ++i) {
            req.writeData.data[i] = tile->data[beat_offset + i];
        }
    }
    return req;
}

bool
MmaEngine::allocateDWindow(WorkItem &work)
{
    const auto banks = std::min<uint8_t>(work.shape.mt, maxDWindowBanks);
    for (uint8_t i = 0; i < banks; ++i) {
        if (!dacc.allocate(work.entry.token, &work.dBanks[i])) {
            dacc.release(work.entry.token);
            return false;
        }
        ++work.dBankCount;
    }
    return work.dBankCount != 0;
}

uint32_t
MmaEngine::dTileOffset(uint8_t bank_index, uint8_t tile_index) const
{
    return static_cast<uint32_t>(
        ((active->mWindowBase + bank_index) * active->shape.nt +
         tile_index) * dTileBytes);
}

bool
MmaEngine::startNextDWindow()
{
    if (!active) {
        return false;
    }
    buffers.release(active->entry.token);
    dacc.release(active->entry.token);
    active->aPayload = BytePayload512{};
    active->bPayload = BytePayload512{};
    active->cPayload = BytePayload1024{};
    active->dPayload = BytePayload1024{};
    active->rowScalePayloads = {};
    active->rowScaleBytes.clear();
    active->aBeat = 0;
    active->bBeat = 0;
    active->cBeat = 0;
    active->dBeat = 0;
    active->rowScaleLoaded = false;
    active->aSlot = 0;
    active->bSlot = 0;
    active->dBanks = {};
    active->dBankCount = 0;
    active->fillBankIndex = 0;
    active->fillTileIndex = 0;
    active->rowScaleBankIndex = 0;
    active->backendN = 0;
    active->backendK = 0;
    active->drainBankIndex = 0;
    active->drainTileIndex = 0;
    active->mWindowBase += maxDWindowBanks;
    if (active->mWindowBase >= active->shape.mt) {
        if (!markExecDone()) {
            return false;
        }
        active->stage = Stage::Terminal;
        return true;
    }
    active->backendM = active->mWindowBase;
    if (!allocateDWindow(*active)) {
        latchFault(LpuErrorCode::AsyncRuntimeFault);
        return false;
    }
    active->stage = Stage::RefillA;
    return true;
}

CompletionUpdateReq
MmaEngine::makeCompletionUpdateReq(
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
MmaEngine::markExecDone()
{
    if (!active || active->execDone) {
        return true;
    }
    const auto kind = active->faultLatched ?
        CompletionUpdateKind::RuntimeErrorPendingVis :
        CompletionUpdateKind::ExecDone;
    const auto resp = completionUpdate(
        makeCompletionUpdateReq(kind, active->fault));
    if (resp.status != LpuStatus::Accept) {
        return false;
    }
    active->execDone = true;
    return true;
}

bool
MmaEngine::markVisDone()
{
    if (!active || active->visDone) {
        return true;
    }
    const auto kind = active->faultLatched ?
        CompletionUpdateKind::VisDoneErr : CompletionUpdateKind::VisDoneOk;
    const auto resp = completionUpdate(
        makeCompletionUpdateReq(kind, active->fault));
    if (resp.status != LpuStatus::Accept) {
        return false;
    }
    active->visDone = true;
    return true;
}

bool
MmaEngine::refillA()
{
    if (!active || active->stage != Stage::RefillA) {
        return false;
    }
    const uint16_t beat = active->aBeat;
    if (beat < 2) {
        if (active->entry.desc.aSource == TensorSpace::Smem) {
            auto req = makeSmemRead(
                active->entry.desc.aSaddr + beat * tmemBeatBytes,
                SramClientId::MmaARefill);
            const auto admission = smem.tryAcceptInternal(req);
            if (admission.status != LpuStatus::Accept) {
                latchFault(admission.error);
                return false;
            }
            auto resp = smem.takeResp(SramClientId::MmaARefill);
            if (!resp || resp->status != LpuStatus::DoneOk) {
                latchFault(resp ? resp->error : LpuErrorCode::AsyncRuntimeFault);
                return false;
            }
            for (uint16_t i = 0; i < resp->projection.bytes; ++i) {
                active->aPayload.data[beat * tmemBeatBytes + i] =
                    resp->readData.data[resp->projection.byteMap[i].containerLane];
            }
        } else {
            TmemAccessReq req;
            req.header = engineHeader("TmemSubsystem");
            req.op = TmemOp::Read;
            req.accessKind = TmemAccessKind::MmaARead;
            req.taddr = active->entry.desc.aTaddr;
            req.tOffset = active->entry.desc.aOffset + beat * tmemBeatBytes;
            req.bytes = tmemBeatBytes;
            req.layoutRow = tmemLinearLayoutRow();
            req.clientId = TmemClientId::MmaARefill;
            req.debugId = active->entry.header.debugId;
            const auto admission = tmem.tryAccept(req);
            if (admission.status != LpuStatus::Accept) {
                latchFault(admission.error);
                return false;
            }
            auto resp = tmem.takeResp(TmemClientId::MmaARefill);
            if (!resp || resp->status != LpuStatus::DoneOk) {
                latchFault(resp ? resp->error : LpuErrorCode::AsyncRuntimeFault);
                return false;
            }
            for (uint16_t i = 0; i < resp->projection.bytes; ++i) {
                active->aPayload.data[beat * tmemBeatBytes + i] =
                    resp->readData.data[resp->projection.byteMap[i].containerLane];
            }
        }
        ++active->aBeat;
        return false;
    }
    if (!buffers.allocateA(active->entry.token, active->aPayload,
                           &active->aSlot)) {
        latchFault(LpuErrorCode::AsyncRuntimeFault);
        return false;
    }
    active->stage = Stage::RefillB;
    ensureCommitBundle();
    pendingCommit.stats.aBytes += operandBytes;
    return true;
}

bool
MmaEngine::refillB()
{
    if (!active || active->stage != Stage::RefillB) {
        return false;
    }
    const uint16_t beat = active->bBeat;
    if (beat < 2) {
        auto req = makeSmemRead(
            active->entry.desc.bSaddr + beat * tmemBeatBytes,
            SramClientId::MmaBRefill);
        const auto admission = smem.tryAcceptInternal(req);
        if (admission.status != LpuStatus::Accept) {
            latchFault(admission.error);
            return false;
        }
        auto resp = smem.takeResp(SramClientId::MmaBRefill);
        if (!resp || resp->status != LpuStatus::DoneOk) {
            latchFault(resp ? resp->error : LpuErrorCode::AsyncRuntimeFault);
            return false;
        }
        for (uint16_t i = 0; i < resp->projection.bytes; ++i) {
            active->bPayload.data[beat * tmemBeatBytes + i] =
                resp->readData.data[resp->projection.byteMap[i].containerLane];
        }
        ++active->bBeat;
        return false;
    }
    if (!buffers.allocateB(active->entry.token, active->bPayload,
                           &active->bSlot)) {
        latchFault(LpuErrorCode::AsyncRuntimeFault);
        return false;
    }
    active->stage = Stage::FillC;
    ensureCommitBundle();
    pendingCommit.stats.bBytes += operandBytes;
    return true;
}

bool
MmaEngine::fillC()
{
    if (!active || active->stage != Stage::FillC) {
        return false;
    }
    if (active->entry.desc.accMode == MmaAccMode::Overwrite) {
        for (uint8_t bank_index = 0; bank_index < active->dBankCount;
             ++bank_index) {
            for (uint8_t tile_index = 0; tile_index < active->shape.nt;
                 ++tile_index) {
                if (!dacc.writeTile(
                        active->dBanks[bank_index], tile_index,
                        BytePayload1024{})) {
                    latchFault(LpuErrorCode::InternalInvariant);
                    return false;
                }
            }
        }
        active->cPayload = BytePayload1024{};
        active->stage = Stage::Backend;
        return true;
    }
    if (active->fillBankIndex < active->dBankCount && active->cBeat < 4) {
        const uint16_t beat = active->cBeat;
        const auto tile_offset = dTileOffset(
            active->fillBankIndex, active->fillTileIndex);
        const auto admission = tmem.tryAccept(makeTmemReq(
            TmemOp::Read, TmemAccessKind::MmaCRead, TmemClientId::MmaCFill,
            tile_offset, beat * tmemBeatBytes, tmemBeatBytes));
        if (admission.status != LpuStatus::Accept) {
            latchFault(admission.error);
            return false;
        }
        auto resp = tmem.takeResp(TmemClientId::MmaCFill);
        if (!resp || resp->status != LpuStatus::DoneOk) {
            latchFault(resp ? resp->error : LpuErrorCode::AsyncRuntimeFault);
            return false;
        }
        for (uint16_t i = 0; i < resp->projection.bytes; ++i) {
            active->cPayload.data[beat * tmemBeatBytes + i] =
                resp->readData.data[resp->projection.byteMap[i].containerLane];
        }
        ++active->cBeat;
        return false;
    }
    if (active->entry.desc.accMode == MmaAccMode::RowScaleAccumulate) {
        if (active->fillBankIndex < active->dBankCount) {
            if (!dacc.writeTile(
                    active->dBanks[active->fillBankIndex],
                    active->fillTileIndex, active->cPayload)) {
                latchFault(LpuErrorCode::InternalInvariant);
                return false;
            }
            active->cPayload = BytePayload1024{};
            active->cBeat = 0;
            ++active->fillTileIndex;
            if (active->fillTileIndex >= active->shape.nt) {
                active->fillTileIndex = 0;
                ++active->fillBankIndex;
            }
            return false;
        }
        if (active->rowScaleBankIndex >= active->dBankCount) {
            active->rowScaleLoaded = false;
            active->rowScaleBankIndex = 0;
            active->stage = Stage::Backend;
            active->backendM = active->mWindowBase;
            active->backendN = 0;
            active->backendK = 0;
            ensureCommitBundle();
            pendingCommit.stats.cFillBytes +=
                static_cast<uint64_t>(active->dBankCount) *
                active->shape.nt * dTileBytes;
            return true;
        }
        SramPortReq req = makeSmemRead(
            active->entry.desc.rowScalePtr +
                (active->mWindowBase + active->rowScaleBankIndex) * 64,
            SramClientId::MmaARefill);
        req.bytes = 64;
        const auto admission = smem.tryAcceptInternal(req);
        if (admission.status != LpuStatus::Accept) {
            latchFault(admission.error);
            return false;
        }
        auto resp = smem.takeResp(SramClientId::MmaARefill);
        if (!resp || resp->status != LpuStatus::DoneOk) {
            latchFault(resp ? resp->error : LpuErrorCode::AsyncRuntimeFault);
            return false;
        }
        for (uint16_t i = 0; i < resp->projection.bytes; ++i) {
            active->rowScalePayloads[active->rowScaleBankIndex][i] =
                resp->readData.data[resp->projection.byteMap[i].containerLane];
        }
        ++active->rowScaleBankIndex;
        return false;
    }
    if (!dacc.writeTile(
            active->dBanks[active->fillBankIndex], active->fillTileIndex,
            active->cPayload)) {
        latchFault(LpuErrorCode::InternalInvariant);
        return false;
    }
    active->cPayload = BytePayload1024{};
    active->cBeat = 0;
    ++active->fillTileIndex;
    if (active->fillTileIndex >= active->shape.nt) {
        active->fillTileIndex = 0;
        ++active->fillBankIndex;
    }
    if (active->fillBankIndex >= active->dBankCount) {
        active->stage = Stage::Backend;
        active->backendM = active->mWindowBase;
        active->backendN = 0;
        active->backendK = 0;
        ensureCommitBundle();
        pendingCommit.stats.cFillBytes +=
            static_cast<uint64_t>(active->dBankCount) * active->shape.nt *
            dTileBytes;
        return true;
    }
    return false;
}

bool
MmaEngine::runBackend()
{
    if (!active || active->stage != Stage::Backend) {
        return false;
    }
    MmaFunctionalRequest req;
    req.header = engineHeader("TensorFunctionalBackend");
    req.token = active->entry.token;
    req.shapeId = active->entry.desc.shapeId;
    req.microtile = MicrotileIndex{
        active->backendM, active->backendN, active->backendK};
    req.dotKind = active->entry.desc.dotKind;
    req.accMode = active->backendK == 0 ?
        active->entry.desc.accMode : MmaAccMode::Accumulate;
    req.aDtype = active->entry.desc.dotKind == DotKind::BF16 ?
        TensorDataType::BF16 : TensorDataType::FP16;
    req.bDtype = req.aDtype;
    req.accDtype = TensorDataType::FP32;
    req.aBytes = active->aPayload;
    req.bBytes = active->bPayload;
    const auto bank_index = active->backendM - active->mWindowBase;
    const auto d_bank = active->dBanks[bank_index];
    const auto d_tile = active->backendN;
    const auto *initial_tile = dacc.tile(d_bank, d_tile);
    if (initial_tile == nullptr) {
        latchFault(LpuErrorCode::InternalInvariant);
        return false;
    }
    req.cOrDInitialBytes = *initial_tile;
    if (req.accMode == MmaAccMode::RowScaleAccumulate) {
        req.rowScaleBytes.assign(
            active->rowScalePayloads[bank_index].begin(),
            active->rowScalePayloads[bank_index].end());
    }
    req.debugId = active->entry.header.debugId;

    MmaFunctionalResponse resp;
    const auto status = backend.runMma(req, resp);
    ensureCommitBundle();
    if (active->shape.shapeId == 0x0100 && active->backendM == 0 &&
        active->backendN == 0 && active->backendK == 0) {
        ++pendingCommit.stats.m64ActiveStarts;
    }
    ++pendingCommit.stats.backendCalls;
    ++pendingCommit.stats.microtiles;
    if (!status.ok()) {
        latchFault(status.error);
        return false;
    }
    active->dPayload = resp.dResultBytes;
    if (!dacc.writeTile(d_bank, d_tile, active->dPayload)) {
        latchFault(LpuErrorCode::InternalInvariant);
        return false;
    }
    ++active->backendN;
    if (active->backendN >= active->shape.nt) {
        active->backendN = 0;
        ++active->backendK;
    }
    if (active->backendK >= active->shape.kt) {
        active->backendK = 0;
        ++active->backendM;
    }
    if (active->backendM >= active->mWindowBase + active->dBankCount) {
        active->stage = Stage::DrainD;
    }
    return true;
}

bool
MmaEngine::drainD()
{
    if (!active || active->stage != Stage::DrainD) {
        return false;
    }
    if (active->mWindowBase + active->dBankCount >= active->shape.mt &&
        !markExecDone()) {
        return false;
    }
    if (active->dBeat < 4) {
        const uint16_t beat = active->dBeat;
        const auto tile_offset = dTileOffset(
            active->drainBankIndex, active->drainTileIndex);
        const auto admission = tmem.tryAccept(makeTmemReq(
            TmemOp::Write, TmemAccessKind::MmaDWrite, TmemClientId::MmaDDrain,
            tile_offset, beat * tmemBeatBytes, tmemBeatBytes));
        if (admission.status != LpuStatus::Accept) {
            latchFault(admission.error);
            return false;
        }
        ++active->dBeat;
        return false;
    }
    ensureCommitBundle();
    pendingCommit.stats.dDrainBytes += dTileBytes;
    active->dBeat = 0;
    ++active->drainTileIndex;
    if (active->drainTileIndex >= active->shape.nt) {
        active->drainTileIndex = 0;
        ++active->drainBankIndex;
    }
    if (active->drainBankIndex < active->dBankCount) {
        return false;
    }
    return startNextDWindow();
}

void
MmaEngine::finishIfTerminalReady()
{
    if (!active || active->stage != Stage::Terminal) {
        return;
    }
    if (!markExecDone()) {
        return;
    }
    if (!tmem.hasPendingCommit()) {
        if (!markVisDone()) {
            return;
        }
        buffers.release(active->entry.token);
        dacc.release(active->entry.token);
        DPRINTF(LpuMMA, "%s mma_done token=%#llx error=%u\n",
                engineName.c_str(),
                static_cast<unsigned long long>(active->entry.token.bits),
                static_cast<unsigned>(active->fault));
        active.reset();
    }
}

void
MmaEngine::evaluate()
{
    if (!active) {
        return;
    }
    if (active->faultLatched) {
        active->stage = Stage::Terminal;
        finishIfTerminalReady();
        return;
    }
    refillA();
    refillB();
    fillC();
    runBackend();
    drainD();
    finishIfTerminalReady();
}

void
MmaEngine::commitTick()
{
    const Tick commit_cycle = statsCycle++;
    if (!pendingCommit.active) {
        return;
    }
    applyStats(pendingCommit.stats, commit_cycle);
    pendingCommit = PendingCommit{};
}

DrainState
MmaEngine::drain()
{
    if (pendingCommit.active || tmem.hasPendingCommit()) {
        return DrainState::Draining;
    }
    return DrainState::Drained;
}

void
MmaEngine::serialize(CheckpointOut &cp) const
{
    fatal_if(pendingCommit.active,
             "%s cannot serialize uncommitted MMA stats state\n",
             engineName.c_str());
    fatal_if(tmem.hasPendingCommit(),
             "%s cannot serialize MMA while TMEM has a pending commit\n",
             engineName.c_str());
    paramOut(cp, "mmaStatsCycle", statsCycle);
    paramOut(cp, "mmaHasM64FastPathStart", hasM64FastPathStart);
    paramOut(cp, "mmaNextM64FastPathStart", nextM64FastPathStart);
    const bool hasActive = active.has_value();
    paramOut(cp, "mmaHasActive", hasActive);
    if (!hasActive) {
        return;
    }

    const auto *a_slot = buffers.aSlot(active->aSlot);
    const auto *b_slot = buffers.bSlot(active->bSlot);
    const bool a_allocated = a_slot != nullptr &&
        a_slot->owner.bits == active->entry.token.bits;
    const bool b_allocated = b_slot != nullptr &&
        b_slot->owner.bits == active->entry.token.bits;
    const uint64_t stage = static_cast<uint64_t>(active->stage);
    const uint64_t fault = static_cast<uint64_t>(active->fault);

    paramOut(cp, "mmaActiveStage", stage);
    serializeMmaEntry(cp, "mmaActiveEntry", active->entry);
    serializeShapeTemplate(cp, "mmaActiveShape", active->shape);
    serializeBytePayload512(cp, "mmaActiveA", active->aPayload);
    serializeBytePayload512(cp, "mmaActiveB", active->bPayload);
    serializeBytePayload1024(cp, "mmaActiveC", active->cPayload);
    serializeBytePayload1024(cp, "mmaActiveD", active->dPayload);
    for (std::size_t i = 0; i < active->rowScalePayloads.size(); ++i) {
        arrayParamOut(cp, "mmaActiveRowScalePayload" + std::to_string(i),
                      active->rowScalePayloads[i]);
    }
    arrayParamOut(cp, "mmaActiveRowScaleBytes", active->rowScaleBytes);
    paramOut(cp, "mmaActiveABeat", active->aBeat);
    paramOut(cp, "mmaActiveBBeat", active->bBeat);
    paramOut(cp, "mmaActiveCBeat", active->cBeat);
    paramOut(cp, "mmaActiveDBeat", active->dBeat);
    paramOut(cp, "mmaActiveRowScaleLoaded", active->rowScaleLoaded);
    paramOut(cp, "mmaActiveASlot", active->aSlot);
    paramOut(cp, "mmaActiveBSlot", active->bSlot);
    paramOut(cp, "mmaActiveAAllocated", a_allocated);
    paramOut(cp, "mmaActiveBAllocated", b_allocated);
    for (std::size_t i = 0; i < active->dBanks.size(); ++i) {
        paramOut(cp, "mmaActiveDBank" + std::to_string(i),
                 active->dBanks[i]);
    }
    paramOut(cp, "mmaActiveDBankCount", active->dBankCount);
    paramOut(cp, "mmaActiveMWindowBase", active->mWindowBase);
    paramOut(cp, "mmaActiveFillBankIndex", active->fillBankIndex);
    paramOut(cp, "mmaActiveFillTileIndex", active->fillTileIndex);
    paramOut(cp, "mmaActiveRowScaleBankIndex",
             active->rowScaleBankIndex);
    paramOut(cp, "mmaActiveBackendM", active->backendM);
    paramOut(cp, "mmaActiveBackendN", active->backendN);
    paramOut(cp, "mmaActiveBackendK", active->backendK);
    paramOut(cp, "mmaActiveDrainBankIndex", active->drainBankIndex);
    paramOut(cp, "mmaActiveDrainTileIndex", active->drainTileIndex);
    paramOut(cp, "mmaActiveExecDone", active->execDone);
    paramOut(cp, "mmaActiveVisDone", active->visDone);
    paramOut(cp, "mmaActiveFaultLatched", active->faultLatched);
    paramOut(cp, "mmaActiveFault", fault);
    paramOut(cp, "mmaActiveReplayCount", active->replayCount);

    for (std::size_t bank_index = 0; bank_index < maxDWindowBanks;
         ++bank_index) {
        for (uint8_t tile_index = 0; tile_index < DAccumulator::tilesPerBank;
             ++tile_index) {
            const std::string prefix = "mmaActiveDAccBank" +
                std::to_string(bank_index) + "Tile" +
                std::to_string(tile_index);
            bool valid = false;
            BytePayload1024 payload;
            if (bank_index < active->dBankCount) {
                if (const auto *tile = dacc.tile(
                        active->dBanks[bank_index], tile_index)) {
                    valid = true;
                    payload = *tile;
                }
            }
            paramOut(cp, prefix + "Valid", valid);
            if (valid) {
                serializeBytePayload1024(cp, prefix, payload);
            }
        }
    }
}

void
MmaEngine::unserialize(CheckpointIn &cp)
{
    bool hasActive = false;
    Tick restored_stats_cycle = 0;
    Tick restored_next_m64_fast_path_start = 0;
    optParamIn(cp, "mmaStatsCycle", restored_stats_cycle, false);
    statsCycle = restored_stats_cycle;
    optParamIn(cp, "mmaHasM64FastPathStart", hasM64FastPathStart, false);
    optParamIn(cp, "mmaNextM64FastPathStart",
               restored_next_m64_fast_path_start, false);
    nextM64FastPathStart = restored_next_m64_fast_path_start;
    paramIn(cp, "mmaHasActive", hasActive);
    if (active) {
        buffers.release(active->entry.token);
        dacc.release(active->entry.token);
    }
    active.reset();
    pendingCommit = PendingCommit{};
    if (!hasActive) {
        return;
    }

    WorkItem work;
    uint64_t stage = 0;
    uint64_t fault = 0;
    bool a_allocated = false;
    bool b_allocated = false;
    std::array<std::array<bool, DAccumulator::tilesPerBank>,
               maxDWindowBanks> dacc_valid = {};
    std::array<std::array<BytePayload1024, DAccumulator::tilesPerBank>,
               maxDWindowBanks> dacc_payloads = {};

    paramIn(cp, "mmaActiveStage", stage);
    work.entry = unserializeMmaEntry(cp, "mmaActiveEntry");
    work.shape = unserializeShapeTemplate(cp, "mmaActiveShape");
    work.aPayload = unserializeBytePayload512(cp, "mmaActiveA");
    work.bPayload = unserializeBytePayload512(cp, "mmaActiveB");
    work.cPayload = unserializeBytePayload1024(cp, "mmaActiveC");
    work.dPayload = unserializeBytePayload1024(cp, "mmaActiveD");
    for (std::size_t i = 0; i < work.rowScalePayloads.size(); ++i) {
        arrayParamIn(cp, "mmaActiveRowScalePayload" + std::to_string(i),
                     work.rowScalePayloads[i].data(),
                     work.rowScalePayloads[i].size());
    }
    arrayParamIn(cp, "mmaActiveRowScaleBytes", work.rowScaleBytes);
    paramIn(cp, "mmaActiveABeat", work.aBeat);
    paramIn(cp, "mmaActiveBBeat", work.bBeat);
    paramIn(cp, "mmaActiveCBeat", work.cBeat);
    paramIn(cp, "mmaActiveDBeat", work.dBeat);
    paramIn(cp, "mmaActiveRowScaleLoaded", work.rowScaleLoaded);
    paramIn(cp, "mmaActiveASlot", work.aSlot);
    paramIn(cp, "mmaActiveBSlot", work.bSlot);
    paramIn(cp, "mmaActiveAAllocated", a_allocated);
    paramIn(cp, "mmaActiveBAllocated", b_allocated);
    for (std::size_t i = 0; i < work.dBanks.size(); ++i) {
        paramIn(cp, "mmaActiveDBank" + std::to_string(i),
                work.dBanks[i]);
    }
    paramIn(cp, "mmaActiveDBankCount", work.dBankCount);
    paramIn(cp, "mmaActiveMWindowBase", work.mWindowBase);
    paramIn(cp, "mmaActiveFillBankIndex", work.fillBankIndex);
    paramIn(cp, "mmaActiveFillTileIndex", work.fillTileIndex);
    paramIn(cp, "mmaActiveRowScaleBankIndex",
            work.rowScaleBankIndex);
    paramIn(cp, "mmaActiveBackendM", work.backendM);
    paramIn(cp, "mmaActiveBackendN", work.backendN);
    paramIn(cp, "mmaActiveBackendK", work.backendK);
    paramIn(cp, "mmaActiveDrainBankIndex", work.drainBankIndex);
    paramIn(cp, "mmaActiveDrainTileIndex", work.drainTileIndex);
    paramIn(cp, "mmaActiveExecDone", work.execDone);
    paramIn(cp, "mmaActiveVisDone", work.visDone);
    paramIn(cp, "mmaActiveFaultLatched", work.faultLatched);
    paramIn(cp, "mmaActiveFault", fault);
    paramIn(cp, "mmaActiveReplayCount", work.replayCount);
    for (std::size_t bank_index = 0; bank_index < maxDWindowBanks;
         ++bank_index) {
        for (uint8_t tile_index = 0; tile_index < DAccumulator::tilesPerBank;
             ++tile_index) {
            const std::string prefix = "mmaActiveDAccBank" +
                std::to_string(bank_index) + "Tile" +
                std::to_string(tile_index);
            paramIn(cp, prefix + "Valid", dacc_valid[bank_index][tile_index]);
            if (dacc_valid[bank_index][tile_index]) {
                dacc_payloads[bank_index][tile_index] =
                    unserializeBytePayload1024(cp, prefix);
            }
        }
    }

    fatal_if(stage == static_cast<uint64_t>(Stage::Idle) ||
             stage > static_cast<uint64_t>(Stage::Terminal),
             "%s restored checkpoint contains invalid active MMA stage %llu\n",
             engineName.c_str(), static_cast<unsigned long long>(stage));
    work.stage = static_cast<Stage>(stage);
    work.fault = static_cast<LpuErrorCode>(fault);
    work.entry.header.sourceModule = "MmaEngineCheckpoint";
    work.entry.header.destModule = "MmaEngine";
    work.entry.header.lifetime = PayloadLifetime::UntilTerminal;
    work.entry.header.ownership = PayloadOwnership::CopiedBytes;
    work.entry.header.copyMovePolicy = "restore-mma-payload";

    const auto restored_shape = findShapeTemplate(work.entry.desc.shapeId);
    fatal_if(!restored_shape || !legalEntry(work.entry),
             "%s restored checkpoint contains invalid active MMA entry\n",
             engineName.c_str());
    fatal_if(work.shape.shapeId != restored_shape->shapeId ||
             work.shape.mt != restored_shape->mt ||
             work.shape.nt != restored_shape->nt ||
             work.shape.kt != restored_shape->kt,
             "%s restored checkpoint MMA shape does not match descriptor\n",
             engineName.c_str());
    fatal_if(work.dBankCount > maxDWindowBanks,
             "%s restored checkpoint has too many active D banks: %u\n",
             engineName.c_str(), work.dBankCount);
    fatal_if(work.dBankCount == 0 && work.stage != Stage::Terminal,
             "%s restored checkpoint has no active D banks outside terminal\n",
             engineName.c_str());
    fatal_if(work.aBeat > 2 || work.bBeat > 2 || work.cBeat > 4 ||
             work.dBeat > 4,
             "%s restored checkpoint has invalid MMA beat counters\n",
             engineName.c_str());
    fatal_if(work.mWindowBase > work.shape.mt ||
             work.fillBankIndex > maxDWindowBanks ||
             work.fillTileIndex > work.shape.nt ||
             work.rowScaleBankIndex > maxDWindowBanks ||
             work.backendM > work.shape.mt ||
             work.backendN > work.shape.nt ||
             work.backendK > work.shape.kt ||
             work.drainBankIndex > maxDWindowBanks ||
             work.drainTileIndex > work.shape.nt,
             "%s restored checkpoint has invalid MMA cursor state\n",
             engineName.c_str());

    if (a_allocated) {
        fatal_if(!buffers.allocateA(work.entry.token, work.aPayload,
                                    &work.aSlot),
                 "%s failed to restore active MMA A buffer slot\n",
                 engineName.c_str());
    }
    if (b_allocated) {
        fatal_if(!buffers.allocateB(work.entry.token, work.bPayload,
                                    &work.bSlot),
                 "%s failed to restore active MMA B buffer slot\n",
                 engineName.c_str());
    }
    for (uint8_t i = 0; i < work.dBankCount; ++i) {
        uint8_t restored_bank = 0;
        fatal_if(!dacc.allocate(work.entry.token, &restored_bank),
                 "%s failed to restore active MMA D bank\n",
                 engineName.c_str());
        work.dBanks[i] = restored_bank;
        for (uint8_t tile_index = 0; tile_index < DAccumulator::tilesPerBank;
             ++tile_index) {
            if (!dacc_valid[i][tile_index]) {
                continue;
            }
            fatal_if(!dacc.writeTile(
                         work.dBanks[i], tile_index,
                         dacc_payloads[i][tile_index]),
                     "%s failed to restore active MMA D tile\n",
                     engineName.c_str());
        }
    }
    for (std::size_t i = work.dBankCount; i < work.dBanks.size(); ++i) {
        work.dBanks[i] = 0;
    }
    active = std::move(work);
}

} // namespace gem5::lpu
