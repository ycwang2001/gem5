#include "lpu/ldst/ldst_engine.hh"

#include <algorithm>
#include <string>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/LpuLDST.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

namespace
{

constexpr uint16_t maxBeatBytes = 256;

const char *
dirName(LdstDirection dir)
{
    return dir == LdstDirection::TmemToVrf ? "tld" : "tst";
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
    header.sourceModule = "LdstEngineCheckpoint";
    header.destModule = "LdstEngine";
    header.lifetime = static_cast<PayloadLifetime>(lifetime);
    header.ownership = static_cast<PayloadOwnership>(ownership);
    header.copyMovePolicy = "restore-ldst-payload";
    header.backpressure = static_cast<LpuBackpressureClass>(backpressure);
    return header;
}

void
serializeReservation(CheckpointOut &cp, const std::string &prefix,
                     const RegGroupReservation &reservation)
{
    const uint64_t op = static_cast<uint64_t>(reservation.op);
    const uint64_t state = static_cast<uint64_t>(reservation.state);
    paramOut(cp, prefix + "AcceptId", reservation.acceptId);
    paramOut(cp, prefix + "Token", reservation.provisionalToken.bits);
    paramOut(cp, prefix + "Op", op);
    paramOut(cp, prefix + "Coverage", reservation.coverage.bits);
    paramOut(cp, prefix + "State", state);
    serializeDebugId(cp, prefix + "Debug", reservation.debugId);
}

RegGroupReservation
unserializeReservation(CheckpointIn &cp, const std::string &prefix)
{
    RegGroupReservation reservation;
    uint64_t op = 0;
    uint64_t state = 0;
    paramIn(cp, prefix + "AcceptId", reservation.acceptId);
    paramIn(cp, prefix + "Token", reservation.provisionalToken.bits);
    paramIn(cp, prefix + "Op", op);
    paramIn(cp, prefix + "Coverage", reservation.coverage.bits);
    paramIn(cp, prefix + "State", state);
    reservation.debugId = unserializeDebugId(cp, prefix + "Debug");
    reservation.op = static_cast<RegGroupTensorOp>(op);
    reservation.state = static_cast<TfeReservationState>(state);
    return reservation;
}

void
serializeVrfSchema(CheckpointOut &cp, const std::string &prefix,
                   const VrfPayloadSchema &schema)
{
    const uint64_t dtype = static_cast<uint64_t>(schema.dtype);
    const uint64_t lane_order = static_cast<uint64_t>(schema.laneOrder);
    paramOut(cp, prefix + "Vbase", schema.vbase);
    paramOut(cp, prefix + "FirstReg", schema.firstReg);
    paramOut(cp, prefix + "RegCount", schema.regCount);
    paramOut(cp, prefix + "ElemCount", schema.elemCount);
    paramOut(cp, prefix + "Dtype", dtype);
    paramOut(cp, prefix + "LaneOrder", lane_order);
    paramOut(cp, prefix + "BytesPerElement", schema.bytesPerElement);
    paramOut(cp, prefix + "VlenBytes", schema.vlenBytes);
    paramOut(cp, prefix + "ZeroFillInactiveTail",
             schema.zeroFillInactiveTail);
}

VrfPayloadSchema
unserializeVrfSchema(CheckpointIn &cp, const std::string &prefix)
{
    VrfPayloadSchema schema;
    uint64_t dtype = 0;
    uint64_t lane_order = 0;
    paramIn(cp, prefix + "Vbase", schema.vbase);
    paramIn(cp, prefix + "FirstReg", schema.firstReg);
    paramIn(cp, prefix + "RegCount", schema.regCount);
    paramIn(cp, prefix + "ElemCount", schema.elemCount);
    paramIn(cp, prefix + "Dtype", dtype);
    paramIn(cp, prefix + "LaneOrder", lane_order);
    paramIn(cp, prefix + "BytesPerElement", schema.bytesPerElement);
    paramIn(cp, prefix + "VlenBytes", schema.vlenBytes);
    paramIn(cp, prefix + "ZeroFillInactiveTail",
            schema.zeroFillInactiveTail);
    schema.dtype = static_cast<LdstDType>(dtype);
    schema.laneOrder = static_cast<LdstLaneOrder>(lane_order);
    return schema;
}

void
serializeLdstDescriptor(CheckpointOut &cp, const std::string &prefix,
                        const LdstQueueEntry::DescriptorSnapshot &desc)
{
    const uint64_t dir = static_cast<uint64_t>(desc.dir);
    const uint64_t redop = static_cast<uint64_t>(desc.redop);
    const uint64_t pack_mode = static_cast<uint64_t>(desc.packMode);
    const uint64_t dtype = static_cast<uint64_t>(desc.dtype);
    const uint64_t lane_order = static_cast<uint64_t>(desc.laneOrder);
    arrayParamOut(cp, prefix + "RawDesc", desc.rawDesc);
    paramOut(cp, prefix + "Dir", dir);
    paramOut(cp, prefix + "Redop", redop);
    paramOut(cp, prefix + "PackMode", pack_mode);
    paramOut(cp, prefix + "SplitEnable", desc.splitEnable);
    paramOut(cp, prefix + "HalfSplitOffset", desc.halfSplitOffset);
    paramOut(cp, prefix + "Taddr", desc.taddr.bits);
    paramOut(cp, prefix + "TOffset", desc.tOffset);
    paramOut(cp, prefix + "ElemCount", desc.elemCount);
    paramOut(cp, prefix + "Dtype", dtype);
    paramOut(cp, prefix + "LaneOrder", lane_order);
    paramOut(cp, prefix + "ElemStride", desc.elemStride);
    paramOut(cp, prefix + "DebugField", desc.debugField);
}

LdstQueueEntry::DescriptorSnapshot
unserializeLdstDescriptor(CheckpointIn &cp, const std::string &prefix)
{
    LdstQueueEntry::DescriptorSnapshot desc;
    uint64_t dir = 0;
    uint64_t redop = 0;
    uint64_t pack_mode = 0;
    uint64_t dtype = 0;
    uint64_t lane_order = 0;
    arrayParamIn(cp, prefix + "RawDesc", desc.rawDesc.data(),
                 desc.rawDesc.size());
    paramIn(cp, prefix + "Dir", dir);
    paramIn(cp, prefix + "Redop", redop);
    paramIn(cp, prefix + "PackMode", pack_mode);
    paramIn(cp, prefix + "SplitEnable", desc.splitEnable);
    paramIn(cp, prefix + "HalfSplitOffset", desc.halfSplitOffset);
    paramIn(cp, prefix + "Taddr", desc.taddr.bits);
    paramIn(cp, prefix + "TOffset", desc.tOffset);
    paramIn(cp, prefix + "ElemCount", desc.elemCount);
    paramIn(cp, prefix + "Dtype", dtype);
    paramIn(cp, prefix + "LaneOrder", lane_order);
    paramIn(cp, prefix + "ElemStride", desc.elemStride);
    paramIn(cp, prefix + "DebugField", desc.debugField);
    desc.dir = static_cast<LdstDirection>(dir);
    desc.redop = static_cast<LdstRedOp>(redop);
    desc.packMode = static_cast<LdstPackMode>(pack_mode);
    desc.dtype = static_cast<LdstDType>(dtype);
    desc.laneOrder = static_cast<LdstLaneOrder>(lane_order);
    return desc;
}

void
serializeLdstEntry(CheckpointOut &cp, const std::string &prefix,
                   const LdstQueueEntry &entry)
{
    serializeHeader(cp, prefix + "Header", entry.header);
    paramOut(cp, prefix + "Token", entry.token.bits);
    paramOut(cp, prefix + "DescriptorId", entry.descriptorId);
    serializeLdstDescriptor(cp, prefix + "Desc", entry.desc);
    serializeVrfSchema(cp, prefix + "VrfSchema", entry.vrfSchema);
    serializeReservation(cp, prefix + "Reservation", entry.reservation);
    paramOut(cp, prefix + "TmemRange", entry.tmemRange);
}

LdstQueueEntry
unserializeLdstEntry(CheckpointIn &cp, const std::string &prefix)
{
    LdstQueueEntry entry;
    entry.header = unserializeHeader(cp, prefix + "Header");
    paramIn(cp, prefix + "Token", entry.token.bits);
    paramIn(cp, prefix + "DescriptorId", entry.descriptorId);
    entry.desc = unserializeLdstDescriptor(cp, prefix + "Desc");
    entry.vrfSchema = unserializeVrfSchema(cp, prefix + "VrfSchema");
    entry.reservation = unserializeReservation(cp, prefix + "Reservation");
    paramIn(cp, prefix + "TmemRange", entry.tmemRange);
    return entry;
}

void
serializeVrfReadPayload(CheckpointOut &cp, const std::string &prefix,
                        const VrfReadPayload &payload)
{
    const uint64_t ownership = static_cast<uint64_t>(payload.ownership);
    serializeVrfSchema(cp, prefix + "Schema", payload.schema);
    arrayParamOut(cp, prefix + "Bytes", payload.bytes);
    paramOut(cp, prefix + "Ownership", ownership);
    serializeDebugId(cp, prefix + "Debug", payload.debugId);
}

VrfReadPayload
unserializeVrfReadPayload(CheckpointIn &cp, const std::string &prefix)
{
    VrfReadPayload payload;
    uint64_t ownership = 0;
    payload.schema = unserializeVrfSchema(cp, prefix + "Schema");
    arrayParamIn(cp, prefix + "Bytes", payload.bytes);
    paramIn(cp, prefix + "Ownership", ownership);
    payload.debugId = unserializeDebugId(cp, prefix + "Debug");
    payload.ownership = static_cast<PayloadOwnership>(ownership);
    return payload;
}

void
serializeVrfWritePayload(CheckpointOut &cp, const std::string &prefix,
                         const VrfWritePayload &payload)
{
    const uint64_t ownership = static_cast<uint64_t>(payload.ownership);
    std::vector<uint64_t> element_valid;
    element_valid.reserve(payload.elementValid.size());
    for (const auto valid : payload.elementValid) {
        element_valid.push_back(valid ? 1 : 0);
    }
    serializeVrfSchema(cp, prefix + "Schema", payload.schema);
    arrayParamOut(cp, prefix + "Bytes", payload.bytes);
    arrayParamOut(cp, prefix + "ElementValid", element_valid);
    paramOut(cp, prefix + "Ownership", ownership);
    serializeDebugId(cp, prefix + "Debug", payload.debugId);
}

VrfWritePayload
unserializeVrfWritePayload(CheckpointIn &cp, const std::string &prefix)
{
    VrfWritePayload payload;
    uint64_t ownership = 0;
    std::vector<uint64_t> element_valid;
    payload.schema = unserializeVrfSchema(cp, prefix + "Schema");
    arrayParamIn(cp, prefix + "Bytes", payload.bytes);
    arrayParamIn(cp, prefix + "ElementValid", element_valid);
    paramIn(cp, prefix + "Ownership", ownership);
    payload.debugId = unserializeDebugId(cp, prefix + "Debug");
    payload.ownership = static_cast<PayloadOwnership>(ownership);
    payload.elementValid.clear();
    payload.elementValid.reserve(element_valid.size());
    for (const auto valid : element_valid) {
        payload.elementValid.push_back(valid != 0);
    }
    return payload;
}

void
serializeVrfWriteToken(CheckpointOut &cp, const std::string &prefix,
                       const VrfWriteToken &token)
{
    serializeHeader(cp, prefix + "Header", token.header);
    paramOut(cp, prefix + "Token", token.token.bits);
    serializeReservation(cp, prefix + "Reservation", token.reservation);
    paramOut(cp, prefix + "WriteSeq", token.writeSeq);
    serializeDebugId(cp, prefix + "Debug", token.debugId);
}

VrfWriteToken
unserializeVrfWriteToken(CheckpointIn &cp, const std::string &prefix)
{
    VrfWriteToken token;
    token.header = unserializeHeader(cp, prefix + "Header");
    paramIn(cp, prefix + "Token", token.token.bits);
    token.reservation = unserializeReservation(cp, prefix + "Reservation");
    paramIn(cp, prefix + "WriteSeq", token.writeSeq);
    token.debugId = unserializeDebugId(cp, prefix + "Debug");
    return token;
}

} // namespace

LdstEngine::LdstStats::LdstStats(statistics::Group *parent)
    : statistics::Group(parent, "ldstLocal"),
      acceptedByDir(this, "acceptedByDir", statistics::units::Count::get(),
                    "LDST accepts by direction"),
      ADD_STAT(tldBytes, statistics::units::Byte::get(),
               "Bytes moved from TMEM to VRF"),
      ADD_STAT(tstBytes, statistics::units::Byte::get(),
               "Bytes moved from VRF to TMEM"),
      ADD_STAT(tmemReplay, statistics::units::Count::get(),
               "LDST TMEM replay events"),
      ADD_STAT(vrfReadBytes, statistics::units::Byte::get(),
               "VRF source bytes captured by LDST"),
      ADD_STAT(vrfWriteBytes, statistics::units::Byte::get(),
               "VRF destination bytes written by LDST"),
      ADD_STAT(asyncFaults, statistics::units::Count::get(),
               "Accepted LDST operations completed with async fault")
{
    acceptedByDir.init(2);
    acceptedByDir.subname(0, "tld");
    acceptedByDir.subname(1, "tst");
}

LdstEngine::LdstEngine(
    const std::string &name, TmemSubsystem &tmem_subsystem,
    RegGroupScoreboard &reg_group, CompletionTable &completion_table,
    VrfAccessIf &vrf_if, statistics::Group *stats_parent)
    : LdstEngine(
          name, tmem_subsystem, reg_group,
          [&completion_table](const CompletionUpdateReq &req) {
              return completion_table.tryUpdate(req);
          },
          vrf_if, stats_parent)
{
}

LdstEngine::LdstEngine(
    const std::string &name, TmemSubsystem &tmem_subsystem,
    RegGroupScoreboard &reg_group,
    std::function<CompletionUpdateResp(const CompletionUpdateReq &)>
        completion_update,
    VrfAccessIf &vrf_if, statistics::Group *stats_parent)
    : engineName(name),
      tmem(tmem_subsystem),
      regGroup(reg_group),
      completionUpdate(std::move(completion_update)),
      vrf(vrf_if),
      stats(stats_parent)
{
}

void
LdstEngine::setSharedStats(LpuStatsRoot *stats_root)
{
    sharedStats = stats_root;
}

bool
LdstEngine::validEntry(const LdstQueueEntry &entry)
{
    return entry.token.validBits() && entry.vrfSchema.regCount != 0 &&
        entry.vrfSchema.firstReg + entry.vrfSchema.regCount <= 32 &&
        entry.vrfSchema.vlenBytes != 0 && entry.desc.elemCount != 0 &&
        entry.desc.elemCount <= entry.vrfSchema.elemCount &&
        ldstBytesPerElement(entry.desc.dtype) == entry.vrfSchema.bytesPerElement;
}

uint16_t
LdstEngine::transferBytes(const LdstQueueEntry &entry)
{
    const auto bytes = static_cast<uint32_t>(entry.desc.elemCount) *
        static_cast<uint32_t>(entry.vrfSchema.bytesPerElement);
    return static_cast<uint16_t>(std::min<uint32_t>(bytes, maxBeatBytes));
}

LpuErrorCode
LdstEngine::preflightError(const LdstQueueEntry &entry)
{
    if (!validEntry(entry)) {
        return LpuErrorCode::InvalidDescriptor;
    }
    if (transferBytes(entry) == 0) {
        return LpuErrorCode::InvalidDescriptor;
    }
    if (entry.desc.dir == LdstDirection::VrfToTmem &&
        entry.desc.redop != LdstRedOp::None) {
        return LpuErrorCode::InvalidDescriptor;
    }
    if (entry.desc.dir == LdstDirection::VrfToTmem &&
        entry.desc.packMode == LdstPackMode::Unpack32To2x16) {
        return LpuErrorCode::UnsupportedShape;
    }
    return LpuErrorCode::None;
}

std::vector<uint8_t>
LdstEngine::mapTmemToVrf(
    const LdstQueueEntry &entry, const TmemAccessResp &resp)
{
    std::vector<uint8_t> bytes(vrfPayloadBytes(entry.vrfSchema), 0);
    const uint16_t total = transferBytes(entry);
    const uint16_t elem_bytes = entry.vrfSchema.bytesPerElement;
    for (uint16_t elem = 0; elem < entry.desc.elemCount; ++elem) {
        const uint16_t logical = entry.desc.laneOrder == LdstLaneOrder::Reverse ?
            entry.desc.elemCount - 1 - elem : elem;
        const auto src = static_cast<std::size_t>(logical) * elem_bytes;
        const auto dst = static_cast<std::size_t>(elem) * elem_bytes;
        if (src + elem_bytes > total || dst + elem_bytes > bytes.size()) {
            break;
        }
        for (uint16_t i = 0; i < elem_bytes; ++i) {
            const auto &span = resp.projection.byteMap[src + i];
            bytes[dst + i] = resp.readData.data[span.containerLane];
        }
    }
    return bytes;
}

BytePayload256
LdstEngine::mapVrfToTmem(
    const LdstQueueEntry &entry, const VrfReadPayload &payload)
{
    BytePayload256 data;
    const uint16_t elem_bytes = entry.vrfSchema.bytesPerElement;
    for (uint16_t elem = 0; elem < entry.desc.elemCount; ++elem) {
        const uint16_t logical = entry.desc.laneOrder == LdstLaneOrder::Reverse ?
            entry.desc.elemCount - 1 - elem : elem;
        const auto src = static_cast<std::size_t>(elem) * elem_bytes;
        const auto dst = static_cast<std::size_t>(logical) * elem_bytes;
        if (src + elem_bytes > payload.bytes.size() ||
            dst + elem_bytes > data.data.size()) {
            break;
        }
        std::copy_n(payload.bytes.begin() + src, elem_bytes, &data.data[dst]);
    }
    return data;
}

void
LdstEngine::ensureCommitBundle()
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
LdstEngine::applyStats(const CommitDelta &delta)
{
    stats.acceptedByDir[0] += delta.acceptedTld;
    stats.acceptedByDir[1] += delta.acceptedTst;
    stats.tldBytes += delta.tldBytes;
    stats.tstBytes += delta.tstBytes;
    stats.vrfReadBytes += delta.vrfReadBytes;
    stats.vrfWriteBytes += delta.vrfWriteBytes;
    stats.asyncFaults += delta.asyncFaults;
    stats.tmemReplay += delta.tmemReplays;
    if (sharedStats != nullptr) {
        if (delta.tldBytes != 0) {
            if (delta.hasDebugId) {
                sharedStats->recordEngineBytes(
                    LpuEngineKind::Ldst, LpuEngineDirection::Dir0,
                    delta.tldBytes, delta.debugId);
            } else {
                sharedStats->recordEngineBytes(
                    LpuEngineKind::Ldst, LpuEngineDirection::Dir0,
                    delta.tldBytes);
            }
        }
        if (delta.tstBytes != 0) {
            if (delta.hasDebugId) {
                sharedStats->recordEngineBytes(
                    LpuEngineKind::Ldst, LpuEngineDirection::Dir1,
                    delta.tstBytes, delta.debugId);
            } else {
                sharedStats->recordEngineBytes(
                    LpuEngineKind::Ldst, LpuEngineDirection::Dir1,
                    delta.tstBytes);
            }
        }
    }
}

LpuStatus
LdstEngine::tryAccept(const LdstQueueEntry &entry)
{
    const auto error = preflightError(entry);
    if (error != LpuErrorCode::None) {
        return LpuStatus::Reject;
    }
    if (active) {
        return LpuStatus::Stall;
    }

    WorkItem work;
    work.entry = entry;
    work.stage = entry.desc.dir == LdstDirection::TmemToVrf ?
        Stage::TldTmemRead : Stage::TstSourceCapture;
    work.tmemBytes.resize(transferBytes(entry), 0);
    active = std::move(work);

    ensureCommitBundle();
    if (entry.desc.dir == LdstDirection::TmemToVrf) {
        ++pendingCommit.stats.acceptedTld;
    } else {
        ++pendingCommit.stats.acceptedTst;
    }

    DPRINTF(LpuLDST, "%s accepts %s token=%#llx bytes=%u\n",
            engineName.c_str(), dirName(entry.desc.dir),
            static_cast<unsigned long long>(entry.token.bits),
            transferBytes(entry));
    return LpuStatus::Accept;
}

LpuStatus
LdstEngine::tryAcceptGrant(const SchedulerGrant &grant)
{
    if (!grant.valid || grant.grantClass != GrantClass::LdstIssue ||
        !std::holds_alternative<LdstQueueEntry>(grant.payload)) {
        return LpuStatus::Reject;
    }
    auto entry = std::get<LdstQueueEntry>(grant.payload);
    entry.token = grant.token;
    entry.header.sourceModule = "TensorScheduler";
    entry.header.destModule = "LdstEngine";
    entry.header.lifetime = PayloadLifetime::UntilTerminal;
    entry.header.ownership = PayloadOwnership::CopiedBytes;
    entry.header.copyMovePolicy = "copy-ldst-grant";
    entry.header.readyTick = grant.header.readyTick;
    entry.header.tid = grant.header.tid;
    entry.header.contextId = grant.header.contextId;
    entry.header.seqNum = grant.header.seqNum;
    entry.header.debugId = grant.debugId;
    const auto status = tryAccept(entry);
    if (status == LpuStatus::Accept && active) {
        active->attemptId = grant.attemptId;
    }
    return status;
}

bool
LdstEngine::busy() const
{
    return active.has_value();
}

bool
LdstEngine::hasSerializableLiveState() const
{
    return active.has_value();
}

Token
LdstEngine::activeToken() const
{
    return active ? active->entry.token : Token{};
}

LdstFaultRecord
LdstEngine::activeFault() const
{
    return active ? active->fault : LdstFaultRecord{};
}

LdstVisibilityState
LdstEngine::activeVisibility() const
{
    return active ? active->visibility : LdstVisibilityState{};
}

void
LdstEngine::latchFault(LpuErrorCode error)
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

LpuReqHeader
LdstEngine::engineHeader(const char *dest) const
{
    LpuReqHeader header;
    if (active) {
        header = active->entry.header;
    }
    header.sourceModule = "LdstEngine";
    header.destModule = dest;
    header.lifetime = PayloadLifetime::UntilTerminal;
    header.ownership = PayloadOwnership::CopiedBytes;
    header.copyMovePolicy = "copy-ldst-payload";
    if (active) {
        header.debugId = active->entry.header.debugId;
        header.debugId.tokenBits = active->entry.token.bits;
    }
    return header;
}

TmemAccessReq
LdstEngine::makeTmemReq(TmemOp op) const
{
    TmemAccessReq req;
    req.header = engineHeader("TmemSubsystem");
    req.op = op;
    req.accessKind = op == TmemOp::Read ?
        TmemAccessKind::TldRead : TmemAccessKind::TstWrite;
    req.taddr = active->entry.desc.taddr;
    req.tOffset = active->entry.desc.tOffset;
    req.bytes = transferBytes(active->entry);
    req.layoutRow = tmemLinearLayoutRow();
    req.clientId = TmemClientId::LdstEngine;
    req.debugId = req.header.debugId;
    if (op == TmemOp::Write) {
        req.writeData = mapVrfToTmem(active->entry, active->captured);
        req.linearWriteData = true;
    }
    return req;
}

RegGroupReleaseReq
LdstEngine::makeRegGroupReleaseReq(bool error_state) const
{
    RegGroupReleaseReq req;
    req.header = engineHeader("RegGroupScoreboard");
    req.token = active->entry.token;
    req.op = active->entry.reservation.op;
    req.coverage = active->entry.reservation.coverage;
    req.errorState = error_state;
    req.debugId = req.header.debugId;
    return req;
}

CompletionUpdateReq
LdstEngine::makeCompletionUpdateReq(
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
LdstEngine::releaseRegGroup(bool error_state)
{
    if (!active || active->visibility.regGroupReleased) {
        return true;
    }
    const auto resp = regGroup.releaseOnLdstVisDone(
        makeRegGroupReleaseReq(error_state));
    if (resp.status != LpuStatus::Accept) {
        latchFault(resp.error);
        return false;
    }
    active->visibility.regGroupReleased = true;
    return true;
}

bool
LdstEngine::markCompletionExecDone()
{
    if (!active || active->visibility.completionExecDone) {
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
    active->visibility.completionExecDone = true;
    return true;
}

bool
LdstEngine::markCompletionVisDone()
{
    if (!active || active->visibility.completionVisDone) {
        return true;
    }
    const auto kind = active->fault.latched ?
        CompletionUpdateKind::VisDoneErr : CompletionUpdateKind::VisDoneOk;
    const auto resp = completionUpdate(
        makeCompletionUpdateReq(kind, active->fault.error));
    if (resp.status != LpuStatus::Accept) {
        return false;
    }
    active->visibility.completionVisDone = true;
    return true;
}

void
LdstEngine::finishIfTerminalReady()
{
    if (!active || active->stage != Stage::Terminal) {
        return;
    }
    if (!releaseRegGroup(active->fault.latched)) {
        return;
    }
    if (!markCompletionExecDone()) {
        return;
    }
    if (!markCompletionVisDone()) {
        return;
    }
    DPRINTF(LpuLDST, "%s terminal token=%#llx error=%u\n",
            engineName.c_str(),
            static_cast<unsigned long long>(active->entry.token.bits),
            static_cast<unsigned>(active->fault.error));
    active.reset();
}

void
LdstEngine::evaluateTld()
{
    if (!active) {
        return;
    }
    if (active->stage == Stage::TldTmemRead) {
        const auto admission = tmem.tryAccept(makeTmemReq(TmemOp::Read));
        if (admission.status == LpuStatus::Replay ||
            admission.status == LpuStatus::Stall) {
            ensureCommitBundle();
            ++pendingCommit.stats.tmemReplays;
            return;
        }
        if (admission.status != LpuStatus::Accept) {
            latchFault(admission.error);
            active->stage = Stage::Terminal;
            return;
        }
        auto resp = tmem.takeResp(TmemClientId::LdstEngine);
        if (!resp) {
            return;
        }
        if (resp->status == LpuStatus::DoneErr) {
            latchFault(resp->error);
            active->stage = Stage::Terminal;
            return;
        }
        active->writePayload.schema = active->entry.vrfSchema;
        active->writePayload.bytes = mapTmemToVrf(active->entry, *resp);
        active->writePayload.elementValid.assign(
            active->entry.vrfSchema.elemCount, true);
        active->writePayload.debugId = active->entry.header.debugId;
        ensureCommitBundle();
        pendingCommit.stats.tldBytes += transferBytes(active->entry);
        active->stage = Stage::TldVrfWrite;
    }

    if (active->stage == Stage::TldVrfWrite) {
        VrfWriteReq req;
        req.header = engineHeader("VrfAccessIf");
        req.token = active->entry.token;
        req.schema = active->entry.vrfSchema;
        req.reservation = active->entry.reservation;
        req.debugId = req.header.debugId;
        const auto status = vrf.writeGroup(
            req, active->writePayload, active->writeToken);
        if (status != LpuStatus::Accept) {
            latchFault(LpuErrorCode::AsyncRuntimeFault);
            active->stage = Stage::Terminal;
            return;
        }
        active->visibility.vrfWriteIssued = true;
        ensureCommitBundle();
        pendingCommit.stats.vrfWriteBytes += active->writePayload.bytes.size();
        active->stage = Stage::TldVisible;
    }

    if (active->stage == Stage::TldVisible) {
        if (!vrf.writeVisible(active->writeToken)) {
            return;
        }
        active->visibility.vrfWriteVisible = true;
        const auto resp = regGroup.notifyVrfWriteVisible(
            makeRegGroupReleaseReq(false));
        if (resp.status != LpuStatus::Accept) {
            latchFault(resp.error);
        }
        active->stage = Stage::Terminal;
    }
}

void
LdstEngine::evaluateTst()
{
    if (!active) {
        return;
    }
    if (active->stage == Stage::TstSourceCapture) {
        VrfReadReq req;
        req.header = engineHeader("VrfAccessIf");
        req.token = active->entry.token;
        req.schema = active->entry.vrfSchema;
        req.reservation = active->entry.reservation;
        req.debugId = req.header.debugId;
        const auto status = vrf.readGroup(req, active->captured);
        if (status != LpuStatus::Accept) {
            latchFault(LpuErrorCode::AsyncRuntimeFault);
            active->stage = Stage::Terminal;
            return;
        }
        active->visibility.sourceCaptured = true;
        ensureCommitBundle();
        pendingCommit.stats.vrfReadBytes += active->captured.bytes.size();
        auto capture_req = makeRegGroupReleaseReq(false);
        const auto capture_resp = regGroup.notifySourceCaptured(capture_req);
        if (capture_resp.status != LpuStatus::Accept) {
            latchFault(capture_resp.error);
            active->stage = Stage::Terminal;
            return;
        }
        active->stage = Stage::TstTmemWrite;
    }

    if (active->stage == Stage::TstTmemWrite) {
        const auto admission = tmem.tryAccept(makeTmemReq(TmemOp::Write));
        if (admission.status == LpuStatus::Replay ||
            admission.status == LpuStatus::Stall) {
            ensureCommitBundle();
            ++pendingCommit.stats.tmemReplays;
            return;
        }
        if (admission.status != LpuStatus::Accept) {
            latchFault(admission.error);
            active->stage = Stage::Terminal;
            return;
        }
        ensureCommitBundle();
        pendingCommit.stats.tstBytes += transferBytes(active->entry);
        active->stage = Stage::TstVisible;
    }

    if (active->stage == Stage::TstVisible) {
        if (tmem.hasPendingCommit()) {
            return;
        }
        active->visibility.tmemWriteVisible = true;
        active->stage = Stage::Terminal;
    }
}

void
LdstEngine::evaluate()
{
    if (!active) {
        return;
    }
    if (active->entry.desc.dir == LdstDirection::TmemToVrf) {
        evaluateTld();
    } else {
        evaluateTst();
    }
    finishIfTerminalReady();
}

void
LdstEngine::commitTick()
{
    if (!pendingCommit.active) {
        return;
    }
    applyStats(pendingCommit.stats);
    pendingCommit = PendingCommit{};
}

DrainState
LdstEngine::drain()
{
    if (pendingCommit.active || tmem.hasPendingCommit()) {
        return DrainState::Draining;
    }
    if (active && active->stage == Stage::TldVisible) {
        return DrainState::Draining;
    }
    return DrainState::Drained;
}

void
LdstEngine::serialize(CheckpointOut &cp) const
{
    fatal_if(pendingCommit.active,
             "%s cannot serialize uncommitted LDST stats state\n",
             engineName.c_str());
    fatal_if(tmem.hasPendingCommit(),
             "%s cannot serialize LDST while TMEM has a pending commit\n",
             engineName.c_str());
    const bool hasActive = active.has_value();
    paramOut(cp, "ldstHasActive", hasActive);
    if (!hasActive) {
        return;
    }
    fatal_if(active->stage == Stage::TldVisible,
             "%s cannot serialize in-flight LDST VRF write state\n",
             engineName.c_str());

    const uint64_t stage = static_cast<uint64_t>(active->stage);
    const uint64_t fault_error = static_cast<uint64_t>(active->fault.error);
    paramOut(cp, "ldstActiveStage", stage);
    paramOut(cp, "ldstActiveAttemptId", active->attemptId);
    serializeLdstEntry(cp, "ldstActiveEntry", active->entry);
    paramOut(cp, "ldstActiveCursorIssuedBytes",
             active->cursor.issuedBytes);
    paramOut(cp, "ldstActiveCursorCompletedBytes",
             active->cursor.completedBytes);
    paramOut(cp, "ldstActiveCursorReplayCount",
             active->cursor.replayCount);
    paramOut(cp, "ldstActiveFaultError", fault_error);
    paramOut(cp, "ldstActiveFaultLatched", active->fault.latched);
    paramOut(cp, "ldstActiveSourceCaptured",
             active->visibility.sourceCaptured);
    paramOut(cp, "ldstActiveVrfWriteIssued",
             active->visibility.vrfWriteIssued);
    paramOut(cp, "ldstActiveVrfWriteVisible",
             active->visibility.vrfWriteVisible);
    paramOut(cp, "ldstActiveTmemWriteVisible",
             active->visibility.tmemWriteVisible);
    paramOut(cp, "ldstActiveRegGroupReleased",
             active->visibility.regGroupReleased);
    paramOut(cp, "ldstActiveCompletionExecDone",
             active->visibility.completionExecDone);
    paramOut(cp, "ldstActiveCompletionVisDone",
             active->visibility.completionVisDone);
    serializeVrfReadPayload(cp, "ldstActiveCaptured", active->captured);
    serializeVrfWritePayload(cp, "ldstActiveWritePayload",
                             active->writePayload);
    serializeVrfWriteToken(cp, "ldstActiveWriteToken",
                           active->writeToken);
    arrayParamOut(cp, "ldstActiveTmemBytes", active->tmemBytes);
}

void
LdstEngine::unserialize(CheckpointIn &cp)
{
    bool hasActive = false;
    paramIn(cp, "ldstHasActive", hasActive);
    active.reset();
    pendingCommit = PendingCommit{};
    if (!hasActive) {
        return;
    }

    WorkItem work;
    uint64_t stage = 0;
    uint64_t fault_error = 0;
    paramIn(cp, "ldstActiveStage", stage);
    paramIn(cp, "ldstActiveAttemptId", work.attemptId);
    work.entry = unserializeLdstEntry(cp, "ldstActiveEntry");
    paramIn(cp, "ldstActiveCursorIssuedBytes",
            work.cursor.issuedBytes);
    paramIn(cp, "ldstActiveCursorCompletedBytes",
            work.cursor.completedBytes);
    paramIn(cp, "ldstActiveCursorReplayCount",
            work.cursor.replayCount);
    paramIn(cp, "ldstActiveFaultError", fault_error);
    paramIn(cp, "ldstActiveFaultLatched", work.fault.latched);
    paramIn(cp, "ldstActiveSourceCaptured",
            work.visibility.sourceCaptured);
    paramIn(cp, "ldstActiveVrfWriteIssued",
            work.visibility.vrfWriteIssued);
    paramIn(cp, "ldstActiveVrfWriteVisible",
            work.visibility.vrfWriteVisible);
    paramIn(cp, "ldstActiveTmemWriteVisible",
            work.visibility.tmemWriteVisible);
    paramIn(cp, "ldstActiveRegGroupReleased",
            work.visibility.regGroupReleased);
    paramIn(cp, "ldstActiveCompletionExecDone",
            work.visibility.completionExecDone);
    paramIn(cp, "ldstActiveCompletionVisDone",
            work.visibility.completionVisDone);
    work.captured = unserializeVrfReadPayload(cp, "ldstActiveCaptured");
    work.writePayload = unserializeVrfWritePayload(
        cp, "ldstActiveWritePayload");
    work.writeToken = unserializeVrfWriteToken(cp, "ldstActiveWriteToken");
    arrayParamIn(cp, "ldstActiveTmemBytes", work.tmemBytes);

    fatal_if(stage == static_cast<uint64_t>(Stage::Idle) ||
             stage > static_cast<uint64_t>(Stage::Terminal) ||
             stage == static_cast<uint64_t>(Stage::TldVisible),
             "%s restored checkpoint contains invalid active LDST stage %llu\n",
             engineName.c_str(), static_cast<unsigned long long>(stage));
    work.stage = static_cast<Stage>(stage);
    work.fault.error = static_cast<LpuErrorCode>(fault_error);
    work.entry.header.sourceModule = "LdstEngineCheckpoint";
    work.entry.header.destModule = "LdstEngine";
    work.entry.header.lifetime = PayloadLifetime::UntilTerminal;
    work.entry.header.ownership = PayloadOwnership::CopiedBytes;
    work.entry.header.copyMovePolicy = "restore-ldst-payload";

    fatal_if(!validEntry(work.entry),
             "%s restored checkpoint contains invalid active LDST entry\n",
             engineName.c_str());
    active = std::move(work);
}

} // namespace gem5::lpu
