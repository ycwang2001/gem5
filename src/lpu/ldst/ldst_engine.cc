#include "lpu/ldst/ldst_engine.hh"

#include <algorithm>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/LpuLDST.hh"
#include "sim/core.hh"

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
    const LdstQueueEntry &entry, const BytePayload256 &payload)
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
        std::copy_n(&payload.data[src], elem_bytes, bytes.begin() + dst);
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
                    delta.tldBytes, delta.debugId, curTick());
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
                    delta.tstBytes, delta.debugId, curTick());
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
        active->writePayload.bytes = mapTmemToVrf(active->entry,
                                                  resp->readData);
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
    return (pendingCommit.active || active.has_value()) ?
        DrainState::Draining : DrainState::Drained;
}

void
LdstEngine::serialize(CheckpointOut &cp) const
{
    const bool hasActive = active.has_value();
    paramOut(cp, "ldstHasActive", hasActive);
    fatal_if(hasActive,
             "%s cannot serialize active LDST payload state yet\n",
             engineName.c_str());
}

void
LdstEngine::unserialize(CheckpointIn &cp)
{
    bool hasActive = false;
    paramIn(cp, "ldstHasActive", hasActive);
    fatal_if(hasActive,
             "%s restored checkpoint contains unsupported active LDST\n",
             engineName.c_str());
}

} // namespace gem5::lpu
