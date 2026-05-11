#include "lpu/tcp/tcp_engine.hh"

#include <algorithm>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/LpuTCP.hh"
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

const char *
dirName(TcpDirection dir)
{
    return dir == TcpDirection::SmemToTmem ? "s2t" : "t2s";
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
                    delta.s2tBytes, delta.debugId, curTick());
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
                    delta.t2sBytes, delta.debugId, curTick());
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
    return (pendingCommit.active || active.has_value()) ?
        DrainState::Draining : DrainState::Drained;
}

void
TcpEngine::serialize(CheckpointOut &cp) const
{
    const bool hasActive = active.has_value();
    paramOut(cp, "tcpHasActive", hasActive);
    fatal_if(hasActive,
             "%s cannot serialize active TCP payload state yet\n",
             engineName.c_str());
}

void
TcpEngine::unserialize(CheckpointIn &cp)
{
    bool hasActive = false;
    paramIn(cp, "tcpHasActive", hasActive);
    fatal_if(hasActive,
             "%s restored checkpoint contains unsupported active TCP\n",
             engineName.c_str());
}

} // namespace gem5::lpu
