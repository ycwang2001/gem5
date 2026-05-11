#include "lpu/dma/dma_engine.hh"

#include <algorithm>
#include <limits>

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
                    delta.g2sBytes, delta.debugId, curTick());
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
                    delta.s2gBytes, delta.debugId, curTick());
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
        hasSerializableLiveState()) {
        return DrainState::Draining;
    }
    return DrainState::Drained;
}

void
DmaEngine::serialize(CheckpointOut &cp) const
{
    const bool hasActive = active.has_value();
    const bool hasRetry = retryShadow.has_value();
    const uint64_t outstanding = outstandingGmem.size();
    paramOut(cp, "dmaHasActive", hasActive);
    paramOut(cp, "dmaHasRetryShadow", hasRetry);
    paramOut(cp, "dmaOutstandingGmem", outstanding);
    fatal_if(hasActive || hasRetry || outstanding != 0,
             "%s cannot serialize active DMA payload state yet\n",
             engineName.c_str());
}

void
DmaEngine::unserialize(CheckpointIn &cp)
{
    bool hasActive = false;
    bool hasRetry = false;
    uint64_t outstanding = 0;
    paramIn(cp, "dmaHasActive", hasActive);
    paramIn(cp, "dmaHasRetryShadow", hasRetry);
    paramIn(cp, "dmaOutstandingGmem", outstanding);
    fatal_if(hasActive || hasRetry || outstanding != 0,
             "%s restored checkpoint contains unsupported active DMA\n",
             engineName.c_str());
}

} // namespace gem5::lpu
