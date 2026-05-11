#include "lpu/mma/mma_engine.hh"

#include <algorithm>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/LpuMMA.hh"

namespace gem5::lpu
{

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
            if (delta.hasDebugId) {
                sharedStats->recordM64ActiveStart(
                    commit_cycle, delta.debugId);
            } else {
                sharedStats->recordM64ActiveStart(commit_cycle);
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
    return (pendingCommit.active || active.has_value()) ?
        DrainState::Draining : DrainState::Drained;
}

void
MmaEngine::serialize(CheckpointOut &cp) const
{
    const bool hasActive = active.has_value();
    paramOut(cp, "mmaHasActive", hasActive);
    fatal_if(hasActive,
             "%s cannot serialize active MMA payload state yet\n",
             engineName.c_str());
}

void
MmaEngine::unserialize(CheckpointIn &cp)
{
    bool hasActive = false;
    paramIn(cp, "mmaHasActive", hasActive);
    fatal_if(hasActive,
             "%s restored checkpoint contains unsupported active MMA\n",
             engineName.c_str());
}

} // namespace gem5::lpu
