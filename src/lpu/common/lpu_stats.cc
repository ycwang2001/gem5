#include "lpu/common/lpu_stats.hh"

#include <algorithm>
#include <string>

#include "lpu/frontend/DescriptorBuffer.hh"
#include "lpu/sched/TensorScheduler.hh"

namespace gem5::lpu
{

namespace
{

constexpr unsigned numXtmOpcodes = 10;
constexpr unsigned defaultReasonBins = 16;
constexpr unsigned sramClientBins = 8;
constexpr unsigned tmemDecodedGroups = 4;

const char *
tokenTraceEventName(LpuTokenTransition transition)
{
    switch (transition) {
      case LpuTokenTransition::Allocated:
        return "token_allocated";
      case LpuTokenTransition::ExecDone:
        return "token_exec_done";
      case LpuTokenTransition::VisDone:
        return "token_vis_done";
      case LpuTokenTransition::DoneErr:
        return "token_done_err";
      case LpuTokenTransition::Observed:
        return "token_observed";
      case LpuTokenTransition::Reusable:
        return "token_reusable";
    }
    return "token_unknown";
}

LpuStatus
tokenTraceStatus(LpuTokenTransition transition, LpuErrorCode error)
{
    if (transition == LpuTokenTransition::DoneErr ||
        error != LpuErrorCode::None) {
        return LpuStatus::DoneErr;
    }
    if (transition == LpuTokenTransition::Allocated ||
        transition == LpuTokenTransition::ExecDone) {
        return LpuStatus::Accept;
    }
    return LpuStatus::DoneOk;
}

const char *
sramModuleName(LpuSramSpace space)
{
    return space == LpuSramSpace::Smem ? "SmemSubsystem" : "TmemSubsystem";
}

const char *
sramTraceEventName(LpuStatus status)
{
    switch (status) {
      case LpuStatus::Replay:
        return "sram_replay";
      case LpuStatus::Stall:
        return "sram_stall";
      case LpuStatus::Reject:
        return "sram_reject";
      default:
        return "sram_accept";
    }
}

const char *
engineModuleName(LpuEngineKind engine)
{
    switch (engine) {
      case LpuEngineKind::Dma:
        return "DmaEngine";
      case LpuEngineKind::Tcp:
        return "TcpEngine";
      case LpuEngineKind::Ldst:
        return "LdstEngine";
      case LpuEngineKind::NumEngines:
        break;
    }
    return "LpuEngine";
}

const char *
engineTraceEventName(LpuEngineKind engine)
{
    switch (engine) {
      case LpuEngineKind::Dma:
        return "dma_beat";
      case LpuEngineKind::Tcp:
        return "tcp_beat";
      case LpuEngineKind::Ldst:
        return "ldst_vrf_beat";
      case LpuEngineKind::NumEngines:
        break;
    }
    return "engine_beat";
}

Token
tokenFromDebugId(const DebugId &debug_id)
{
    return Token{debug_id.tokenBits};
}

LpuErrorCode
traceErrorForStatus(LpuStatus status)
{
    return status == LpuStatus::Reject ?
        LpuErrorCode::InvalidDescriptor : LpuErrorCode::None;
}

uint64_t
uopPayloadDigest(const NormalizedTensorUop &uop)
{
    if (std::holds_alternative<TcpQueueEntry>(uop.payload)) {
        return std::get<TcpQueueEntry>(uop.payload).descriptorDigest;
    }
    if (std::holds_alternative<DmaQueueEntry>(uop.payload)) {
        return std::get<DmaQueueEntry>(uop.payload).descriptorDigest;
    }
    if (std::holds_alternative<MmaQueueEntry>(uop.payload)) {
        return std::get<MmaQueueEntry>(uop.payload).descriptorDigest;
    }
    return uop.descriptorId;
}

const char *
asyncFaultModuleName(LpuAsyncFaultModule module)
{
    switch (module) {
      case LpuAsyncFaultModule::Dma:
        return "DmaEngine";
      case LpuAsyncFaultModule::Tcp:
        return "TcpEngine";
      case LpuAsyncFaultModule::Ldst:
        return "LdstEngine";
      case LpuAsyncFaultModule::Mma:
        return "MmaEngine";
      case LpuAsyncFaultModule::Completion:
        return "CompletionTable";
      case LpuAsyncFaultModule::NumModules:
        break;
    }
    return "CompletionTable";
}

DebugId
debugIdForXtm(const XtmO3Command &cmd, Token token_bits)
{
    DebugId debug_id;
    debug_id.tid = cmd.tid;
    debug_id.seqNum = cmd.seqNum;
    debug_id.tokenBits = token_bits.bits;
    debug_id.descriptorId = cmd.rs1;
    debug_id.moduleId = static_cast<uint32_t>(cmd.opcode);
    return debug_id;
}

void
initDirectionVector(statistics::Vector &stat)
{
    stat.init(static_cast<unsigned>(LpuEngineDirection::NumDirections));
    stat.subname(static_cast<unsigned>(LpuEngineDirection::Dir0), "dir0");
    stat.subname(static_cast<unsigned>(LpuEngineDirection::Dir1), "dir1");
}

} // namespace

unsigned
xtmOpcodeIndex(XtmOpcode opcode)
{
    return static_cast<unsigned>(opcode);
}

LpuO3CommitStallReason
mapXtmStallReason(XtmCommitStallReason reason)
{
    switch (reason) {
      case XtmCommitStallReason::None:
        return LpuO3CommitStallReason::None;
      case XtmCommitStallReason::DescriptorParserBusy:
        return LpuO3CommitStallReason::DescriptorMiss;
      case XtmCommitStallReason::CompletionSlotUnavailable:
        return LpuO3CommitStallReason::TokenFreeListEmpty;
      case XtmCommitStallReason::TargetQueueFull:
        return LpuO3CommitStallReason::SchedulerQueueFull;
      case XtmCommitStallReason::TAddrRefcountUnavailable:
      case XtmCommitStallReason::TAddrAllocatorBusy:
        return LpuO3CommitStallReason::TAddrRefcnt;
      case XtmCommitStallReason::TokenBusy:
        return LpuO3CommitStallReason::TwaitNotVisible;
      case XtmCommitStallReason::FrontendPipelineBusy:
        return LpuO3CommitStallReason::TfeCredit;
      case XtmCommitStallReason::LpuDrainInProgress:
        return LpuO3CommitStallReason::DrainBarrier;
      case XtmCommitStallReason::Unsupported:
        return LpuO3CommitStallReason::InternalInvariant;
    }
    return LpuO3CommitStallReason::InternalInvariant;
}

LpuO3Stats::LpuO3Stats(statistics::Group *parent)
    : statistics::Group(parent, "o3"),
      ADD_STAT(xtmIssued, statistics::units::Count::get(),
               "XTM instructions presented to the LPU bridge"),
      ADD_STAT(xtmRobHeadRetries, statistics::units::Count::get(),
               "ROB-head XTM retries requested by the LPU bridge"),
      syncRejectByOpcode(this, "syncRejectByOpcode",
                         statistics::units::Count::get(),
                         "Precise sync rejects by XTM opcode"),
      ADD_STAT(xtmSquashedBeforeAccept, statistics::units::Count::get(),
               "XTM instructions squashed before LPU accept"),
      ADD_STAT(xtmAccepted, statistics::units::Count::get(),
               "XTM instructions accepted by the LPU bridge"),
      ADD_STAT(commitStallAccept, statistics::units::Count::get(),
               "O3 commit stalls while waiting for LPU accept"),
      ADD_STAT(commitStallTwait, statistics::units::Count::get(),
               "O3 commit stalls on twait visibility"),
      ADD_STAT(tqueryBusy, statistics::units::Count::get(),
               "tquery observations of busy tokens"),
      ADD_STAT(tqueryTerminalObserve, statistics::units::Count::get(),
               "tquery observations of terminal tokens"),
      ADD_STAT(squashedPreAcceptXtm, statistics::units::Count::get(),
               "Pre-accept XTM squashes with no token side effect"),
      ADD_STAT(rejectedWrongPathSideEffects, statistics::units::Count::get(),
               "Rejected wrong-path side effect assertions"),
      ADD_STAT(tokenAllocAtAccept, statistics::units::Count::get(),
               "Tokens allocated at an accepted XTM boundary"),
      ADD_STAT(tokenStaleEpochReject, statistics::units::Count::get(),
               "Stale token epoch rejects observed by O3"),
      ADD_STAT(regGroupScoreboardStalls, statistics::units::Count::get(),
               "O3-facing stalls attributed to RegGroupScoreboard"),
      ADD_STAT(asyncFaultsNoSquash, statistics::units::Count::get(),
               "Accepted async faults that do not redirect O3")
{
    syncRejectByOpcode.init(numXtmOpcodes);
}

LpuTokenStats::LpuTokenStats(statistics::Group *parent)
    : statistics::Group(parent, "token"),
      ADD_STAT(allocated, statistics::units::Count::get(),
               "Completion tokens allocated at accept"),
      ADD_STAT(execDone, statistics::units::Count::get(),
               "Completion tokens reaching exec_done"),
      ADD_STAT(visDone, statistics::units::Count::get(),
               "Completion tokens reaching vis_done"),
      ADD_STAT(doneErr, statistics::units::Count::get(),
               "Completion tokens reaching DoneErr"),
      ADD_STAT(observed, statistics::units::Count::get(),
               "Terminal tokens observed by tquery/twait"),
      ADD_STAT(reusable, statistics::units::Count::get(),
               "Completion slots returned to reusable/free state"),
      ADD_STAT(execToVisLatency, statistics::units::Cycle::get(),
               "Cycles between exec_done and vis_done")
{
}

LpuSramStats::LpuSramStats(statistics::Group *parent, const char *name)
    : statistics::Group(parent, name),
      bytesByClient(this, "bytesByClient", statistics::units::Byte::get(),
                    "SRAM payload bytes by client"),
      replayByReason(this, "replayByReason", statistics::units::Count::get(),
                     "SRAM replay events by reason"),
      stallByReason(this, "stallByReason", statistics::units::Count::get(),
                    "SRAM stall events by reason"),
      rejectByReason(this, "rejectByReason", statistics::units::Count::get(),
                     "SRAM reject events by reason"),
      ADD_STAT(dualLaneGrants, statistics::units::Count::get(),
               "Cycles with dual-lane SRAM service grants")
{
    bytesByClient.init(sramClientBins);
    replayByReason.init(defaultReasonBins);
    stallByReason.init(defaultReasonBins);
    rejectByReason.init(defaultReasonBins);
}

LpuTmemStats::LpuTmemStats(statistics::Group *parent)
    : LpuSramStats(parent, "tmem"),
      bytesByGroupDirection(this, "bytesByGroupDirection",
                            statistics::units::Byte::get(),
                            "TMEM bytes by decoded group and direction")
{
    bytesByGroupDirection.init(tmemDecodedGroups *
                               static_cast<unsigned>(
                                   LpuEngineDirection::NumDirections));
    for (unsigned group = 0; group < tmemDecodedGroups; ++group) {
        bytesByGroupDirection.subname(
            group * 2, "BG" + std::to_string(group) + "Read");
        bytesByGroupDirection.subname(
            group * 2 + 1, "BG" + std::to_string(group) + "Write");
    }
}

LpuRegGroupStats::LpuRegGroupStats(statistics::Group *parent)
    : statistics::Group(parent, "reggroup"),
      stallByReason(this, "stallByReason", statistics::units::Count::get(),
                    "RegGroup stalls by reason")
{
    stallByReason.init(defaultReasonBins);
    stallByReason.subname(
        static_cast<unsigned>(LpuRegGroupStallReason::PendingTensorDst),
        "pendingTensorDst");
    stallByReason.subname(
        static_cast<unsigned>(LpuRegGroupStallReason::PendingTensorSrc),
        "pendingTensorSrc");
    stallByReason.subname(
        static_cast<unsigned>(LpuRegGroupStallReason::MaskOverlap),
        "maskOverlap");
    stallByReason.subname(
        static_cast<unsigned>(LpuRegGroupStallReason::LmulOverlap),
        "lmulOverlap");
}

LpuEngineStats::LpuEngineStats(statistics::Group *parent, const char *name)
    : statistics::Group(parent, name),
      bytesByDirection(this, "bytesByDirection",
                       statistics::units::Byte::get(),
                       "Engine payload bytes by direction"),
      ADD_STAT(gmemRetries, statistics::units::Count::get(),
               "GMEM timing retry callbacks or send blockage")
{
    initDirectionVector(bytesByDirection);
}

LpuMmaStats::LpuMmaStats(statistics::Group *parent)
    : statistics::Group(parent, "mma"),
      ADD_STAT(microtilesIssued, statistics::units::Count::get(),
               "MMA microtiles issued"),
      ADD_STAT(m64ActiveStartIntervalHist, statistics::units::Cycle::get(),
               "M64 active-start interval histogram"),
      m64WindowSlipByReason(this, "m64WindowSlipByReason",
                            statistics::units::Count::get(),
                            "M64 active-start slip attribution")
{
    m64WindowSlipByReason.init(
        static_cast<unsigned>(LpuM64SlipReason::NumReasons));
}

LpuDrainStats::LpuDrainStats(statistics::Group *parent)
    : statistics::Group(parent, "drain"),
      ADD_STAT(requests, statistics::units::Count::get(),
               "Drain requests received by the LPU tile")
{
}

LpuCheckpointStats::LpuCheckpointStats(statistics::Group *parent)
    : statistics::Group(parent, "checkpoint"),
      ADD_STAT(serializeCount, statistics::units::Count::get(),
               "LPU tile checkpoint serializations"),
      ADD_STAT(unserializeCount, statistics::units::Count::get(),
               "LPU tile checkpoint restores"),
      ADD_STAT(restoreValidationFailures, statistics::units::Count::get(),
               "LPU tile restore validation failures")
{
}

LpuTraceStats::LpuTraceStats(statistics::Group *parent)
    : statistics::Group(parent, "trace"),
      ADD_STAT(recordsEmitted, statistics::units::Count::get(),
               "Trace records emitted"),
      ADD_STAT(recordsDropped, statistics::units::Count::get(),
               "Trace records dropped")
{
}

LpuStatsRoot::LpuStatsRoot(statistics::Group *parent)
    : o3(parent),
      token(parent),
      smem(parent, "smem"),
      tmem(parent),
      reggroup(parent),
      dma(parent, "dma"),
      tcp(parent, "tcp"),
      ldst(parent, "ldst"),
      mma(parent),
      drain(parent),
      checkpoint(parent),
      trace(parent),
      asyncFaultsByModule(parent, "asyncFaultsByModule",
                          statistics::units::Count::get(),
                          "Accepted async runtime faults by module")
{
    asyncFaultsByModule.init(
        static_cast<unsigned>(LpuAsyncFaultModule::NumModules));
    regStats();
}

void
LpuStatsRoot::regStats()
{
    token.execToVisLatency.init(16);
    mma.m64ActiveStartIntervalHist.init(5);
}

void
LpuStatsRoot::setTraceSink(LpuTraceSink *sink)
{
    traceSink = sink;
}

void
LpuStatsRoot::recordO3CommitAttempt(const XtmO3Command &cmd)
{
    ++o3.xtmIssued;
    emitO3Trace(
        cmd, "o3_commit_attempt", LpuStatus::Accept, LpuErrorCode::None,
        Token{}, 0, 0);
}

void
LpuStatsRoot::recordRobHeadRetry(
    const XtmO3Command &cmd, XtmCommitStallReason reason)
{
    ++o3.xtmRobHeadRetries;
    const auto mapped = mapXtmStallReason(reason);
    if (mapped == LpuO3CommitStallReason::TwaitNotVisible) {
        ++o3.commitStallTwait;
    } else if (mapped == LpuO3CommitStallReason::RegGroupHazard) {
        ++o3.regGroupScoreboardStalls;
    } else {
        ++o3.commitStallAccept;
    }
    emitO3Trace(
        cmd, "o3_retry", LpuStatus::Stall, LpuErrorCode::None, Token{},
        static_cast<uint16_t>(reason), static_cast<uint16_t>(mapped));
}

void
LpuStatsRoot::recordO3Accept(const XtmO3Command &cmd, Token token_bits)
{
    ++o3.xtmAccepted;
    if (token_bits.validBits()) {
        ++o3.tokenAllocAtAccept;
    }
    emitO3Trace(
        cmd, "o3_accept", LpuStatus::Accept, LpuErrorCode::None,
        token_bits, 0, 0);
}

void
LpuStatsRoot::recordSyncReject(const XtmO3Command &cmd)
{
    const unsigned index = xtmOpcodeIndex(cmd.opcode);
    if (index < numXtmOpcodes) {
        ++o3.syncRejectByOpcode[index];
    }
    emitO3Trace(
        cmd, "o3_sync_fault", LpuStatus::Reject,
        LpuErrorCode::InvalidDescriptor, Token{}, 0, 0);
}

void
LpuStatsRoot::recordPreAcceptSquash(uint64_t count)
{
    o3.xtmSquashedBeforeAccept += count;
    o3.squashedPreAcceptXtm += count;
}

void
LpuStatsRoot::recordPreAcceptSquash(const XtmO3Command &cmd)
{
    recordPreAcceptSquash();
    emitO3Trace(
        cmd, "o3_pre_accept_squash", LpuStatus::Reject,
        LpuErrorCode::None, Token{}, 0, 0);
}

void
LpuStatsRoot::recordTokenLifecycle(
    Token token_bits, LpuTokenTransition transition, Tick latency,
    DebugId debug_id, Tick cycle, LpuErrorCode error)
{
    (void)token_bits;
    switch (transition) {
      case LpuTokenTransition::Allocated:
        ++token.allocated;
        break;
      case LpuTokenTransition::ExecDone:
        ++token.execDone;
        break;
      case LpuTokenTransition::VisDone:
        ++token.visDone;
        token.execToVisLatency.sample(latency);
        break;
      case LpuTokenTransition::DoneErr:
        ++token.doneErr;
        break;
      case LpuTokenTransition::Observed:
        ++token.observed;
        break;
      case LpuTokenTransition::Reusable:
        ++token.reusable;
        break;
    }
    if (traceSink != nullptr) {
        debug_id.tokenBits = token_bits.bits;
        LpuTraceRecord record;
        record.event.header.sourceModule = "CompletionTable";
        record.event.header.destModule = "LpuTraceSink";
        record.event.header.lifetime = PayloadLifetime::EvaluateOnly;
        record.event.header.ownership = PayloadOwnership::CopiedBytes;
        record.event.header.copyMovePolicy = "token-lifecycle-trace";
        record.event.header.tid = debug_id.tid;
        record.event.header.seqNum = debug_id.seqNum;
        record.event.header.debugId = debug_id;
        record.event.cycle = cycle;
        record.event.module = "CompletionTable";
        record.event.event = tokenTraceEventName(transition);
        record.event.tid = debug_id.tid;
        record.event.seqNum = debug_id.seqNum;
        record.event.debugId = debug_id;
        record.event.token = token_bits;
        record.event.epoch = decodeToken(token_bits).epoch;
        record.event.status = tokenTraceStatus(transition, error);
        record.event.error = error;
        record.event.payloadBytes = 0;
        const auto resp = traceSink->emitTrace(record);
        recordTraceResult(resp);
    }
}

void
LpuStatsRoot::recordSramAdmission(
    LpuSramSpace space, uint16_t client, LpuStatus status,
    uint16_t reason, uint64_t bytes)
{
    auto &target = space == LpuSramSpace::Smem ? smem : tmem;
    if (client < sramClientBins) {
        target.bytesByClient[client] += bytes;
    }
    switch (status) {
      case LpuStatus::Replay:
        if (reason < defaultReasonBins) {
            ++target.replayByReason[reason];
        }
        break;
      case LpuStatus::Stall:
        if (reason < defaultReasonBins) {
            ++target.stallByReason[reason];
        }
        break;
      case LpuStatus::Reject:
        if (reason < defaultReasonBins) {
            ++target.rejectByReason[reason];
        }
        break;
      default:
        break;
    }
}

void
LpuStatsRoot::recordSramAdmission(
    LpuSramSpace space, uint16_t client, LpuStatus status,
    uint16_t reason, uint64_t bytes, DebugId debug_id, Tick cycle)
{
    recordSramAdmission(space, client, status, reason, bytes);
    const uint16_t retry_reason =
        status == LpuStatus::Replay ? reason : 0;
    const uint16_t stall_reason =
        status == LpuStatus::Stall || status == LpuStatus::Reject ?
        reason : 0;
    emitModuleTrace(
        sramModuleName(space), sramTraceEventName(status),
        "sram-admission-trace", debug_id, cycle, status,
        traceErrorForStatus(status), bytes, retry_reason, stall_reason);
}

void
LpuStatsRoot::recordTmemGroupDirectionBytes(
    uint8_t decoded_group, LpuEngineDirection direction, uint64_t bytes)
{
    if (decoded_group >= tmemDecodedGroups ||
        direction >= LpuEngineDirection::NumDirections) {
        return;
    }
    const auto index = decoded_group *
        static_cast<unsigned>(LpuEngineDirection::NumDirections) +
        static_cast<unsigned>(direction);
    tmem.bytesByGroupDirection[index] += bytes;
}

void
LpuStatsRoot::recordDescriptorSnapshot(
    const DescriptorSnapshot &snapshot, Tick cycle, bool cache_hit)
{
    if (!snapshot.valid) {
        return;
    }

    DebugId debug_id = snapshot.debugId;
    debug_id.descriptorId = snapshot.descPtr;
    emitModuleTrace(
        "TensorFrontEnd", "descriptor_snapshot",
        cache_hit ? "descriptor-buffer-hit-trace" :
        "descriptor-buffer-fill-trace",
        debug_id, cycle, LpuStatus::Accept, LpuErrorCode::None,
        snapshot.bytes.size(), 0, 0, snapshot.digest);
}

void
LpuStatsRoot::recordUopAccept(
    const NormalizedTensorUop &uop, uint32_t queue_depth, Tick cycle)
{
    emitModuleTrace(
        "TensorFrontEnd", "uop_accept", "tensor-uop-accept-trace",
        uop.debugId, cycle, LpuStatus::Accept, LpuErrorCode::None, 0, 0,
        static_cast<uint16_t>(uop.uopClass), uopPayloadDigest(uop),
        queue_depth);
}

void
LpuStatsRoot::recordRegGroupStall(uint16_t reason, bool count_o3)
{
    if (reason < defaultReasonBins) {
        ++reggroup.stallByReason[reason];
    }
    if (count_o3) {
        ++o3.regGroupScoreboardStalls;
    }
}

void
LpuStatsRoot::recordRegGroupStall(
    uint16_t reason, DebugId debug_id, bool count_o3, Tick cycle)
{
    recordRegGroupStall(reason, count_o3);
    emitModuleTrace(
        "RegGroupScoreboard", "reggroup_stall", "reggroup-stall-trace",
        debug_id, cycle, LpuStatus::Stall, LpuErrorCode::None, 0, 0,
        reason);
}

void
LpuStatsRoot::recordEngineBytes(
    LpuEngineKind engine, LpuEngineDirection direction, uint64_t bytes)
{
    LpuEngineStats *target = nullptr;
    switch (engine) {
      case LpuEngineKind::Dma:
        target = &dma;
        break;
      case LpuEngineKind::Tcp:
        target = &tcp;
        break;
      case LpuEngineKind::Ldst:
        target = &ldst;
        break;
      case LpuEngineKind::NumEngines:
        return;
    }
    const unsigned dir = static_cast<unsigned>(direction);
    if (dir < static_cast<unsigned>(LpuEngineDirection::NumDirections)) {
        target->bytesByDirection[dir] += bytes;
    }
}

void
LpuStatsRoot::recordEngineBytes(
    LpuEngineKind engine, LpuEngineDirection direction, uint64_t bytes,
    DebugId debug_id, Tick cycle)
{
    recordEngineBytes(engine, direction, bytes);
    emitModuleTrace(
        engineModuleName(engine), engineTraceEventName(engine),
        "engine-beat-trace", debug_id, cycle, LpuStatus::DoneOk,
        LpuErrorCode::None, bytes, static_cast<uint16_t>(direction), 0);
}

void
LpuStatsRoot::recordGmemRetry()
{
    ++dma.gmemRetries;
}

void
LpuStatsRoot::recordMmaMicrotileIssue()
{
    ++mma.microtilesIssued;
}

void
LpuStatsRoot::recordMmaMicrotileIssue(
    DebugId debug_id, Tick cycle, uint64_t payload_bytes)
{
    recordMmaMicrotileIssue();
    emitModuleTrace(
        "MmaEngine", "mma_microtile_issue", "mma-microtile-trace",
        debug_id, cycle, LpuStatus::DoneOk, LpuErrorCode::None,
        payload_bytes);
}

bool
LpuStatsRoot::recordM64ActiveStartSample(
    Tick cycle, LpuM64SlipReason slip, Tick &interval)
{
    const bool has_interval = hasLastM64Start;
    if (has_interval) {
        interval = cycle - lastM64Start;
        mma.m64ActiveStartIntervalHist.sample(interval);
    }
    lastM64Start = cycle;
    hasLastM64Start = true;

    const unsigned index = static_cast<unsigned>(slip);
    if (index < static_cast<unsigned>(LpuM64SlipReason::NumReasons)) {
        ++mma.m64WindowSlipByReason[index];
    }
    return has_interval;
}

void
LpuStatsRoot::recordM64ActiveStart(Tick cycle, LpuM64SlipReason slip)
{
    Tick interval = 0;
    recordM64ActiveStartSample(cycle, slip, interval);
}

void
LpuStatsRoot::recordM64ActiveStart(
    Tick cycle, DebugId debug_id, LpuM64SlipReason slip)
{
    Tick interval = 0;
    if (recordM64ActiveStartSample(cycle, slip, interval)) {
        emitModuleTrace(
            "MmaEngine", "m64_active_start_interval",
            "mma-m64-interval-trace", debug_id, cycle, LpuStatus::DoneOk,
            LpuErrorCode::None, interval, 0, static_cast<uint16_t>(slip));
    }
}

void
LpuStatsRoot::recordAsyncFault(
    LpuAsyncFaultModule module, Token token_bits, DebugId debug_id,
    Tick cycle, LpuErrorCode error)
{
    const unsigned index = static_cast<unsigned>(module);
    if (index < static_cast<unsigned>(LpuAsyncFaultModule::NumModules)) {
        ++asyncFaultsByModule[index];
    }
    ++o3.asyncFaultsNoSquash;
    if (traceSink != nullptr) {
        debug_id.tokenBits = token_bits.bits;
        LpuTraceRecord record;
        record.event.header.sourceModule = "CompletionTable";
        record.event.header.destModule = "LpuTraceSink";
        record.event.header.lifetime = PayloadLifetime::EvaluateOnly;
        record.event.header.ownership = PayloadOwnership::CopiedBytes;
        record.event.header.copyMovePolicy = "async-fault-trace";
        record.event.header.tid = debug_id.tid;
        record.event.header.seqNum = debug_id.seqNum;
        record.event.header.debugId = debug_id;
        record.event.cycle = cycle;
        record.event.module = asyncFaultModuleName(module);
        record.event.event = "async_fault";
        record.event.tid = debug_id.tid;
        record.event.seqNum = debug_id.seqNum;
        record.event.debugId = debug_id;
        record.event.token = token_bits;
        record.event.epoch = decodeToken(token_bits).epoch;
        record.event.status = LpuStatus::DoneErr;
        record.event.error = error == LpuErrorCode::None ?
            LpuErrorCode::AsyncRuntimeFault : error;
        const auto resp = traceSink->emitTrace(record);
        recordTraceResult(resp);
    }
}

void
LpuStatsRoot::recordCheckpointSerialize()
{
    ++checkpoint.serializeCount;
}

void
LpuStatsRoot::recordCheckpointUnserialize()
{
    ++checkpoint.unserializeCount;
}

void
LpuStatsRoot::recordCheckpointRestoreValidationFailure()
{
    ++checkpoint.restoreValidationFailures;
}

void
LpuStatsRoot::emitO3Trace(
    const XtmO3Command &cmd, const char *event, LpuStatus status,
    LpuErrorCode error, Token token_bits, uint16_t retry_reason,
    uint16_t stall_reason)
{
    if (traceSink == nullptr) {
        return;
    }

    const auto debug_id = debugIdForXtm(cmd, token_bits);
    LpuTraceRecord record;
    record.event.header.sourceModule = "LpuO3Bridge";
    record.event.header.destModule = "LpuTraceSink";
    record.event.header.lifetime = PayloadLifetime::EvaluateOnly;
    record.event.header.ownership = PayloadOwnership::CopiedBytes;
    record.event.header.copyMovePolicy = "o3-trace";
    record.event.header.tid = cmd.tid;
    record.event.header.contextId = cmd.contextId;
    record.event.header.seqNum = cmd.seqNum;
    record.event.header.debugId = debug_id;
    record.event.module = "LpuO3Bridge";
    record.event.event = event;
    record.event.tid = cmd.tid;
    record.event.seqNum = cmd.seqNum;
    record.event.debugId = debug_id;
    record.event.token = token_bits;
    record.event.epoch = token_bits.validBits() ?
        decodeToken(token_bits).epoch : 0;
    record.event.descriptorId = debug_id.descriptorId;
    record.event.status = status;
    record.event.error = error;
    record.event.retryReason = retry_reason;
    record.event.stallReason = stall_reason;
    const auto resp = traceSink->emitTrace(record);
    recordTraceResult(resp);
}

void
LpuStatsRoot::emitModuleTrace(
    const char *module, const char *event, const char *policy,
    DebugId debug_id, Tick cycle, LpuStatus status, LpuErrorCode error,
    uint64_t payload_bytes, uint16_t retry_reason, uint16_t stall_reason,
    uint64_t payload_digest, uint32_t queue_depth)
{
    if (traceSink == nullptr || debug_id.tid == InvalidThreadID) {
        return;
    }

    const Token token_bits = tokenFromDebugId(debug_id);
    LpuTraceRecord record;
    record.event.header.sourceModule = module;
    record.event.header.destModule = "LpuTraceSink";
    record.event.header.lifetime = PayloadLifetime::EvaluateOnly;
    record.event.header.ownership = PayloadOwnership::CopiedBytes;
    record.event.header.copyMovePolicy = policy;
    record.event.header.tid = debug_id.tid;
    record.event.header.seqNum = debug_id.seqNum;
    record.event.header.debugId = debug_id;
    record.event.cycle = cycle;
    record.event.module = module;
    record.event.event = event;
    record.event.tid = debug_id.tid;
    record.event.seqNum = debug_id.seqNum;
    record.event.debugId = debug_id;
    record.event.token = token_bits;
    record.event.epoch = token_bits.validBits() ?
        decodeToken(token_bits).epoch : 0;
    record.event.descriptorId = debug_id.descriptorId;
    record.event.status = status;
    record.event.error = error;
    record.event.payloadBytes = payload_bytes;
    record.event.payloadDigest = payload_digest;
    record.event.retryReason = retry_reason;
    record.event.stallReason = stall_reason;
    record.event.queueDepth = queue_depth;
    const auto resp = traceSink->emitTrace(record);
    recordTraceResult(resp);
}

void
LpuStatsRoot::recordTraceResult(const LpuTraceSinkResp &resp)
{
    trace.recordsEmitted += resp.acceptedRecords;
    trace.recordsDropped += resp.droppedRecords;
}

} // namespace gem5::lpu
