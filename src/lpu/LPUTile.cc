#include "lpu/LPUTile.hh"

#include <limits>

#include "base/logging.hh"
#include "cpu/o3/dyn_inst.hh"
#include "debug/LpuDrain.hh"
#include "debug/LpuO3.hh"
#include "debug/LpuTrace.hh"
#include "lpu/backend/reference_functional_backend.hh"
#include "lpu/dma/dma_engine.hh"
#include "lpu/frontend/TensorFrontEnd.hh"
#include "lpu/ldst/ldst_engine.hh"
#include "lpu/mem/SmemSubsystem.hh"
#include "lpu/mem/TmemSubsystem.hh"
#include "lpu/mma/mma_engine.hh"
#include "lpu/o3/LpuO3Bridge.hh"
#include "lpu/o3/RvvLpuIssueGuard.hh"
#include "lpu/sched/TensorScheduler.hh"
#include "lpu/state/completion_table.hh"
#include "lpu/state/range_scoreboard.hh"
#include "lpu/state/reg_group_scoreboard.hh"
#include "lpu/state/taddr_table.hh"
#include "lpu/tcp/tcp_engine.hh"
#include "mem/packet.hh"
#include "sim/serialize.hh"
#include "sim/system.hh"

namespace gem5
{
namespace lpu
{

LPUTile::CpuSidePort::CpuSidePort(const std::string &name, LPUTile &tile)
    : SimpleTimingPort(name, &tile), tile(tile)
{
}

Tick
LPUTile::CpuSidePort::recvAtomic(PacketPtr pkt)
{
    return tile.smemSubsystem->accessCpuPacket(pkt);
}

void
LPUTile::CpuSidePort::recvFunctional(PacketPtr pkt)
{
    tile.smemSubsystem->accessFunctional(pkt);
}

AddrRangeList
LPUTile::CpuSidePort::getAddrRanges() const
{
    return tile.getSmemAddrRanges();
}

LPUTile::O3Stats::O3Stats(statistics::Group *parent)
    : statistics::Group(parent, "o3"),
      ADD_STAT(xtmIssued, statistics::units::Count::get(),
               "XTM instructions presented to the LPU bridge"),
      ADD_STAT(xtmAccepted, statistics::units::Count::get(),
               "XTM instructions accepted by the LPU bridge"),
      ADD_STAT(xtmRetries, statistics::units::Count::get(),
               "ROB-head XTM retries requested by the LPU bridge"),
      ADD_STAT(commitStallAccept, statistics::units::Count::get(),
               "O3 commit stalls while waiting for LPU accept"),
      ADD_STAT(xtmSquashed, statistics::units::Count::get(),
               "XTM dyninsts removed by O3 squashes before ROB-head accept"),
      ADD_STAT(preAcceptSquash, statistics::units::Count::get(),
               "XTM instructions squashed before LPU accept")
{
}

LPUTile::MmaStats::MmaStats(statistics::Group *parent)
    : statistics::Group(parent, "mma"),
      ADD_STAT(microtilesIssued, statistics::units::Count::get(),
               "MMA microtiles issued"),
      ADD_STAT(m64ActiveStarts, statistics::units::Count::get(),
               "M64 active-start events")
{
}

LPUTile::DrainStats::DrainStats(statistics::Group *parent)
    : statistics::Group(parent, "drain"),
      ADD_STAT(requests, statistics::units::Count::get(),
               "Drain requests received by the LPU tile")
{
}

LPUTile::CheckpointStats::CheckpointStats(statistics::Group *parent)
    : statistics::Group(parent, "checkpoint"),
      ADD_STAT(serializeCount, statistics::units::Count::get(),
               "LPU tile checkpoint serializations"),
      ADD_STAT(unserializeCount, statistics::units::Count::get(),
               "LPU tile checkpoint restores"),
      ADD_STAT(restoreValidationFailures, statistics::units::Count::get(),
               "LPU tile restore validation failures")
{
}

LPUTile::TraceStats::TraceStats(statistics::Group *parent)
    : statistics::Group(parent, "trace"),
      ADD_STAT(recordsEmitted, statistics::units::Count::get(),
               "Trace records emitted"),
      ADD_STAT(recordsDropped, statistics::units::Count::get(),
               "Trace records dropped")
{
}

LPUTile::LpuStatsRoot::LpuStatsRoot(statistics::Group *parent)
    : o3(parent),
      mma(parent),
      drain(parent),
      checkpoint(parent),
      trace(parent)
{
}

LPUTile::LPUTile(const Params &p)
    : ClockedObject(p),
      system(p.system),
      cpuSidePort(name() + ".cpu_side", *this),
      tickEvent([this]{ processTick(); }, name() + ".tick"),
      completionTable(std::make_unique<CompletionTable>(
          name() + ".completion", p.completion_entries, this)),
      taddrTable(std::make_unique<TAddrTable>(
          name() + ".taddr", p.tmem_size, this)),
      rangeScoreboard(std::make_unique<RangeScoreboard>(
          name() + ".range_scoreboard", this)),
      regGroupScoreboard(std::make_unique<RegGroupScoreboard>(
          name() + ".reg_group_scoreboard", this)),
      tensorScheduler(std::make_unique<TensorScheduler>(
          name() + ".tensor_scheduler", p.dma_queue_entries,
          p.tcp_queue_entries, p.ldst_queue_entries, p.mma_queue_entries,
          this)),
      smemSubsystem(std::make_unique<SmemSubsystem>(
          name() + ".smem_subsystem", p.smem_base, p.smem_size, this)),
      tmemSubsystem(std::make_unique<TmemSubsystem>(
          name() + ".tmem_subsystem", p.tmem_size, taddrTable.get(), this)),
      vrfAccess(std::make_unique<SimpleVrfAccess>(256)),
      dmaEngine(nullptr),
      functionalBackendImpl(std::make_unique<ReferenceFunctionalBackend>()),
      tcpEngine(std::make_unique<TcpEngine>(
          name() + ".tcp", *smemSubsystem, *tmemSubsystem,
          *completionTable, this)),
      ldstEngine(std::make_unique<LdstEngine>(
          name() + ".ldst", *tmemSubsystem, *regGroupScoreboard,
          *completionTable, *vrfAccess, this)),
      mmaEngine(std::make_unique<MmaEngine>(
          name() + ".mma", *smemSubsystem, *tmemSubsystem,
          *functionalBackendImpl, *completionTable, this)),
      tensorFrontEnd(std::make_unique<TensorFrontEnd>(
          name() + ".tfe", *completionTable, *tensorScheduler,
          *smemSubsystem,
          p.tcp_queue_entries)),
      o3Bridge(std::make_unique<LpuO3Bridge>(*this)),
      smemBase(p.smem_base),
      smemSize(p.smem_size),
      tmemSize(p.tmem_size),
      completionEntries(p.completion_entries),
      dmaQueueEntries(p.dma_queue_entries),
      tcpQueueEntries(p.tcp_queue_entries),
      ldstQueueEntries(p.ldst_queue_entries),
      mmaQueueEntries(p.mma_queue_entries),
      maxOutstandingGmemPackets(p.max_outstanding_gmem_packets),
      smemProfile(p.smem_profile),
      tmemProfile(p.tmem_profile),
      functionalBackend(p.functional_backend),
      gmemRequestorName(p.gmem_requestor_name),
      traceFormat(p.trace_format),
      m64FastPath(p.m64_fast_path),
      enableTrace(p.enable_lpu_trace),
      traceIncludePayloadDigest(p.trace_include_payload_digest),
      traceIncludePayloadPreview(p.trace_include_payload_preview),
      traceMaxQueuedRecords(p.trace_max_queued_records),
      gmemRequestorId(Request::invldRequestorId),
      stats(this)
{
    validateParams(p);
    gmemRequestorId = system->getRequestorId(this, gmemRequestorName);
    dmaEngine = std::make_unique<DmaEngine>(
        name() + ".dma", *smemSubsystem, *completionTable, gmemRequestorId,
        static_cast<uint16_t>(maxOutstandingGmemPackets), this);
}

LPUTile::~LPUTile() = default;

void
LPUTile::validateParams(const Params &p) const
{
    fatal_if(system == nullptr, "%s requires a System pointer\n", name());
    fatal_if(smemSize != expectedLocalBytes,
             "%s requires 256KiB SMEM, got %llu bytes\n", name(),
             static_cast<unsigned long long>(smemSize));
    fatal_if(tmemSize != expectedLocalBytes,
             "%s requires 256KiB TMEM, got %llu bytes\n", name(),
             static_cast<unsigned long long>(tmemSize));
    fatal_if(smemBase % smemAccessGranularity != 0,
             "%s requires %llu-byte aligned SMEM base, got %#llx\n", name(),
             static_cast<unsigned long long>(smemAccessGranularity),
             static_cast<unsigned long long>(smemBase));
    for (const auto &range : system->getPhysMem().getConfAddrRanges()) {
        fatal_if(RangeSize(smemBase, smemSize).intersects(range),
                 "%s SMEM range [%#llx:%#llx) overlaps memory range %s\n",
                 name(), static_cast<unsigned long long>(smemBase),
                 static_cast<unsigned long long>(smemBase + smemSize),
                 range.to_string().c_str());
    }
    fatal_if(completionEntries != 64,
             "%s requires exactly %llu completion entries, got %llu\n",
             name(), static_cast<unsigned long long>(expectedCompletionEntries),
             static_cast<unsigned long long>(completionEntries));
    fatal_if(smemProfile != "smem_lpu_256k_2bg",
             "%s requires v1.2 SMEM profile smem_lpu_256k_2bg, got %s\n",
             name(), smemProfile.c_str());
    fatal_if(tmemProfile != "tmem_lpu_256k_4bg_512B",
             "%s requires v1.2 TMEM profile tmem_lpu_256k_4bg_512B, got %s\n",
             name(), tmemProfile.c_str());
    fatal_if(functionalBackend != "internal",
             "%s requires the configured internal functional backend, got %s\n",
             name(), functionalBackend.c_str());
    fatal_if(dmaQueueEntries == 0 || tcpQueueEntries == 0 ||
             ldstQueueEntries == 0 || mmaQueueEntries == 0,
             "%s requires non-zero engine queue entries\n", name());
    fatal_if(p.max_outstanding_gmem_packets == 0 ||
             p.max_outstanding_gmem_packets >
             std::numeric_limits<uint16_t>::max(),
             "%s requires 1..65535 max_outstanding_gmem_packets\n", name());
    fatal_if(p.expose_tmem_as_cpu_memory,
             "%s does not expose TMEM as CPU memory\n", name());
    fatal_if(gmemRequestorName.empty(),
             "%s requires a GMEM requestor name\n", name());
    fatal_if(traceFormat != "jsonl" && traceFormat != "csv",
             "%s supports jsonl or csv trace formats, got %s\n",
             name(), traceFormat.c_str());
    fatal_if(traceMaxQueuedRecords == 0,
             "%s requires a non-zero trace queue limit\n", name());
}

void
LPUTile::init()
{
    ClockedObject::init();

    fatal_if(!cpuSidePort.isConnected(),
             "%s cpu_side port is not connected\n", name());
    fatal_if(!dmaEngine->getGmemPort().isConnected(),
             "%s gmem port is not connected\n", name());

    cpuSidePort.sendRangeChange();
}

void
LPUTile::startup()
{
    DPRINTF(LpuTrace, "LPUTile shell startup: trace=%d format=%s\n",
            enableTrace, traceFormat.c_str());
}

Port &
LPUTile::getPort(const std::string &if_name, PortID idx)
{
    if (if_name == "cpu_side") {
        return cpuSidePort;
    }
    if (if_name == "gmem") {
        return dmaEngine->getGmemPort();
    }
    return ClockedObject::getPort(if_name, idx);
}

AddrRangeList
LPUTile::getSmemAddrRanges() const
{
    return {RangeSize(smemBase, smemSize)};
}

XtmO3Response
LPUTile::tryExecuteAtRobHead(const XtmO3Command &cmd)
{
    return o3Bridge->tryExecuteAtRobHead(cmd);
}

bool
LPUTile::canIssueRvv(
    const o3::DynInstPtr &inst, RvvRegGroupConflictSummary *why) const
{
    RvvLpuIssueGuard guard(*regGroupScoreboard);
    const bool allowed = guard.canIssue(inst, why);
    if (!allowed && why != nullptr) {
        DPRINTF(LpuO3,
                "RVV issue blocked by RegGroupScoreboard "
                "[tid:%u] [sn:%llu] touched=%#x dst=%#x src=%#x "
                "token=%#llx\n",
                inst->threadNumber, inst->seqNum, why->touched.bits,
                why->blockedByTensorDst.bits,
                why->blockedByTensorSrc.bits,
                static_cast<unsigned long long>(
                    why->blockingToken.bits));
    }
    return allowed;
}

void
LPUTile::squashXtmYoungerThan(
    ThreadID tid, InstSeqNum seq_num, uint64_t squashed_xtm)
{
    o3Bridge->squashYoungerThan(tid, seq_num, squashed_xtm);
}

void
LPUTile::notifyXtmDynInstExecuted(ThreadID tid, InstSeqNum seq_num)
{
    o3Bridge->notifyDynInstExecuted(tid, seq_num);
}

DrainState
LPUTile::drain()
{
    ++stats.drain.requests;
    if (smemSubsystem->drain() != DrainState::Drained) {
        DPRINTF(LpuDrain, "LPUTile drain waits on SMEM subsystem\n");
        return DrainState::Draining;
    }
    if (tmemSubsystem->drain() != DrainState::Drained) {
        DPRINTF(LpuDrain, "LPUTile drain waits on TMEM subsystem\n");
        return DrainState::Draining;
    }
    if (completionTable->drain() != DrainState::Drained) {
        DPRINTF(LpuDrain, "LPUTile drain waits on completion reservations\n");
        return DrainState::Draining;
    }
    if (taddrTable->drain() != DrainState::Drained) {
        DPRINTF(LpuDrain, "LPUTile drain waits on TAddrTable\n");
        return DrainState::Draining;
    }
    if (rangeScoreboard->drain() != DrainState::Drained) {
        DPRINTF(LpuDrain, "LPUTile drain waits on RangeScoreboard\n");
        return DrainState::Draining;
    }
    if (regGroupScoreboard->drain() != DrainState::Drained) {
        DPRINTF(LpuDrain, "LPUTile drain waits on RegGroupScoreboard\n");
        return DrainState::Draining;
    }
    if (dmaEngine->drain() != DrainState::Drained) {
        DPRINTF(LpuDrain, "LPUTile drain waits on DMA engine\n");
        return DrainState::Draining;
    }
    if (tcpEngine->drain() != DrainState::Drained) {
        DPRINTF(LpuDrain, "LPUTile drain waits on TCP engine\n");
        return DrainState::Draining;
    }
    if (ldstEngine->drain() != DrainState::Drained) {
        DPRINTF(LpuDrain, "LPUTile drain waits on LDST engine\n");
        return DrainState::Draining;
    }
    if (mmaEngine->drain() != DrainState::Drained) {
        DPRINTF(LpuDrain, "LPUTile drain waits on MMA engine\n");
        return DrainState::Draining;
    }
    if (tensorScheduler->drain() != DrainState::Drained) {
        DPRINTF(LpuDrain, "LPUTile drain waits on TensorScheduler\n");
        return DrainState::Draining;
    }
    DPRINTF(LpuDrain, "LPUTile drained\n");
    return DrainState::Drained;
}

void
LPUTile::drainResume()
{
    if (smemSubsystem->hasPendingCommit() ||
        tmemSubsystem->hasPendingCommit() ||
        completionTable->hasSerializableLiveState() ||
        taddrTable->hasSerializableLiveState() ||
        rangeScoreboard->hasSerializableLiveState() ||
        regGroupScoreboard->hasSerializableLiveState() ||
        dmaEngine->hasSerializableLiveState() ||
        tcpEngine->hasSerializableLiveState() ||
        ldstEngine->hasSerializableLiveState() ||
        mmaEngine->hasSerializableLiveState() ||
        tensorScheduler->hasSerializableLiveState()) {
        DPRINTF(LpuDrain,
                "LPUTile drain resume reschedules restored LPU work\n");
        scheduleTickForRestoredWork();
    } else {
        DPRINTF(LpuDrain, "LPUTile drain resume with no restored work\n");
    }
}

void
LPUTile::serialize(CheckpointOut &cp) const
{
    uint32_t schemaVersion = checkpointSchemaVersion;

    ClockedObject::serialize(cp);
    SERIALIZE_SCALAR(schemaVersion);
    paramOut(cp, "smemBase", smemBase);
    paramOut(cp, "smemSize", smemSize);
    paramOut(cp, "tmemSize", tmemSize);
    paramOut(cp, "completionEntries", completionEntries);
    paramOut(cp, "dmaQueueEntries", dmaQueueEntries);
    paramOut(cp, "tcpQueueEntries", tcpQueueEntries);
    paramOut(cp, "ldstQueueEntries", ldstQueueEntries);
    paramOut(cp, "mmaQueueEntries", mmaQueueEntries);
    paramOut(cp, "maxOutstandingGmemPackets", maxOutstandingGmemPackets);
    paramOut(cp, "smemProfile", smemProfile);
    paramOut(cp, "tmemProfile", tmemProfile);
    paramOut(cp, "functionalBackend", functionalBackend);
    paramOut(cp, "gmemRequestorName", gmemRequestorName);
    paramOut(cp, "traceFormat", traceFormat);
    paramOut(cp, "m64FastPath", m64FastPath);
    paramOut(cp, "enableTrace", enableTrace);
    paramOut(cp, "traceIncludePayloadDigest", traceIncludePayloadDigest);
    paramOut(cp, "traceIncludePayloadPreview", traceIncludePayloadPreview);
    paramOut(cp, "traceMaxQueuedRecords", traceMaxQueuedRecords);
    smemSubsystem->serialize(cp);
    tmemSubsystem->serialize(cp);
    completionTable->serialize(cp);
    taddrTable->serialize(cp);
    rangeScoreboard->serialize(cp);
    regGroupScoreboard->serialize(cp);
    dmaEngine->serialize(cp);
    functionalBackendImpl->serialize(cp);
    tcpEngine->serialize(cp);
    ldstEngine->serialize(cp);
    mmaEngine->serialize(cp);
    tensorScheduler->serialize(cp);
    tensorFrontEnd->serialize(cp);
    o3Bridge->serialize(cp);
}

void
LPUTile::unserialize(CheckpointIn &cp)
{
    uint32_t schemaVersion = 0;
    Addr restoredSmemBase = 0;
    uint64_t restoredSmemSize = 0;
    uint64_t restoredTmemSize = 0;
    uint64_t restoredCompletionEntries = 0;
    uint64_t restoredDmaQueueEntries = 0;
    uint64_t restoredTcpQueueEntries = 0;
    uint64_t restoredLdstQueueEntries = 0;
    uint64_t restoredMmaQueueEntries = 0;
    uint64_t restoredMaxOutstandingGmemPackets = 0;
    std::string restoredSmemProfile;
    std::string restoredTmemProfile;
    std::string restoredFunctionalBackend;
    std::string restoredGmemRequestorName;
    std::string restoredTraceFormat;
    bool restoredM64FastPath = false;
    bool restoredEnableTrace = false;
    bool restoredTraceIncludePayloadDigest = false;
    bool restoredTraceIncludePayloadPreview = false;
    uint64_t restoredTraceMaxQueuedRecords = 0;

    ClockedObject::unserialize(cp);
    UNSERIALIZE_SCALAR(schemaVersion);
    paramIn(cp, "smemBase", restoredSmemBase);
    paramIn(cp, "smemSize", restoredSmemSize);
    paramIn(cp, "tmemSize", restoredTmemSize);
    paramIn(cp, "completionEntries", restoredCompletionEntries);
    paramIn(cp, "dmaQueueEntries", restoredDmaQueueEntries);
    paramIn(cp, "tcpQueueEntries", restoredTcpQueueEntries);
    paramIn(cp, "ldstQueueEntries", restoredLdstQueueEntries);
    paramIn(cp, "mmaQueueEntries", restoredMmaQueueEntries);
    paramIn(cp, "maxOutstandingGmemPackets",
            restoredMaxOutstandingGmemPackets);
    paramIn(cp, "smemProfile", restoredSmemProfile);
    paramIn(cp, "tmemProfile", restoredTmemProfile);
    paramIn(cp, "functionalBackend", restoredFunctionalBackend);
    paramIn(cp, "gmemRequestorName", restoredGmemRequestorName);
    paramIn(cp, "traceFormat", restoredTraceFormat);
    paramIn(cp, "m64FastPath", restoredM64FastPath);
    paramIn(cp, "enableTrace", restoredEnableTrace);
    paramIn(cp, "traceIncludePayloadDigest",
            restoredTraceIncludePayloadDigest);
    paramIn(cp, "traceIncludePayloadPreview",
            restoredTraceIncludePayloadPreview);
    paramIn(cp, "traceMaxQueuedRecords", restoredTraceMaxQueuedRecords);

    fatal_if(schemaVersion != checkpointSchemaVersion,
             "%s checkpoint schema mismatch: got %u expected %u\n",
             name(), schemaVersion, checkpointSchemaVersion);
    fatal_if(restoredSmemBase != smemBase || restoredSmemSize != smemSize ||
             restoredTmemSize != tmemSize ||
             restoredCompletionEntries != completionEntries ||
             restoredDmaQueueEntries != dmaQueueEntries ||
             restoredTcpQueueEntries != tcpQueueEntries ||
             restoredLdstQueueEntries != ldstQueueEntries ||
             restoredMmaQueueEntries != mmaQueueEntries ||
             restoredMaxOutstandingGmemPackets !=
             maxOutstandingGmemPackets ||
             restoredSmemProfile != smemProfile ||
             restoredTmemProfile != tmemProfile ||
             restoredFunctionalBackend != functionalBackend ||
             restoredGmemRequestorName != gmemRequestorName ||
             restoredTraceFormat != traceFormat ||
             restoredM64FastPath != m64FastPath ||
             restoredEnableTrace != enableTrace ||
             restoredTraceIncludePayloadDigest != traceIncludePayloadDigest ||
             restoredTraceIncludePayloadPreview !=
             traceIncludePayloadPreview ||
             restoredTraceMaxQueuedRecords != traceMaxQueuedRecords,
             "%s checkpoint manifest does not match current config\n",
             name());
    smemSubsystem->unserialize(cp);
    tmemSubsystem->unserialize(cp);
    completionTable->unserialize(cp);
    taddrTable->unserialize(cp);
    rangeScoreboard->unserialize(cp);
    regGroupScoreboard->unserialize(cp);
    dmaEngine->unserialize(cp);
    functionalBackendImpl->unserialize(cp);
    tcpEngine->unserialize(cp);
    ldstEngine->unserialize(cp);
    mmaEngine->unserialize(cp);
    tensorScheduler->unserialize(cp);
    tensorFrontEnd->unserialize(cp);
    o3Bridge->unserialize(cp);
}

void
LPUTile::scheduleTickIfNeeded()
{
    if ((smemSubsystem->hasPendingCommit() ||
         tmemSubsystem->hasPendingCommit() ||
         completionTable->hasPendingCommit() ||
         taddrTable->hasPendingCommit() ||
         rangeScoreboard->hasPendingCommit() ||
         regGroupScoreboard->hasPendingCommit() ||
         dmaEngine->hasSerializableLiveState() ||
         tcpEngine->hasSerializableLiveState() ||
         ldstEngine->hasSerializableLiveState() ||
         mmaEngine->hasSerializableLiveState() ||
         tensorScheduler->hasPendingCommit()) && !tickEvent.scheduled()) {
        schedule(tickEvent, clockEdge(Cycles(1)));
    }
}

void
LPUTile::scheduleTickForRestoredWork()
{
    if (!tickEvent.scheduled()) {
        schedule(tickEvent, clockEdge(Cycles(1)));
    }
}

void
LPUTile::processTick()
{
    smemSubsystem->evaluate();
    smemSubsystem->commitTick();
    tmemSubsystem->evaluate();
    tmemSubsystem->commitTick();
    taddrTable->evaluate();
    taddrTable->commitTick();
    completionTable->evaluate();
    completionTable->commitTick();
    rangeScoreboard->evaluate();
    rangeScoreboard->commitTick();
    regGroupScoreboard->evaluate();
    regGroupScoreboard->commitTick();
    auto grant = tensorScheduler->grantsForThisCycle();
    if (grant.valid && (grant.grantClass == GrantClass::DmaIssue ||
                        grant.grantClass == GrantClass::TcpIssue ||
                        grant.grantClass == GrantClass::LdstIssue ||
                        grant.grantClass == GrantClass::MmaArray)) {
        LpuStatus status = LpuStatus::Reject;
        if (grant.grantClass == GrantClass::DmaIssue) {
            status = dmaEngine->tryAcceptGrant(grant);
        } else if (grant.grantClass == GrantClass::TcpIssue) {
            status = tcpEngine->tryAcceptGrant(grant);
        } else if (grant.grantClass == GrantClass::LdstIssue) {
            status = ldstEngine->tryAcceptGrant(grant);
        } else {
            status = mmaEngine->tryAcceptGrant(grant);
        }
        SchedulerGrantResult result;
        result.header.sourceModule = "LPUTile";
        result.header.destModule = "TensorScheduler";
        result.header.readyTick = grant.header.readyTick;
        result.header.tid = grant.header.tid;
        result.header.contextId = grant.header.contextId;
        result.header.seqNum = grant.header.seqNum;
        result.header.debugId = grant.debugId;
        result.attemptId = grant.attemptId;
        result.token = grant.token;
        result.grantClass = grant.grantClass;
        result.status = status;
        result.reason = status == LpuStatus::Stall ?
            SchedulerBlockReason::EngineBusy : SchedulerBlockReason::None;
        result.error = status == LpuStatus::Reject ?
            LpuErrorCode::InvalidDescriptor : LpuErrorCode::None;
        result.debugId = grant.debugId;
        tensorScheduler->reportGrantResult(result);
    }
    dmaEngine->evaluate();
    dmaEngine->commitTick();
    tcpEngine->evaluate();
    tcpEngine->commitTick();
    ldstEngine->evaluate();
    ldstEngine->commitTick();
    mmaEngine->evaluate();
    mmaEngine->commitTick();
    tensorScheduler->evaluate();
    tensorScheduler->commitTick();

    if (smemSubsystem->hasPendingCommit() ||
        tmemSubsystem->hasPendingCommit() ||
        completionTable->hasPendingCommit() ||
        taddrTable->hasPendingCommit() ||
        rangeScoreboard->hasPendingCommit() ||
        regGroupScoreboard->hasPendingCommit() ||
        dmaEngine->hasSerializableLiveState() ||
        tcpEngine->hasSerializableLiveState() ||
        ldstEngine->hasSerializableLiveState() ||
        mmaEngine->hasSerializableLiveState() ||
        tensorScheduler->hasPendingCommit()) {
        schedule(tickEvent, clockEdge(Cycles(1)));
    }
}

} // namespace lpu
} // namespace gem5
