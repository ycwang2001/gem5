#include "lpu/sched/TensorScheduler.hh"

#include <algorithm>
#include <array>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/LpuSched.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

namespace
{

const char *
uopClassName(TensorUopClass queue_class)
{
    switch (queue_class) {
      case TensorUopClass::Dma:
        return "Dma";
      case TensorUopClass::Tcp:
        return "Tcp";
      case TensorUopClass::Ldst:
        return "Ldst";
      case TensorUopClass::Mma:
        return "Mma";
      case TensorUopClass::DescriptorFetch:
        return "DescriptorFetch";
      case TensorUopClass::VisibilityDrain:
        return "VisibilityDrain";
      case TensorUopClass::ScalarLocal:
        return "ScalarLocal";
      case TensorUopClass::NumClasses:
        break;
    }
    return "Invalid";
}

const char *
grantClassName(GrantClass grant_class)
{
    switch (grant_class) {
      case GrantClass::MmaArray:
        return "MmaArray";
      case GrantClass::ResultSubphase:
        return "ResultSubphase";
      case GrantClass::OperandRefill:
        return "OperandRefill";
      case GrantClass::DmaIssue:
        return "DmaIssue";
      case GrantClass::TcpIssue:
        return "TcpIssue";
      case GrantClass::LdstIssue:
        return "LdstIssue";
      case GrantClass::DescriptorFetch:
        return "DescriptorFetch";
      case GrantClass::VisibilityDrain:
        return "VisibilityDrain";
      case GrantClass::NumGrantClasses:
        break;
    }
    return "Invalid";
}

constexpr std::array<GrantClass, 8> priorityOrder = {
    GrantClass::VisibilityDrain,
    GrantClass::MmaArray,
    GrantClass::ResultSubphase,
    GrantClass::OperandRefill,
    GrantClass::DmaIssue,
    GrantClass::TcpIssue,
    GrantClass::LdstIssue,
    GrantClass::DescriptorFetch,
};

constexpr std::size_t tcpRawDescBytes = 32;
constexpr std::size_t mmaRawDescBytes = 96;

struct LayoutRowCheckpointVectors
{
    std::vector<uint64_t> layoutRowId;
    std::vector<uint64_t> layoutKind;
    std::vector<uint64_t> swizzleMode;
    std::vector<uint64_t> packetMode;
    std::vector<uint64_t> packetPhaseMode;
    std::vector<uint64_t> schedulePhase;
    std::vector<uint64_t> atomSizeBytes;
    std::vector<uint64_t> rowBytes;
    std::vector<uint64_t> rowStride;
    std::vector<uint64_t> panelStride;
    std::vector<uint64_t> affectsSourceContract;
    std::vector<uint64_t> affectsBeatization;
    std::vector<uint64_t> affectsSinkLayout;

    void push(const LayoutRow &row)
    {
        layoutRowId.push_back(static_cast<uint64_t>(row.layoutRowId));
        layoutKind.push_back(static_cast<uint64_t>(row.layoutKind));
        swizzleMode.push_back(static_cast<uint64_t>(row.swizzleMode));
        packetMode.push_back(static_cast<uint64_t>(row.packetMode));
        packetPhaseMode.push_back(
            static_cast<uint64_t>(row.packetPhaseMode));
        schedulePhase.push_back(row.schedulePhase);
        atomSizeBytes.push_back(row.atomSizeBytes);
        rowBytes.push_back(row.rowBytes);
        rowStride.push_back(row.rowStride);
        panelStride.push_back(row.panelStride);
        affectsSourceContract.push_back(row.affectsSourceContract);
        affectsBeatization.push_back(row.affectsBeatization);
        affectsSinkLayout.push_back(row.affectsSinkLayout);
    }

    void serialize(CheckpointOut &cp, const std::string &prefix) const
    {
        arrayParamOut(cp, prefix + "LayoutRowId", layoutRowId);
        arrayParamOut(cp, prefix + "LayoutKind", layoutKind);
        arrayParamOut(cp, prefix + "SwizzleMode", swizzleMode);
        arrayParamOut(cp, prefix + "PacketMode", packetMode);
        arrayParamOut(cp, prefix + "PacketPhaseMode", packetPhaseMode);
        arrayParamOut(cp, prefix + "SchedulePhase", schedulePhase);
        arrayParamOut(cp, prefix + "AtomSizeBytes", atomSizeBytes);
        arrayParamOut(cp, prefix + "RowBytes", rowBytes);
        arrayParamOut(cp, prefix + "RowStride", rowStride);
        arrayParamOut(cp, prefix + "PanelStride", panelStride);
        arrayParamOut(cp, prefix + "AffectsSourceContract",
                      affectsSourceContract);
        arrayParamOut(cp, prefix + "AffectsBeatization",
                      affectsBeatization);
        arrayParamOut(cp, prefix + "AffectsSinkLayout", affectsSinkLayout);
    }

    void unserialize(CheckpointIn &cp, const std::string &prefix)
    {
        arrayParamIn(cp, prefix + "LayoutRowId", layoutRowId);
        arrayParamIn(cp, prefix + "LayoutKind", layoutKind);
        arrayParamIn(cp, prefix + "SwizzleMode", swizzleMode);
        arrayParamIn(cp, prefix + "PacketMode", packetMode);
        arrayParamIn(cp, prefix + "PacketPhaseMode", packetPhaseMode);
        arrayParamIn(cp, prefix + "SchedulePhase", schedulePhase);
        arrayParamIn(cp, prefix + "AtomSizeBytes", atomSizeBytes);
        arrayParamIn(cp, prefix + "RowBytes", rowBytes);
        arrayParamIn(cp, prefix + "RowStride", rowStride);
        arrayParamIn(cp, prefix + "PanelStride", panelStride);
        arrayParamIn(cp, prefix + "AffectsSourceContract",
                     affectsSourceContract);
        arrayParamIn(cp, prefix + "AffectsBeatization",
                     affectsBeatization);
        arrayParamIn(cp, prefix + "AffectsSinkLayout", affectsSinkLayout);
    }

    bool sizeIs(std::size_t count) const
    {
        return layoutRowId.size() == count &&
            layoutKind.size() == count &&
            swizzleMode.size() == count &&
            packetMode.size() == count &&
            packetPhaseMode.size() == count &&
            schedulePhase.size() == count &&
            atomSizeBytes.size() == count &&
            rowBytes.size() == count &&
            rowStride.size() == count &&
            panelStride.size() == count &&
            affectsSourceContract.size() == count &&
            affectsBeatization.size() == count &&
            affectsSinkLayout.size() == count;
    }

    LayoutRow at(std::size_t index) const
    {
        LayoutRow row;
        row.layoutRowId = static_cast<LayoutRowId>(layoutRowId[index]);
        row.layoutKind = static_cast<LayoutKind>(layoutKind[index]);
        row.swizzleMode = static_cast<SwizzleMode>(swizzleMode[index]);
        row.packetMode = static_cast<PacketMode>(packetMode[index]);
        row.packetPhaseMode =
            static_cast<PacketPhaseMode>(packetPhaseMode[index]);
        row.schedulePhase = static_cast<uint8_t>(schedulePhase[index]);
        row.atomSizeBytes = static_cast<uint16_t>(atomSizeBytes[index]);
        row.rowBytes = static_cast<uint16_t>(rowBytes[index]);
        row.rowStride = static_cast<uint32_t>(rowStride[index]);
        row.panelStride = static_cast<uint32_t>(panelStride[index]);
        row.affectsSourceContract = affectsSourceContract[index] != 0;
        row.affectsBeatization = affectsBeatization[index] != 0;
        row.affectsSinkLayout = affectsSinkLayout[index] != 0;
        return row;
    }
};

} // namespace

TensorScheduler::SchedulerStats::SchedulerStats(statistics::Group *parent)
    : statistics::Group(parent, "sched"),
      queueDepthByClass(this, "queueDepthByClass",
                        statistics::units::Count::get(),
                        "Tensor scheduler queue depth by uop class"),
      grantsByClass(this, "grantsByClass",
                    statistics::units::Count::get(),
                    "Tensor scheduler grants by grant class"),
      firstCycleStallByReason(this, "firstCycleStallByReason",
                              statistics::units::Count::get(),
                              "First scheduler stall by block reason"),
      blockedCyclesByReason(this, "blockedCyclesByReason",
                            statistics::units::Count::get(),
                            "Scheduler blocked cycles by block reason"),
      replayByReason(this, "replayByReason", statistics::units::Count::get(),
                     "Scheduler replay records by reason"),
      ADD_STAT(visibilityDrainGrants, statistics::units::Count::get(),
               "Visibility drain grants issued by the scheduler"),
      ADD_STAT(mmaArrayGrants, statistics::units::Count::get(),
               "MMA array grants issued by the scheduler"),
      ADD_STAT(resultSubphaseGrants, statistics::units::Count::get(),
               "Result subphase grants issued by the scheduler"),
      ADD_STAT(abRefillGrants, statistics::units::Count::get(),
               "A/B operand refill grants issued by the scheduler"),
      ADD_STAT(dmaTcpLdstGrants, statistics::units::Count::get(),
               "DMA/TCP/LDST grants issued by the scheduler"),
      ADD_STAT(descriptorFetchGrants, statistics::units::Count::get(),
               "Descriptor fetch grants issued by the scheduler"),
      ADD_STAT(fairnessAgeMax, statistics::units::Count::get(),
               "Maximum scheduler fairness age observed"),
      ADD_STAT(deadlockWatchdogResets, statistics::units::Count::get(),
               "Scheduler deadlock watchdog progress resets")
{
    queueDepthByClass.init(numClasses);
    for (unsigned i = 0; i < numClasses; ++i) {
        queueDepthByClass.subname(i, uopClassName(static_cast<TensorUopClass>(i)));
    }

    grantsByClass.init(numGrantClasses);
    for (unsigned i = 0; i < numGrantClasses; ++i) {
        grantsByClass.subname(i, grantClassName(static_cast<GrantClass>(i)));
    }

    firstCycleStallByReason.init(numBlockReasons);
    blockedCyclesByReason.init(numBlockReasons);
    replayByReason.init(numBlockReasons);
    for (unsigned i = 0; i < numBlockReasons; ++i) {
        const std::string name = std::to_string(i);
        firstCycleStallByReason.subname(i, name);
        blockedCyclesByReason.subname(i, name);
        replayByReason.subname(i, name);
    }
}

TensorScheduler::TensorScheduler(
    const std::string &name, uint64_t dma_queue_entries,
    uint64_t tcp_queue_entries, uint64_t ldst_queue_entries,
    uint64_t mma_queue_entries, statistics::Group *stats_parent)
    : schedulerName(name),
      stats(stats_parent)
{
    queueCapacity[queueIndex(TensorUopClass::Dma)] = dma_queue_entries;
    queueCapacity[queueIndex(TensorUopClass::Tcp)] = tcp_queue_entries;
    queueCapacity[queueIndex(TensorUopClass::Ldst)] = ldst_queue_entries;
    queueCapacity[queueIndex(TensorUopClass::Mma)] = mma_queue_entries;
    queueCapacity[queueIndex(TensorUopClass::DescriptorFetch)] = 4;
    queueCapacity[queueIndex(TensorUopClass::VisibilityDrain)] = 16;
    queueCapacity[queueIndex(TensorUopClass::ScalarLocal)] = 4;
    refreshQueueDepthStats();
}

bool
TensorScheduler::validQueueClass(TensorUopClass queue_class) const
{
    return queue_class < TensorUopClass::NumClasses;
}

bool
TensorScheduler::validGrantClass(GrantClass grant_class) const
{
    return grant_class < GrantClass::NumGrantClasses;
}

unsigned
TensorScheduler::queueIndex(TensorUopClass queue_class) const
{
    return static_cast<unsigned>(queue_class);
}

unsigned
TensorScheduler::grantIndex(GrantClass grant_class) const
{
    return static_cast<unsigned>(grant_class);
}

void
TensorScheduler::ensureCommitBundle()
{
    if (!pendingCommit.active) {
        pendingCommit = CommitBundle{};
        pendingCommit.active = true;
    }
}

SchedulerQueueReserveResp
TensorScheduler::makeReserveResp(
    const SchedulerQueueReserveReq &req, LpuStatus status,
    LpuErrorCode error) const
{
    SchedulerQueueReserveResp resp;
    resp.header.sourceModule = "TensorScheduler";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = status;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.debugId;
    resp.status = status;
    resp.error = error;
    resp.debugId = req.debugId;
    return resp;
}

SchedulerCommitAcceptResp
TensorScheduler::makeCommitResp(
    const SchedulerCommitAcceptReq &req, LpuStatus status,
    LpuErrorCode error) const
{
    SchedulerCommitAcceptResp resp;
    resp.header.sourceModule = "TensorScheduler";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = status;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.debugId;
    resp.status = status;
    resp.error = error;
    resp.debugId = req.debugId;
    return resp;
}

SchedulerReleaseAfterPublishResp
TensorScheduler::makePublishResp(
    const SchedulerReleaseAfterPublishReq &req, LpuStatus status,
    LpuErrorCode error) const
{
    SchedulerReleaseAfterPublishResp resp;
    resp.header.sourceModule = "TensorScheduler";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = status;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.debugId;
    resp.status = status;
    resp.error = error;
    resp.debugId = req.debugId;
    return resp;
}

SchedulerAbortAcceptResp
TensorScheduler::makeAbortResp(
    const SchedulerAbortAcceptReq &req, LpuStatus status,
    LpuErrorCode error) const
{
    SchedulerAbortAcceptResp resp;
    resp.header.sourceModule = "TensorScheduler";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = status;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.debugId;
    resp.status = status;
    resp.error = error;
    resp.debugId = req.debugId;
    return resp;
}

std::size_t
TensorScheduler::reservedCredits(TensorUopClass queue_class) const
{
    return std::count_if(
        pendingReservations.begin(), pendingReservations.end(),
        [queue_class](const QueueReservation &reservation) {
            return reservation.creditHeld &&
                reservation.queueClass == queue_class;
        });
}

std::size_t
TensorScheduler::committedCredits(TensorUopClass queue_class) const
{
    return queues[queueIndex(queue_class)].size();
}

bool
TensorScheduler::hasQueueCredit(TensorUopClass queue_class) const
{
    if (!validQueueClass(queue_class)) {
        return false;
    }
    const auto used = reservedCredits(queue_class) +
        committedCredits(queue_class);
    return used < queueCapacity[queueIndex(queue_class)];
}

SchedulerQueueReserveResp
TensorScheduler::reserveQueue(const SchedulerQueueReserveReq &req)
{
    auto resp = makeReserveResp(req, LpuStatus::Stall);
    if (!req.provisionalToken.validBits() || !validQueueClass(req.queueClass)) {
        resp.status = LpuStatus::Reject;
        resp.header.status = LpuStatus::Reject;
        resp.error = LpuErrorCode::InvalidDescriptor;
        resp.header.error = resp.error;
        return resp;
    }
    if (!hasQueueCredit(req.queueClass)) {
        stats.firstCycleStallByReason[
            static_cast<unsigned>(SchedulerBlockReason::QueueCredit)]++;
        resp.header.backpressure = LpuBackpressureClass::QueueFull;
        return resp;
    }

    QueueReservation reservation;
    reservation.acceptId = req.acceptId;
    reservation.provisionalToken = req.provisionalToken;
    reservation.queueClass = req.queueClass;
    reservation.queueSlot = nextQueueSlot++;
    reservation.creditHeld = true;
    reservation.state = TfeReservationState::Reserved;
    reservation.debugId = req.debugId;
    pendingReservations.push_back(reservation);

    resp.status = LpuStatus::Accept;
    resp.header.status = LpuStatus::Accept;
    resp.reservation = reservation;
    DPRINTF(LpuSched,
            "%s sched_enqueue reserve token=%#llx class=%s slot=%u\n",
            schedulerName.c_str(),
            static_cast<unsigned long long>(req.provisionalToken.bits),
            uopClassName(req.queueClass), reservation.queueSlot);
    return resp;
}

QueueReservation *
TensorScheduler::findReservation(const QueueReservation &reservation)
{
    for (auto &entry : pendingReservations) {
        if (entry.acceptId == reservation.acceptId &&
            entry.provisionalToken.bits == reservation.provisionalToken.bits &&
            entry.queueSlot == reservation.queueSlot) {
            return &entry;
        }
    }
    return nullptr;
}

SchedulerCommitAcceptResp
TensorScheduler::commitAccept(const SchedulerCommitAcceptReq &req)
{
    auto *reservation = findReservation(req.reservation);
    if (reservation == nullptr || !reservation->creditHeld ||
        reservation->state != TfeReservationState::Reserved) {
        return makeCommitResp(
            req, LpuStatus::Reject, LpuErrorCode::InvalidDescriptor);
    }

    QueueRecord record;
    record.reservation = *reservation;
    record.reservation.state = TfeReservationState::Committed;
    record.uop = req.uop;
    record.uop.token = req.reservation.provisionalToken;
    record.uop.uopClass = req.reservation.queueClass;
    record.uop.debugId.tokenBits = req.reservation.provisionalToken.bits;
    record.visible = false;
    record.attemptId = nextAttemptId++;
    queues[queueIndex(req.reservation.queueClass)].push_back(record);
    pendingReservations.erase(
        std::remove_if(
            pendingReservations.begin(), pendingReservations.end(),
            [&req](const QueueReservation &entry) {
                return entry.acceptId == req.reservation.acceptId &&
                    entry.provisionalToken.bits ==
                    req.reservation.provisionalToken.bits &&
                    entry.queueSlot == req.reservation.queueSlot;
            }),
        pendingReservations.end());
    refreshQueueDepthStats();
    return makeCommitResp(req, LpuStatus::Accept);
}

TensorScheduler::QueueRecord *
TensorScheduler::findRecord(const QueueReservation &reservation)
{
    auto &queue = queues[queueIndex(reservation.queueClass)];
    for (auto &record : queue) {
        if (record.reservation.acceptId == reservation.acceptId &&
            record.reservation.provisionalToken.bits ==
            reservation.provisionalToken.bits &&
            record.reservation.queueSlot == reservation.queueSlot) {
            return &record;
        }
    }
    return nullptr;
}

const TensorScheduler::QueueRecord *
TensorScheduler::findRecord(const QueueReservation &reservation) const
{
    return const_cast<TensorScheduler *>(this)->findRecord(reservation);
}

TensorScheduler::QueueRecord *
TensorScheduler::findRecord(Token token, uint64_t attempt_id)
{
    for (auto &queue : queues) {
        for (auto &record : queue) {
            if (record.uop.token.bits == token.bits &&
                record.attemptId == attempt_id) {
                return &record;
            }
        }
    }
    return nullptr;
}

const TensorScheduler::QueueRecord *
TensorScheduler::findRecord(Token token, uint64_t attempt_id) const
{
    return const_cast<TensorScheduler *>(this)->findRecord(token, attempt_id);
}

SchedulerReleaseAfterPublishResp
TensorScheduler::releaseAfterTokenPublish(
    const SchedulerReleaseAfterPublishReq &req)
{
    auto *record = findRecord(req.reservation);
    if (record == nullptr || !req.publishedToken.validBits()) {
        return makePublishResp(
            req, LpuStatus::Reject, LpuErrorCode::InvalidDescriptor);
    }
    record->uop.token = req.publishedToken;
    record->uop.debugId.tokenBits = req.publishedToken.bits;
    record->reservation.provisionalToken = req.publishedToken;
    record->visible = true;
    DPRINTF(LpuSched,
            "%s sched_enqueue publish token=%#llx class=%s depth=%zu\n",
            schedulerName.c_str(),
            static_cast<unsigned long long>(req.publishedToken.bits),
            uopClassName(record->uop.uopClass),
            queues[queueIndex(record->uop.uopClass)].size());
    return makePublishResp(req, LpuStatus::Accept);
}

SchedulerAbortAcceptResp
TensorScheduler::abortAccept(const SchedulerAbortAcceptReq &req)
{
    pendingReservations.erase(
        std::remove_if(
            pendingReservations.begin(), pendingReservations.end(),
            [&req](const QueueReservation &entry) {
                return entry.acceptId == req.reservation.acceptId &&
                    entry.provisionalToken.bits ==
                    req.reservation.provisionalToken.bits &&
                    entry.queueSlot == req.reservation.queueSlot;
            }),
        pendingReservations.end());
    auto &queue = queues[queueIndex(req.reservation.queueClass)];
    queue.erase(
        std::remove_if(
            queue.begin(), queue.end(),
            [&req](const QueueRecord &record) {
                return record.reservation.acceptId ==
                    req.reservation.acceptId &&
                    record.reservation.queueSlot ==
                    req.reservation.queueSlot;
            }),
        queue.end());
    refreshQueueDepthStats();
    return makeAbortResp(req, LpuStatus::Accept);
}

LpuStatus
TensorScheduler::enqueue(const NormalizedTensorUop &uop)
{
    SchedulerQueueReserveReq reserve_req;
    reserve_req.header = uop.header;
    reserve_req.acceptId = nextQueueSlot;
    reserve_req.provisionalToken = uop.token;
    reserve_req.queueClass = uop.uopClass;
    reserve_req.debugId = uop.debugId;
    auto reserved = reserveQueue(reserve_req);
    if (reserved.status != LpuStatus::Accept) {
        return reserved.status;
    }
    SchedulerCommitAcceptReq commit_req;
    commit_req.header = uop.header;
    commit_req.reservation = reserved.reservation;
    commit_req.uop = uop;
    commit_req.debugId = uop.debugId;
    auto committed = commitAccept(commit_req);
    if (committed.status != LpuStatus::Accept) {
        return committed.status;
    }
    SchedulerReleaseAfterPublishReq publish_req;
    publish_req.header = uop.header;
    publish_req.reservation = reserved.reservation;
    publish_req.publishedToken = uop.token;
    publish_req.debugId = uop.debugId;
    return releaseAfterTokenPublish(publish_req).status;
}

GrantClass
TensorScheduler::grantClassFor(const NormalizedTensorUop &uop) const
{
    if (validGrantClass(uop.preferredGrant)) {
        return uop.preferredGrant;
    }
    switch (uop.uopClass) {
      case TensorUopClass::Dma:
        return GrantClass::DmaIssue;
      case TensorUopClass::Tcp:
        return GrantClass::TcpIssue;
      case TensorUopClass::Ldst:
        return GrantClass::LdstIssue;
      case TensorUopClass::Mma:
        return GrantClass::MmaArray;
      case TensorUopClass::DescriptorFetch:
        return GrantClass::DescriptorFetch;
      case TensorUopClass::VisibilityDrain:
        return GrantClass::VisibilityDrain;
      case TensorUopClass::ScalarLocal:
      case TensorUopClass::NumClasses:
        break;
    }
    return GrantClass::DmaIssue;
}

TensorUopClass
TensorScheduler::queueClassFor(GrantClass grant_class) const
{
    switch (grant_class) {
      case GrantClass::MmaArray:
      case GrantClass::ResultSubphase:
      case GrantClass::OperandRefill:
        return TensorUopClass::Mma;
      case GrantClass::DmaIssue:
        return TensorUopClass::Dma;
      case GrantClass::TcpIssue:
        return TensorUopClass::Tcp;
      case GrantClass::LdstIssue:
        return TensorUopClass::Ldst;
      case GrantClass::DescriptorFetch:
        return TensorUopClass::DescriptorFetch;
      case GrantClass::VisibilityDrain:
        return TensorUopClass::VisibilityDrain;
      case GrantClass::NumGrantClasses:
        break;
    }
    return TensorUopClass::ScalarLocal;
}

SchedulerGrantPayload
TensorScheduler::grantPayloadFor(
    const NormalizedTensorUop &uop, GrantClass grant_class) const
{
    switch (grant_class) {
      case GrantClass::MmaArray:
        {
            MmaArrayReq req;
            req.token = uop.token;
            req.microtileId = uop.descriptorId;
            if (std::holds_alternative<MmaQueueEntry>(uop.payload)) {
                req.entry = std::get<MmaQueueEntry>(uop.payload);
            } else {
                req.entry = MmaQueueEntry{uop.debugId.descriptorId};
                req.entry.token = uop.token;
            }
            return req;
        }
      case GrantClass::ResultSubphase:
        return ResultPathReq{uop.token, 0};
      case GrantClass::OperandRefill:
        return OperandRefillReq{uop.token, 0};
      case GrantClass::DmaIssue:
        if (std::holds_alternative<DmaQueueEntry>(uop.payload)) {
            return std::get<DmaQueueEntry>(uop.payload);
        }
        return DmaQueueEntry{uop.debugId.descriptorId};
      case GrantClass::TcpIssue:
        if (std::holds_alternative<TcpQueueEntry>(uop.payload)) {
            return std::get<TcpQueueEntry>(uop.payload);
        }
        return TcpQueueEntry{uop.debugId.descriptorId};
      case GrantClass::LdstIssue:
        if (std::holds_alternative<LdstQueueEntry>(uop.payload)) {
            return std::get<LdstQueueEntry>(uop.payload);
        }
        {
            LdstQueueEntry entry;
            entry.descriptorId = uop.debugId.descriptorId;
            return entry;
        }
      case GrantClass::DescriptorFetch:
        if (std::holds_alternative<DescriptorFetchWork>(uop.payload)) {
            return std::get<DescriptorFetchWork>(uop.payload);
        }
        return DescriptorFetchWork{};
      case GrantClass::VisibilityDrain:
        return VisibilityWork{uop.token, uop.destRanges, false};
      case GrantClass::NumGrantClasses:
        break;
    }
    return DmaQueueEntry{};
}

SchedulerGrant
TensorScheduler::makeGrant(
    const QueueRecord &record, GrantClass grant_class,
    uint64_t attempt_id) const
{
    SchedulerGrant grant;
    grant.header.sourceModule = "TensorScheduler";
    grant.header.destModule = "TensorEngine";
    grant.header.status = LpuStatus::Accept;
    grant.header.tid = record.uop.header.tid;
    grant.header.contextId = record.uop.header.contextId;
    grant.header.seqNum = record.uop.header.seqNum;
    grant.header.debugId = record.uop.debugId;
    grant.valid = true;
    grant.grantClass = grant_class;
    grant.attemptId = attempt_id;
    grant.token = record.uop.token;
    grant.ownership = PayloadOwnership::CopiedBytes;
    grant.payload = grantPayloadFor(record.uop, grant_class);
    grant.debugId = record.uop.debugId;
    return grant;
}

SchedulerGrant
TensorScheduler::makeVisibilityGrant(const VisibilityWork &work) const
{
    SchedulerGrant grant;
    grant.header.sourceModule = "TensorScheduler";
    grant.header.destModule = "VisibilityDrain";
    grant.header.status = LpuStatus::Accept;
    grant.header.debugId = work.token.validBits() ?
        DebugId{InvalidThreadID, 0, work.token.bits, 0, 0} : DebugId{};
    grant.valid = true;
    grant.grantClass = GrantClass::VisibilityDrain;
    grant.attemptId = work.token.bits;
    grant.token = work.token;
    grant.payload = work;
    grant.debugId = grant.header.debugId;
    return grant;
}

SchedulerGrant
TensorScheduler::grantsForThisCycle() const
{
    if (!visibilityQueue.empty()) {
        return makeVisibilityGrant(visibilityQueue.front());
    }

    for (const auto grant_class : priorityOrder) {
        const auto &replays = replayQueues[grantIndex(grant_class)];
        for (const auto &replay : replays) {
            const auto *record = findRecord(replay.token, replay.attemptId);
            if (record != nullptr && record->visible && record->uop.ready) {
                return makeGrant(*record, grant_class, replay.attemptId);
            }
        }
    }

    for (const auto grant_class : priorityOrder) {
        const auto queue_class = queueClassFor(grant_class);
        if (!validQueueClass(queue_class)) {
            continue;
        }
        const QueueRecord *best = nullptr;
        for (const auto &record : queues[queueIndex(queue_class)]) {
            if (!record.visible || !record.uop.ready ||
                grantClassFor(record.uop) != grant_class) {
                continue;
            }
            if (best == nullptr ||
                record.fairnessAge > best->fairnessAge ||
                (record.fairnessAge == best->fairnessAge &&
                 record.attemptId < best->attemptId)) {
                best = &record;
            }
        }
        if (best != nullptr) {
            return makeGrant(*best, grant_class, best->attemptId);
        }
    }

    return SchedulerGrant{};
}

void
TensorScheduler::reportReplay(const ReplayEvent &event)
{
    ensureCommitBundle();
    pendingCommit.replayEvents.push_back(event);
}

void
TensorScheduler::reportEngineDone(const EngineDoneEvent &event)
{
    ensureCommitBundle();
    pendingCommit.doneEvents.push_back(event);
}

void
TensorScheduler::reportGrantResult(const SchedulerGrantResult &result)
{
    ensureCommitBundle();
    pendingCommit.grantResults.push_back(result);
}

void
TensorScheduler::eraseReplay(GrantClass grant_class, uint64_t attempt_id)
{
    auto &replays = replayQueues[grantIndex(grant_class)];
    replays.erase(
        std::remove_if(
            replays.begin(), replays.end(),
            [attempt_id](const ReplayRecord &record) {
                return record.attemptId == attempt_id;
            }),
        replays.end());
}

void
TensorScheduler::eraseRecord(Token token, uint64_t attempt_id)
{
    for (auto &queue : queues) {
        queue.erase(
            std::remove_if(
                queue.begin(), queue.end(),
                [token, attempt_id](const QueueRecord &record) {
                    return record.uop.token.bits == token.bits &&
                        record.attemptId == attempt_id;
                }),
            queue.end());
    }
}

void
TensorScheduler::noteGrantStats(GrantClass grant_class)
{
    stats.grantsByClass[grantIndex(grant_class)]++;
    switch (grant_class) {
      case GrantClass::VisibilityDrain:
        ++stats.visibilityDrainGrants;
        break;
      case GrantClass::MmaArray:
        ++stats.mmaArrayGrants;
        break;
      case GrantClass::ResultSubphase:
        ++stats.resultSubphaseGrants;
        break;
      case GrantClass::OperandRefill:
        ++stats.abRefillGrants;
        break;
      case GrantClass::DmaIssue:
      case GrantClass::TcpIssue:
      case GrantClass::LdstIssue:
        ++stats.dmaTcpLdstGrants;
        break;
      case GrantClass::DescriptorFetch:
        ++stats.descriptorFetchGrants;
        break;
      case GrantClass::NumGrantClasses:
        break;
    }
}

void
TensorScheduler::noteBlockReason(SchedulerBlockReason reason)
{
    if (reason < SchedulerBlockReason::NumReasons) {
        stats.blockedCyclesByReason[static_cast<unsigned>(reason)]++;
    }
}

void
TensorScheduler::noteReplayReason(SchedulerBlockReason reason)
{
    if (reason < SchedulerBlockReason::NumReasons) {
        stats.replayByReason[static_cast<unsigned>(reason)]++;
    }
}

void
TensorScheduler::applyStatsDelta(const CommitStatsDelta &delta)
{
    stats.visibilityDrainGrants += delta.visibilityDrainGrants;
    stats.mmaArrayGrants += delta.mmaArrayGrants;
    stats.resultSubphaseGrants += delta.resultSubphaseGrants;
    stats.abRefillGrants += delta.abRefillGrants;
    stats.dmaTcpLdstGrants += delta.dmaTcpLdstGrants;
    stats.descriptorFetchGrants += delta.descriptorFetchGrants;
    stats.deadlockWatchdogResets += delta.deadlockWatchdogResets;
}

void
TensorScheduler::refreshQueueDepthStats()
{
    for (unsigned i = 0; i < numClasses; ++i) {
        stats.queueDepthByClass[i] = queues[i].size();
    }
}

void
TensorScheduler::updateAgingAndWatchdog(bool progress)
{
    uint64_t max_age = 0;
    bool live = !visibilityQueue.empty();
    for (auto &queue : queues) {
        for (auto &record : queue) {
            live = true;
            if (record.visible) {
                ++record.fairnessAge;
                max_age = std::max<uint64_t>(max_age, record.fairnessAge);
            }
            if (!record.uop.ready) {
                noteBlockReason(record.uop.notReadyReason);
            }
        }
    }
    if (max_age > 0) {
        stats.fairnessAgeMax = std::max<uint64_t>(max_age, deadlockWatchdog);
    }
    if (progress) {
        deadlockWatchdog = 0;
        ++stats.deadlockWatchdogResets;
    } else if (live) {
        ++deadlockWatchdog;
        DPRINTF(LpuSched,
                "%s sched_deadlock_probe live=1 watchdog=%llu\n",
                schedulerName.c_str(),
                static_cast<unsigned long long>(deadlockWatchdog));
    }
}

void
TensorScheduler::evaluate()
{
}

void
TensorScheduler::commitTick()
{
    bool progress = false;
    if (pendingCommit.active) {
        for (const auto &event : pendingCommit.doneEvents) {
            if (event.execDone && !event.visDone) {
                visibilityQueue.push_back(
                    VisibilityWork{event.token, event.rangeDigest,
                                   event.doneErr});
                DPRINTF(LpuSched,
                        "%s sched_visibility_drain token=%#llx digest=%#llx\n",
                        schedulerName.c_str(),
                        static_cast<unsigned long long>(event.token.bits),
                        static_cast<unsigned long long>(event.rangeDigest));
            } else if (event.visDone) {
                progress = true;
            }
        }

        for (const auto &event : pendingCommit.replayEvents) {
            if (!validGrantClass(event.grantClass)) {
                continue;
            }
            auto &replays = replayQueues[grantIndex(event.grantClass)];
            auto it = std::find_if(
                replays.begin(), replays.end(),
                [&event](const ReplayRecord &record) {
                    return record.attemptId == event.attemptId;
                });
            if (it == replays.end()) {
                ReplayRecord record;
                record.attemptId = event.attemptId;
                record.token = event.token;
                record.grantClass = event.grantClass;
                record.reason = event.reason;
                record.firstReplayTick = event.header.readyTick;
                record.replayCount = 1;
                record.debugId = event.debugId;
                replays.push_back(record);
            } else {
                ++it->replayCount;
            }
            noteReplayReason(event.reason);
            DPRINTF(LpuSched,
                    "%s sched_replay attempt=%llu class=%s reason=%u\n",
                    schedulerName.c_str(),
                    static_cast<unsigned long long>(event.attemptId),
                    grantClassName(event.grantClass),
                    static_cast<unsigned>(event.reason));
        }

        for (const auto &result : pendingCommit.grantResults) {
            if (!validGrantClass(result.grantClass)) {
                continue;
            }
            if (result.status == LpuStatus::Accept ||
                result.status == LpuStatus::DoneOk) {
                noteGrantStats(result.grantClass);
                if (result.grantClass == GrantClass::VisibilityDrain) {
                    if (!visibilityQueue.empty()) {
                        visibilityQueue.pop_front();
                    }
                } else {
                    eraseReplay(result.grantClass, result.attemptId);
                    eraseRecord(result.token, result.attemptId);
                }
                progress = true;
                DPRINTF(LpuSched,
                        "%s sched_grant accept attempt=%llu class=%s\n",
                        schedulerName.c_str(),
                        static_cast<unsigned long long>(result.attemptId),
                        grantClassName(result.grantClass));
            } else if (result.status == LpuStatus::Replay) {
                ReplayEvent replay;
                replay.header = result.header;
                replay.attemptId = result.attemptId;
                replay.token = result.token;
                replay.grantClass = result.grantClass;
                replay.reason = result.reason;
                replay.debugId = result.debugId;
                pendingCommit.replayEvents.push_back(replay);
                noteBlockReason(result.reason);
            } else if (result.status == LpuStatus::Stall) {
                noteBlockReason(result.reason);
            }
        }
        applyStatsDelta(pendingCommit.stats);
        pendingCommit = CommitBundle{};
    }

    updateAgingAndWatchdog(progress);
    refreshQueueDepthStats();
}

std::size_t
TensorScheduler::queueDepth(TensorUopClass queue_class) const
{
    return queues[queueIndex(queue_class)].size();
}

std::size_t
TensorScheduler::replayDepth(GrantClass grant_class) const
{
    return replayQueues[grantIndex(grant_class)].size();
}

bool
TensorScheduler::hasPendingCommit() const
{
    return pendingCommit.active;
}

bool
TensorScheduler::hasSerializableLiveState() const
{
    if (!visibilityQueue.empty() || !pendingReservations.empty() ||
        pendingCommit.active) {
        return true;
    }
    for (const auto &queue : queues) {
        if (!queue.empty()) {
            return true;
        }
    }
    for (const auto &replays : replayQueues) {
        if (!replays.empty()) {
            return true;
        }
    }
    return false;
}

DrainState
TensorScheduler::drain()
{
    if (pendingCommit.active || !pendingReservations.empty()) {
        return DrainState::Draining;
    }
    return DrainState::Drained;
}

uint64_t
TensorScheduler::digestUpdate(uint64_t digest, uint64_t value) const
{
    for (unsigned i = 0; i < sizeof(value); ++i) {
        digest ^= (value >> (i * 8)) & 0xff;
        digest *= 1099511628211ULL;
    }
    return digest;
}

uint64_t
TensorScheduler::stateDigest() const
{
    uint64_t digest = 1469598103934665603ULL;
    digest = digestUpdate(digest, nextQueueSlot);
    digest = digestUpdate(digest, nextAttemptId);
    digest = digestUpdate(digest, deadlockWatchdog);
    for (const auto &queue : queues) {
        digest = digestUpdate(digest, queue.size());
        for (const auto &record : queue) {
            digest = digestUpdate(digest, record.uop.token.bits);
            digest = digestUpdate(digest, record.attemptId);
            digest = digestUpdate(digest, record.visible);
            digest = digestUpdate(
                digest, static_cast<uint64_t>(record.uop.uopClass));
            digest = digestUpdate(
                digest, static_cast<uint64_t>(record.uop.preferredGrant));
            digest = digestUpdate(digest, record.uop.ready);
        }
    }
    for (const auto &replays : replayQueues) {
        digest = digestUpdate(digest, replays.size());
        for (const auto &replay : replays) {
            digest = digestUpdate(digest, replay.attemptId);
            digest = digestUpdate(digest, replay.token.bits);
            digest = digestUpdate(
                digest, static_cast<uint64_t>(replay.reason));
        }
    }
    digest = digestUpdate(digest, visibilityQueue.size());
    for (const auto &work : visibilityQueue) {
        digest = digestUpdate(digest, work.token.bits);
        digest = digestUpdate(digest, work.rangeDigest);
        digest = digestUpdate(digest, work.doneErr);
    }
    return digest;
}

void
TensorScheduler::serialize(CheckpointOut &cp) const
{
    fatal_if(pendingCommit.active,
             "%s cannot serialize pending TensorScheduler commit bundle\n",
             schedulerName.c_str());

    std::vector<uint64_t> queueClass;
    std::vector<uint64_t> queueAcceptId;
    std::vector<uint64_t> queueSlot;
    std::vector<uint64_t> queueToken;
    std::vector<uint64_t> queueVisible;
    std::vector<uint64_t> queueAttempt;
    std::vector<uint64_t> queueUopClass;
    std::vector<uint64_t> queueGrantClass;
    std::vector<uint64_t> queueReady;
    std::vector<uint64_t> queueBlockReason;
    std::vector<uint64_t> queueSourceDigest;
    std::vector<uint64_t> queueDestDigest;
    std::vector<uint64_t> queueRegGroups;
    std::vector<uint64_t> queueDebugTid;
    std::vector<uint64_t> queueDebugSeqNum;
    std::vector<uint64_t> queueDebugTokenBits;
    std::vector<uint64_t> queueDebugDescriptorId;
    std::vector<uint64_t> queueDebugModuleId;
    std::vector<uint64_t> queueTcpPayloadPresent;
    std::vector<uint64_t> queueTcpDescriptorId;
    std::vector<uint64_t> queueTcpDescriptorDigest;
    std::vector<uint64_t> queueTcpRawDesc;
    std::vector<uint64_t> queueTcpDir;
    std::vector<uint64_t> queueTcpSaddr;
    std::vector<uint64_t> queueTcpTaddr;
    std::vector<uint64_t> queueTcpTOffset;
    std::vector<uint64_t> queueTcpElemCount;
    std::vector<uint64_t> queueTcpDtype;
    std::vector<uint64_t> queueTcpLayoutKind;
    std::vector<uint64_t> queueTcpSwizzleMode;
    std::vector<uint64_t> queueTcpPacketMode;
    std::vector<uint64_t> queueTcpAtomSizeBytes;
    std::vector<uint64_t> queueTcpPacketPhaseMode;
    std::vector<uint64_t> queueTcpPackMode;
    std::vector<uint64_t> queueTcpTransposeEnable;
    std::vector<uint64_t> queueTcpSplitEnable;
    std::vector<uint64_t> queueTcpHalfSplitOffset;
    std::vector<uint64_t> queueTcpRepeatCount;
    std::vector<uint64_t> queueTcpSStride;
    std::vector<uint64_t> queueTcpAcceptedFault;
    std::vector<uint64_t> queueTcpSourceRange;
    std::vector<uint64_t> queueTcpDestRange;
    std::vector<uint64_t> queueTcpOwnership;
    LayoutRowCheckpointVectors queueTcpSmemLayoutRow;
    LayoutRowCheckpointVectors queueTcpTmemLayoutRow;
    std::vector<uint64_t> queueMmaPayloadPresent;
    std::vector<uint64_t> queueMmaDescriptorId;
    std::vector<uint64_t> queueMmaDescriptorDigest;
    std::vector<uint64_t> queueMmaRawDesc;
    std::vector<uint64_t> queueMmaShapeId;
    std::vector<uint64_t> queueMmaDotKind;
    std::vector<uint64_t> queueMmaAccMode;
    std::vector<uint64_t> queueMmaASource;
    std::vector<uint64_t> queueMmaBSource;
    std::vector<uint64_t> queueMmaASaddr;
    std::vector<uint64_t> queueMmaATaddr;
    std::vector<uint64_t> queueMmaAOffset;
    std::vector<uint64_t> queueMmaBSaddr;
    std::vector<uint64_t> queueMmaDTaddr;
    std::vector<uint64_t> queueMmaDOffset;
    std::vector<uint64_t> queueMmaStrideA;
    std::vector<uint64_t> queueMmaStrideB;
    std::vector<uint64_t> queueMmaStrideD;
    std::vector<uint64_t> queueMmaRowScalePtr;
    std::vector<uint64_t> queueMmaAScaleDesc;
    std::vector<uint64_t> queueMmaBScaleDesc;
    std::vector<uint64_t> queueMmaAcceptedFault;
    std::vector<uint64_t> queueMmaSourceRanges;
    std::vector<uint64_t> queueMmaDestRange;
    std::vector<uint64_t> queueMmaOwnership;
    LayoutRowCheckpointVectors queueMmaLayoutA;
    LayoutRowCheckpointVectors queueMmaLayoutB;
    LayoutRowCheckpointVectors queueMmaLayoutD;
    for (unsigned i = 0; i < numClasses; ++i) {
        for (const auto &record : queues[i]) {
            queueClass.push_back(i);
            queueAcceptId.push_back(record.reservation.acceptId);
            queueSlot.push_back(record.reservation.queueSlot);
            queueToken.push_back(record.uop.token.bits);
            queueVisible.push_back(record.visible);
            queueAttempt.push_back(record.attemptId);
            queueUopClass.push_back(static_cast<uint64_t>(record.uop.uopClass));
            queueGrantClass.push_back(
                static_cast<uint64_t>(record.uop.preferredGrant));
            queueReady.push_back(record.uop.ready);
            queueBlockReason.push_back(
                static_cast<uint64_t>(record.uop.notReadyReason));
            queueSourceDigest.push_back(record.uop.sourceRanges);
            queueDestDigest.push_back(record.uop.destRanges);
            queueRegGroups.push_back(record.uop.regGroups);
            queueDebugTid.push_back(record.uop.debugId.tid);
            queueDebugSeqNum.push_back(record.uop.debugId.seqNum);
            queueDebugTokenBits.push_back(record.uop.debugId.tokenBits);
            queueDebugDescriptorId.push_back(record.uop.debugId.descriptorId);
            queueDebugModuleId.push_back(record.uop.debugId.moduleId);
            const auto *tcp = std::get_if<TcpQueueEntry>(
                &record.uop.payload);
            queueTcpPayloadPresent.push_back(tcp != nullptr);
            if (tcp != nullptr) {
                queueTcpDescriptorId.push_back(tcp->descriptorId);
                queueTcpDescriptorDigest.push_back(tcp->descriptorDigest);
                for (const auto byte : tcp->desc.rawDesc) {
                    queueTcpRawDesc.push_back(byte);
                }
                queueTcpDir.push_back(static_cast<uint64_t>(tcp->desc.dir));
                queueTcpSaddr.push_back(tcp->desc.saddr);
                queueTcpTaddr.push_back(tcp->desc.taddr.bits);
                queueTcpTOffset.push_back(tcp->desc.tOffset);
                queueTcpElemCount.push_back(tcp->desc.elemCount);
                queueTcpDtype.push_back(
                    static_cast<uint64_t>(tcp->desc.dtype));
                queueTcpLayoutKind.push_back(
                    static_cast<uint64_t>(tcp->desc.layoutKind));
                queueTcpSwizzleMode.push_back(
                    static_cast<uint64_t>(tcp->desc.swizzleMode));
                queueTcpPacketMode.push_back(
                    static_cast<uint64_t>(tcp->desc.packetMode));
                queueTcpAtomSizeBytes.push_back(tcp->desc.atomSizeBytes);
                queueTcpPacketPhaseMode.push_back(
                    static_cast<uint64_t>(tcp->desc.packetPhaseMode));
                queueTcpPackMode.push_back(
                    static_cast<uint64_t>(tcp->desc.packMode));
                queueTcpTransposeEnable.push_back(
                    tcp->desc.transposeEnable);
                queueTcpSplitEnable.push_back(tcp->desc.splitEnable);
                queueTcpHalfSplitOffset.push_back(
                    tcp->desc.halfSplitOffset);
                queueTcpRepeatCount.push_back(tcp->desc.repeatCount);
                queueTcpSStride.push_back(tcp->desc.sStride);
                queueTcpAcceptedFault.push_back(
                    static_cast<uint64_t>(tcp->desc.acceptedFault));
                queueTcpSourceRange.push_back(tcp->sourceRange);
                queueTcpDestRange.push_back(tcp->destRange);
                queueTcpOwnership.push_back(
                    static_cast<uint64_t>(tcp->ownership));
                queueTcpSmemLayoutRow.push(tcp->desc.smemLayoutRow);
                queueTcpTmemLayoutRow.push(tcp->desc.tmemLayoutRow);
            }
            const auto *mma = std::get_if<MmaQueueEntry>(
                &record.uop.payload);
            queueMmaPayloadPresent.push_back(mma != nullptr);
            if (mma != nullptr) {
                queueMmaDescriptorId.push_back(mma->descriptorId);
                queueMmaDescriptorDigest.push_back(mma->descriptorDigest);
                for (const auto byte : mma->desc.rawDesc) {
                    queueMmaRawDesc.push_back(byte);
                }
                queueMmaShapeId.push_back(mma->desc.shapeId);
                queueMmaDotKind.push_back(
                    static_cast<uint64_t>(mma->desc.dotKind));
                queueMmaAccMode.push_back(
                    static_cast<uint64_t>(mma->desc.accMode));
                queueMmaASource.push_back(
                    static_cast<uint64_t>(mma->desc.aSource));
                queueMmaBSource.push_back(
                    static_cast<uint64_t>(mma->desc.bSource));
                queueMmaASaddr.push_back(mma->desc.aSaddr);
                queueMmaATaddr.push_back(mma->desc.aTaddr.bits);
                queueMmaAOffset.push_back(mma->desc.aOffset);
                queueMmaBSaddr.push_back(mma->desc.bSaddr);
                queueMmaDTaddr.push_back(mma->desc.dTaddr.bits);
                queueMmaDOffset.push_back(mma->desc.dOffset);
                queueMmaStrideA.push_back(mma->desc.strideA);
                queueMmaStrideB.push_back(mma->desc.strideB);
                queueMmaStrideD.push_back(mma->desc.strideD);
                queueMmaRowScalePtr.push_back(mma->desc.rowScalePtr);
                queueMmaAScaleDesc.push_back(mma->desc.aScaleDesc);
                queueMmaBScaleDesc.push_back(mma->desc.bScaleDesc);
                queueMmaAcceptedFault.push_back(
                    static_cast<uint64_t>(mma->desc.acceptedFault));
                queueMmaSourceRanges.push_back(mma->sourceRanges);
                queueMmaDestRange.push_back(mma->destRange);
                queueMmaOwnership.push_back(
                    static_cast<uint64_t>(mma->ownership));
                queueMmaLayoutA.push(mma->desc.layoutA);
                queueMmaLayoutB.push(mma->desc.layoutB);
                queueMmaLayoutD.push(mma->desc.layoutD);
            }
        }
    }

    std::vector<uint64_t> replayGrantClass;
    std::vector<uint64_t> replayAttempt;
    std::vector<uint64_t> replayToken;
    std::vector<uint64_t> replayReason;
    std::vector<uint64_t> replayCount;
    for (unsigned i = 0; i < numGrantClasses; ++i) {
        for (const auto &replay : replayQueues[i]) {
            replayGrantClass.push_back(i);
            replayAttempt.push_back(replay.attemptId);
            replayToken.push_back(replay.token.bits);
            replayReason.push_back(static_cast<uint64_t>(replay.reason));
            replayCount.push_back(replay.replayCount);
        }
    }

    std::vector<uint64_t> visibilityToken;
    std::vector<uint64_t> visibilityDigest;
    std::vector<uint64_t> visibilityDoneErr;
    for (const auto &work : visibilityQueue) {
        visibilityToken.push_back(work.token.bits);
        visibilityDigest.push_back(work.rangeDigest);
        visibilityDoneErr.push_back(work.doneErr);
    }

    uint64_t queueRecordCount = queueToken.size();
    uint64_t replayRecordCount = replayToken.size();
    uint64_t visibilityRecordCount = visibilityToken.size();
    paramOut(cp, "schedQueueRecordCount", queueRecordCount);
    arrayParamOut(cp, "schedQueueClass", queueClass);
    arrayParamOut(cp, "schedQueueAcceptId", queueAcceptId);
    arrayParamOut(cp, "schedQueueSlot", queueSlot);
    arrayParamOut(cp, "schedQueueToken", queueToken);
    arrayParamOut(cp, "schedQueueVisible", queueVisible);
    arrayParamOut(cp, "schedQueueAttempt", queueAttempt);
    arrayParamOut(cp, "schedQueueUopClass", queueUopClass);
    arrayParamOut(cp, "schedQueueGrantClass", queueGrantClass);
    arrayParamOut(cp, "schedQueueReady", queueReady);
    arrayParamOut(cp, "schedQueueBlockReason", queueBlockReason);
    arrayParamOut(cp, "schedQueueSourceDigest", queueSourceDigest);
    arrayParamOut(cp, "schedQueueDestDigest", queueDestDigest);
    arrayParamOut(cp, "schedQueueRegGroups", queueRegGroups);
    arrayParamOut(cp, "schedQueueDebugTid", queueDebugTid);
    arrayParamOut(cp, "schedQueueDebugSeqNum", queueDebugSeqNum);
    arrayParamOut(cp, "schedQueueDebugTokenBits", queueDebugTokenBits);
    arrayParamOut(cp, "schedQueueDebugDescriptorId", queueDebugDescriptorId);
    arrayParamOut(cp, "schedQueueDebugModuleId", queueDebugModuleId);
    arrayParamOut(cp, "schedQueueTcpPayloadPresent", queueTcpPayloadPresent);
    arrayParamOut(cp, "schedQueueTcpDescriptorId", queueTcpDescriptorId);
    arrayParamOut(cp, "schedQueueTcpDescriptorDigest",
                  queueTcpDescriptorDigest);
    arrayParamOut(cp, "schedQueueTcpRawDesc", queueTcpRawDesc);
    arrayParamOut(cp, "schedQueueTcpDir", queueTcpDir);
    arrayParamOut(cp, "schedQueueTcpSaddr", queueTcpSaddr);
    arrayParamOut(cp, "schedQueueTcpTaddr", queueTcpTaddr);
    arrayParamOut(cp, "schedQueueTcpTOffset", queueTcpTOffset);
    arrayParamOut(cp, "schedQueueTcpElemCount", queueTcpElemCount);
    arrayParamOut(cp, "schedQueueTcpDtype", queueTcpDtype);
    arrayParamOut(cp, "schedQueueTcpLayoutKind", queueTcpLayoutKind);
    arrayParamOut(cp, "schedQueueTcpSwizzleMode", queueTcpSwizzleMode);
    arrayParamOut(cp, "schedQueueTcpPacketMode", queueTcpPacketMode);
    arrayParamOut(cp, "schedQueueTcpAtomSizeBytes", queueTcpAtomSizeBytes);
    arrayParamOut(cp, "schedQueueTcpPacketPhaseMode",
                  queueTcpPacketPhaseMode);
    arrayParamOut(cp, "schedQueueTcpPackMode", queueTcpPackMode);
    arrayParamOut(cp, "schedQueueTcpTransposeEnable",
                  queueTcpTransposeEnable);
    arrayParamOut(cp, "schedQueueTcpSplitEnable", queueTcpSplitEnable);
    arrayParamOut(cp, "schedQueueTcpHalfSplitOffset",
                  queueTcpHalfSplitOffset);
    arrayParamOut(cp, "schedQueueTcpRepeatCount", queueTcpRepeatCount);
    arrayParamOut(cp, "schedQueueTcpSStride", queueTcpSStride);
    arrayParamOut(cp, "schedQueueTcpAcceptedFault", queueTcpAcceptedFault);
    arrayParamOut(cp, "schedQueueTcpSourceRange", queueTcpSourceRange);
    arrayParamOut(cp, "schedQueueTcpDestRange", queueTcpDestRange);
    arrayParamOut(cp, "schedQueueTcpOwnership", queueTcpOwnership);
    queueTcpSmemLayoutRow.serialize(cp, "schedQueueTcpSmem");
    queueTcpTmemLayoutRow.serialize(cp, "schedQueueTcpTmem");
    arrayParamOut(cp, "schedQueueMmaPayloadPresent", queueMmaPayloadPresent);
    arrayParamOut(cp, "schedQueueMmaDescriptorId", queueMmaDescriptorId);
    arrayParamOut(cp, "schedQueueMmaDescriptorDigest",
                  queueMmaDescriptorDigest);
    arrayParamOut(cp, "schedQueueMmaRawDesc", queueMmaRawDesc);
    arrayParamOut(cp, "schedQueueMmaShapeId", queueMmaShapeId);
    arrayParamOut(cp, "schedQueueMmaDotKind", queueMmaDotKind);
    arrayParamOut(cp, "schedQueueMmaAccMode", queueMmaAccMode);
    arrayParamOut(cp, "schedQueueMmaASource", queueMmaASource);
    arrayParamOut(cp, "schedQueueMmaBSource", queueMmaBSource);
    arrayParamOut(cp, "schedQueueMmaASaddr", queueMmaASaddr);
    arrayParamOut(cp, "schedQueueMmaATaddr", queueMmaATaddr);
    arrayParamOut(cp, "schedQueueMmaAOffset", queueMmaAOffset);
    arrayParamOut(cp, "schedQueueMmaBSaddr", queueMmaBSaddr);
    arrayParamOut(cp, "schedQueueMmaDTaddr", queueMmaDTaddr);
    arrayParamOut(cp, "schedQueueMmaDOffset", queueMmaDOffset);
    arrayParamOut(cp, "schedQueueMmaStrideA", queueMmaStrideA);
    arrayParamOut(cp, "schedQueueMmaStrideB", queueMmaStrideB);
    arrayParamOut(cp, "schedQueueMmaStrideD", queueMmaStrideD);
    arrayParamOut(cp, "schedQueueMmaRowScalePtr", queueMmaRowScalePtr);
    arrayParamOut(cp, "schedQueueMmaAScaleDesc", queueMmaAScaleDesc);
    arrayParamOut(cp, "schedQueueMmaBScaleDesc", queueMmaBScaleDesc);
    arrayParamOut(cp, "schedQueueMmaAcceptedFault",
                  queueMmaAcceptedFault);
    arrayParamOut(cp, "schedQueueMmaSourceRanges", queueMmaSourceRanges);
    arrayParamOut(cp, "schedQueueMmaDestRange", queueMmaDestRange);
    arrayParamOut(cp, "schedQueueMmaOwnership", queueMmaOwnership);
    queueMmaLayoutA.serialize(cp, "schedQueueMmaLayoutA");
    queueMmaLayoutB.serialize(cp, "schedQueueMmaLayoutB");
    queueMmaLayoutD.serialize(cp, "schedQueueMmaLayoutD");
    paramOut(cp, "schedReplayRecordCount", replayRecordCount);
    arrayParamOut(cp, "schedReplayGrantClass", replayGrantClass);
    arrayParamOut(cp, "schedReplayAttempt", replayAttempt);
    arrayParamOut(cp, "schedReplayToken", replayToken);
    arrayParamOut(cp, "schedReplayReason", replayReason);
    arrayParamOut(cp, "schedReplayCount", replayCount);
    paramOut(cp, "schedVisibilityRecordCount", visibilityRecordCount);
    arrayParamOut(cp, "schedVisibilityToken", visibilityToken);
    arrayParamOut(cp, "schedVisibilityDigest", visibilityDigest);
    arrayParamOut(cp, "schedVisibilityDoneErr", visibilityDoneErr);
    paramOut(cp, "schedNextQueueSlot", nextQueueSlot);
    paramOut(cp, "schedNextAttemptId", nextAttemptId);
    paramOut(cp, "schedDeadlockWatchdog", deadlockWatchdog);
}

void
TensorScheduler::unserialize(CheckpointIn &cp)
{
    uint64_t queueRecordCount = 0;
    uint64_t replayRecordCount = 0;
    uint64_t visibilityRecordCount = 0;
    std::vector<uint64_t> queueClass;
    std::vector<uint64_t> queueAcceptId;
    std::vector<uint64_t> queueSlot;
    std::vector<uint64_t> queueToken;
    std::vector<uint64_t> queueVisible;
    std::vector<uint64_t> queueAttempt;
    std::vector<uint64_t> queueUopClass;
    std::vector<uint64_t> queueGrantClass;
    std::vector<uint64_t> queueReady;
    std::vector<uint64_t> queueBlockReason;
    std::vector<uint64_t> queueSourceDigest;
    std::vector<uint64_t> queueDestDigest;
    std::vector<uint64_t> queueRegGroups;
    std::vector<uint64_t> queueDebugTid;
    std::vector<uint64_t> queueDebugSeqNum;
    std::vector<uint64_t> queueDebugTokenBits;
    std::vector<uint64_t> queueDebugDescriptorId;
    std::vector<uint64_t> queueDebugModuleId;
    std::vector<uint64_t> queueTcpPayloadPresent;
    std::vector<uint64_t> queueTcpDescriptorId;
    std::vector<uint64_t> queueTcpDescriptorDigest;
    std::vector<uint64_t> queueTcpRawDesc;
    std::vector<uint64_t> queueTcpDir;
    std::vector<uint64_t> queueTcpSaddr;
    std::vector<uint64_t> queueTcpTaddr;
    std::vector<uint64_t> queueTcpTOffset;
    std::vector<uint64_t> queueTcpElemCount;
    std::vector<uint64_t> queueTcpDtype;
    std::vector<uint64_t> queueTcpLayoutKind;
    std::vector<uint64_t> queueTcpSwizzleMode;
    std::vector<uint64_t> queueTcpPacketMode;
    std::vector<uint64_t> queueTcpAtomSizeBytes;
    std::vector<uint64_t> queueTcpPacketPhaseMode;
    std::vector<uint64_t> queueTcpPackMode;
    std::vector<uint64_t> queueTcpTransposeEnable;
    std::vector<uint64_t> queueTcpSplitEnable;
    std::vector<uint64_t> queueTcpHalfSplitOffset;
    std::vector<uint64_t> queueTcpRepeatCount;
    std::vector<uint64_t> queueTcpSStride;
    std::vector<uint64_t> queueTcpAcceptedFault;
    std::vector<uint64_t> queueTcpSourceRange;
    std::vector<uint64_t> queueTcpDestRange;
    std::vector<uint64_t> queueTcpOwnership;
    LayoutRowCheckpointVectors queueTcpSmemLayoutRow;
    LayoutRowCheckpointVectors queueTcpTmemLayoutRow;
    std::vector<uint64_t> queueMmaPayloadPresent;
    std::vector<uint64_t> queueMmaDescriptorId;
    std::vector<uint64_t> queueMmaDescriptorDigest;
    std::vector<uint64_t> queueMmaRawDesc;
    std::vector<uint64_t> queueMmaShapeId;
    std::vector<uint64_t> queueMmaDotKind;
    std::vector<uint64_t> queueMmaAccMode;
    std::vector<uint64_t> queueMmaASource;
    std::vector<uint64_t> queueMmaBSource;
    std::vector<uint64_t> queueMmaASaddr;
    std::vector<uint64_t> queueMmaATaddr;
    std::vector<uint64_t> queueMmaAOffset;
    std::vector<uint64_t> queueMmaBSaddr;
    std::vector<uint64_t> queueMmaDTaddr;
    std::vector<uint64_t> queueMmaDOffset;
    std::vector<uint64_t> queueMmaStrideA;
    std::vector<uint64_t> queueMmaStrideB;
    std::vector<uint64_t> queueMmaStrideD;
    std::vector<uint64_t> queueMmaRowScalePtr;
    std::vector<uint64_t> queueMmaAScaleDesc;
    std::vector<uint64_t> queueMmaBScaleDesc;
    std::vector<uint64_t> queueMmaAcceptedFault;
    std::vector<uint64_t> queueMmaSourceRanges;
    std::vector<uint64_t> queueMmaDestRange;
    std::vector<uint64_t> queueMmaOwnership;
    LayoutRowCheckpointVectors queueMmaLayoutA;
    LayoutRowCheckpointVectors queueMmaLayoutB;
    LayoutRowCheckpointVectors queueMmaLayoutD;
    std::vector<uint64_t> replayGrantClass;
    std::vector<uint64_t> replayAttempt;
    std::vector<uint64_t> replayToken;
    std::vector<uint64_t> replayReason;
    std::vector<uint64_t> replayCount;
    std::vector<uint64_t> visibilityToken;
    std::vector<uint64_t> visibilityDigest;
    std::vector<uint64_t> visibilityDoneErr;

    paramIn(cp, "schedQueueRecordCount", queueRecordCount);
    arrayParamIn(cp, "schedQueueClass", queueClass);
    arrayParamIn(cp, "schedQueueAcceptId", queueAcceptId);
    arrayParamIn(cp, "schedQueueSlot", queueSlot);
    arrayParamIn(cp, "schedQueueToken", queueToken);
    arrayParamIn(cp, "schedQueueVisible", queueVisible);
    arrayParamIn(cp, "schedQueueAttempt", queueAttempt);
    arrayParamIn(cp, "schedQueueUopClass", queueUopClass);
    arrayParamIn(cp, "schedQueueGrantClass", queueGrantClass);
    arrayParamIn(cp, "schedQueueReady", queueReady);
    arrayParamIn(cp, "schedQueueBlockReason", queueBlockReason);
    arrayParamIn(cp, "schedQueueSourceDigest", queueSourceDigest);
    arrayParamIn(cp, "schedQueueDestDigest", queueDestDigest);
    arrayParamIn(cp, "schedQueueRegGroups", queueRegGroups);
    arrayParamIn(cp, "schedQueueDebugTid", queueDebugTid);
    arrayParamIn(cp, "schedQueueDebugSeqNum", queueDebugSeqNum);
    arrayParamIn(cp, "schedQueueDebugTokenBits", queueDebugTokenBits);
    arrayParamIn(cp, "schedQueueDebugDescriptorId", queueDebugDescriptorId);
    arrayParamIn(cp, "schedQueueDebugModuleId", queueDebugModuleId);
    arrayParamIn(cp, "schedQueueTcpPayloadPresent", queueTcpPayloadPresent);
    arrayParamIn(cp, "schedQueueTcpDescriptorId", queueTcpDescriptorId);
    arrayParamIn(cp, "schedQueueTcpDescriptorDigest",
                 queueTcpDescriptorDigest);
    arrayParamIn(cp, "schedQueueTcpRawDesc", queueTcpRawDesc);
    arrayParamIn(cp, "schedQueueTcpDir", queueTcpDir);
    arrayParamIn(cp, "schedQueueTcpSaddr", queueTcpSaddr);
    arrayParamIn(cp, "schedQueueTcpTaddr", queueTcpTaddr);
    arrayParamIn(cp, "schedQueueTcpTOffset", queueTcpTOffset);
    arrayParamIn(cp, "schedQueueTcpElemCount", queueTcpElemCount);
    arrayParamIn(cp, "schedQueueTcpDtype", queueTcpDtype);
    arrayParamIn(cp, "schedQueueTcpLayoutKind", queueTcpLayoutKind);
    arrayParamIn(cp, "schedQueueTcpSwizzleMode", queueTcpSwizzleMode);
    arrayParamIn(cp, "schedQueueTcpPacketMode", queueTcpPacketMode);
    arrayParamIn(cp, "schedQueueTcpAtomSizeBytes", queueTcpAtomSizeBytes);
    arrayParamIn(cp, "schedQueueTcpPacketPhaseMode",
                 queueTcpPacketPhaseMode);
    arrayParamIn(cp, "schedQueueTcpPackMode", queueTcpPackMode);
    arrayParamIn(cp, "schedQueueTcpTransposeEnable",
                 queueTcpTransposeEnable);
    arrayParamIn(cp, "schedQueueTcpSplitEnable", queueTcpSplitEnable);
    arrayParamIn(cp, "schedQueueTcpHalfSplitOffset",
                 queueTcpHalfSplitOffset);
    arrayParamIn(cp, "schedQueueTcpRepeatCount", queueTcpRepeatCount);
    arrayParamIn(cp, "schedQueueTcpSStride", queueTcpSStride);
    arrayParamIn(cp, "schedQueueTcpAcceptedFault", queueTcpAcceptedFault);
    arrayParamIn(cp, "schedQueueTcpSourceRange", queueTcpSourceRange);
    arrayParamIn(cp, "schedQueueTcpDestRange", queueTcpDestRange);
    arrayParamIn(cp, "schedQueueTcpOwnership", queueTcpOwnership);
    queueTcpSmemLayoutRow.unserialize(cp, "schedQueueTcpSmem");
    queueTcpTmemLayoutRow.unserialize(cp, "schedQueueTcpTmem");
    arrayParamIn(cp, "schedQueueMmaPayloadPresent", queueMmaPayloadPresent);
    arrayParamIn(cp, "schedQueueMmaDescriptorId", queueMmaDescriptorId);
    arrayParamIn(cp, "schedQueueMmaDescriptorDigest",
                 queueMmaDescriptorDigest);
    arrayParamIn(cp, "schedQueueMmaRawDesc", queueMmaRawDesc);
    arrayParamIn(cp, "schedQueueMmaShapeId", queueMmaShapeId);
    arrayParamIn(cp, "schedQueueMmaDotKind", queueMmaDotKind);
    arrayParamIn(cp, "schedQueueMmaAccMode", queueMmaAccMode);
    arrayParamIn(cp, "schedQueueMmaASource", queueMmaASource);
    arrayParamIn(cp, "schedQueueMmaBSource", queueMmaBSource);
    arrayParamIn(cp, "schedQueueMmaASaddr", queueMmaASaddr);
    arrayParamIn(cp, "schedQueueMmaATaddr", queueMmaATaddr);
    arrayParamIn(cp, "schedQueueMmaAOffset", queueMmaAOffset);
    arrayParamIn(cp, "schedQueueMmaBSaddr", queueMmaBSaddr);
    arrayParamIn(cp, "schedQueueMmaDTaddr", queueMmaDTaddr);
    arrayParamIn(cp, "schedQueueMmaDOffset", queueMmaDOffset);
    arrayParamIn(cp, "schedQueueMmaStrideA", queueMmaStrideA);
    arrayParamIn(cp, "schedQueueMmaStrideB", queueMmaStrideB);
    arrayParamIn(cp, "schedQueueMmaStrideD", queueMmaStrideD);
    arrayParamIn(cp, "schedQueueMmaRowScalePtr", queueMmaRowScalePtr);
    arrayParamIn(cp, "schedQueueMmaAScaleDesc", queueMmaAScaleDesc);
    arrayParamIn(cp, "schedQueueMmaBScaleDesc", queueMmaBScaleDesc);
    arrayParamIn(cp, "schedQueueMmaAcceptedFault",
                 queueMmaAcceptedFault);
    arrayParamIn(cp, "schedQueueMmaSourceRanges", queueMmaSourceRanges);
    arrayParamIn(cp, "schedQueueMmaDestRange", queueMmaDestRange);
    arrayParamIn(cp, "schedQueueMmaOwnership", queueMmaOwnership);
    queueMmaLayoutA.unserialize(cp, "schedQueueMmaLayoutA");
    queueMmaLayoutB.unserialize(cp, "schedQueueMmaLayoutB");
    queueMmaLayoutD.unserialize(cp, "schedQueueMmaLayoutD");
    paramIn(cp, "schedReplayRecordCount", replayRecordCount);
    arrayParamIn(cp, "schedReplayGrantClass", replayGrantClass);
    arrayParamIn(cp, "schedReplayAttempt", replayAttempt);
    arrayParamIn(cp, "schedReplayToken", replayToken);
    arrayParamIn(cp, "schedReplayReason", replayReason);
    arrayParamIn(cp, "schedReplayCount", replayCount);
    paramIn(cp, "schedVisibilityRecordCount", visibilityRecordCount);
    arrayParamIn(cp, "schedVisibilityToken", visibilityToken);
    arrayParamIn(cp, "schedVisibilityDigest", visibilityDigest);
    arrayParamIn(cp, "schedVisibilityDoneErr", visibilityDoneErr);
    paramIn(cp, "schedNextQueueSlot", nextQueueSlot);
    paramIn(cp, "schedNextAttemptId", nextAttemptId);
    paramIn(cp, "schedDeadlockWatchdog", deadlockWatchdog);

    fatal_if(queueClass.size() != queueRecordCount ||
             queueToken.size() != queueRecordCount ||
             queueAttempt.size() != queueRecordCount ||
             queueTcpPayloadPresent.size() != queueRecordCount ||
             queueMmaPayloadPresent.size() != queueRecordCount ||
             replayToken.size() != replayRecordCount ||
             visibilityToken.size() != visibilityRecordCount,
             "%s checkpoint scheduler vector length mismatch\n",
             schedulerName.c_str());
    const auto tcpPayloadCount = std::count_if(
        queueTcpPayloadPresent.begin(), queueTcpPayloadPresent.end(),
        [](const uint64_t present) { return present != 0; });
    fatal_if(queueTcpDescriptorId.size() != tcpPayloadCount ||
             queueTcpDescriptorDigest.size() != tcpPayloadCount ||
             queueTcpRawDesc.size() != tcpPayloadCount * tcpRawDescBytes ||
             queueTcpDir.size() != tcpPayloadCount ||
             queueTcpSaddr.size() != tcpPayloadCount ||
             queueTcpTaddr.size() != tcpPayloadCount ||
             queueTcpTOffset.size() != tcpPayloadCount ||
             queueTcpElemCount.size() != tcpPayloadCount ||
             queueTcpDtype.size() != tcpPayloadCount ||
             queueTcpLayoutKind.size() != tcpPayloadCount ||
             queueTcpSwizzleMode.size() != tcpPayloadCount ||
             queueTcpPacketMode.size() != tcpPayloadCount ||
             queueTcpAtomSizeBytes.size() != tcpPayloadCount ||
             queueTcpPacketPhaseMode.size() != tcpPayloadCount ||
             queueTcpPackMode.size() != tcpPayloadCount ||
             queueTcpTransposeEnable.size() != tcpPayloadCount ||
             queueTcpSplitEnable.size() != tcpPayloadCount ||
             queueTcpHalfSplitOffset.size() != tcpPayloadCount ||
             queueTcpRepeatCount.size() != tcpPayloadCount ||
             queueTcpSStride.size() != tcpPayloadCount ||
             queueTcpAcceptedFault.size() != tcpPayloadCount ||
             queueTcpSourceRange.size() != tcpPayloadCount ||
             queueTcpDestRange.size() != tcpPayloadCount ||
             queueTcpOwnership.size() != tcpPayloadCount ||
             !queueTcpSmemLayoutRow.sizeIs(tcpPayloadCount) ||
             !queueTcpTmemLayoutRow.sizeIs(tcpPayloadCount),
             "%s checkpoint scheduler TCP payload arrays mismatch\n",
             schedulerName.c_str());
    const auto mmaPayloadCount = std::count_if(
        queueMmaPayloadPresent.begin(), queueMmaPayloadPresent.end(),
        [](const uint64_t present) { return present != 0; });
    fatal_if(queueMmaDescriptorId.size() != mmaPayloadCount ||
             queueMmaDescriptorDigest.size() != mmaPayloadCount ||
             queueMmaRawDesc.size() != mmaPayloadCount * mmaRawDescBytes ||
             queueMmaShapeId.size() != mmaPayloadCount ||
             queueMmaDotKind.size() != mmaPayloadCount ||
             queueMmaAccMode.size() != mmaPayloadCount ||
             queueMmaASource.size() != mmaPayloadCount ||
             queueMmaBSource.size() != mmaPayloadCount ||
             queueMmaASaddr.size() != mmaPayloadCount ||
             queueMmaATaddr.size() != mmaPayloadCount ||
             queueMmaAOffset.size() != mmaPayloadCount ||
             queueMmaBSaddr.size() != mmaPayloadCount ||
             queueMmaDTaddr.size() != mmaPayloadCount ||
             queueMmaDOffset.size() != mmaPayloadCount ||
             queueMmaStrideA.size() != mmaPayloadCount ||
             queueMmaStrideB.size() != mmaPayloadCount ||
             queueMmaStrideD.size() != mmaPayloadCount ||
             queueMmaRowScalePtr.size() != mmaPayloadCount ||
             queueMmaAScaleDesc.size() != mmaPayloadCount ||
             queueMmaBScaleDesc.size() != mmaPayloadCount ||
             queueMmaAcceptedFault.size() != mmaPayloadCount ||
             queueMmaSourceRanges.size() != mmaPayloadCount ||
             queueMmaDestRange.size() != mmaPayloadCount ||
             queueMmaOwnership.size() != mmaPayloadCount ||
             !queueMmaLayoutA.sizeIs(mmaPayloadCount) ||
             !queueMmaLayoutB.sizeIs(mmaPayloadCount) ||
             !queueMmaLayoutD.sizeIs(mmaPayloadCount),
             "%s checkpoint scheduler MMA payload arrays mismatch\n",
             schedulerName.c_str());

    for (auto &queue : queues) {
        queue.clear();
    }
    for (auto &replays : replayQueues) {
        replays.clear();
    }
    visibilityQueue.clear();
    pendingReservations.clear();
    pendingCommit = CommitBundle{};

    std::size_t tcpPayloadIndex = 0;
    std::size_t mmaPayloadIndex = 0;
    for (std::size_t i = 0; i < queueRecordCount; ++i) {
        QueueRecord record;
        record.reservation.acceptId = queueAcceptId[i];
        record.reservation.provisionalToken.bits = queueToken[i];
        record.reservation.queueClass =
            static_cast<TensorUopClass>(queueClass[i]);
        record.reservation.queueSlot = queueSlot[i];
        record.reservation.creditHeld = true;
        record.reservation.state = TfeReservationState::Committed;
        record.uop.token.bits = queueToken[i];
        record.uop.uopClass = static_cast<TensorUopClass>(queueUopClass[i]);
        record.uop.preferredGrant = static_cast<GrantClass>(queueGrantClass[i]);
        record.uop.ready = queueReady[i] != 0;
        record.uop.notReadyReason =
            static_cast<SchedulerBlockReason>(queueBlockReason[i]);
        record.uop.sourceRanges = queueSourceDigest[i];
        record.uop.destRanges = queueDestDigest[i];
        record.uop.regGroups = queueRegGroups[i];
        record.uop.debugId.tid = queueDebugTid[i];
        record.uop.debugId.seqNum = queueDebugSeqNum[i];
        record.uop.debugId.tokenBits = queueDebugTokenBits[i];
        record.uop.debugId.descriptorId = queueDebugDescriptorId[i];
        record.uop.debugId.moduleId = queueDebugModuleId[i];
        if (queueTcpPayloadPresent[i] != 0) {
            TcpQueueEntry tcp;
            tcp.header = record.uop.header;
            tcp.token = record.uop.token;
            tcp.descriptorId = queueTcpDescriptorId[tcpPayloadIndex];
            tcp.descriptorDigest =
                queueTcpDescriptorDigest[tcpPayloadIndex];
            const auto raw_offset = tcpPayloadIndex * tcpRawDescBytes;
            for (std::size_t byte = 0; byte < tcpRawDescBytes; ++byte) {
                tcp.desc.rawDesc[byte] =
                    static_cast<uint8_t>(queueTcpRawDesc[raw_offset + byte]);
            }
            tcp.desc.dir = static_cast<TcpDirection>(
                queueTcpDir[tcpPayloadIndex]);
            tcp.desc.saddr =
                static_cast<uint32_t>(queueTcpSaddr[tcpPayloadIndex]);
            tcp.desc.taddr.bits =
                static_cast<uint32_t>(queueTcpTaddr[tcpPayloadIndex]);
            tcp.desc.tOffset =
                static_cast<uint32_t>(queueTcpTOffset[tcpPayloadIndex]);
            tcp.desc.elemCount =
                static_cast<uint16_t>(queueTcpElemCount[tcpPayloadIndex]);
            tcp.desc.dtype = static_cast<TcpDType>(
                queueTcpDtype[tcpPayloadIndex]);
            tcp.desc.layoutKind = static_cast<LayoutKind>(
                queueTcpLayoutKind[tcpPayloadIndex]);
            tcp.desc.swizzleMode = static_cast<SwizzleMode>(
                queueTcpSwizzleMode[tcpPayloadIndex]);
            tcp.desc.packetMode = static_cast<PacketMode>(
                queueTcpPacketMode[tcpPayloadIndex]);
            tcp.desc.atomSizeBytes =
                static_cast<uint16_t>(queueTcpAtomSizeBytes[tcpPayloadIndex]);
            tcp.desc.packetPhaseMode = static_cast<PacketPhaseMode>(
                queueTcpPacketPhaseMode[tcpPayloadIndex]);
            tcp.desc.packMode = static_cast<TcpPackMode>(
                queueTcpPackMode[tcpPayloadIndex]);
            tcp.desc.transposeEnable =
                queueTcpTransposeEnable[tcpPayloadIndex] != 0;
            tcp.desc.splitEnable =
                queueTcpSplitEnable[tcpPayloadIndex] != 0;
            tcp.desc.halfSplitOffset = static_cast<uint16_t>(
                queueTcpHalfSplitOffset[tcpPayloadIndex]);
            tcp.desc.repeatCount =
                static_cast<uint16_t>(queueTcpRepeatCount[tcpPayloadIndex]);
            tcp.desc.sStride =
                static_cast<uint32_t>(queueTcpSStride[tcpPayloadIndex]);
            tcp.desc.acceptedFault = static_cast<LpuErrorCode>(
                queueTcpAcceptedFault[tcpPayloadIndex]);
            tcp.desc.smemLayoutRow =
                queueTcpSmemLayoutRow.at(tcpPayloadIndex);
            tcp.desc.tmemLayoutRow =
                queueTcpTmemLayoutRow.at(tcpPayloadIndex);
            tcp.sourceRange = queueTcpSourceRange[tcpPayloadIndex];
            tcp.destRange = queueTcpDestRange[tcpPayloadIndex];
            tcp.ownership = static_cast<PayloadOwnership>(
                queueTcpOwnership[tcpPayloadIndex]);
            record.uop.payload = tcp;
            ++tcpPayloadIndex;
        }
        if (queueMmaPayloadPresent[i] != 0) {
            MmaQueueEntry mma;
            mma.header = record.uop.header;
            mma.token = record.uop.token;
            mma.descriptorId = queueMmaDescriptorId[mmaPayloadIndex];
            mma.descriptorDigest =
                queueMmaDescriptorDigest[mmaPayloadIndex];
            const auto raw_offset = mmaPayloadIndex * mmaRawDescBytes;
            for (std::size_t byte = 0; byte < mmaRawDescBytes; ++byte) {
                mma.desc.rawDesc[byte] =
                    static_cast<uint8_t>(queueMmaRawDesc[raw_offset + byte]);
            }
            mma.desc.shapeId =
                static_cast<uint16_t>(queueMmaShapeId[mmaPayloadIndex]);
            mma.desc.dotKind = static_cast<DotKind>(
                queueMmaDotKind[mmaPayloadIndex]);
            mma.desc.accMode = static_cast<MmaAccMode>(
                queueMmaAccMode[mmaPayloadIndex]);
            mma.desc.aSource = static_cast<TensorSpace>(
                queueMmaASource[mmaPayloadIndex]);
            mma.desc.bSource = static_cast<TensorSpace>(
                queueMmaBSource[mmaPayloadIndex]);
            mma.desc.aSaddr =
                static_cast<uint32_t>(queueMmaASaddr[mmaPayloadIndex]);
            mma.desc.aTaddr.bits =
                static_cast<uint32_t>(queueMmaATaddr[mmaPayloadIndex]);
            mma.desc.aOffset =
                static_cast<uint32_t>(queueMmaAOffset[mmaPayloadIndex]);
            mma.desc.bSaddr =
                static_cast<uint32_t>(queueMmaBSaddr[mmaPayloadIndex]);
            mma.desc.dTaddr.bits =
                static_cast<uint32_t>(queueMmaDTaddr[mmaPayloadIndex]);
            mma.desc.dOffset =
                static_cast<uint32_t>(queueMmaDOffset[mmaPayloadIndex]);
            mma.desc.strideA =
                static_cast<uint32_t>(queueMmaStrideA[mmaPayloadIndex]);
            mma.desc.strideB =
                static_cast<uint32_t>(queueMmaStrideB[mmaPayloadIndex]);
            mma.desc.strideD =
                static_cast<uint32_t>(queueMmaStrideD[mmaPayloadIndex]);
            mma.desc.layoutA = queueMmaLayoutA.at(mmaPayloadIndex);
            mma.desc.layoutB = queueMmaLayoutB.at(mmaPayloadIndex);
            mma.desc.layoutD = queueMmaLayoutD.at(mmaPayloadIndex);
            mma.desc.rowScalePtr =
                static_cast<uint32_t>(queueMmaRowScalePtr[mmaPayloadIndex]);
            mma.desc.aScaleDesc =
                static_cast<uint32_t>(queueMmaAScaleDesc[mmaPayloadIndex]);
            mma.desc.bScaleDesc =
                static_cast<uint32_t>(queueMmaBScaleDesc[mmaPayloadIndex]);
            mma.desc.acceptedFault = static_cast<LpuErrorCode>(
                queueMmaAcceptedFault[mmaPayloadIndex]);
            mma.sourceRanges = queueMmaSourceRanges[mmaPayloadIndex];
            mma.destRange = queueMmaDestRange[mmaPayloadIndex];
            mma.ownership = static_cast<PayloadOwnership>(
                queueMmaOwnership[mmaPayloadIndex]);
            record.uop.payload = mma;
            ++mmaPayloadIndex;
        }
        record.visible = queueVisible[i] != 0;
        record.attemptId = queueAttempt[i];
        fatal_if(!validQueueClass(record.reservation.queueClass) ||
                 !record.uop.token.validBits(),
                 "%s restored malformed scheduler queue record %zu\n",
                 schedulerName.c_str(), i);
        queues[queueIndex(record.reservation.queueClass)].push_back(record);
    }

    for (std::size_t i = 0; i < replayRecordCount; ++i) {
        ReplayRecord record;
        record.grantClass = static_cast<GrantClass>(replayGrantClass[i]);
        record.attemptId = replayAttempt[i];
        record.token.bits = replayToken[i];
        record.reason = static_cast<SchedulerBlockReason>(replayReason[i]);
        record.replayCount = replayCount[i];
        replayQueues[grantIndex(record.grantClass)].push_back(record);
    }

    for (std::size_t i = 0; i < visibilityRecordCount; ++i) {
        VisibilityWork work;
        work.token.bits = visibilityToken[i];
        work.rangeDigest = visibilityDigest[i];
        work.doneErr = visibilityDoneErr[i] != 0;
        visibilityQueue.push_back(work);
    }
    refreshQueueDepthStats();
}

} // namespace gem5::lpu
