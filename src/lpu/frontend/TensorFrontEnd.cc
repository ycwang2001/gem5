#include "lpu/frontend/TensorFrontEnd.hh"

#include <cassert>
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "base/trace.hh"
#include "base/logging.hh"
#include "debug/LpuTFE.hh"
#include "lpu/mem/SmemSubsystem.hh"
#include "lpu/mem/TmemSubsystem.hh"
#include "lpu/mma/shape_template.hh"
#include "lpu/sched/TensorScheduler.hh"
#include "sim/core.hh"

namespace gem5::lpu
{

namespace
{

constexpr uint64_t tcpDescriptorSize = 32;
constexpr uint64_t dmaDescriptorSize = 32;
constexpr uint64_t ldstDescriptorSize = 32;
constexpr uint64_t mmaBaseDescriptorSize = 64;
constexpr uint64_t mmaExtendedDescriptorSize = 96;
constexpr uint64_t descriptorAlignment = 32;
constexpr uint8_t dmaDescriptorType = 0x01;
constexpr uint8_t dmaDescriptorVersion = 0x01;
constexpr uint8_t tcpDescriptorType = 0x02;
constexpr uint8_t tcpDescriptorVersion = 0x01;
constexpr uint32_t tcpFlagsReservedMask = 0xffffff00U;
constexpr uint8_t ldstDescriptorType = 0x04;
constexpr uint8_t ldstDescriptorVersion = 0x01;
constexpr uint32_t ldstFlagsReservedMask = 0xfffffff8U;
constexpr uint8_t mmaDescriptorType = 0x10;
constexpr uint8_t mmaDescriptorVersion = 0x01;
constexpr uint32_t mmaOperandBytes = 512;
constexpr uint16_t ldstVlenBytes = 256;

uint32_t
loadLe32(const std::vector<uint8_t> &bytes, std::size_t offset)
{
    return static_cast<uint32_t>(bytes[offset]) |
        (static_cast<uint32_t>(bytes[offset + 1]) << 8) |
        (static_cast<uint32_t>(bytes[offset + 2]) << 16) |
        (static_cast<uint32_t>(bytes[offset + 3]) << 24);
}

uint16_t
low16(uint32_t value)
{
    return static_cast<uint16_t>(value & 0xffff);
}

uint8_t
byteAt(uint32_t value, unsigned shift)
{
    return static_cast<uint8_t>((value >> shift) & 0xff);
}

uint16_t
tcpBytesPerElement(uint8_t dtype)
{
    switch (dtype) {
      case static_cast<uint8_t>(TcpDType::U8):
        return 1;
      case static_cast<uint8_t>(TcpDType::U16):
        return 2;
      case static_cast<uint8_t>(TcpDType::U32):
        return 4;
      case static_cast<uint8_t>(TcpDType::U64):
        return 8;
      default:
        return 0;
    }
}

} // namespace

TensorFrontEnd::TensorFrontEnd(
    const std::string &name, CompletionTable &completion_table,
    TensorScheduler &tensor_scheduler, SmemSubsystem &smem_subsystem,
    RegGroupScoreboard &reg_group_scoreboard,
    uint64_t tcp_queue_entries)
    : frontendName(name),
      completionTable(completion_table),
      scheduler(tensor_scheduler),
      smem(smem_subsystem),
      regGroups(reg_group_scoreboard)
{
    for (uint64_t slot = 0; slot < tcp_queue_entries; ++slot) {
        freeTcpQueueSlots.push_back(static_cast<uint16_t>(slot + 1));
    }
}

void
TensorFrontEnd::setSharedStats(LpuStatsRoot *stats_root)
{
    sharedStats = stats_root;
}

DmaQueueEntry
TensorFrontEnd::makeDmaQueueEntry(
    const TensorFrontEndDmaReq &req,
    const TfeAcceptBundle &bundle) const
{
    DmaQueueEntry::DescriptorSnapshot parsed;
    LpuErrorCode error = LpuErrorCode::None;
    fatal_if(!parseDmaDescriptor(bundle.descriptorSnapshot.bytes, parsed,
                                 error),
             "%s accepted invalid DMA descriptor snapshot %#llx error=%u\n",
             frontendName.c_str(),
             static_cast<unsigned long long>(
                 bundle.descriptorSnapshot.descPtr),
             static_cast<unsigned>(error));

    DmaQueueEntry entry;
    entry.header = req.header;
    entry.header.sourceModule = "TensorFrontEnd";
    entry.header.destModule = "TensorScheduler";
    entry.header.lifetime = PayloadLifetime::UntilTerminal;
    entry.header.ownership = PayloadOwnership::CopiedBytes;
    entry.header.copyMovePolicy = "copy-dma-descriptor-snapshot";
    entry.header.debugId = bundle.completion.debugId;
    entry.token = bundle.completion.provisionalToken;
    entry.descriptorId = bundle.descriptorSnapshot.descPtr;
    entry.descriptorDigest = bundle.descriptorSnapshot.digest;
    entry.desc = parsed;
    entry.ownership = PayloadOwnership::CopiedBytes;
    return entry;
}

TcpQueueEntry
TensorFrontEnd::makeTcpQueueEntry(
    const TensorFrontEndTcpReq &req,
    const TfeAcceptBundle &bundle) const
{
    const auto &parsed = bundle.descriptorSnapshot.parsed;
    TcpQueueEntry entry;
    entry.header = req.header;
    entry.header.sourceModule = "TensorFrontEnd";
    entry.header.destModule = "TensorScheduler";
    entry.header.lifetime = PayloadLifetime::UntilTerminal;
    entry.header.ownership = PayloadOwnership::CopiedBytes;
    entry.header.copyMovePolicy = "copy-tcp-descriptor-snapshot";
    entry.header.debugId = bundle.completion.debugId;
    entry.token = bundle.completion.provisionalToken;
    entry.descriptorId = bundle.descriptorSnapshot.descPtr;
    entry.descriptorDigest = bundle.descriptorSnapshot.digest;
    entry.ownership = PayloadOwnership::CopiedBytes;
    std::copy_n(bundle.descriptorSnapshot.bytes.begin(),
                std::min<std::size_t>(
                    bundle.descriptorSnapshot.bytes.size(),
                    entry.desc.rawDesc.size()),
                entry.desc.rawDesc.begin());
    entry.desc.dir = parsed.dir == 0 ?
        TcpDirection::SmemToTmem : TcpDirection::TmemToSmem;
    entry.desc.saddr = parsed.saddr;
    entry.desc.taddr = TAddr{parsed.taddr};
    entry.desc.tOffset = parsed.tOffset;
    entry.desc.elemCount = parsed.elemCount;
    entry.desc.dtype = static_cast<TcpDType>(parsed.dtype);
    entry.desc.layoutKind = parsed.layout == 0 ?
        LayoutKind::Normal : LayoutKind::RightRowChunkSwizzled;
    entry.desc.swizzleMode = static_cast<SwizzleMode>(
        (parsed.flags >> 4) & 0xf);
    entry.desc.packetMode = entry.desc.swizzleMode == SwizzleMode::Linear ?
        PacketMode::Linear : PacketMode::Packet256B;
    entry.desc.packetPhaseMode = PacketPhaseMode::None;
    entry.desc.atomSizeBytes = entry.desc.swizzleMode == SwizzleMode::Linear ?
        1 : 16;
    entry.desc.packMode = static_cast<TcpPackMode>(parsed.flags & 0x3);
    entry.desc.transposeEnable = (parsed.flags & 0x8) != 0;
    entry.desc.splitEnable = (parsed.flags & 0x4) != 0;
    entry.desc.halfSplitOffset = parsed.halfSplitOffset;
    entry.desc.repeatCount = parsed.repeatCount;
    entry.desc.sStride = parsed.sStride;
    entry.desc.smemLayoutRow = entry.desc.swizzleMode == SwizzleMode::Linear ?
        smemLinearLayoutRow() :
        smemPower2Xor16LayoutRow(
            static_cast<uint16_t>(std::min<uint32_t>(
                256, std::max<uint32_t>(16, parsed.elemCount))),
            parsed.sStride == 0 ? 256 : parsed.sStride);
    entry.desc.tmemLayoutRow = tmemLinearLayoutRow();
    return entry;
}

MmaQueueEntry
TensorFrontEnd::makeMmaQueueEntry(
    const TensorFrontEndMmaReq &req,
    const TfeAcceptBundle &bundle) const
{
    MmaDescriptorSnapshot parsed;
    LpuErrorCode error = LpuErrorCode::None;
    fatal_if(!parseMmaDescriptor(bundle.descriptorSnapshot.bytes, parsed,
                                 error),
             "%s accepted invalid MMA descriptor snapshot %#llx error=%u\n",
             frontendName.c_str(),
             static_cast<unsigned long long>(
                 bundle.descriptorSnapshot.descPtr),
             static_cast<unsigned>(error));

    MmaQueueEntry entry;
    entry.header = req.header;
    entry.header.sourceModule = "TensorFrontEnd";
    entry.header.destModule = "TensorScheduler";
    entry.header.lifetime = PayloadLifetime::UntilTerminal;
    entry.header.ownership = PayloadOwnership::CopiedBytes;
    entry.header.copyMovePolicy = "copy-mma-descriptor-snapshot";
    entry.header.debugId = bundle.completion.debugId;
    entry.token = bundle.completion.provisionalToken;
    entry.descriptorId = bundle.descriptorSnapshot.descPtr;
    entry.descriptorDigest = bundle.descriptorSnapshot.digest;
    entry.ownership = PayloadOwnership::CopiedBytes;
    entry.desc = parsed;
    return entry;
}

LdstQueueEntry
TensorFrontEnd::makeLdstQueueEntry(
    const TensorFrontEndLdstReq &req,
    const TfeAcceptBundle &bundle) const
{
    LdstQueueEntry::DescriptorSnapshot parsed;
    LpuErrorCode error = LpuErrorCode::None;
    fatal_if(!parseLdstDescriptor(bundle.descriptorSnapshot.bytes, parsed,
                                  error),
             "%s accepted invalid LDST descriptor snapshot %#llx error=%u\n",
             frontendName.c_str(),
             static_cast<unsigned long long>(
                 bundle.descriptorSnapshot.descPtr),
             static_cast<unsigned>(error));

    VrfPayloadSchema schema;
    TensorLdstRegSpec reg_spec;
    fatal_if(!makeLdstVrfSchema(req, parsed, schema, reg_spec, error),
             "%s accepted invalid LDST VRF schema desc=%#llx error=%u\n",
             frontendName.c_str(),
             static_cast<unsigned long long>(
                 bundle.descriptorSnapshot.descPtr),
             static_cast<unsigned>(error));

    LdstQueueEntry entry;
    entry.header = req.header;
    entry.header.sourceModule = "TensorFrontEnd";
    entry.header.destModule = "TensorScheduler";
    entry.header.lifetime = PayloadLifetime::UntilTerminal;
    entry.header.ownership = PayloadOwnership::CopiedBytes;
    entry.header.copyMovePolicy = "copy-ldst-descriptor-snapshot";
    entry.header.debugId = bundle.completion.debugId;
    entry.token = bundle.completion.provisionalToken;
    entry.descriptorId = bundle.descriptorSnapshot.descPtr;
    entry.desc = parsed;
    entry.desc.dir = req.opcode == XtmOpcode::Tst ?
        LdstDirection::VrfToTmem : LdstDirection::TmemToVrf;
    entry.vrfSchema = schema;
    entry.reservation = bundle.regGroup;
    entry.tmemRange = bundle.completion.rangeDigest;
    return entry;
}

NormalizedTensorUop
TensorFrontEnd::makeDmaUop(
    const TensorFrontEndDmaReq &req,
    const TfeAcceptBundle &bundle) const
{
    NormalizedTensorUop uop;
    uop.header = req.header;
    uop.header.sourceModule = "TensorFrontEnd";
    uop.header.destModule = "TensorScheduler";
    uop.header.ownership = PayloadOwnership::CopiedBytes;
    uop.header.copyMovePolicy = "copy-dma-uop";
    uop.header.debugId = bundle.completion.debugId;
    uop.token = bundle.completion.provisionalToken;
    uop.descriptorId = bundle.descriptorSnapshot.descPtr;
    uop.uopClass = TensorUopClass::Dma;
    uop.preferredGrant = GrantClass::DmaIssue;
    uop.payload = makeDmaQueueEntry(req, bundle);
    uop.sourceRanges = bundle.completion.rangeDigest;
    uop.destRanges = bundle.completion.rangeDigest;
    uop.ready = true;
    uop.debugId = bundle.completion.debugId;
    return uop;
}

NormalizedTensorUop
TensorFrontEnd::makeTcpUop(
    const TensorFrontEndTcpReq &req,
    const TfeAcceptBundle &bundle) const
{
    NormalizedTensorUop uop;
    uop.header = req.header;
    uop.header.sourceModule = "TensorFrontEnd";
    uop.header.destModule = "TensorScheduler";
    uop.header.ownership = PayloadOwnership::CopiedBytes;
    uop.header.copyMovePolicy = "copy-tcp-uop";
    uop.header.debugId = bundle.completion.debugId;
    uop.token = bundle.completion.provisionalToken;
    uop.descriptorId = bundle.descriptorSnapshot.descPtr;
    uop.uopClass = TensorUopClass::Tcp;
    uop.preferredGrant = GrantClass::TcpIssue;
    uop.payload = makeTcpQueueEntry(req, bundle);
    uop.sourceRanges = bundle.completion.rangeDigest;
    uop.destRanges = bundle.completion.rangeDigest;
    uop.ready = true;
    uop.debugId = bundle.completion.debugId;
    return uop;
}

NormalizedTensorUop
TensorFrontEnd::makeMmaUop(
    const TensorFrontEndMmaReq &req,
    const TfeAcceptBundle &bundle) const
{
    NormalizedTensorUop uop;
    uop.header = req.header;
    uop.header.sourceModule = "TensorFrontEnd";
    uop.header.destModule = "TensorScheduler";
    uop.header.ownership = PayloadOwnership::CopiedBytes;
    uop.header.copyMovePolicy = "copy-mma-uop";
    uop.header.debugId = bundle.completion.debugId;
    uop.token = bundle.completion.provisionalToken;
    uop.descriptorId = bundle.descriptorSnapshot.descPtr;
    uop.uopClass = TensorUopClass::Mma;
    uop.preferredGrant = GrantClass::MmaArray;
    uop.payload = makeMmaQueueEntry(req, bundle);
    uop.sourceRanges = bundle.completion.rangeDigest;
    uop.destRanges = bundle.completion.rangeDigest;
    uop.ready = true;
    uop.debugId = bundle.completion.debugId;
    return uop;
}

NormalizedTensorUop
TensorFrontEnd::makeLdstUop(
    const TensorFrontEndLdstReq &req,
    const TfeAcceptBundle &bundle) const
{
    NormalizedTensorUop uop;
    uop.header = req.header;
    uop.header.sourceModule = "TensorFrontEnd";
    uop.header.destModule = "TensorScheduler";
    uop.header.ownership = PayloadOwnership::CopiedBytes;
    uop.header.copyMovePolicy = "copy-ldst-uop";
    uop.header.debugId = bundle.completion.debugId;
    uop.token = bundle.completion.provisionalToken;
    uop.descriptorId = bundle.descriptorSnapshot.descPtr;
    uop.uopClass = TensorUopClass::Ldst;
    uop.preferredGrant = GrantClass::LdstIssue;
    uop.payload = makeLdstQueueEntry(req, bundle);
    uop.sourceRanges = bundle.completion.rangeDigest;
    uop.destRanges = bundle.completion.rangeDigest;
    uop.regGroups = bundle.regGroup.coverage.bits;
    uop.ready = true;
    uop.debugId = bundle.completion.debugId;
    return uop;
}

bool
TensorFrontEnd::enqueueDmaSchedulerReservation(
    const TensorFrontEndDmaReq &req, TfeAcceptBundle &bundle)
{
    SchedulerCommitAcceptReq commit_req;
    commit_req.header = req.header;
    commit_req.header.sourceModule = "TensorFrontEnd";
    commit_req.header.destModule = "TensorScheduler";
    commit_req.reservation.acceptId = bundle.tcpQueue.acceptId;
    commit_req.reservation.provisionalToken =
        bundle.tcpQueue.provisionalToken;
    commit_req.reservation.queueClass = TensorUopClass::Dma;
    commit_req.reservation.queueSlot = bundle.tcpQueue.queueSlot;
    commit_req.reservation.creditHeld = bundle.tcpQueue.creditHeld;
    commit_req.reservation.state = bundle.tcpQueue.state;
    commit_req.reservation.debugId = bundle.tcpQueue.debugId;
    commit_req.uop = makeDmaUop(req, bundle);
    commit_req.debugId = bundle.tcpQueue.debugId;
    const auto commit_resp = scheduler.commitAccept(commit_req);
    if (commit_resp.status != LpuStatus::Accept) {
        return false;
    }
    if (sharedStats != nullptr) {
        sharedStats->recordUopAccept(
            commit_req.uop, static_cast<uint32_t>(pendingTcpPublishes.size()));
    }
    return true;
}

bool
TensorFrontEnd::enqueueTcpSchedulerReservation(
    const TensorFrontEndTcpReq &req, TfeAcceptBundle &bundle)
{
    SchedulerCommitAcceptReq commit_req;
    commit_req.header = req.header;
    commit_req.header.sourceModule = "TensorFrontEnd";
    commit_req.header.destModule = "TensorScheduler";
    commit_req.reservation.acceptId = bundle.tcpQueue.acceptId;
    commit_req.reservation.provisionalToken =
        bundle.tcpQueue.provisionalToken;
    commit_req.reservation.queueClass = TensorUopClass::Tcp;
    commit_req.reservation.queueSlot = bundle.tcpQueue.queueSlot;
    commit_req.reservation.creditHeld = bundle.tcpQueue.creditHeld;
    commit_req.reservation.state = bundle.tcpQueue.state;
    commit_req.reservation.debugId = bundle.tcpQueue.debugId;
    commit_req.uop = makeTcpUop(req, bundle);
    commit_req.debugId = bundle.tcpQueue.debugId;
    const auto commit_resp = scheduler.commitAccept(commit_req);
    if (commit_resp.status != LpuStatus::Accept) {
        return false;
    }
    if (sharedStats != nullptr) {
        sharedStats->recordUopAccept(
            commit_req.uop, static_cast<uint32_t>(pendingTcpPublishes.size()));
    }
    return true;
}

bool
TensorFrontEnd::enqueueMmaSchedulerReservation(
    const TensorFrontEndMmaReq &req, TfeAcceptBundle &bundle)
{
    SchedulerCommitAcceptReq commit_req;
    commit_req.header = req.header;
    commit_req.header.sourceModule = "TensorFrontEnd";
    commit_req.header.destModule = "TensorScheduler";
    commit_req.reservation.acceptId = bundle.tcpQueue.acceptId;
    commit_req.reservation.provisionalToken =
        bundle.tcpQueue.provisionalToken;
    commit_req.reservation.queueClass = TensorUopClass::Mma;
    commit_req.reservation.queueSlot = bundle.tcpQueue.queueSlot;
    commit_req.reservation.creditHeld = bundle.tcpQueue.creditHeld;
    commit_req.reservation.state = bundle.tcpQueue.state;
    commit_req.reservation.debugId = bundle.tcpQueue.debugId;
    commit_req.uop = makeMmaUop(req, bundle);
    commit_req.debugId = bundle.tcpQueue.debugId;
    const auto commit_resp = scheduler.commitAccept(commit_req);
    if (commit_resp.status != LpuStatus::Accept) {
        return false;
    }
    if (sharedStats != nullptr) {
        sharedStats->recordUopAccept(
            commit_req.uop, static_cast<uint32_t>(pendingTcpPublishes.size()));
    }
    return true;
}

bool
TensorFrontEnd::enqueueLdstSchedulerReservation(
    const TensorFrontEndLdstReq &req, TfeAcceptBundle &bundle)
{
    SchedulerCommitAcceptReq commit_req;
    commit_req.header = req.header;
    commit_req.header.sourceModule = "TensorFrontEnd";
    commit_req.header.destModule = "TensorScheduler";
    commit_req.reservation.acceptId = bundle.tcpQueue.acceptId;
    commit_req.reservation.provisionalToken =
        bundle.tcpQueue.provisionalToken;
    commit_req.reservation.queueClass = TensorUopClass::Ldst;
    commit_req.reservation.queueSlot = bundle.tcpQueue.queueSlot;
    commit_req.reservation.creditHeld = bundle.tcpQueue.creditHeld;
    commit_req.reservation.state = bundle.tcpQueue.state;
    commit_req.reservation.debugId = bundle.tcpQueue.debugId;
    commit_req.uop = makeLdstUop(req, bundle);
    commit_req.debugId = bundle.tcpQueue.debugId;
    const auto commit_resp = scheduler.commitAccept(commit_req);
    if (commit_resp.status != LpuStatus::Accept) {
        return false;
    }
    if (sharedStats != nullptr) {
        sharedStats->recordUopAccept(
            commit_req.uop, static_cast<uint32_t>(pendingTcpPublishes.size()));
    }
    return true;
}

bool
TensorFrontEnd::publishDmaSchedulerReservation(
    const TensorFrontEndDmaReq &req, const TfeAcceptBundle &bundle,
    Token published_token)
{
    SchedulerReleaseAfterPublishReq publish_req;
    publish_req.header = req.header;
    publish_req.header.sourceModule = "TensorFrontEnd";
    publish_req.header.destModule = "TensorScheduler";
    publish_req.reservation.acceptId = bundle.tcpQueue.acceptId;
    publish_req.reservation.provisionalToken =
        bundle.tcpQueue.provisionalToken;
    publish_req.reservation.queueClass = TensorUopClass::Dma;
    publish_req.reservation.queueSlot = bundle.tcpQueue.queueSlot;
    publish_req.reservation.creditHeld = bundle.tcpQueue.creditHeld;
    publish_req.reservation.state = bundle.tcpQueue.state;
    publish_req.reservation.debugId = bundle.tcpQueue.debugId;
    publish_req.publishedToken = published_token;
    publish_req.debugId = bundle.tcpQueue.debugId;
    return scheduler.releaseAfterTokenPublish(publish_req).status ==
        LpuStatus::Accept;
}

bool
TensorFrontEnd::publishTcpSchedulerReservation(
    const TensorFrontEndTcpReq &req, const TfeAcceptBundle &bundle,
    Token published_token)
{
    SchedulerReleaseAfterPublishReq publish_req;
    publish_req.header = req.header;
    publish_req.header.sourceModule = "TensorFrontEnd";
    publish_req.header.destModule = "TensorScheduler";
    publish_req.reservation.acceptId = bundle.tcpQueue.acceptId;
    publish_req.reservation.provisionalToken =
        bundle.tcpQueue.provisionalToken;
    publish_req.reservation.queueClass = TensorUopClass::Tcp;
    publish_req.reservation.queueSlot = bundle.tcpQueue.queueSlot;
    publish_req.reservation.creditHeld = bundle.tcpQueue.creditHeld;
    publish_req.reservation.state = bundle.tcpQueue.state;
    publish_req.reservation.debugId = bundle.tcpQueue.debugId;
    publish_req.publishedToken = published_token;
    publish_req.debugId = bundle.tcpQueue.debugId;
    return scheduler.releaseAfterTokenPublish(publish_req).status ==
        LpuStatus::Accept;
}

bool
TensorFrontEnd::publishMmaSchedulerReservation(
    const TensorFrontEndMmaReq &req, const TfeAcceptBundle &bundle,
    Token published_token)
{
    SchedulerReleaseAfterPublishReq publish_req;
    publish_req.header = req.header;
    publish_req.header.sourceModule = "TensorFrontEnd";
    publish_req.header.destModule = "TensorScheduler";
    publish_req.reservation.acceptId = bundle.tcpQueue.acceptId;
    publish_req.reservation.provisionalToken =
        bundle.tcpQueue.provisionalToken;
    publish_req.reservation.queueClass = TensorUopClass::Mma;
    publish_req.reservation.queueSlot = bundle.tcpQueue.queueSlot;
    publish_req.reservation.creditHeld = bundle.tcpQueue.creditHeld;
    publish_req.reservation.state = bundle.tcpQueue.state;
    publish_req.reservation.debugId = bundle.tcpQueue.debugId;
    publish_req.publishedToken = published_token;
    publish_req.debugId = bundle.tcpQueue.debugId;
    return scheduler.releaseAfterTokenPublish(publish_req).status ==
        LpuStatus::Accept;
}

bool
TensorFrontEnd::publishLdstSchedulerReservation(
    const TensorFrontEndLdstReq &req, const TfeAcceptBundle &bundle,
    Token published_token)
{
    SchedulerReleaseAfterPublishReq publish_req;
    publish_req.header = req.header;
    publish_req.header.sourceModule = "TensorFrontEnd";
    publish_req.header.destModule = "TensorScheduler";
    publish_req.reservation.acceptId = bundle.tcpQueue.acceptId;
    publish_req.reservation.provisionalToken =
        bundle.tcpQueue.provisionalToken;
    publish_req.reservation.queueClass = TensorUopClass::Ldst;
    publish_req.reservation.queueSlot = bundle.tcpQueue.queueSlot;
    publish_req.reservation.creditHeld = bundle.tcpQueue.creditHeld;
    publish_req.reservation.state = bundle.tcpQueue.state;
    publish_req.reservation.debugId = bundle.tcpQueue.debugId;
    publish_req.publishedToken = published_token;
    publish_req.debugId = bundle.tcpQueue.debugId;
    return scheduler.releaseAfterTokenPublish(publish_req).status ==
        LpuStatus::Accept;
}

TfeAcceptId
TensorFrontEnd::acceptIdFor(const RobKey &rob_key) const
{
    const uint64_t tid_part = static_cast<uint64_t>(rob_key.tid + 1) << 56;
    const uint64_t seq_part = static_cast<uint64_t>(rob_key.seqNum);
    const uint64_t accept_id = tid_part ^ seq_part;
    return accept_id == 0 ? 1 : accept_id;
}

CompletionReserveReq
TensorFrontEnd::makeReserveReq(
    const TensorFrontEndDmaReq &req, TfeAcceptId accept_id,
    const DescriptorSnapshot &snapshot) const
{
    CompletionReserveReq reserve_req;
    reserve_req.header = req.header;
    reserve_req.header.sourceModule = "TensorFrontEnd";
    reserve_req.header.destModule = "CompletionTable";
    reserve_req.header.debugId.descriptorId = req.o3.descriptorWord;
    reserve_req.acceptId = accept_id;
    reserve_req.robKey = req.robKey;
    reserve_req.engine = req.engine;
    reserve_req.resourceMask = req.resourceMask;
    reserve_req.visibilityReleaseMask = req.visibilityReleaseMask;
    reserve_req.reuseReleaseMask = req.reuseReleaseMask;
    reserve_req.descriptorSnapshotRef = req.descriptorSnapshotRef;
    reserve_req.descriptorSnapshotRef.typedHandle = snapshot.descPtr;
    reserve_req.descriptorSnapshotRef.ownedBytes = snapshot.bytes;
    reserve_req.descriptorSnapshotRef.typedPayloadKind =
        static_cast<uint32_t>(snapshot.parsed.type);
    return reserve_req;
}

CompletionReserveReq
TensorFrontEnd::makeReserveReq(
    const TensorFrontEndTcpReq &req, TfeAcceptId accept_id,
    const DescriptorSnapshot &snapshot) const
{
    CompletionReserveReq reserve_req;
    reserve_req.header = req.header;
    reserve_req.header.sourceModule = "TensorFrontEnd";
    reserve_req.header.destModule = "CompletionTable";
    reserve_req.header.debugId.descriptorId = req.o3.descriptorWord;
    reserve_req.acceptId = accept_id;
    reserve_req.robKey = req.robKey;
    reserve_req.engine = req.engine;
    reserve_req.resourceMask = req.resourceMask;
    reserve_req.visibilityReleaseMask = req.visibilityReleaseMask;
    reserve_req.reuseReleaseMask = req.reuseReleaseMask;
    reserve_req.descriptorSnapshotRef = req.descriptorSnapshotRef;
    reserve_req.descriptorSnapshotRef.typedHandle = snapshot.descPtr;
    reserve_req.descriptorSnapshotRef.ownedBytes = snapshot.bytes;
    reserve_req.descriptorSnapshotRef.typedPayloadKind =
        static_cast<uint32_t>(snapshot.parsed.type);
    return reserve_req;
}

CompletionReserveReq
TensorFrontEnd::makeReserveReq(
    const TensorFrontEndMmaReq &req, TfeAcceptId accept_id,
    const DescriptorSnapshot &snapshot) const
{
    CompletionReserveReq reserve_req;
    reserve_req.header = req.header;
    reserve_req.header.sourceModule = "TensorFrontEnd";
    reserve_req.header.destModule = "CompletionTable";
    reserve_req.header.debugId.descriptorId = req.o3.descriptorWord;
    reserve_req.acceptId = accept_id;
    reserve_req.robKey = req.robKey;
    reserve_req.engine = req.engine;
    reserve_req.resourceMask = req.resourceMask;
    reserve_req.visibilityReleaseMask = req.visibilityReleaseMask;
    reserve_req.reuseReleaseMask = req.reuseReleaseMask;
    reserve_req.descriptorSnapshotRef = req.descriptorSnapshotRef;
    reserve_req.descriptorSnapshotRef.typedHandle = snapshot.descPtr;
    reserve_req.descriptorSnapshotRef.ownedBytes = snapshot.bytes;
    reserve_req.descriptorSnapshotRef.typedPayloadKind =
        static_cast<uint32_t>(snapshot.parsed.type);
    return reserve_req;
}

CompletionReserveReq
TensorFrontEnd::makeReserveReq(
    const TensorFrontEndLdstReq &req, TfeAcceptId accept_id,
    const DescriptorSnapshot &snapshot) const
{
    CompletionReserveReq reserve_req;
    reserve_req.header = req.header;
    reserve_req.header.sourceModule = "TensorFrontEnd";
    reserve_req.header.destModule = "CompletionTable";
    reserve_req.header.debugId.descriptorId = req.o3.descriptorWord;
    reserve_req.acceptId = accept_id;
    reserve_req.robKey = req.robKey;
    reserve_req.engine = req.engine;
    reserve_req.resourceMask = req.resourceMask;
    reserve_req.visibilityReleaseMask = req.visibilityReleaseMask;
    reserve_req.reuseReleaseMask = req.reuseReleaseMask;
    reserve_req.descriptorSnapshotRef = req.descriptorSnapshotRef;
    reserve_req.descriptorSnapshotRef.typedHandle = snapshot.descPtr;
    reserve_req.descriptorSnapshotRef.ownedBytes = snapshot.bytes;
    reserve_req.descriptorSnapshotRef.typedPayloadKind =
        static_cast<uint32_t>(snapshot.parsed.type);
    return reserve_req;
}

CompletionCommitAcceptReq
TensorFrontEnd::makeCommitReq(
    const TensorFrontEndDmaReq &req,
    const TfeAcceptBundle &bundle) const
{
    CompletionCommitAcceptReq commit_req;
    commit_req.header = req.header;
    commit_req.header.sourceModule = "TensorFrontEnd";
    commit_req.header.destModule = "CompletionTable";
    commit_req.acceptId = bundle.acceptId;
    commit_req.robKey = bundle.robKey;
    commit_req.provisionalToken = bundle.completion.provisionalToken;
    commit_req.reservation = bundle.completion;
    commit_req.downstreamReservationsCommitted =
        bundle.downstreamReservationsCommitted();
    commit_req.debugId = bundle.completion.debugId;
    return commit_req;
}

CompletionCommitAcceptReq
TensorFrontEnd::makeCommitReq(
    const TensorFrontEndTcpReq &req,
    const TfeAcceptBundle &bundle) const
{
    CompletionCommitAcceptReq commit_req;
    commit_req.header = req.header;
    commit_req.header.sourceModule = "TensorFrontEnd";
    commit_req.header.destModule = "CompletionTable";
    commit_req.acceptId = bundle.acceptId;
    commit_req.robKey = bundle.robKey;
    commit_req.provisionalToken = bundle.completion.provisionalToken;
    commit_req.reservation = bundle.completion;
    commit_req.downstreamReservationsCommitted =
        bundle.downstreamReservationsCommitted();
    commit_req.debugId = bundle.completion.debugId;
    return commit_req;
}

CompletionCommitAcceptReq
TensorFrontEnd::makeCommitReq(
    const TensorFrontEndMmaReq &req,
    const TfeAcceptBundle &bundle) const
{
    CompletionCommitAcceptReq commit_req;
    commit_req.header = req.header;
    commit_req.header.sourceModule = "TensorFrontEnd";
    commit_req.header.destModule = "CompletionTable";
    commit_req.acceptId = bundle.acceptId;
    commit_req.robKey = bundle.robKey;
    commit_req.provisionalToken = bundle.completion.provisionalToken;
    commit_req.reservation = bundle.completion;
    commit_req.downstreamReservationsCommitted =
        bundle.downstreamReservationsCommitted();
    commit_req.debugId = bundle.completion.debugId;
    return commit_req;
}

CompletionCommitAcceptReq
TensorFrontEnd::makeCommitReq(
    const TensorFrontEndLdstReq &req,
    const TfeAcceptBundle &bundle) const
{
    CompletionCommitAcceptReq commit_req;
    commit_req.header = req.header;
    commit_req.header.sourceModule = "TensorFrontEnd";
    commit_req.header.destModule = "CompletionTable";
    commit_req.acceptId = bundle.acceptId;
    commit_req.robKey = bundle.robKey;
    commit_req.provisionalToken = bundle.completion.provisionalToken;
    commit_req.reservation = bundle.completion;
    commit_req.downstreamReservationsCommitted =
        bundle.downstreamReservationsCommitted();
    commit_req.debugId = bundle.completion.debugId;
    return commit_req;
}

CompletionAbortAcceptReq
TensorFrontEnd::makeAbortReq(
    const TensorFrontEndDmaReq &req,
    const TfeAcceptBundle &bundle,
    TfeReservationAbortReason reason) const
{
    CompletionAbortAcceptReq abort_req;
    abort_req.header = req.header;
    abort_req.header.sourceModule = "TensorFrontEnd";
    abort_req.header.destModule = "CompletionTable";
    abort_req.acceptId = bundle.acceptId;
    abort_req.robKey = bundle.robKey;
    abort_req.provisionalToken = bundle.completion.provisionalToken;
    abort_req.reservation = bundle.completion;
    abort_req.reason = reason;
    abort_req.debugId = bundle.completion.debugId;
    return abort_req;
}

CompletionAbortAcceptReq
TensorFrontEnd::makeAbortReq(
    const TensorFrontEndTcpReq &req,
    const TfeAcceptBundle &bundle,
    TfeReservationAbortReason reason) const
{
    CompletionAbortAcceptReq abort_req;
    abort_req.header = req.header;
    abort_req.header.sourceModule = "TensorFrontEnd";
    abort_req.header.destModule = "CompletionTable";
    abort_req.acceptId = bundle.acceptId;
    abort_req.robKey = bundle.robKey;
    abort_req.provisionalToken = bundle.completion.provisionalToken;
    abort_req.reservation = bundle.completion;
    abort_req.reason = reason;
    abort_req.debugId = bundle.completion.debugId;
    return abort_req;
}

CompletionAbortAcceptReq
TensorFrontEnd::makeAbortReq(
    const TensorFrontEndMmaReq &req,
    const TfeAcceptBundle &bundle,
    TfeReservationAbortReason reason) const
{
    CompletionAbortAcceptReq abort_req;
    abort_req.header = req.header;
    abort_req.header.sourceModule = "TensorFrontEnd";
    abort_req.header.destModule = "CompletionTable";
    abort_req.acceptId = bundle.acceptId;
    abort_req.robKey = bundle.robKey;
    abort_req.provisionalToken = bundle.completion.provisionalToken;
    abort_req.reservation = bundle.completion;
    abort_req.reason = reason;
    abort_req.debugId = bundle.completion.debugId;
    return abort_req;
}

CompletionAbortAcceptReq
TensorFrontEnd::makeAbortReq(
    const TensorFrontEndLdstReq &req,
    const TfeAcceptBundle &bundle,
    TfeReservationAbortReason reason) const
{
    CompletionAbortAcceptReq abort_req;
    abort_req.header = req.header;
    abort_req.header.sourceModule = "TensorFrontEnd";
    abort_req.header.destModule = "CompletionTable";
    abort_req.acceptId = bundle.acceptId;
    abort_req.robKey = bundle.robKey;
    abort_req.provisionalToken = bundle.completion.provisionalToken;
    abort_req.reservation = bundle.completion;
    abort_req.reason = reason;
    abort_req.debugId = bundle.completion.debugId;
    return abort_req;
}

TensorFrontEnd::TcpQueueReservation
TensorFrontEnd::reserveDmaQueue(
    const TensorFrontEndDmaReq &req,
    const CompletionReservation &reservation)
{
    TcpQueueReservation queue_reservation;
    queue_reservation.kind = DownstreamReservationKind::DmaQueue;
    SchedulerQueueReserveReq reserve_req;
    reserve_req.header = req.header;
    reserve_req.header.sourceModule = "TensorFrontEnd";
    reserve_req.header.destModule = "TensorScheduler";
    reserve_req.acceptId = reservation.acceptId;
    reserve_req.provisionalToken = reservation.provisionalToken;
    reserve_req.queueClass = TensorUopClass::Dma;
    reserve_req.debugId = reservation.debugId;
    const auto reserve_resp = scheduler.reserveQueue(reserve_req);
    if (reserve_resp.status != LpuStatus::Accept) {
        return queue_reservation;
    }

    queue_reservation.acceptId = reserve_resp.reservation.acceptId;
    queue_reservation.robKey = req.robKey;
    queue_reservation.provisionalToken =
        reserve_resp.reservation.provisionalToken;
    queue_reservation.queueSlot = reserve_resp.reservation.queueSlot;
    queue_reservation.creditHeld = reserve_resp.reservation.creditHeld;
    queue_reservation.state = reserve_resp.reservation.state;
    queue_reservation.debugId = reserve_resp.reservation.debugId;
    return queue_reservation;
}

TensorFrontEnd::TcpQueueReservation
TensorFrontEnd::reserveTcpQueue(
    const TensorFrontEndTcpReq &req,
    const CompletionReservation &reservation)
{
    TcpQueueReservation queue_reservation;
    SchedulerQueueReserveReq reserve_req;
    reserve_req.header = req.header;
    reserve_req.header.sourceModule = "TensorFrontEnd";
    reserve_req.header.destModule = "TensorScheduler";
    reserve_req.acceptId = reservation.acceptId;
    reserve_req.provisionalToken = reservation.provisionalToken;
    reserve_req.queueClass = TensorUopClass::Tcp;
    reserve_req.debugId = reservation.debugId;
    const auto reserve_resp = scheduler.reserveQueue(reserve_req);
    if (reserve_resp.status != LpuStatus::Accept) {
        return queue_reservation;
    }

    queue_reservation.acceptId = reserve_resp.reservation.acceptId;
    queue_reservation.robKey = req.robKey;
    queue_reservation.provisionalToken =
        reserve_resp.reservation.provisionalToken;
    queue_reservation.queueSlot = reserve_resp.reservation.queueSlot;
    queue_reservation.creditHeld = reserve_resp.reservation.creditHeld;
    queue_reservation.state = reserve_resp.reservation.state;
    queue_reservation.debugId = reserve_resp.reservation.debugId;
    return queue_reservation;
}

TensorFrontEnd::TcpQueueReservation
TensorFrontEnd::reserveMmaQueue(
    const TensorFrontEndMmaReq &req,
    const CompletionReservation &reservation)
{
    TcpQueueReservation queue_reservation;
    queue_reservation.kind = DownstreamReservationKind::MmaQueue;
    SchedulerQueueReserveReq reserve_req;
    reserve_req.header = req.header;
    reserve_req.header.sourceModule = "TensorFrontEnd";
    reserve_req.header.destModule = "TensorScheduler";
    reserve_req.acceptId = reservation.acceptId;
    reserve_req.provisionalToken = reservation.provisionalToken;
    reserve_req.queueClass = TensorUopClass::Mma;
    reserve_req.debugId = reservation.debugId;
    const auto reserve_resp = scheduler.reserveQueue(reserve_req);
    if (reserve_resp.status != LpuStatus::Accept) {
        return queue_reservation;
    }

    queue_reservation.acceptId = reserve_resp.reservation.acceptId;
    queue_reservation.robKey = req.robKey;
    queue_reservation.provisionalToken =
        reserve_resp.reservation.provisionalToken;
    queue_reservation.queueSlot = reserve_resp.reservation.queueSlot;
    queue_reservation.creditHeld = reserve_resp.reservation.creditHeld;
    queue_reservation.state = reserve_resp.reservation.state;
    queue_reservation.debugId = reserve_resp.reservation.debugId;
    return queue_reservation;
}

TensorFrontEnd::TcpQueueReservation
TensorFrontEnd::reserveLdstQueue(
    const TensorFrontEndLdstReq &req,
    const CompletionReservation &reservation)
{
    TcpQueueReservation queue_reservation;
    queue_reservation.kind = DownstreamReservationKind::LdstQueue;
    SchedulerQueueReserveReq reserve_req;
    reserve_req.header = req.header;
    reserve_req.header.sourceModule = "TensorFrontEnd";
    reserve_req.header.destModule = "TensorScheduler";
    reserve_req.acceptId = reservation.acceptId;
    reserve_req.provisionalToken = reservation.provisionalToken;
    reserve_req.queueClass = TensorUopClass::Ldst;
    reserve_req.debugId = reservation.debugId;
    const auto reserve_resp = scheduler.reserveQueue(reserve_req);
    if (reserve_resp.status != LpuStatus::Accept) {
        return queue_reservation;
    }

    queue_reservation.acceptId = reserve_resp.reservation.acceptId;
    queue_reservation.robKey = req.robKey;
    queue_reservation.provisionalToken =
        reserve_resp.reservation.provisionalToken;
    queue_reservation.queueSlot = reserve_resp.reservation.queueSlot;
    queue_reservation.creditHeld = reserve_resp.reservation.creditHeld;
    queue_reservation.state = reserve_resp.reservation.state;
    queue_reservation.debugId = reserve_resp.reservation.debugId;
    return queue_reservation;
}

bool
TensorFrontEnd::commitTcpQueueReservation(TfeAcceptBundle &bundle) const
{
    if (!bundle.tcpQueue.creditHeld ||
        bundle.tcpQueue.queueSlot == 0 ||
        bundle.tcpQueue.state != TfeReservationState::Reserved ||
        bundle.tcpQueue.acceptId != bundle.acceptId ||
        !(bundle.tcpQueue.robKey == bundle.robKey) ||
        bundle.tcpQueue.provisionalToken.bits !=
        bundle.completion.provisionalToken.bits) {
        return false;
    }

    bundle.tcpQueue.state = TfeReservationState::Committed;
    return true;
}

bool
TensorFrontEnd::acquireLdstRegGroup(
    const TensorFrontEndLdstReq &req, TfeAcceptBundle &bundle,
    LpuErrorCode &error, LpuStatus &status)
{
    LdstQueueEntry::DescriptorSnapshot parsed;
    if (!parseLdstDescriptor(bundle.descriptorSnapshot.bytes, parsed, error)) {
        status = LpuStatus::Reject;
        return false;
    }
    VrfPayloadSchema schema;
    TensorLdstRegSpec reg_spec;
    if (!makeLdstVrfSchema(req, parsed, schema, reg_spec, error)) {
        status = LpuStatus::Reject;
        return false;
    }

    RegGroupAcquireReq acquire_req;
    acquire_req.header = req.header;
    acquire_req.header.sourceModule = "TensorFrontEnd";
    acquire_req.header.destModule = "RegGroupScoreboard";
    acquire_req.acceptId = bundle.acceptId;
    acquire_req.provisionalToken = bundle.completion.provisionalToken;
    acquire_req.op = req.opcode == XtmOpcode::Tst ?
        RegGroupTensorOp::Tst : RegGroupTensorOp::Tld;
    acquire_req.regSpec = reg_spec;
    acquire_req.coverage = {};
    acquire_req.atomicWithTfeAccept = true;
    acquire_req.descriptorDigest.typedHandle = bundle.descriptorSnapshot.descPtr;
    acquire_req.descriptorDigest.typedPayloadKind =
        static_cast<uint32_t>(bundle.descriptorSnapshot.opcode);
    acquire_req.descriptorDigest.ownedBytes = bundle.descriptorSnapshot.bytes;

    const auto acquire_resp = regGroups.tryAcquireTensor(acquire_req);
    status = acquire_resp.status;
    if (acquire_resp.status == LpuStatus::Accept) {
        bundle.regGroup = acquire_resp.reservation;
        error = LpuErrorCode::None;
        return true;
    }
    error = acquire_resp.error;
    return false;
}

bool
TensorFrontEnd::commitLdstRegGroupReservation(TfeAcceptBundle &bundle) const
{
    if (bundle.regGroup.state != TfeReservationState::Reserved ||
        bundle.regGroup.acceptId != bundle.acceptId ||
        bundle.regGroup.provisionalToken.bits !=
        bundle.completion.provisionalToken.bits) {
        return false;
    }

    RegGroupCommitAcceptReq commit_req;
    commit_req.header.sourceModule = "TensorFrontEnd";
    commit_req.header.destModule = "RegGroupScoreboard";
    commit_req.header.debugId = bundle.regGroup.debugId;
    commit_req.acceptId = bundle.regGroup.acceptId;
    commit_req.provisionalToken = bundle.regGroup.provisionalToken;
    commit_req.reservation = bundle.regGroup;
    const auto commit_resp = regGroups.commitAccept(commit_req);
    if (commit_resp.status != LpuStatus::Accept) {
        return false;
    }
    bundle.regGroup.state = TfeReservationState::Committed;
    return true;
}

void
TensorFrontEnd::abortLdstRegGroupReservation(
    RegGroupReservation &reservation, TfeReservationAbortReason reason)
{
    if (reservation.state == TfeReservationState::None ||
        reservation.state == TfeReservationState::Aborted ||
        reservation.state == TfeReservationState::Committed) {
        return;
    }

    RegGroupAbortAcceptReq abort_req;
    abort_req.header.sourceModule = "TensorFrontEnd";
    abort_req.header.destModule = "RegGroupScoreboard";
    abort_req.header.debugId = reservation.debugId;
    abort_req.acceptId = reservation.acceptId;
    abort_req.provisionalToken = reservation.provisionalToken;
    abort_req.reservation = reservation;
    abort_req.reason = reason;
    regGroups.abortAccept(abort_req);
    reservation.state = TfeReservationState::Aborted;
}

void
TensorFrontEnd::releaseTcpQueueReservation(
    TcpQueueReservation &reservation, Token published_token)
{
    assert(reservation.creditHeld);
    assert(reservation.state == TfeReservationState::Committed);
    assert(reservation.provisionalToken.bits == published_token.bits);
    const uint16_t released_slot = reservation.queueSlot;
    reservation.creditHeld = false;
    reservation.state = TfeReservationState::None;
    reservation.queueSlot = 0;
    (void)released_slot;
}

void
TensorFrontEnd::abortTcpQueueReservation(
    TcpQueueReservation &reservation,
    TfeReservationAbortReason reason)
{
    if (reservation.state == TfeReservationState::None ||
        reservation.state == TfeReservationState::Aborted) {
        return;
    }

    const uint16_t released_slot = reservation.queueSlot;
    SchedulerAbortAcceptReq abort_req;
    abort_req.header.sourceModule = "TensorFrontEnd";
    abort_req.header.destModule = "TensorScheduler";
    abort_req.reservation.acceptId = reservation.acceptId;
    abort_req.reservation.provisionalToken = reservation.provisionalToken;
    if (reservation.kind == DownstreamReservationKind::DmaQueue) {
        abort_req.reservation.queueClass = TensorUopClass::Dma;
    } else if (reservation.kind == DownstreamReservationKind::LdstQueue) {
        abort_req.reservation.queueClass = TensorUopClass::Ldst;
    } else if (reservation.kind == DownstreamReservationKind::MmaQueue) {
        abort_req.reservation.queueClass = TensorUopClass::Mma;
    } else {
        abort_req.reservation.queueClass = TensorUopClass::Tcp;
    }
    abort_req.reservation.queueSlot = reservation.queueSlot;
    abort_req.reservation.creditHeld = reservation.creditHeld;
    abort_req.reservation.state = reservation.state;
    abort_req.reservation.debugId = reservation.debugId;
    abort_req.reason = reason;
    abort_req.debugId = reservation.debugId;
    scheduler.abortAccept(abort_req);
    reservation.creditHeld = false;
    reservation.state = TfeReservationState::Aborted;
    reservation.queueSlot = 0;
    (void)released_slot;
    DPRINTF(LpuTFE,
            "%s aborts typed queue reservation "
            "acceptId=%llu reason=%u\n",
            frontendName.c_str(),
            static_cast<unsigned long long>(reservation.acceptId),
            static_cast<unsigned>(reason));
}

uint64_t
TensorFrontEnd::currentDescriptorEpoch(ContextID context_id) const
{
    if (auto it = descriptorEpochs.find(context_id);
        it != descriptorEpochs.end()) {
        return it->second;
    }
    return 0;
}

bool
TensorFrontEnd::parseDmaDescriptor(
    const std::vector<uint8_t> &bytes,
    DmaQueueEntry::DescriptorSnapshot &parsed,
    LpuErrorCode &error) const
{
    if (bytes.size() < dmaDescriptorSize) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }

    const uint32_t header = loadLe32(bytes, 0x00);
    const uint8_t type = byteAt(header, 0);
    const uint8_t version = byteAt(header, 8);
    const uint8_t length = byteAt(header, 16);
    const uint8_t dir = byteAt(header, 24);
    if (type != dmaDescriptorType ||
        version != dmaDescriptorVersion ||
        length != dmaDescriptorSize ||
        dir > 1) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }

    const uint32_t flags = loadLe32(bytes, 0x04);
    const uint8_t swizzle_mode = (flags >> 4) & 0xf;
    if ((flags & ~0xf0U) != 0 || swizzle_mode > 2) {
        error = LpuErrorCode::UnsupportedShape;
        return false;
    }

    const uint32_t gaddr_lo = loadLe32(bytes, 0x08);
    const uint32_t gaddr_hi = loadLe32(bytes, 0x0c);
    const uint32_t saddr = loadLe32(bytes, 0x10);
    const uint32_t count_word = loadLe32(bytes, 0x14);
    const uint16_t x_count = low16(count_word);
    const uint16_t y_count = static_cast<uint16_t>(count_word >> 16);
    const uint32_t g_stride = loadLe32(bytes, 0x18);
    const uint32_t s_stride = loadLe32(bytes, 0x1c);
    if (x_count == 0 || y_count == 0) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }
    if (y_count == 1 && (g_stride != 0 || s_stride != 0)) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }
    if (y_count > 1 && (g_stride == 0 || s_stride == 0)) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }
    for (uint16_t row = 0; row < y_count; ++row) {
        const uint64_t row_addr = static_cast<uint64_t>(saddr) +
            static_cast<uint64_t>(row) * s_stride;
        if (row_addr > UINT32_MAX ||
            !smem.containsLocal(static_cast<Addr>(row_addr), x_count)) {
            error = LpuErrorCode::BoundsFault;
            return false;
        }
    }

    parsed = DmaQueueEntry::DescriptorSnapshot{};
    std::copy_n(bytes.begin(),
                std::min<std::size_t>(
                    bytes.size(), parsed.rawDescExtBytes.size()),
                parsed.rawDescExtBytes.begin());
    parsed.dir = dir == 0 ?
        DmaQueueEntry::Direction::GmemToSmem :
        DmaQueueEntry::Direction::SmemToGmem;
    parsed.gaddr = (static_cast<Addr>(gaddr_hi) << 32) | gaddr_lo;
    parsed.saddr = saddr;
    parsed.xCount = x_count;
    parsed.yCount = y_count;
    parsed.gStride = g_stride;
    parsed.sStride = s_stride;
    if (swizzle_mode == 1) {
        parsed.layoutRow = smemPower2Xor16LayoutRow(
            std::min<uint16_t>(x_count, 256),
            s_stride == 0 ? 256 : s_stride);
    } else if (swizzle_mode == 2) {
        parsed.layoutRow = smemChunkPhase12LayoutRow(
            std::min<uint16_t>(x_count, 256),
            s_stride == 0 ? 256 : s_stride);
    } else {
        parsed.layoutRow = smemLinearLayoutRow();
    }
    parsed.swizzleMode = parsed.layoutRow.swizzleMode;
    error = LpuErrorCode::None;
    return true;
}

bool
TensorFrontEnd::parseTcpDescriptor(
    const std::vector<uint8_t> &bytes, ParsedTensorDescriptor &parsed,
    LpuErrorCode &error) const
{
    if (bytes.size() < tcpDescriptorSize) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }

    const uint32_t header = loadLe32(bytes, 0x00);
    parsed.type = byteAt(header, 0);
    parsed.version = byteAt(header, 8);
    parsed.length = byteAt(header, 16);
    parsed.dir = byteAt(header, 24);
    if (parsed.type != tcpDescriptorType ||
        parsed.version != tcpDescriptorVersion ||
        parsed.length != tcpDescriptorSize ||
        parsed.dir > 1) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }

    parsed.flags = loadLe32(bytes, 0x04);
    parsed.saddr = loadLe32(bytes, 0x08);
    parsed.taddr = loadLe32(bytes, 0x0c);
    parsed.tOffset = loadLe32(bytes, 0x10);
    const uint32_t elem_word = loadLe32(bytes, 0x14);
    parsed.elemCount = low16(elem_word);
    parsed.dtype = byteAt(elem_word, 16);
    parsed.layout = byteAt(elem_word, 24);
    parsed.sStride = loadLe32(bytes, 0x18);
    const uint32_t repeat_word = loadLe32(bytes, 0x1c);
    parsed.repeatCount = low16(repeat_word);
    parsed.halfSplitOffset = static_cast<uint16_t>(repeat_word >> 16);

    const uint8_t pack_mode = parsed.flags & 0x3;
    const bool split_enable = (parsed.flags & 0x4) != 0;
    const bool transpose_enable = (parsed.flags & 0x8) != 0;
    const uint8_t swizzle_mode = (parsed.flags >> 4) & 0xf;
    if (parsed.flags & tcpFlagsReservedMask) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }
    const uint16_t elem_bytes = tcpBytesPerElement(parsed.dtype);
    uint32_t source_bytes = static_cast<uint32_t>(parsed.elemCount) *
        elem_bytes;
    uint32_t dest_bytes = source_bytes;
    if (pack_mode == static_cast<uint8_t>(TcpPackMode::Pack2x16To32)) {
        source_bytes = static_cast<uint32_t>(parsed.elemCount) * 2U;
        dest_bytes = static_cast<uint32_t>(parsed.elemCount / 2U) * 4U;
    } else if (
        pack_mode == static_cast<uint8_t>(TcpPackMode::Unpack32To2x16)) {
        source_bytes = static_cast<uint32_t>(parsed.elemCount / 2U) * 4U;
        dest_bytes = static_cast<uint32_t>(parsed.elemCount) * 2U;
    }

    if (parsed.elemCount == 0 || parsed.repeatCount != 1 ||
        elem_bytes == 0 || parsed.layout > 1 || swizzle_mode > 2 ||
        pack_mode > 2 || split_enable ||
        transpose_enable) {
        error = LpuErrorCode::UnsupportedShape;
        return false;
    }
    if (pack_mode == static_cast<uint8_t>(TcpPackMode::Pack2x16To32) &&
        (parsed.dir != 0 ||
         parsed.dtype != static_cast<uint8_t>(TcpDType::U16) ||
         (parsed.elemCount % 2) != 0)) {
        error = LpuErrorCode::UnsupportedShape;
        return false;
    }
    if (pack_mode == static_cast<uint8_t>(TcpPackMode::Unpack32To2x16) &&
        (parsed.dir != 1 ||
         parsed.dtype != static_cast<uint8_t>(TcpDType::U16) ||
         (parsed.elemCount % 2) != 0)) {
        error = LpuErrorCode::UnsupportedShape;
        return false;
    }
    if (parsed.halfSplitOffset != 0) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }
    if (source_bytes == 0 || source_bytes > 256 ||
        dest_bytes == 0 || dest_bytes > 256) {
        error = LpuErrorCode::UnsupportedShape;
        return false;
    }
    const uint32_t smem_bytes = parsed.dir == 0 ? source_bytes : dest_bytes;
    if (!smem.containsLocal(parsed.saddr, smem_bytes)) {
        error = LpuErrorCode::BoundsFault;
        return false;
    }

    error = LpuErrorCode::None;
    return true;
}

bool
TensorFrontEnd::parseMmaDescriptor(
    const std::vector<uint8_t> &bytes, MmaDescriptorSnapshot &parsed,
    LpuErrorCode &error) const
{
    if (bytes.size() != mmaBaseDescriptorSize &&
        bytes.size() != mmaExtendedDescriptorSize) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }

    const uint32_t header = loadLe32(bytes, 0x00);
    const uint8_t type = byteAt(header, 0);
    const uint8_t version = byteAt(header, 8);
    const uint8_t length = byteAt(header, 16);
    const uint8_t reserved0 = byteAt(header, 24);
    if (type != mmaDescriptorType ||
        version != mmaDescriptorVersion ||
        (length != mmaBaseDescriptorSize &&
         length != mmaExtendedDescriptorSize) ||
        length != bytes.size() ||
        reserved0 != 0) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }

    const uint32_t shape_word = loadLe32(bytes, 0x04);
    const uint16_t shape_id = low16(shape_word);
    const uint8_t dot_kind = byteAt(shape_word, 16);
    const uint8_t acc_mode = (shape_word >> 24) & 0x3;
    const uint8_t a_source = (shape_word >> 26) & 0x3;
    const uint8_t b_source = (shape_word >> 28) & 0x3;
    const uint8_t reserved1 = (shape_word >> 30) & 0x3;
    if (!findShapeTemplate(shape_id)) {
        error = LpuErrorCode::UnsupportedShape;
        return false;
    }
    if (dot_kind > static_cast<uint8_t>(DotKind::FP16) ||
        acc_mode > static_cast<uint8_t>(MmaAccMode::RowScaleAccumulate) ||
        a_source > static_cast<uint8_t>(TensorSpace::Tmem) ||
        b_source != static_cast<uint8_t>(TensorSpace::Smem) ||
        reserved1 != 0) {
        error = LpuErrorCode::UnsupportedShape;
        return false;
    }

    const uint32_t flags = loadLe32(bytes, 0x08);
    if (flags != 0) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }

    const uint32_t a_addr = loadLe32(bytes, 0x0c);
    const uint32_t a_offset = loadLe32(bytes, 0x10);
    const uint32_t b_saddr = loadLe32(bytes, 0x14);
    const uint32_t d_taddr = loadLe32(bytes, 0x18);
    const uint32_t d_offset = loadLe32(bytes, 0x1c);
    const uint32_t stride_a = loadLe32(bytes, 0x20);
    const uint32_t stride_b = loadLe32(bytes, 0x24);
    const uint32_t stride_d = loadLe32(bytes, 0x28);
    const uint32_t layout_word = loadLe32(bytes, 0x2c);
    const uint8_t layout_a = byteAt(layout_word, 0);
    const uint8_t layout_b = byteAt(layout_word, 8);
    const uint8_t layout_d = byteAt(layout_word, 16);
    const uint8_t reserved2 = byteAt(layout_word, 24);
    if (layout_a != 0 || layout_b != 0 || layout_d != 0 ||
        reserved2 != 0) {
        error = LpuErrorCode::UnsupportedShape;
        return false;
    }

    const uint32_t row_scale_ptr = loadLe32(bytes, 0x30);
    const uint32_t a_scale_desc = loadLe32(bytes, 0x34);
    const uint32_t b_scale_desc = loadLe32(bytes, 0x38);
    if (static_cast<MmaAccMode>(acc_mode) ==
        MmaAccMode::RowScaleAccumulate) {
        if (row_scale_ptr == 0 ||
            !smem.containsLocal(row_scale_ptr, 256)) {
            error = LpuErrorCode::InvalidDescriptor;
            return false;
        }
    } else if (row_scale_ptr != 0) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }
    if (a_scale_desc != 0 || b_scale_desc != 0) {
        error = LpuErrorCode::UnsupportedShape;
        return false;
    }
    if (bytes.size() == mmaExtendedDescriptorSize) {
        for (uint64_t offset = mmaBaseDescriptorSize;
             offset < mmaExtendedDescriptorSize; ++offset) {
            if (bytes[offset] != 0) {
                error = LpuErrorCode::UnsupportedShape;
                return false;
            }
        }
    }

    if (static_cast<TensorSpace>(a_source) == TensorSpace::Smem &&
        !smem.containsLocal(a_addr, mmaOperandBytes)) {
        error = LpuErrorCode::BoundsFault;
        return false;
    }
    if (!smem.containsLocal(b_saddr, mmaOperandBytes)) {
        error = LpuErrorCode::BoundsFault;
        return false;
    }

    parsed = MmaDescriptorSnapshot{};
    std::copy_n(bytes.begin(),
                std::min<std::size_t>(bytes.size(), parsed.rawDesc.size()),
                parsed.rawDesc.begin());
    parsed.shapeId = shape_id;
    parsed.dotKind = static_cast<DotKind>(dot_kind);
    parsed.accMode = static_cast<MmaAccMode>(acc_mode);
    parsed.aSource = static_cast<TensorSpace>(a_source);
    parsed.bSource = TensorSpace::Smem;
    if (parsed.aSource == TensorSpace::Smem) {
        parsed.aSaddr = a_addr;
    } else {
        parsed.aTaddr = TAddr{a_addr};
    }
    parsed.aOffset = a_offset;
    parsed.bSaddr = b_saddr;
    parsed.dTaddr = TAddr{d_taddr};
    parsed.dOffset = d_offset;
    parsed.strideA = stride_a;
    parsed.strideB = stride_b;
    parsed.strideD = stride_d;
    parsed.layoutA = parsed.aSource == TensorSpace::Smem ?
        smemLinearLayoutRow() : tmemLinearLayoutRow();
    parsed.layoutB = smemLinearLayoutRow();
    parsed.layoutD = tmemResultCDLinearLayoutRow();
    parsed.rowScalePtr = row_scale_ptr;
    parsed.aScaleDesc = a_scale_desc;
    parsed.bScaleDesc = b_scale_desc;
    error = LpuErrorCode::None;
    return true;
}

bool
TensorFrontEnd::parseLdstDescriptor(
    const std::vector<uint8_t> &bytes,
    LdstQueueEntry::DescriptorSnapshot &parsed,
    LpuErrorCode &error) const
{
    if (bytes.size() < ldstDescriptorSize) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }

    const uint32_t header = loadLe32(bytes, 0x00);
    const uint8_t type = byteAt(header, 0);
    const uint8_t version = byteAt(header, 8);
    const uint8_t length = byteAt(header, 16);
    const uint8_t redop = byteAt(header, 24);
    if (type != ldstDescriptorType ||
        version != ldstDescriptorVersion ||
        length != ldstDescriptorSize ||
        redop > static_cast<uint8_t>(LdstRedOp::Max)) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }

    const uint32_t flags = loadLe32(bytes, 0x04);
    const uint8_t pack_mode = flags & 0x3;
    const bool split_enable = (flags & 0x4) != 0;
    if ((flags & ldstFlagsReservedMask) != 0 ||
        pack_mode > static_cast<uint8_t>(LdstPackMode::Unpack32To2x16) ||
        split_enable || pack_mode != 0) {
        error = LpuErrorCode::UnsupportedShape;
        return false;
    }

    const uint32_t elem_word = loadLe32(bytes, 0x10);
    const uint16_t elem_count = low16(elem_word);
    const uint8_t dtype = byteAt(elem_word, 16);
    const uint8_t lane_order = byteAt(elem_word, 24);
    const uint32_t stride_word = loadLe32(bytes, 0x14);
    const uint16_t elem_stride = low16(stride_word);
    const uint16_t half_split_offset =
        static_cast<uint16_t>(stride_word >> 16);
    const uint32_t reserved3 = loadLe32(bytes, 0x18);
    if (elem_count == 0 ||
        dtype > static_cast<uint8_t>(LdstDType::U64) ||
        lane_order > static_cast<uint8_t>(LdstLaneOrder::Reverse) ||
        elem_stride != 1 || half_split_offset != 0 ||
        reserved3 != 0) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }
    const auto elem_bytes = ldstBytesPerElement(static_cast<LdstDType>(dtype));
    if (elem_bytes == 0 ||
        static_cast<uint32_t>(elem_count) * elem_bytes > 256) {
        error = LpuErrorCode::UnsupportedShape;
        return false;
    }

    parsed = LdstQueueEntry::DescriptorSnapshot{};
    std::copy_n(bytes.begin(),
                std::min<std::size_t>(bytes.size(), parsed.rawDesc.size()),
                parsed.rawDesc.begin());
    parsed.redop = static_cast<LdstRedOp>(redop);
    parsed.packMode = static_cast<LdstPackMode>(pack_mode);
    parsed.splitEnable = split_enable;
    parsed.halfSplitOffset = half_split_offset;
    parsed.taddr = TAddr{loadLe32(bytes, 0x08)};
    parsed.tOffset = loadLe32(bytes, 0x0c);
    parsed.elemCount = elem_count;
    parsed.dtype = static_cast<LdstDType>(dtype);
    parsed.laneOrder = static_cast<LdstLaneOrder>(lane_order);
    parsed.elemStride = elem_stride;
    parsed.debugField = loadLe32(bytes, 0x1c);
    error = LpuErrorCode::None;
    return true;
}

bool
TensorFrontEnd::makeLdstVrfSchema(
    const TensorFrontEndLdstReq &req,
    const LdstQueueEntry::DescriptorSnapshot &desc,
    VrfPayloadSchema &schema, TensorLdstRegSpec &reg_spec,
    LpuErrorCode &error) const
{
    const uint64_t vbase = req.o3.rs2;
    if (vbase >= 32) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }
    const auto elem_bytes = ldstBytesPerElement(desc.dtype);
    if (elem_bytes == 0 || desc.elemCount == 0) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }
    const uint32_t bytes =
        static_cast<uint32_t>(desc.elemCount) * elem_bytes;
    const uint16_t regs = static_cast<uint16_t>(
        std::max<uint32_t>(1, (bytes + ldstVlenBytes - 1) / ldstVlenBytes));
    if (vbase + regs > 32) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }

    schema = VrfPayloadSchema{};
    schema.vbase = static_cast<uint16_t>(vbase);
    schema.firstReg = static_cast<uint16_t>(vbase);
    schema.regCount = regs;
    schema.elemCount = desc.elemCount;
    schema.dtype = desc.dtype;
    schema.laneOrder = desc.laneOrder;
    schema.bytesPerElement = elem_bytes;
    schema.vlenBytes = ldstVlenBytes;
    schema.zeroFillInactiveTail = true;

    reg_spec = TensorLdstRegSpec{};
    reg_spec.vbase = static_cast<uint8_t>(vbase);
    reg_spec.elemCount = desc.elemCount;
    reg_spec.elemBytes = static_cast<uint8_t>(elem_bytes);
    reg_spec.laneOrder = static_cast<uint8_t>(desc.laneOrder);
    reg_spec.vlenBytes = ldstVlenBytes;
    reg_spec.packOrUnpackExpandsCoverage = false;
    const auto coverage = regGroups.computeTensorCoverage(reg_spec);
    if (coverage.bits == 0) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }
    error = LpuErrorCode::None;
    return true;
}

LpuStatus
TensorFrontEnd::makeDmaDescriptorSnapshot(
    const TensorFrontEndDmaReq &req, DescriptorSnapshot &snapshot,
    LpuErrorCode &error)
{
    const Addr desc_ptr = static_cast<Addr>(req.o3.descriptorWord);
    if ((desc_ptr % descriptorAlignment) != 0 ||
        !smem.contains(desc_ptr, dmaDescriptorSize)) {
        error = LpuErrorCode::BoundsFault;
        return LpuStatus::Reject;
    }

    const uint64_t epoch = currentDescriptorEpoch(req.o3.contextId);
    if (descriptorBuffer.lookup(
            req.o3.contextId, desc_ptr, epoch, XtmOpcode::Tdma, snapshot)) {
        ++descriptorBufferHits;
        if (sharedStats != nullptr) {
            sharedStats->recordDescriptorSnapshot(snapshot, 0, true);
        }
        return LpuStatus::Accept;
    }

    std::vector<uint8_t> bytes;
    auto status = smem.readDescriptor(
        desc_ptr, dmaDescriptorSize, bytes, error, req.header.debugId);
    if (status != LpuStatus::Accept) {
        return status;
    }
    ++descriptorFetches;

    DmaQueueEntry::DescriptorSnapshot parsed_dma;
    if (!parseDmaDescriptor(bytes, parsed_dma, error)) {
        return LpuStatus::Reject;
    }

    const uint32_t header = loadLe32(bytes, 0x00);
    ParsedTensorDescriptor parsed;
    parsed.type = byteAt(header, 0);
    parsed.version = byteAt(header, 8);
    parsed.length = byteAt(header, 16);
    parsed.dir = byteAt(header, 24);
    parsed.flags = loadLe32(bytes, 0x04);
    parsed.saddr = parsed_dma.saddr;

    snapshot = DescriptorSnapshot{};
    snapshot.valid = true;
    snapshot.contextId = req.o3.contextId;
    snapshot.descPtr = desc_ptr;
    snapshot.descEpoch = epoch;
    snapshot.opcode = XtmOpcode::Tdma;
    snapshot.parsed = parsed;
    snapshot.bytes = std::move(bytes);
    snapshot.digest = descriptorDigest(snapshot.bytes);
    snapshot.debugId = req.header.debugId;
    snapshot.debugId.descriptorId = desc_ptr;
    if (sharedStats != nullptr) {
        sharedStats->recordDescriptorSnapshot(snapshot);
    }
    return LpuStatus::Accept;
}

LpuStatus
TensorFrontEnd::makeTcpDescriptorSnapshot(
    const TensorFrontEndTcpReq &req, DescriptorSnapshot &snapshot,
    LpuErrorCode &error)
{
    const Addr desc_ptr = static_cast<Addr>(req.o3.descriptorWord);
    if ((desc_ptr % descriptorAlignment) != 0 ||
        !smem.contains(desc_ptr, tcpDescriptorSize)) {
        error = LpuErrorCode::BoundsFault;
        return LpuStatus::Reject;
    }

    const uint64_t epoch = currentDescriptorEpoch(req.o3.contextId);
    if (descriptorBuffer.lookup(
            req.o3.contextId, desc_ptr, epoch, XtmOpcode::Tcp, snapshot)) {
        ++descriptorBufferHits;
        if (sharedStats != nullptr) {
            sharedStats->recordDescriptorSnapshot(snapshot, 0, true);
        }
        return LpuStatus::Accept;
    }

    std::vector<uint8_t> bytes;
    auto status = smem.readDescriptor(
        desc_ptr, tcpDescriptorSize, bytes, error, req.header.debugId);
    if (status != LpuStatus::Accept) {
        return status;
    }
    ++descriptorFetches;

    ParsedTensorDescriptor parsed;
    if (!parseTcpDescriptor(bytes, parsed, error)) {
        return LpuStatus::Reject;
    }

    snapshot = DescriptorSnapshot{};
    snapshot.valid = true;
    snapshot.contextId = req.o3.contextId;
    snapshot.descPtr = desc_ptr;
    snapshot.descEpoch = epoch;
    snapshot.opcode = XtmOpcode::Tcp;
    snapshot.parsed = parsed;
    snapshot.bytes = std::move(bytes);
    snapshot.digest = descriptorDigest(snapshot.bytes);
    snapshot.debugId = req.header.debugId;
    snapshot.debugId.descriptorId = desc_ptr;
    if (sharedStats != nullptr) {
        sharedStats->recordDescriptorSnapshot(snapshot);
    }
    return LpuStatus::Accept;
}

LpuStatus
TensorFrontEnd::makeMmaDescriptorSnapshot(
    const TensorFrontEndMmaReq &req, DescriptorSnapshot &snapshot,
    LpuErrorCode &error)
{
    const Addr desc_ptr = static_cast<Addr>(req.o3.descriptorWord);
    if ((desc_ptr % descriptorAlignment) != 0 ||
        !smem.contains(desc_ptr, mmaBaseDescriptorSize)) {
        error = LpuErrorCode::BoundsFault;
        return LpuStatus::Reject;
    }

    const uint64_t epoch = currentDescriptorEpoch(req.o3.contextId);
    if (descriptorBuffer.lookup(
            req.o3.contextId, desc_ptr, epoch, XtmOpcode::TmmaLaunch,
            snapshot)) {
        ++descriptorBufferHits;
        if (sharedStats != nullptr) {
            sharedStats->recordDescriptorSnapshot(snapshot, 0, true);
        }
        return LpuStatus::Accept;
    }

    std::vector<uint8_t> bytes;
    auto status = smem.readDescriptor(
        desc_ptr, mmaBaseDescriptorSize, bytes, error,
        req.header.debugId);
    if (status != LpuStatus::Accept) {
        return status;
    }
    if (bytes.size() != mmaBaseDescriptorSize) {
        error = LpuErrorCode::InvalidDescriptor;
        return LpuStatus::Reject;
    }

    const uint32_t header = loadLe32(bytes, 0);
    const uint8_t length = byteAt(header, 16);
    if ((length != mmaBaseDescriptorSize &&
         length != mmaExtendedDescriptorSize) ||
        !smem.contains(desc_ptr, length)) {
        error = LpuErrorCode::BoundsFault;
        return LpuStatus::Reject;
    }
    if (length == mmaExtendedDescriptorSize) {
        status = smem.readDescriptor(
            desc_ptr, length, bytes, error, req.header.debugId);
        if (status != LpuStatus::Accept) {
            return status;
        }
    }
    ++descriptorFetches;

    MmaDescriptorSnapshot parsed_mma;
    if (!parseMmaDescriptor(bytes, parsed_mma, error)) {
        return LpuStatus::Reject;
    }

    ParsedTensorDescriptor parsed;
    parsed.type = byteAt(header, 0);
    parsed.version = byteAt(header, 8);
    parsed.length = length;
    parsed.flags = loadLe32(bytes, 0x08);

    snapshot = DescriptorSnapshot{};
    snapshot.valid = true;
    snapshot.contextId = req.o3.contextId;
    snapshot.descPtr = desc_ptr;
    snapshot.descEpoch = epoch;
    snapshot.opcode = XtmOpcode::TmmaLaunch;
    snapshot.parsed = parsed;
    snapshot.bytes = std::move(bytes);
    snapshot.digest = descriptorDigest(snapshot.bytes);
    snapshot.debugId = req.header.debugId;
    snapshot.debugId.descriptorId = desc_ptr;
    if (sharedStats != nullptr) {
        sharedStats->recordDescriptorSnapshot(snapshot);
    }
    return LpuStatus::Accept;
}

LpuStatus
TensorFrontEnd::makeLdstDescriptorSnapshot(
    const TensorFrontEndLdstReq &req, DescriptorSnapshot &snapshot,
    LpuErrorCode &error)
{
    const Addr desc_ptr = static_cast<Addr>(req.o3.descriptorWord);
    if ((desc_ptr % descriptorAlignment) != 0 ||
        !smem.contains(desc_ptr, ldstDescriptorSize)) {
        error = LpuErrorCode::BoundsFault;
        return LpuStatus::Reject;
    }

    const uint64_t epoch = currentDescriptorEpoch(req.o3.contextId);
    if (descriptorBuffer.lookup(
            req.o3.contextId, desc_ptr, epoch, req.opcode, snapshot)) {
        ++descriptorBufferHits;
        if (sharedStats != nullptr) {
            sharedStats->recordDescriptorSnapshot(snapshot, 0, true);
        }
        return LpuStatus::Accept;
    }

    std::vector<uint8_t> bytes;
    auto status = smem.readDescriptor(
        desc_ptr, ldstDescriptorSize, bytes, error, req.header.debugId);
    if (status != LpuStatus::Accept) {
        return status;
    }
    ++descriptorFetches;

    LdstQueueEntry::DescriptorSnapshot parsed_ldst;
    if (!parseLdstDescriptor(bytes, parsed_ldst, error)) {
        return LpuStatus::Reject;
    }
    if (req.opcode == XtmOpcode::Tst &&
        parsed_ldst.redop != LdstRedOp::None) {
        error = LpuErrorCode::InvalidDescriptor;
        return LpuStatus::Reject;
    }
    VrfPayloadSchema schema;
    TensorLdstRegSpec reg_spec;
    if (!makeLdstVrfSchema(req, parsed_ldst, schema, reg_spec, error)) {
        return LpuStatus::Reject;
    }

    const uint32_t header = loadLe32(bytes, 0x00);
    ParsedTensorDescriptor parsed;
    parsed.type = byteAt(header, 0);
    parsed.version = byteAt(header, 8);
    parsed.length = byteAt(header, 16);
    parsed.flags = loadLe32(bytes, 0x04);
    parsed.taddr = parsed_ldst.taddr.bits;
    parsed.tOffset = parsed_ldst.tOffset;
    parsed.elemCount = parsed_ldst.elemCount;
    parsed.dtype = static_cast<uint8_t>(parsed_ldst.dtype);
    parsed.layout = static_cast<uint8_t>(parsed_ldst.laneOrder);
    parsed.halfSplitOffset = parsed_ldst.halfSplitOffset;

    snapshot = DescriptorSnapshot{};
    snapshot.valid = true;
    snapshot.contextId = req.o3.contextId;
    snapshot.descPtr = desc_ptr;
    snapshot.descEpoch = epoch;
    snapshot.opcode = req.opcode;
    snapshot.parsed = parsed;
    snapshot.bytes = std::move(bytes);
    snapshot.digest = descriptorDigest(snapshot.bytes);
    snapshot.debugId = req.header.debugId;
    snapshot.debugId.descriptorId = desc_ptr;
    if (sharedStats != nullptr) {
        sharedStats->recordDescriptorSnapshot(snapshot);
    }
    return LpuStatus::Accept;
}

TensorFrontEndAcceptResp
TensorFrontEnd::reject(
    const TensorFrontEndDmaReq &req, LpuErrorCode error) const
{
    TensorFrontEndAcceptResp resp;
    resp.header.sourceModule = "TensorFrontEnd";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Reject;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Reject;
    resp.error = error;
    resp.debugId = req.header.debugId;
    return resp;
}

TensorFrontEndAcceptResp
TensorFrontEnd::reject(
    const TensorFrontEndTcpReq &req, LpuErrorCode error) const
{
    TensorFrontEndAcceptResp resp;
    resp.header.sourceModule = "TensorFrontEnd";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Reject;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Reject;
    resp.error = error;
    resp.debugId = req.header.debugId;
    return resp;
}

TensorFrontEndAcceptResp
TensorFrontEnd::reject(
    const TensorFrontEndMmaReq &req, LpuErrorCode error) const
{
    TensorFrontEndAcceptResp resp;
    resp.header.sourceModule = "TensorFrontEnd";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Reject;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Reject;
    resp.error = error;
    resp.debugId = req.header.debugId;
    return resp;
}

TensorFrontEndAcceptResp
TensorFrontEnd::reject(
    const TensorFrontEndLdstReq &req, LpuErrorCode error) const
{
    TensorFrontEndAcceptResp resp;
    resp.header.sourceModule = "TensorFrontEnd";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Reject;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Reject;
    resp.error = error;
    resp.debugId = req.header.debugId;
    return resp;
}

TensorFrontEndAcceptResp
TensorFrontEnd::rejectFence(
    const TensorFrontEndFenceReq &req, LpuErrorCode error) const
{
    TensorFrontEndAcceptResp resp;
    resp.header.sourceModule = "TensorFrontEnd";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Reject;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Reject;
    resp.error = error;
    resp.debugId = req.header.debugId;
    return resp;
}

TensorFrontEndAcceptResp
TensorFrontEnd::stall(
    const TensorFrontEndDmaReq &req, Tick retry_after,
    LpuBackpressureClass backpressure) const
{
    TensorFrontEndAcceptResp resp;
    resp.header.sourceModule = "TensorFrontEnd";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Stall;
    resp.header.backpressure = backpressure;
    resp.header.retryAfter = retry_after;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Stall;
    resp.retryAfter = retry_after;
    resp.debugId = req.header.debugId;
    return resp;
}

TensorFrontEndAcceptResp
TensorFrontEnd::stall(
    const TensorFrontEndTcpReq &req, Tick retry_after,
    LpuBackpressureClass backpressure) const
{
    TensorFrontEndAcceptResp resp;
    resp.header.sourceModule = "TensorFrontEnd";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Stall;
    resp.header.backpressure = backpressure;
    resp.header.retryAfter = retry_after;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Stall;
    resp.retryAfter = retry_after;
    resp.debugId = req.header.debugId;
    return resp;
}

TensorFrontEndAcceptResp
TensorFrontEnd::stall(
    const TensorFrontEndLdstReq &req, Tick retry_after,
    LpuBackpressureClass backpressure) const
{
    TensorFrontEndAcceptResp resp;
    resp.header.sourceModule = "TensorFrontEnd";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Stall;
    resp.header.backpressure = backpressure;
    resp.header.retryAfter = retry_after;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Stall;
    resp.retryAfter = retry_after;
    resp.debugId = req.header.debugId;
    return resp;
}

TensorFrontEnd::TfeAcceptBundle *
TensorFrontEnd::findPendingDmaBundle(const RobKey &rob_key)
{
    for (auto &bundle : pendingTcpPublishes) {
        if (bundle.robKey == rob_key &&
            bundle.tcpQueue.kind == DownstreamReservationKind::DmaQueue) {
            return &bundle;
        }
    }
    return nullptr;
}

TensorFrontEndAcceptResp
TensorFrontEnd::stall(
    const TensorFrontEndMmaReq &req, Tick retry_after,
    LpuBackpressureClass backpressure) const
{
    TensorFrontEndAcceptResp resp;
    resp.header.sourceModule = "TensorFrontEnd";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Stall;
    resp.header.backpressure = backpressure;
    resp.header.retryAfter = retry_after;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Stall;
    resp.retryAfter = retry_after;
    resp.debugId = req.header.debugId;
    return resp;
}

TensorFrontEnd::TfeAcceptBundle *
TensorFrontEnd::findPendingTcpBundle(const RobKey &rob_key)
{
    for (auto &bundle : pendingTcpPublishes) {
        if (bundle.robKey == rob_key &&
            bundle.tcpQueue.kind == DownstreamReservationKind::TcpQueue) {
            return &bundle;
        }
    }
    return nullptr;
}

TensorFrontEnd::TfeAcceptBundle *
TensorFrontEnd::findPendingMmaBundle(const RobKey &rob_key)
{
    for (auto &bundle : pendingTcpPublishes) {
        if (bundle.robKey == rob_key &&
            bundle.tcpQueue.kind == DownstreamReservationKind::MmaQueue) {
            return &bundle;
        }
    }
    return nullptr;
}

TensorFrontEnd::TfeAcceptBundle *
TensorFrontEnd::findPendingLdstBundle(
    const RobKey &rob_key, XtmOpcode opcode)
{
    for (auto &bundle : pendingTcpPublishes) {
        if (bundle.robKey == rob_key &&
            bundle.tcpQueue.kind == DownstreamReservationKind::LdstQueue &&
            bundle.descriptorSnapshot.opcode == opcode) {
            return &bundle;
        }
    }
    return nullptr;
}

TensorFrontEndAcceptResp
TensorFrontEnd::stallFence(
    const TensorFrontEndFenceReq &req, Tick retry_after,
    LpuBackpressureClass backpressure) const
{
    TensorFrontEndAcceptResp resp;
    resp.header.sourceModule = "TensorFrontEnd";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Stall;
    resp.header.backpressure = backpressure;
    resp.header.retryAfter = retry_after;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Stall;
    resp.retryAfter = retry_after;
    resp.debugId = req.header.debugId;
    return resp;
}

TensorFrontEndAcceptResp
TensorFrontEnd::acceptTfenceDesc(const TensorFrontEndFenceReq &req)
{
    auto status = smem.beginTfenceDesc(req.header);
    if (status == LpuStatus::Stall || status == LpuStatus::Replay) {
        return stallFence(
            req, curTick() + 1, LpuBackpressureClass::RetryAfterTick);
    }
    if (status != LpuStatus::Accept) {
        return rejectFence(req, LpuErrorCode::InternalInvariant);
    }

    const auto context_id = req.header.contextId;
    const auto old_epoch = currentDescriptorEpoch(context_id);
    const auto invalidated = descriptorBuffer.invalidateContext(context_id);
    descriptorEpochs[context_id] = old_epoch + 1;
    ++tfenceDescAccepts;

    DPRINTF(LpuTFE,
            "%s tfence.desc invalidated %llu descriptor entries "
            "ctx=%u oldEpoch=%llu newEpoch=%llu [tid:%u] [sn:%llu]\n",
            frontendName.c_str(),
            static_cast<unsigned long long>(invalidated), context_id,
            static_cast<unsigned long long>(old_epoch),
            static_cast<unsigned long long>(old_epoch + 1),
            req.robKey.tid, req.robKey.seqNum);

    TensorFrontEndAcceptResp resp;
    resp.header.sourceModule = "TensorFrontEnd";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Accept;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Accept;
    resp.debugId = req.header.debugId;
    return resp;
}

TensorFrontEndAcceptResp
TensorFrontEnd::acceptDma(const TensorFrontEndDmaReq &req)
{
    if (auto *pending = findPendingDmaBundle(req.robKey)) {
        TensorFrontEndAcceptResp resp;
        resp.header.sourceModule = "TensorFrontEnd";
        resp.header.destModule = req.header.sourceModule;
        resp.header.status = LpuStatus::Accept;
        resp.header.tid = req.header.tid;
        resp.header.seqNum = req.header.seqNum;
        resp.header.debugId = pending->completion.debugId;
        resp.status = LpuStatus::Accept;
        resp.publishedToken = pending->completion.provisionalToken;
        resp.debugId = pending->completion.debugId;
        return resp;
    }

    DescriptorSnapshot descriptor_snapshot;
    LpuErrorCode descriptor_error = LpuErrorCode::None;
    auto descriptor_status = makeDmaDescriptorSnapshot(
        req, descriptor_snapshot, descriptor_error);
    if (descriptor_status == LpuStatus::Stall ||
        descriptor_status == LpuStatus::Replay) {
        return stall(
            req, curTick() + 1, LpuBackpressureClass::RetryAfterTick);
    }
    if (descriptor_status != LpuStatus::Accept) {
        return reject(req, descriptor_error);
    }

    const TfeAcceptId accept_id = acceptIdFor(req.robKey);
    auto reserve_resp = completionTable.reserveAccept(
        makeReserveReq(req, accept_id, descriptor_snapshot));
    if (reserve_resp.status == LpuStatus::Stall) {
        return stall(req, reserve_resp.retryAfter,
                     reserve_resp.header.backpressure);
    }
    if (reserve_resp.status != LpuStatus::Accept) {
        return reject(req, reserve_resp.error);
    }

    TfeAcceptBundle bundle;
    bundle.acceptId = accept_id;
    bundle.robKey = req.robKey;
    bundle.completion = reserve_resp.reservation;
    bundle.descriptorSnapshot = descriptor_snapshot;
    bundle.tcpQueue = reserveDmaQueue(req, reserve_resp.reservation);
    if (!bundle.tcpQueue.creditHeld ||
        bundle.tcpQueue.state != TfeReservationState::Reserved) {
        completionTable.abortAccept(
            makeAbortReq(req, bundle, TfeReservationAbortReason::Stall));
        return stall(req, curTick() + 1, LpuBackpressureClass::QueueFull);
    }

    if (!commitTcpQueueReservation(bundle) ||
        !enqueueDmaSchedulerReservation(req, bundle)) {
        abortTcpQueueReservation(bundle.tcpQueue,
                                 TfeReservationAbortReason::Reject);
        completionTable.abortAccept(
            makeAbortReq(req, bundle, TfeReservationAbortReason::Reject));
        return reject(req, LpuErrorCode::InternalInvariant);
    }

    auto commit_resp = completionTable.commitAccept(
        makeCommitReq(req, bundle));
    if (commit_resp.status != LpuStatus::Accept) {
        abortTcpQueueReservation(bundle.tcpQueue,
                                 TfeReservationAbortReason::Reject);
        completionTable.abortAccept(
            makeAbortReq(req, bundle, TfeReservationAbortReason::Reject));
        return reject(req, commit_resp.error);
    }

    descriptorBuffer.fill(descriptor_snapshot);
    ++descriptorBufferFills;
    pendingTcpPublishes.push_back(bundle);
    ++acceptedUopSeq;
    lastDescriptorDigest = descriptor_snapshot.digest;

    TensorFrontEndAcceptResp resp;
    resp.header.sourceModule = "TensorFrontEnd";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Accept;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = commit_resp.debugId;
    resp.status = LpuStatus::Accept;
    resp.publishedToken = commit_resp.publishedToken;
    resp.debugId = commit_resp.debugId;
    return resp;
}

TensorFrontEndAcceptResp
TensorFrontEnd::acceptTcp(const TensorFrontEndTcpReq &req)
{
    if (auto *pending = findPendingTcpBundle(req.robKey)) {
        TensorFrontEndAcceptResp resp;
        resp.header.sourceModule = "TensorFrontEnd";
        resp.header.destModule = req.header.sourceModule;
        resp.header.status = LpuStatus::Accept;
        resp.header.tid = req.header.tid;
        resp.header.seqNum = req.header.seqNum;
        resp.header.debugId = pending->completion.debugId;
        resp.status = LpuStatus::Accept;
        resp.publishedToken = pending->completion.provisionalToken;
        resp.debugId = pending->completion.debugId;
        return resp;
    }

    DescriptorSnapshot descriptor_snapshot;
    LpuErrorCode descriptor_error = LpuErrorCode::None;
    auto descriptor_status = makeTcpDescriptorSnapshot(
        req, descriptor_snapshot, descriptor_error);
    if (descriptor_status == LpuStatus::Stall ||
        descriptor_status == LpuStatus::Replay) {
        return stall(
            req, curTick() + 1, LpuBackpressureClass::RetryAfterTick);
    }
    if (descriptor_status != LpuStatus::Accept) {
        return reject(req, descriptor_error);
    }

    const TfeAcceptId accept_id = acceptIdFor(req.robKey);
    auto reserve_resp = completionTable.reserveAccept(
        makeReserveReq(req, accept_id, descriptor_snapshot));

    if (reserve_resp.status == LpuStatus::Stall) {
        TensorFrontEndAcceptResp resp;
        resp.header.sourceModule = "TensorFrontEnd";
        resp.header.destModule = req.header.sourceModule;
        resp.header.status = LpuStatus::Stall;
        resp.header.backpressure = reserve_resp.header.backpressure;
        resp.header.retryAfter = reserve_resp.retryAfter;
        resp.header.tid = req.header.tid;
        resp.header.seqNum = req.header.seqNum;
        resp.header.debugId = req.header.debugId;
        resp.status = LpuStatus::Stall;
        resp.retryAfter = reserve_resp.retryAfter;
        resp.debugId = req.header.debugId;
        return resp;
    }

    if (reserve_resp.status != LpuStatus::Accept) {
        return reject(req, reserve_resp.error);
    }

    TfeAcceptBundle bundle;
    bundle.acceptId = accept_id;
    bundle.robKey = req.robKey;
    bundle.completion = reserve_resp.reservation;
    bundle.descriptorSnapshot = descriptor_snapshot;
    bundle.tcpQueue = reserveTcpQueue(req, reserve_resp.reservation);
    if (!bundle.tcpQueue.creditHeld ||
        bundle.tcpQueue.state != TfeReservationState::Reserved) {
        completionTable.abortAccept(
            makeAbortReq(req, bundle, TfeReservationAbortReason::Stall));
        return stall(req, curTick() + 1, LpuBackpressureClass::QueueFull);
    }

    if (!commitTcpQueueReservation(bundle)) {
        abortTcpQueueReservation(bundle.tcpQueue, TfeReservationAbortReason::Reject);
        completionTable.abortAccept(
            makeAbortReq(req, bundle, TfeReservationAbortReason::Reject));
        return reject(req, LpuErrorCode::InternalInvariant);
    }
    if (!enqueueTcpSchedulerReservation(req, bundle)) {
        abortTcpQueueReservation(bundle.tcpQueue,
                                 TfeReservationAbortReason::Reject);
        completionTable.abortAccept(
            makeAbortReq(req, bundle, TfeReservationAbortReason::Reject));
        return reject(req, LpuErrorCode::InternalInvariant);
    }

    DPRINTF(LpuTFE,
            "%s T5 commits typed TCP queue accept bundle "
            "[tid:%u] [sn:%llu] acceptId=%llu\n",
            frontendName.c_str(), req.robKey.tid, req.robKey.seqNum,
            static_cast<unsigned long long>(bundle.acceptId));

    auto commit_resp = completionTable.commitAccept(
        makeCommitReq(req, bundle));
    if (commit_resp.status != LpuStatus::Accept) {
        abortTcpQueueReservation(bundle.tcpQueue, TfeReservationAbortReason::Reject);
        completionTable.abortAccept(
            makeAbortReq(req, bundle, TfeReservationAbortReason::Reject));
        return reject(req, commit_resp.error);
    }

    descriptorBuffer.fill(descriptor_snapshot);
    ++descriptorBufferFills;
    pendingTcpPublishes.push_back(bundle);
    ++acceptedUopSeq;
    lastDescriptorDigest = descriptor_snapshot.digest;

    TensorFrontEndAcceptResp resp;
    resp.header.sourceModule = "TensorFrontEnd";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Accept;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = commit_resp.debugId;
    resp.status = LpuStatus::Accept;
    resp.publishedToken = commit_resp.publishedToken;
    resp.debugId = commit_resp.debugId;
    return resp;
}

TensorFrontEndAcceptResp
TensorFrontEnd::acceptMma(const TensorFrontEndMmaReq &req)
{
    if (auto *pending = findPendingMmaBundle(req.robKey)) {
        TensorFrontEndAcceptResp resp;
        resp.header.sourceModule = "TensorFrontEnd";
        resp.header.destModule = req.header.sourceModule;
        resp.header.status = LpuStatus::Accept;
        resp.header.tid = req.header.tid;
        resp.header.seqNum = req.header.seqNum;
        resp.header.debugId = pending->completion.debugId;
        resp.status = LpuStatus::Accept;
        resp.publishedToken = pending->completion.provisionalToken;
        resp.debugId = pending->completion.debugId;
        return resp;
    }

    DescriptorSnapshot descriptor_snapshot;
    LpuErrorCode descriptor_error = LpuErrorCode::None;
    auto descriptor_status = makeMmaDescriptorSnapshot(
        req, descriptor_snapshot, descriptor_error);
    if (descriptor_status == LpuStatus::Stall ||
        descriptor_status == LpuStatus::Replay) {
        return stall(
            req, curTick() + 1, LpuBackpressureClass::RetryAfterTick);
    }
    if (descriptor_status != LpuStatus::Accept) {
        return reject(req, descriptor_error);
    }

    const TfeAcceptId accept_id = acceptIdFor(req.robKey);
    auto reserve_resp = completionTable.reserveAccept(
        makeReserveReq(req, accept_id, descriptor_snapshot));

    if (reserve_resp.status == LpuStatus::Stall) {
        TensorFrontEndAcceptResp resp;
        resp.header.sourceModule = "TensorFrontEnd";
        resp.header.destModule = req.header.sourceModule;
        resp.header.status = LpuStatus::Stall;
        resp.header.backpressure = reserve_resp.header.backpressure;
        resp.header.retryAfter = reserve_resp.retryAfter;
        resp.header.tid = req.header.tid;
        resp.header.seqNum = req.header.seqNum;
        resp.header.debugId = req.header.debugId;
        resp.status = LpuStatus::Stall;
        resp.retryAfter = reserve_resp.retryAfter;
        resp.debugId = req.header.debugId;
        return resp;
    }

    if (reserve_resp.status != LpuStatus::Accept) {
        return reject(req, reserve_resp.error);
    }

    TfeAcceptBundle bundle;
    bundle.acceptId = accept_id;
    bundle.robKey = req.robKey;
    bundle.completion = reserve_resp.reservation;
    bundle.descriptorSnapshot = descriptor_snapshot;
    bundle.tcpQueue = reserveMmaQueue(req, reserve_resp.reservation);
    if (!bundle.tcpQueue.creditHeld ||
        bundle.tcpQueue.state != TfeReservationState::Reserved) {
        completionTable.abortAccept(
            makeAbortReq(req, bundle, TfeReservationAbortReason::Stall));
        return stall(req, curTick() + 1, LpuBackpressureClass::QueueFull);
    }

    if (!commitTcpQueueReservation(bundle)) {
        abortTcpQueueReservation(bundle.tcpQueue,
                                 TfeReservationAbortReason::Reject);
        completionTable.abortAccept(
            makeAbortReq(req, bundle, TfeReservationAbortReason::Reject));
        return reject(req, LpuErrorCode::InternalInvariant);
    }
    if (!enqueueMmaSchedulerReservation(req, bundle)) {
        abortTcpQueueReservation(bundle.tcpQueue,
                                 TfeReservationAbortReason::Reject);
        completionTable.abortAccept(
            makeAbortReq(req, bundle, TfeReservationAbortReason::Reject));
        return reject(req, LpuErrorCode::InternalInvariant);
    }

    DPRINTF(LpuTFE,
            "%s T5 commits typed MMA queue accept bundle "
            "[tid:%u] [sn:%llu] acceptId=%llu\n",
            frontendName.c_str(), req.robKey.tid, req.robKey.seqNum,
            static_cast<unsigned long long>(bundle.acceptId));

    auto commit_resp = completionTable.commitAccept(
        makeCommitReq(req, bundle));
    if (commit_resp.status != LpuStatus::Accept) {
        abortTcpQueueReservation(bundle.tcpQueue,
                                 TfeReservationAbortReason::Reject);
        completionTable.abortAccept(
            makeAbortReq(req, bundle, TfeReservationAbortReason::Reject));
        return reject(req, commit_resp.error);
    }

    descriptorBuffer.fill(descriptor_snapshot);
    ++descriptorBufferFills;
    pendingTcpPublishes.push_back(bundle);
    ++acceptedUopSeq;
    lastDescriptorDigest = descriptor_snapshot.digest;

    TensorFrontEndAcceptResp resp;
    resp.header.sourceModule = "TensorFrontEnd";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Accept;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = commit_resp.debugId;
    resp.status = LpuStatus::Accept;
    resp.publishedToken = commit_resp.publishedToken;
    resp.debugId = commit_resp.debugId;
    return resp;
}

TensorFrontEndAcceptResp
TensorFrontEnd::acceptLdst(const TensorFrontEndLdstReq &req)
{
    if (req.opcode != XtmOpcode::Tld && req.opcode != XtmOpcode::Tst) {
        return reject(req, LpuErrorCode::InvalidDescriptor);
    }
    if (auto *pending = findPendingLdstBundle(req.robKey, req.opcode)) {
        TensorFrontEndAcceptResp resp;
        resp.header.sourceModule = "TensorFrontEnd";
        resp.header.destModule = req.header.sourceModule;
        resp.header.status = LpuStatus::Accept;
        resp.header.tid = req.header.tid;
        resp.header.seqNum = req.header.seqNum;
        resp.header.debugId = pending->completion.debugId;
        resp.status = LpuStatus::Accept;
        resp.publishedToken = pending->completion.provisionalToken;
        resp.debugId = pending->completion.debugId;
        return resp;
    }

    DescriptorSnapshot descriptor_snapshot;
    LpuErrorCode descriptor_error = LpuErrorCode::None;
    auto descriptor_status = makeLdstDescriptorSnapshot(
        req, descriptor_snapshot, descriptor_error);
    if (descriptor_status == LpuStatus::Stall ||
        descriptor_status == LpuStatus::Replay) {
        return stall(
            req, curTick() + 1, LpuBackpressureClass::RetryAfterTick);
    }
    if (descriptor_status != LpuStatus::Accept) {
        return reject(req, descriptor_error);
    }

    const TfeAcceptId accept_id = acceptIdFor(req.robKey);
    auto reserve_resp = completionTable.reserveAccept(
        makeReserveReq(req, accept_id, descriptor_snapshot));
    if (reserve_resp.status == LpuStatus::Stall) {
        return stall(req, reserve_resp.retryAfter,
                     reserve_resp.header.backpressure);
    }
    if (reserve_resp.status != LpuStatus::Accept) {
        return reject(req, reserve_resp.error);
    }

    TfeAcceptBundle bundle;
    bundle.acceptId = accept_id;
    bundle.robKey = req.robKey;
    bundle.completion = reserve_resp.reservation;
    bundle.descriptorSnapshot = descriptor_snapshot;
    bundle.tcpQueue = reserveLdstQueue(req, reserve_resp.reservation);
    if (!bundle.tcpQueue.creditHeld ||
        bundle.tcpQueue.state != TfeReservationState::Reserved) {
        completionTable.abortAccept(
            makeAbortReq(req, bundle, TfeReservationAbortReason::Stall));
        return stall(req, curTick() + 1, LpuBackpressureClass::QueueFull);
    }

    LpuErrorCode reg_error = LpuErrorCode::None;
    LpuStatus reg_status = LpuStatus::Reject;
    if (!acquireLdstRegGroup(req, bundle, reg_error, reg_status)) {
        abortTcpQueueReservation(bundle.tcpQueue,
                                 TfeReservationAbortReason::Stall);
        completionTable.abortAccept(
            makeAbortReq(req, bundle, TfeReservationAbortReason::Stall));
        if (reg_status == LpuStatus::Stall || reg_status == LpuStatus::Replay) {
            return stall(req, curTick() + 1,
                         LpuBackpressureClass::RetryAfterTick);
        }
        return reject(req, reg_error);
    }

    if (!commitTcpQueueReservation(bundle) ||
        !commitLdstRegGroupReservation(bundle) ||
        !enqueueLdstSchedulerReservation(req, bundle)) {
        abortLdstRegGroupReservation(bundle.regGroup,
                                     TfeReservationAbortReason::Reject);
        abortTcpQueueReservation(bundle.tcpQueue,
                                 TfeReservationAbortReason::Reject);
        completionTable.abortAccept(
            makeAbortReq(req, bundle, TfeReservationAbortReason::Reject));
        return reject(req, LpuErrorCode::InternalInvariant);
    }

    auto commit_resp = completionTable.commitAccept(
        makeCommitReq(req, bundle));
    if (commit_resp.status != LpuStatus::Accept) {
        abortTcpQueueReservation(bundle.tcpQueue,
                                 TfeReservationAbortReason::Reject);
        completionTable.abortAccept(
            makeAbortReq(req, bundle, TfeReservationAbortReason::Reject));
        return reject(req, commit_resp.error);
    }

    descriptorBuffer.fill(descriptor_snapshot);
    ++descriptorBufferFills;
    pendingTcpPublishes.push_back(bundle);
    ++acceptedUopSeq;
    lastDescriptorDigest = descriptor_snapshot.digest;

    TensorFrontEndAcceptResp resp;
    resp.header.sourceModule = "TensorFrontEnd";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Accept;
    resp.header.tid = req.header.tid;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = commit_resp.debugId;
    resp.status = LpuStatus::Accept;
    resp.publishedToken = commit_resp.publishedToken;
    resp.debugId = commit_resp.debugId;
    return resp;
}

TensorFrontEndAcceptResp
TensorFrontEnd::finalizePublishedDma(
    const TensorFrontEndDmaReq &req, Token published_token)
{
    for (auto it = pendingTcpPublishes.begin();
         it != pendingTcpPublishes.end(); ++it) {
        if (!(it->robKey == req.robKey) ||
            it->tcpQueue.kind != DownstreamReservationKind::DmaQueue ||
            it->completion.provisionalToken.bits != published_token.bits) {
            continue;
        }

        const auto snapshot = completionTable.peekToken(published_token);
        if (!snapshot.valid) {
            return stall(
                req, curTick() + 1, LpuBackpressureClass::RetryAfterTick);
        }

        if (!publishDmaSchedulerReservation(req, *it, published_token)) {
            return reject(req, LpuErrorCode::InternalInvariant);
        }
        releaseTcpQueueReservation(it->tcpQueue, published_token);
        lastDescriptorDigest = it->descriptorSnapshot.digest;

        TensorFrontEndAcceptResp resp;
        resp.header.sourceModule = "TensorFrontEnd";
        resp.header.destModule = req.header.sourceModule;
        resp.header.status = LpuStatus::Accept;
        resp.header.tid = req.header.tid;
        resp.header.seqNum = req.header.seqNum;
        resp.header.debugId = snapshot.debugId;
        resp.status = LpuStatus::Accept;
        resp.publishedToken = published_token;
        resp.debugId = snapshot.debugId;
        pendingTcpPublishes.erase(it);
        return resp;
    }

    return reject(req, LpuErrorCode::StaleToken);
}

TensorFrontEndAcceptResp
TensorFrontEnd::finalizePublishedTcp(
    const TensorFrontEndTcpReq &req, Token published_token)
{
    for (auto it = pendingTcpPublishes.begin();
         it != pendingTcpPublishes.end(); ++it) {
        if (!(it->robKey == req.robKey) ||
            it->tcpQueue.kind != DownstreamReservationKind::TcpQueue ||
            it->completion.provisionalToken.bits != published_token.bits) {
            continue;
        }

        const auto snapshot = completionTable.peekToken(published_token);
        if (!snapshot.valid) {
            return stall(
                req, curTick() + 1, LpuBackpressureClass::RetryAfterTick);
        }

        if (!publishTcpSchedulerReservation(req, *it, published_token)) {
            return reject(req, LpuErrorCode::InternalInvariant);
        }
        releaseTcpQueueReservation(it->tcpQueue, published_token);
        lastDescriptorDigest = it->descriptorSnapshot.digest;

        TensorFrontEndAcceptResp resp;
        resp.header.sourceModule = "TensorFrontEnd";
        resp.header.destModule = req.header.sourceModule;
        resp.header.status = LpuStatus::Accept;
        resp.header.tid = req.header.tid;
        resp.header.seqNum = req.header.seqNum;
        resp.header.debugId = snapshot.debugId;
        resp.status = LpuStatus::Accept;
        resp.publishedToken = published_token;
        resp.debugId = snapshot.debugId;
        pendingTcpPublishes.erase(it);
        return resp;
    }

    return reject(req, LpuErrorCode::StaleToken);
}

TensorFrontEndAcceptResp
TensorFrontEnd::finalizePublishedMma(
    const TensorFrontEndMmaReq &req, Token published_token)
{
    for (auto it = pendingTcpPublishes.begin();
         it != pendingTcpPublishes.end(); ++it) {
        if (!(it->robKey == req.robKey) ||
            it->tcpQueue.kind != DownstreamReservationKind::MmaQueue ||
            it->completion.provisionalToken.bits != published_token.bits) {
            continue;
        }

        const auto snapshot = completionTable.peekToken(published_token);
        if (!snapshot.valid) {
            return stall(
                req, curTick() + 1, LpuBackpressureClass::RetryAfterTick);
        }

        if (!publishMmaSchedulerReservation(req, *it, published_token)) {
            return reject(req, LpuErrorCode::InternalInvariant);
        }
        releaseTcpQueueReservation(it->tcpQueue, published_token);
        lastDescriptorDigest = it->descriptorSnapshot.digest;

        TensorFrontEndAcceptResp resp;
        resp.header.sourceModule = "TensorFrontEnd";
        resp.header.destModule = req.header.sourceModule;
        resp.header.status = LpuStatus::Accept;
        resp.header.tid = req.header.tid;
        resp.header.seqNum = req.header.seqNum;
        resp.header.debugId = snapshot.debugId;
        resp.status = LpuStatus::Accept;
        resp.publishedToken = published_token;
        resp.debugId = snapshot.debugId;
        pendingTcpPublishes.erase(it);
        return resp;
    }

    return reject(req, LpuErrorCode::StaleToken);
}

TensorFrontEndAcceptResp
TensorFrontEnd::finalizePublishedLdst(
    const TensorFrontEndLdstReq &req, Token published_token)
{
    for (auto it = pendingTcpPublishes.begin();
         it != pendingTcpPublishes.end(); ++it) {
        if (!(it->robKey == req.robKey) ||
            it->tcpQueue.kind != DownstreamReservationKind::LdstQueue ||
            it->descriptorSnapshot.opcode != req.opcode ||
            it->completion.provisionalToken.bits != published_token.bits) {
            continue;
        }

        const auto snapshot = completionTable.peekToken(published_token);
        if (!snapshot.valid) {
            return stall(
                req, curTick() + 1, LpuBackpressureClass::RetryAfterTick);
        }

        if (!publishLdstSchedulerReservation(req, *it, published_token)) {
            return reject(req, LpuErrorCode::InternalInvariant);
        }
        releaseTcpQueueReservation(it->tcpQueue, published_token);
        lastDescriptorDigest = it->descriptorSnapshot.digest;

        TensorFrontEndAcceptResp resp;
        resp.header.sourceModule = "TensorFrontEnd";
        resp.header.destModule = req.header.sourceModule;
        resp.header.status = LpuStatus::Accept;
        resp.header.tid = req.header.tid;
        resp.header.seqNum = req.header.seqNum;
        resp.header.debugId = snapshot.debugId;
        resp.status = LpuStatus::Accept;
        resp.publishedToken = published_token;
        resp.debugId = snapshot.debugId;
        pendingTcpPublishes.erase(it);
        return resp;
    }

    return reject(req, LpuErrorCode::StaleToken);
}

uint64_t
TensorFrontEnd::lastAcceptedDescriptorDigest() const
{
    return lastDescriptorDigest;
}

bool
TensorFrontEnd::hasSerializableState() const
{
    return !pendingTcpPublishes.empty();
}

void
TensorFrontEnd::serialize(CheckpointOut &cp) const
{
    std::vector<uint64_t> freeSlots;
    for (auto slot : freeTcpQueueSlots) {
        freeSlots.push_back(slot);
    }

    std::vector<uint64_t> acceptIds;
    std::vector<uint64_t> robTids;
    std::vector<uint64_t> robSeqNums;
    std::vector<uint64_t> completionTokens;
    std::vector<uint64_t> completionSlots;
    std::vector<uint64_t> completionEpochs;
    std::vector<uint64_t> completionEngines;
    std::vector<uint64_t> completionResourceMasks;
    std::vector<uint64_t> completionVisibilityMasks;
    std::vector<uint64_t> completionReuseMasks;
    std::vector<uint64_t> completionReleaseRecordCounts;
    std::vector<std::string> completionReleaseRecordOwners;
    std::vector<uint64_t> completionReleaseRecordMasks;
    std::vector<uint64_t> completionReleaseRecordGates;
    std::vector<uint64_t> completionRangeDigests;
    std::vector<uint64_t> completionStates;
    std::vector<uint64_t> completionDebugTids;
    std::vector<uint64_t> completionDebugSeqNums;
    std::vector<uint64_t> completionDebugTokenBits;
    std::vector<uint64_t> completionDebugDescriptorIds;
    std::vector<uint64_t> completionDebugModuleIds;
    std::vector<uint64_t> tcpKinds;
    std::vector<uint64_t> tcpTokens;
    std::vector<uint64_t> tcpSlots;
    std::vector<uint64_t> tcpCreditHeld;
    std::vector<uint64_t> tcpStates;
    std::vector<uint64_t> tcpDebugTids;
    std::vector<uint64_t> tcpDebugSeqNums;
    std::vector<uint64_t> tcpDebugTokenBits;
    std::vector<uint64_t> tcpDebugDescriptorIds;
    std::vector<uint64_t> tcpDebugModuleIds;
    std::vector<uint64_t> snapshotValid;
    std::vector<uint64_t> snapshotContextIds;
    std::vector<uint64_t> snapshotDescPtrs;
    std::vector<uint64_t> snapshotEpochs;
    std::vector<uint64_t> snapshotOpcodes;
    std::vector<uint64_t> snapshotByteSizes;
    std::vector<uint64_t> snapshotBytes;
    std::vector<uint64_t> snapshotDigests;
    std::vector<uint64_t> snapshotDebugTids;
    std::vector<uint64_t> snapshotDebugSeqNums;
    std::vector<uint64_t> snapshotDebugTokenBits;
    std::vector<uint64_t> snapshotDebugDescriptorIds;
    std::vector<uint64_t> snapshotDebugModuleIds;
    std::vector<uint64_t> descriptorContextIds;
    std::vector<uint64_t> descriptorEpochValues;

    for (const auto &bundle : pendingTcpPublishes) {
        const auto snapshot_size = bundle.descriptorSnapshot.bytes.size();
        fatal_if(snapshot_size != dmaDescriptorSize &&
                 snapshot_size != tcpDescriptorSize &&
                 snapshot_size != ldstDescriptorSize &&
                 snapshot_size != mmaBaseDescriptorSize &&
                 snapshot_size != mmaExtendedDescriptorSize,
                 "%s cannot checkpoint pending publish with %zu-byte "
                 "descriptor snapshot\n",
                 frontendName.c_str(), snapshot_size);
        acceptIds.push_back(bundle.acceptId);
        robTids.push_back(bundle.robKey.tid);
        robSeqNums.push_back(bundle.robKey.seqNum);
        completionTokens.push_back(bundle.completion.provisionalToken.bits);
        completionSlots.push_back(bundle.completion.slot);
        completionEpochs.push_back(bundle.completion.epoch);
        completionEngines.push_back(
            static_cast<uint64_t>(bundle.completion.engine));
        completionResourceMasks.push_back(bundle.completion.resourceMask);
        completionVisibilityMasks.push_back(
            bundle.completion.visibilityReleaseMask);
        completionReuseMasks.push_back(bundle.completion.reuseReleaseMask);
        completionReleaseRecordCounts.push_back(
            bundle.completion.releaseRecords.size());
        for (const auto &record : bundle.completion.releaseRecords) {
            completionReleaseRecordOwners.push_back(record.ownerModule);
            completionReleaseRecordMasks.push_back(record.releaseMask);
            completionReleaseRecordGates.push_back(
                static_cast<uint64_t>(record.gateClass));
        }
        completionRangeDigests.push_back(bundle.completion.rangeDigest);
        completionStates.push_back(static_cast<uint64_t>(
            bundle.completion.state));
        completionDebugTids.push_back(bundle.completion.debugId.tid);
        completionDebugSeqNums.push_back(bundle.completion.debugId.seqNum);
        completionDebugTokenBits.push_back(
            bundle.completion.debugId.tokenBits);
        completionDebugDescriptorIds.push_back(
            bundle.completion.debugId.descriptorId);
        completionDebugModuleIds.push_back(
            bundle.completion.debugId.moduleId);
        tcpKinds.push_back(static_cast<uint64_t>(bundle.tcpQueue.kind));
        tcpTokens.push_back(bundle.tcpQueue.provisionalToken.bits);
        tcpSlots.push_back(bundle.tcpQueue.queueSlot);
        tcpCreditHeld.push_back(bundle.tcpQueue.creditHeld);
        tcpStates.push_back(static_cast<uint64_t>(bundle.tcpQueue.state));
        tcpDebugTids.push_back(bundle.tcpQueue.debugId.tid);
        tcpDebugSeqNums.push_back(bundle.tcpQueue.debugId.seqNum);
        tcpDebugTokenBits.push_back(bundle.tcpQueue.debugId.tokenBits);
        tcpDebugDescriptorIds.push_back(bundle.tcpQueue.debugId.descriptorId);
        tcpDebugModuleIds.push_back(bundle.tcpQueue.debugId.moduleId);
        snapshotValid.push_back(bundle.descriptorSnapshot.valid);
        snapshotContextIds.push_back(bundle.descriptorSnapshot.contextId);
        snapshotDescPtrs.push_back(bundle.descriptorSnapshot.descPtr);
        snapshotEpochs.push_back(bundle.descriptorSnapshot.descEpoch);
        snapshotOpcodes.push_back(
            static_cast<uint64_t>(bundle.descriptorSnapshot.opcode));
        snapshotByteSizes.push_back(snapshot_size);
        for (auto byte : bundle.descriptorSnapshot.bytes) {
            snapshotBytes.push_back(byte);
        }
        snapshotDigests.push_back(bundle.descriptorSnapshot.digest);
        snapshotDebugTids.push_back(bundle.descriptorSnapshot.debugId.tid);
        snapshotDebugSeqNums.push_back(
            bundle.descriptorSnapshot.debugId.seqNum);
        snapshotDebugTokenBits.push_back(
            bundle.descriptorSnapshot.debugId.tokenBits);
        snapshotDebugDescriptorIds.push_back(
            bundle.descriptorSnapshot.debugId.descriptorId);
        snapshotDebugModuleIds.push_back(
            bundle.descriptorSnapshot.debugId.moduleId);
    }
    for (const auto &[context_id, epoch] : descriptorEpochs) {
        descriptorContextIds.push_back(context_id);
        descriptorEpochValues.push_back(epoch);
    }

    const uint64_t pendingCount = pendingTcpPublishes.size();
    const uint64_t epochCount = descriptorEpochs.size();
    paramOut(cp, "tfeAcceptedUopSeq", acceptedUopSeq);
    paramOut(cp, "tfeLastDescriptorDigest", lastDescriptorDigest);
    paramOut(cp, "tfeDescriptorFetches", descriptorFetches);
    paramOut(cp, "tfeDescriptorBufferHits", descriptorBufferHits);
    paramOut(cp, "tfeDescriptorBufferFills", descriptorBufferFills);
    paramOut(cp, "tfeTfenceDescAccepts", tfenceDescAccepts);
    paramOut(cp, "tfeDescriptorEpochCount", epochCount);
    arrayParamOut(cp, "tfeDescriptorEpochContext", descriptorContextIds);
    arrayParamOut(cp, "tfeDescriptorEpochValue", descriptorEpochValues);
    descriptorBuffer.serialize(cp);
    arrayParamOut(cp, "tfeFreeTcpQueueSlots", freeSlots);
    paramOut(cp, "tfePendingTcpPublishCount", pendingCount);
    arrayParamOut(cp, "tfePendingAcceptId", acceptIds);
    arrayParamOut(cp, "tfePendingRobTid", robTids);
    arrayParamOut(cp, "tfePendingRobSeqNum", robSeqNums);
    arrayParamOut(cp, "tfePendingCompletionToken", completionTokens);
    arrayParamOut(cp, "tfePendingCompletionSlot", completionSlots);
    arrayParamOut(cp, "tfePendingCompletionEpoch", completionEpochs);
    arrayParamOut(cp, "tfePendingCompletionEngine", completionEngines);
    arrayParamOut(cp, "tfePendingCompletionResourceMask",
                  completionResourceMasks);
    arrayParamOut(cp, "tfePendingCompletionVisibilityReleaseMask",
                  completionVisibilityMasks);
    arrayParamOut(cp, "tfePendingCompletionReuseReleaseMask",
                  completionReuseMasks);
    arrayParamOut(cp, "tfePendingCompletionReleaseRecordCount",
                  completionReleaseRecordCounts);
    arrayParamOut(cp, "tfePendingCompletionReleaseRecordOwner",
                  completionReleaseRecordOwners);
    arrayParamOut(cp, "tfePendingCompletionReleaseRecordMask",
                  completionReleaseRecordMasks);
    arrayParamOut(cp, "tfePendingCompletionReleaseRecordGate",
                  completionReleaseRecordGates);
    arrayParamOut(cp, "tfePendingCompletionRangeDigest",
                  completionRangeDigests);
    arrayParamOut(cp, "tfePendingCompletionState", completionStates);
    arrayParamOut(cp, "tfePendingCompletionDebugTid", completionDebugTids);
    arrayParamOut(cp, "tfePendingCompletionDebugSeqNum",
                  completionDebugSeqNums);
    arrayParamOut(cp, "tfePendingCompletionDebugTokenBits",
                  completionDebugTokenBits);
    arrayParamOut(cp, "tfePendingCompletionDebugDescriptorId",
                  completionDebugDescriptorIds);
    arrayParamOut(cp, "tfePendingCompletionDebugModuleId",
                  completionDebugModuleIds);
    arrayParamOut(cp, "tfePendingTcpKind", tcpKinds);
    arrayParamOut(cp, "tfePendingTcpToken", tcpTokens);
    arrayParamOut(cp, "tfePendingTcpSlot", tcpSlots);
    arrayParamOut(cp, "tfePendingTcpCreditHeld", tcpCreditHeld);
    arrayParamOut(cp, "tfePendingTcpState", tcpStates);
    arrayParamOut(cp, "tfePendingTcpDebugTid", tcpDebugTids);
    arrayParamOut(cp, "tfePendingTcpDebugSeqNum", tcpDebugSeqNums);
    arrayParamOut(cp, "tfePendingTcpDebugTokenBits", tcpDebugTokenBits);
    arrayParamOut(cp, "tfePendingTcpDebugDescriptorId",
                  tcpDebugDescriptorIds);
    arrayParamOut(cp, "tfePendingTcpDebugModuleId", tcpDebugModuleIds);
    arrayParamOut(cp, "tfePendingSnapshotValid", snapshotValid);
    arrayParamOut(cp, "tfePendingSnapshotContextId", snapshotContextIds);
    arrayParamOut(cp, "tfePendingSnapshotDescPtr", snapshotDescPtrs);
    arrayParamOut(cp, "tfePendingSnapshotEpoch", snapshotEpochs);
    arrayParamOut(cp, "tfePendingSnapshotOpcode", snapshotOpcodes);
    arrayParamOut(cp, "tfePendingSnapshotByteSize", snapshotByteSizes);
    arrayParamOut(cp, "tfePendingSnapshotBytes", snapshotBytes);
    arrayParamOut(cp, "tfePendingSnapshotDigest", snapshotDigests);
    arrayParamOut(cp, "tfePendingSnapshotDebugTid", snapshotDebugTids);
    arrayParamOut(cp, "tfePendingSnapshotDebugSeqNum",
                  snapshotDebugSeqNums);
    arrayParamOut(cp, "tfePendingSnapshotDebugTokenBits",
                  snapshotDebugTokenBits);
    arrayParamOut(cp, "tfePendingSnapshotDebugDescriptorId",
                  snapshotDebugDescriptorIds);
    arrayParamOut(cp, "tfePendingSnapshotDebugModuleId",
                  snapshotDebugModuleIds);
}

void
TensorFrontEnd::unserialize(CheckpointIn &cp)
{
    std::vector<uint64_t> freeSlots;
    std::vector<uint64_t> acceptIds;
    std::vector<uint64_t> robTids;
    std::vector<uint64_t> robSeqNums;
    std::vector<uint64_t> completionTokens;
    std::vector<uint64_t> completionSlots;
    std::vector<uint64_t> completionEpochs;
    std::vector<uint64_t> completionEngines;
    std::vector<uint64_t> completionResourceMasks;
    std::vector<uint64_t> completionVisibilityMasks;
    std::vector<uint64_t> completionReuseMasks;
    std::vector<uint64_t> completionReleaseRecordCounts;
    std::vector<std::string> completionReleaseRecordOwners;
    std::vector<uint64_t> completionReleaseRecordMasks;
    std::vector<uint64_t> completionReleaseRecordGates;
    std::vector<uint64_t> completionRangeDigests;
    std::vector<uint64_t> completionStates;
    std::vector<uint64_t> completionDebugTids;
    std::vector<uint64_t> completionDebugSeqNums;
    std::vector<uint64_t> completionDebugTokenBits;
    std::vector<uint64_t> completionDebugDescriptorIds;
    std::vector<uint64_t> completionDebugModuleIds;
    std::vector<uint64_t> tcpKinds;
    std::vector<uint64_t> tcpTokens;
    std::vector<uint64_t> tcpSlots;
    std::vector<uint64_t> tcpCreditHeld;
    std::vector<uint64_t> tcpStates;
    std::vector<uint64_t> tcpDebugTids;
    std::vector<uint64_t> tcpDebugSeqNums;
    std::vector<uint64_t> tcpDebugTokenBits;
    std::vector<uint64_t> tcpDebugDescriptorIds;
    std::vector<uint64_t> tcpDebugModuleIds;
    std::vector<uint64_t> snapshotValid;
    std::vector<uint64_t> snapshotContextIds;
    std::vector<uint64_t> snapshotDescPtrs;
    std::vector<uint64_t> snapshotEpochs;
    std::vector<uint64_t> snapshotOpcodes;
    std::vector<uint64_t> snapshotByteSizes;
    std::vector<uint64_t> snapshotBytes;
    std::vector<uint64_t> snapshotDigests;
    std::vector<uint64_t> snapshotDebugTids;
    std::vector<uint64_t> snapshotDebugSeqNums;
    std::vector<uint64_t> snapshotDebugTokenBits;
    std::vector<uint64_t> snapshotDebugDescriptorIds;
    std::vector<uint64_t> snapshotDebugModuleIds;
    std::vector<uint64_t> descriptorContextIds;
    std::vector<uint64_t> descriptorEpochValues;
    uint64_t epochCount = 0;
    uint64_t pendingCount = 0;

    paramIn(cp, "tfeAcceptedUopSeq", acceptedUopSeq);
    paramIn(cp, "tfeLastDescriptorDigest", lastDescriptorDigest);
    paramIn(cp, "tfeDescriptorFetches", descriptorFetches);
    paramIn(cp, "tfeDescriptorBufferHits", descriptorBufferHits);
    paramIn(cp, "tfeDescriptorBufferFills", descriptorBufferFills);
    paramIn(cp, "tfeTfenceDescAccepts", tfenceDescAccepts);
    paramIn(cp, "tfeDescriptorEpochCount", epochCount);
    arrayParamIn(cp, "tfeDescriptorEpochContext", descriptorContextIds);
    arrayParamIn(cp, "tfeDescriptorEpochValue", descriptorEpochValues);
    descriptorBuffer.unserialize(cp);
    arrayParamIn(cp, "tfeFreeTcpQueueSlots", freeSlots);
    paramIn(cp, "tfePendingTcpPublishCount", pendingCount);
    arrayParamIn(cp, "tfePendingAcceptId", acceptIds);
    arrayParamIn(cp, "tfePendingRobTid", robTids);
    arrayParamIn(cp, "tfePendingRobSeqNum", robSeqNums);
    arrayParamIn(cp, "tfePendingCompletionToken", completionTokens);
    arrayParamIn(cp, "tfePendingCompletionSlot", completionSlots);
    arrayParamIn(cp, "tfePendingCompletionEpoch", completionEpochs);
    arrayParamIn(cp, "tfePendingCompletionEngine", completionEngines);
    arrayParamIn(cp, "tfePendingCompletionResourceMask",
                 completionResourceMasks);
    arrayParamIn(cp, "tfePendingCompletionVisibilityReleaseMask",
                 completionVisibilityMasks);
    arrayParamIn(cp, "tfePendingCompletionReuseReleaseMask",
                 completionReuseMasks);
    arrayParamIn(cp, "tfePendingCompletionReleaseRecordCount",
                 completionReleaseRecordCounts);
    arrayParamIn(cp, "tfePendingCompletionReleaseRecordOwner",
                 completionReleaseRecordOwners);
    arrayParamIn(cp, "tfePendingCompletionReleaseRecordMask",
                 completionReleaseRecordMasks);
    arrayParamIn(cp, "tfePendingCompletionReleaseRecordGate",
                 completionReleaseRecordGates);
    arrayParamIn(cp, "tfePendingCompletionRangeDigest",
                 completionRangeDigests);
    arrayParamIn(cp, "tfePendingCompletionState", completionStates);
    arrayParamIn(cp, "tfePendingCompletionDebugTid", completionDebugTids);
    arrayParamIn(cp, "tfePendingCompletionDebugSeqNum",
                 completionDebugSeqNums);
    arrayParamIn(cp, "tfePendingCompletionDebugTokenBits",
                 completionDebugTokenBits);
    arrayParamIn(cp, "tfePendingCompletionDebugDescriptorId",
                 completionDebugDescriptorIds);
    arrayParamIn(cp, "tfePendingCompletionDebugModuleId",
                 completionDebugModuleIds);
    arrayParamIn(cp, "tfePendingTcpKind", tcpKinds);
    arrayParamIn(cp, "tfePendingTcpToken", tcpTokens);
    arrayParamIn(cp, "tfePendingTcpSlot", tcpSlots);
    arrayParamIn(cp, "tfePendingTcpCreditHeld", tcpCreditHeld);
    arrayParamIn(cp, "tfePendingTcpState", tcpStates);
    arrayParamIn(cp, "tfePendingTcpDebugTid", tcpDebugTids);
    arrayParamIn(cp, "tfePendingTcpDebugSeqNum", tcpDebugSeqNums);
    arrayParamIn(cp, "tfePendingTcpDebugTokenBits", tcpDebugTokenBits);
    arrayParamIn(cp, "tfePendingTcpDebugDescriptorId",
                 tcpDebugDescriptorIds);
    arrayParamIn(cp, "tfePendingTcpDebugModuleId", tcpDebugModuleIds);
    arrayParamIn(cp, "tfePendingSnapshotValid", snapshotValid);
    arrayParamIn(cp, "tfePendingSnapshotContextId", snapshotContextIds);
    arrayParamIn(cp, "tfePendingSnapshotDescPtr", snapshotDescPtrs);
    arrayParamIn(cp, "tfePendingSnapshotEpoch", snapshotEpochs);
    arrayParamIn(cp, "tfePendingSnapshotOpcode", snapshotOpcodes);
    arrayParamIn(cp, "tfePendingSnapshotByteSize", snapshotByteSizes);
    arrayParamIn(cp, "tfePendingSnapshotBytes", snapshotBytes);
    arrayParamIn(cp, "tfePendingSnapshotDigest", snapshotDigests);
    arrayParamIn(cp, "tfePendingSnapshotDebugTid", snapshotDebugTids);
    arrayParamIn(cp, "tfePendingSnapshotDebugSeqNum",
                 snapshotDebugSeqNums);
    arrayParamIn(cp, "tfePendingSnapshotDebugTokenBits",
                 snapshotDebugTokenBits);
    arrayParamIn(cp, "tfePendingSnapshotDebugDescriptorId",
                 snapshotDebugDescriptorIds);
    arrayParamIn(cp, "tfePendingSnapshotDebugModuleId",
                 snapshotDebugModuleIds);

    fatal_if(acceptIds.size() != pendingCount ||
             robTids.size() != pendingCount ||
             robSeqNums.size() != pendingCount ||
             completionTokens.size() != pendingCount ||
             completionSlots.size() != pendingCount ||
             completionEpochs.size() != pendingCount ||
             completionEngines.size() != pendingCount ||
             completionResourceMasks.size() != pendingCount ||
             completionVisibilityMasks.size() != pendingCount ||
             completionReuseMasks.size() != pendingCount ||
             completionReleaseRecordCounts.size() != pendingCount ||
             completionRangeDigests.size() != pendingCount ||
             completionStates.size() != pendingCount ||
             completionDebugTids.size() != pendingCount ||
             completionDebugSeqNums.size() != pendingCount ||
             completionDebugTokenBits.size() != pendingCount ||
             completionDebugDescriptorIds.size() != pendingCount ||
             completionDebugModuleIds.size() != pendingCount ||
             tcpKinds.size() != pendingCount ||
             tcpTokens.size() != pendingCount ||
             tcpSlots.size() != pendingCount ||
             tcpCreditHeld.size() != pendingCount ||
             tcpStates.size() != pendingCount ||
             tcpDebugTids.size() != pendingCount ||
             tcpDebugSeqNums.size() != pendingCount ||
             tcpDebugTokenBits.size() != pendingCount ||
             tcpDebugDescriptorIds.size() != pendingCount ||
             tcpDebugModuleIds.size() != pendingCount ||
             snapshotValid.size() != pendingCount ||
             snapshotContextIds.size() != pendingCount ||
             snapshotDescPtrs.size() != pendingCount ||
             snapshotEpochs.size() != pendingCount ||
             snapshotOpcodes.size() != pendingCount ||
             snapshotByteSizes.size() != pendingCount ||
             snapshotDigests.size() != pendingCount ||
             snapshotDebugTids.size() != pendingCount ||
             snapshotDebugSeqNums.size() != pendingCount ||
             snapshotDebugTokenBits.size() != pendingCount ||
             snapshotDebugDescriptorIds.size() != pendingCount ||
             snapshotDebugModuleIds.size() != pendingCount,
             "%s checkpoint TFE pending TCP arrays have inconsistent sizes\n",
             frontendName.c_str());
    uint64_t total_snapshot_bytes = 0;
    for (auto size : snapshotByteSizes) {
        fatal_if(size != dmaDescriptorSize &&
                 size != tcpDescriptorSize &&
                 size != ldstDescriptorSize &&
                 size != mmaBaseDescriptorSize &&
                 size != mmaExtendedDescriptorSize,
                 "%s checkpoint TFE pending descriptor snapshot has "
                 "invalid byte size %llu\n",
                 frontendName.c_str(),
                 static_cast<unsigned long long>(size));
        total_snapshot_bytes += size;
    }
    fatal_if(snapshotBytes.size() != total_snapshot_bytes,
             "%s checkpoint TFE pending descriptor byte stream has "
             "inconsistent size\n",
             frontendName.c_str());
    fatal_if(completionReleaseRecordOwners.size() !=
                 completionReleaseRecordMasks.size() ||
             completionReleaseRecordOwners.size() !=
                 completionReleaseRecordGates.size(),
             "%s checkpoint TFE release record arrays have inconsistent "
             "sizes\n",
             frontendName.c_str());
    fatal_if(descriptorContextIds.size() != epochCount ||
             descriptorEpochValues.size() != epochCount,
             "%s checkpoint TFE descriptor epoch arrays have inconsistent "
             "sizes\n",
             frontendName.c_str());

    freeTcpQueueSlots.clear();
    for (auto slot : freeSlots) {
        freeTcpQueueSlots.push_back(static_cast<uint16_t>(slot));
    }
    descriptorEpochs.clear();
    for (uint64_t i = 0; i < epochCount; ++i) {
        descriptorEpochs[static_cast<ContextID>(descriptorContextIds[i])] =
            descriptorEpochValues[i];
    }

    pendingTcpPublishes.clear();
    std::size_t release_record_index = 0;
    std::size_t snapshot_byte_offset = 0;
    for (uint64_t i = 0; i < pendingCount; ++i) {
        TfeAcceptBundle bundle;
        bundle.acceptId = acceptIds[i];
        bundle.robKey.tid = static_cast<ThreadID>(robTids[i]);
        bundle.robKey.seqNum = static_cast<InstSeqNum>(robSeqNums[i]);
        bundle.completion.acceptId = acceptIds[i];
        bundle.completion.provisionalToken.bits = completionTokens[i];
        bundle.completion.slot = static_cast<uint16_t>(completionSlots[i]);
        bundle.completion.epoch = static_cast<uint16_t>(completionEpochs[i]);
        bundle.completion.engine =
            static_cast<CompletionEngine>(completionEngines[i]);
        bundle.completion.resourceMask = completionResourceMasks[i];
        bundle.completion.visibilityReleaseMask = completionVisibilityMasks[i];
        bundle.completion.reuseReleaseMask = completionReuseMasks[i];
        bundle.completion.releaseRecords.clear();
        uint64_t visibility_mask = 0;
        uint64_t reuse_mask = 0;
        for (uint64_t record = 0; record < completionReleaseRecordCounts[i];
             ++record) {
            fatal_if(release_record_index >=
                         completionReleaseRecordOwners.size(),
                     "%s checkpoint TFE release records end inside bundle "
                     "%llu\n",
                     frontendName.c_str(),
                     static_cast<unsigned long long>(i));
            ResourceReleaseRecord release_record;
            release_record.ownerModule =
                completionReleaseRecordOwners[release_record_index];
            release_record.releaseMask =
                completionReleaseRecordMasks[release_record_index];
            release_record.gateClass = static_cast<ReleaseGateClass>(
                completionReleaseRecordGates[release_record_index]);
            fatal_if(release_record.ownerModule.empty() ||
                     release_record.releaseMask == 0 ||
                     (release_record.gateClass !=
                          ReleaseGateClass::Visibility &&
                      release_record.gateClass != ReleaseGateClass::Reuse),
                     "%s checkpoint TFE bundle %llu has invalid release "
                     "record\n",
                     frontendName.c_str(),
                     static_cast<unsigned long long>(i));
            if (release_record.gateClass == ReleaseGateClass::Visibility) {
                visibility_mask |= release_record.releaseMask;
            } else {
                reuse_mask |= release_record.releaseMask;
            }
            bundle.completion.releaseRecords.push_back(release_record);
            ++release_record_index;
        }
        fatal_if(bundle.completion.resourceMask !=
                     (visibility_mask | reuse_mask) ||
                 bundle.completion.visibilityReleaseMask != visibility_mask ||
                 bundle.completion.reuseReleaseMask != reuse_mask,
                 "%s checkpoint TFE bundle %llu release records do not "
                 "match cached masks\n",
                 frontendName.c_str(),
                 static_cast<unsigned long long>(i));
        bundle.completion.rangeDigest = completionRangeDigests[i];
        bundle.completion.state =
            static_cast<TfeReservationState>(completionStates[i]);
        bundle.completion.debugId.tid =
            static_cast<ThreadID>(completionDebugTids[i]);
        bundle.completion.debugId.seqNum =
            static_cast<InstSeqNum>(completionDebugSeqNums[i]);
        bundle.completion.debugId.tokenBits = completionDebugTokenBits[i];
        bundle.completion.debugId.descriptorId =
            completionDebugDescriptorIds[i];
        bundle.completion.debugId.moduleId =
            static_cast<uint32_t>(completionDebugModuleIds[i]);
        bundle.tcpQueue.kind =
            static_cast<DownstreamReservationKind>(tcpKinds[i]);
        bundle.tcpQueue.acceptId = acceptIds[i];
        bundle.tcpQueue.robKey = bundle.robKey;
        bundle.tcpQueue.provisionalToken.bits = tcpTokens[i];
        bundle.tcpQueue.queueSlot = static_cast<uint16_t>(tcpSlots[i]);
        bundle.tcpQueue.creditHeld = tcpCreditHeld[i] != 0;
        bundle.tcpQueue.state =
            static_cast<TfeReservationState>(tcpStates[i]);
        bundle.tcpQueue.debugId.tid = static_cast<ThreadID>(tcpDebugTids[i]);
        bundle.tcpQueue.debugId.seqNum =
            static_cast<InstSeqNum>(tcpDebugSeqNums[i]);
        bundle.tcpQueue.debugId.tokenBits = tcpDebugTokenBits[i];
        bundle.tcpQueue.debugId.descriptorId = tcpDebugDescriptorIds[i];
        bundle.tcpQueue.debugId.moduleId =
            static_cast<uint32_t>(tcpDebugModuleIds[i]);
        bundle.descriptorSnapshot.valid = snapshotValid[i] != 0;
        bundle.descriptorSnapshot.contextId =
            static_cast<ContextID>(snapshotContextIds[i]);
        bundle.descriptorSnapshot.descPtr = snapshotDescPtrs[i];
        bundle.descriptorSnapshot.descEpoch = snapshotEpochs[i];
        bundle.descriptorSnapshot.opcode =
            static_cast<XtmOpcode>(snapshotOpcodes[i]);
        bundle.descriptorSnapshot.bytes.clear();
        bundle.descriptorSnapshot.bytes.reserve(snapshotByteSizes[i]);
        for (uint64_t byte = 0; byte < snapshotByteSizes[i]; ++byte) {
            bundle.descriptorSnapshot.bytes.push_back(
                static_cast<uint8_t>(
                    snapshotBytes[snapshot_byte_offset + byte]));
        }
        snapshot_byte_offset += snapshotByteSizes[i];
        bundle.descriptorSnapshot.digest = snapshotDigests[i];
        bundle.descriptorSnapshot.debugId.tid =
            static_cast<ThreadID>(snapshotDebugTids[i]);
        bundle.descriptorSnapshot.debugId.seqNum =
            static_cast<InstSeqNum>(snapshotDebugSeqNums[i]);
        bundle.descriptorSnapshot.debugId.tokenBits =
            snapshotDebugTokenBits[i];
        bundle.descriptorSnapshot.debugId.descriptorId =
            snapshotDebugDescriptorIds[i];
        bundle.descriptorSnapshot.debugId.moduleId =
            static_cast<uint32_t>(snapshotDebugModuleIds[i]);
        LpuErrorCode snapshot_error = LpuErrorCode::None;
        bool parsed_ok = false;
        if (bundle.tcpQueue.kind == DownstreamReservationKind::DmaQueue &&
            bundle.descriptorSnapshot.opcode == XtmOpcode::Tdma) {
            DmaQueueEntry::DescriptorSnapshot parsed_dma;
            parsed_ok = parseDmaDescriptor(
                bundle.descriptorSnapshot.bytes, parsed_dma, snapshot_error);
            if (parsed_ok) {
                bundle.descriptorSnapshot.parsed.type = dmaDescriptorType;
                bundle.descriptorSnapshot.parsed.version =
                    dmaDescriptorVersion;
                bundle.descriptorSnapshot.parsed.length =
                    bundle.descriptorSnapshot.bytes.size();
                bundle.descriptorSnapshot.parsed.dir =
                    parsed_dma.dir == DmaQueueEntry::Direction::GmemToSmem ?
                    0 : 1;
                bundle.descriptorSnapshot.parsed.flags =
                    loadLe32(bundle.descriptorSnapshot.bytes, 0x04);
                bundle.descriptorSnapshot.parsed.saddr = parsed_dma.saddr;
            }
        } else if (bundle.tcpQueue.kind == DownstreamReservationKind::TcpQueue &&
            bundle.descriptorSnapshot.opcode == XtmOpcode::Tcp) {
            parsed_ok = parseTcpDescriptor(
                bundle.descriptorSnapshot.bytes,
                bundle.descriptorSnapshot.parsed, snapshot_error);
        } else if (bundle.tcpQueue.kind ==
                       DownstreamReservationKind::MmaQueue &&
                   bundle.descriptorSnapshot.opcode ==
                       XtmOpcode::TmmaLaunch) {
            MmaDescriptorSnapshot parsed_mma;
            parsed_ok = parseMmaDescriptor(
                bundle.descriptorSnapshot.bytes, parsed_mma,
                snapshot_error);
            if (parsed_ok) {
                bundle.descriptorSnapshot.parsed.type =
                    mmaDescriptorType;
                bundle.descriptorSnapshot.parsed.version =
                    mmaDescriptorVersion;
                bundle.descriptorSnapshot.parsed.length =
                    bundle.descriptorSnapshot.bytes.size();
            }
        } else if (bundle.tcpQueue.kind ==
                       DownstreamReservationKind::LdstQueue &&
                   (bundle.descriptorSnapshot.opcode == XtmOpcode::Tld ||
                    bundle.descriptorSnapshot.opcode == XtmOpcode::Tst)) {
            LdstQueueEntry::DescriptorSnapshot parsed_ldst;
            parsed_ok = parseLdstDescriptor(
                bundle.descriptorSnapshot.bytes, parsed_ldst, snapshot_error);
            if (parsed_ok) {
                const uint32_t header =
                    loadLe32(bundle.descriptorSnapshot.bytes, 0x00);
                bundle.descriptorSnapshot.parsed.type = byteAt(header, 0);
                bundle.descriptorSnapshot.parsed.version = byteAt(header, 8);
                bundle.descriptorSnapshot.parsed.length = byteAt(header, 16);
                bundle.descriptorSnapshot.parsed.flags =
                    loadLe32(bundle.descriptorSnapshot.bytes, 0x04);
                bundle.descriptorSnapshot.parsed.taddr =
                    parsed_ldst.taddr.bits;
                bundle.descriptorSnapshot.parsed.tOffset =
                    parsed_ldst.tOffset;
                bundle.descriptorSnapshot.parsed.elemCount =
                    parsed_ldst.elemCount;
                bundle.descriptorSnapshot.parsed.dtype =
                    static_cast<uint8_t>(parsed_ldst.dtype);
                bundle.descriptorSnapshot.parsed.layout =
                    static_cast<uint8_t>(parsed_ldst.laneOrder);
                bundle.descriptorSnapshot.parsed.halfSplitOffset =
                    parsed_ldst.halfSplitOffset;
            }
        }
        fatal_if(!parsed_ok ||
                 bundle.descriptorSnapshot.digest !=
                     descriptorDigest(bundle.descriptorSnapshot.bytes),
                 "%s checkpoint TFE pending descriptor snapshot %llu is "
                 "invalid\n",
                 frontendName.c_str(), static_cast<unsigned long long>(i));
        fatal_if((bundle.tcpQueue.kind !=
                      DownstreamReservationKind::DmaQueue &&
                  bundle.tcpQueue.kind !=
                      DownstreamReservationKind::TcpQueue &&
                  bundle.tcpQueue.kind !=
                      DownstreamReservationKind::MmaQueue &&
                  bundle.tcpQueue.kind !=
                      DownstreamReservationKind::LdstQueue) ||
                 !bundle.downstreamReservationsCommitted(),
                 "%s checkpoint TFE pending publish is not a committed "
                 "typed reservation\n",
                 frontendName.c_str());
        pendingTcpPublishes.push_back(bundle);
    }
    fatal_if(release_record_index != completionReleaseRecordOwners.size(),
             "%s checkpoint TFE has trailing release records\n",
             frontendName.c_str());
}

} // namespace gem5::lpu
