#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <type_traits>

#include "base/gtest/serialization_fixture.hh"
#include "base/statistics.hh"
#include "lpu/common/lpu_stats.hh"
#include "lpu/mem/TmemSubsystem.hh"
#include "lpu/state/taddr_table.hh"
#include "sim/root.hh"
#include "sim/serialize.hh"

namespace gem5
{

Root *Root::_root = nullptr;

} // namespace gem5

namespace gem5::lpu
{

namespace
{

constexpr uint64_t TmemSize = 256 * 1024;
constexpr uint64_t DecodedGroupBytes = 64 * 1024;
constexpr uint64_t BankWordBytes = 32;
constexpr uint64_t MaxRequestBytes = 256;

ResolvedTmemRange
resolvedRange(
    uint8_t base_window, uint32_t base_offset, uint32_t size,
    TAddrClass alloc_class = TAddrClass::Data)
{
    ResolvedTmemRange range;
    TAddrBits bits;
    bits.slot = 1;
    bits.epoch = 1;
    bits.classTag = alloc_class;
    bits.profileTag = 0;
    bits.kind = 1;
    range.taddr = encodeTAddr(bits);
    range.epoch = 1;
    range.allocClass = alloc_class;
    range.baseWindow = base_window;
    range.baseOffset = base_offset;
    range.sizeBytes = size;
    range.roleHint = TAddrRoleHint::OAcc;
    range.setId = 1;
    range.preferredGroup = 0;
    range.groupMask = 0x1;
    return range;
}

TmemResolvedReq
makeResolvedReq(
    TmemOp op, const ResolvedTmemRange &range, uint32_t offset,
    uint16_t bytes, const LayoutRow &layout)
{
    TmemResolvedReq req;
    req.header.sourceModule = "TmemSubsystemTest";
    req.header.destModule = "TmemSubsystem";
    req.header.ownership = PayloadOwnership::CopiedBytes;
    req.op = op;
    req.accessKind = TmemAccessKind::BackendUnitTest;
    req.range = range;
    req.tOffset = offset;
    req.bytes = bytes;
    req.layoutRow = layout;
    req.clientId = TmemClientId::BackendUnitTest;
    return req;
}

LpuReqHeader
testHeader(uint64_t seq)
{
    LpuReqHeader hdr;
    hdr.sourceModule = "TmemSubsystemTest";
    hdr.destModule = "TmemSubsystem";
    hdr.contextId = 1;
    hdr.tid = 0;
    hdr.seqNum = seq;
    hdr.debugId.tid = 0;
    hdr.debugId.seqNum = seq;
    return hdr;
}

void
commitTaddrControl(TAddrTable &taddr)
{
    taddr.evaluate();
    taddr.commitTick();
}

TAddr
allocTmemTaddr(TAddrTable &taddr, TAddrClass alloc_class, uint32_t bytes)
{
    TAddrAllocReq req;
    req.header = testHeader(1);
    req.header.destModule = "TAddrTable";
    req.requestWord = static_cast<uint64_t>(alloc_class) << 4;
    while ((32U << (req.requestWord & 0xf)) < bytes) {
        ++req.requestWord;
    }
    req.allocClass = alloc_class;

    auto resp = taddr.tryAllocAtRobHead(req);
    EXPECT_EQ(resp.status, LpuStatus::Accept);
    EXPECT_TRUE(resp.taddr.validBits());
    commitTaddrControl(taddr);
    return resp.taddr;
}

class TmemSubsystemTest : public testing::Test
{
  protected:
    statistics::Group statsRoot{nullptr};
    TmemSubsystem tmem{"tmem_subsystem.test", TmemSize, nullptr,
                       &statsRoot};

    TmemAccessResp
    expectRead(const TmemResolvedReq &req)
    {
        auto admission = tmem.tryAcceptResolved(req);
        EXPECT_EQ(admission.status, LpuStatus::Accept);
        EXPECT_NE(admission.token.value, 0);
        auto resp = tmem.takeResp(req.clientId);
        EXPECT_TRUE(resp.has_value());
        EXPECT_EQ(resp->status, LpuStatus::DoneOk);
        EXPECT_EQ(resp->bytes, req.bytes);
        tmem.commitTick();
        return *resp;
    }

    void
    expectWrite(const TmemResolvedReq &req)
    {
        auto admission = tmem.tryAcceptResolved(req);
        EXPECT_EQ(admission.status, LpuStatus::Accept);
        EXPECT_NE(admission.token.value, 0);
        EXPECT_TRUE(tmem.hasPendingCommit());
        EXPECT_EQ(tmem.drain(), DrainState::Draining);
        tmem.commitTick();
        EXPECT_FALSE(tmem.hasPendingCommit());
        EXPECT_EQ(tmem.drain(), DrainState::Drained);
    }
};

class TmemSubsystemSerializationTest : public SerializationFixture
{
};

uint8_t
decodedGroup(Addr normalized_addr)
{
    return (normalized_addr >> 16) & 0x3;
}

uint8_t
bankInGroup(Addr normalized_addr)
{
    const uint64_t group_offset = normalized_addr & (DecodedGroupBytes - 1);
    return (group_offset >> 5) & 0xf;
}

} // namespace

TEST_F(TmemSubsystemTest, ProfileGeometry4Bg)
{
    EXPECT_EQ(tmem.capacity(), TmemSize);
    EXPECT_TRUE(tmem.containsNormalized(0, 1));
    EXPECT_TRUE(tmem.containsNormalized(TmemSize - 1, 1));
    EXPECT_FALSE(tmem.containsNormalized(TmemSize, 1));

    const auto resp = expectRead(
        makeResolvedReq(TmemOp::Read, resolvedRange(0, 0, TmemSize), 0,
                        MaxRequestBytes, tmemLinearLayoutRow()));
    EXPECT_EQ(resp.projection.layoutEntry, LayoutRowId::TmemLinear);
    EXPECT_EQ(resp.projection.decodedGroup, 0);
    EXPECT_EQ(resp.projection.lane256, 0);
    EXPECT_EQ(resp.projection.bankMask, 0x00ff);
    EXPECT_TRUE(resp.projection.singleDecodedGroup);
    EXPECT_TRUE(resp.projection.peakClean);
    EXPECT_EQ(resp.projection.byteMap[0].bankInGroup, 0);
    EXPECT_EQ(resp.projection.byteMap[BankWordBytes].bankInGroup, 1);
    EXPECT_EQ(resp.projection.byteMap[MaxRequestBytes - 1].bankInGroup, 7);

    const auto group3_resp = expectRead(
        makeResolvedReq(TmemOp::Read, resolvedRange(3, 0, DecodedGroupBytes),
                        0, 32, tmemLinearLayoutRow()));
    EXPECT_EQ(group3_resp.projection.decodedGroup, 3);
    EXPECT_EQ(group3_resp.projection.byteMap[0].decodedGroup, 3);
    EXPECT_EQ(group3_resp.projection.byteMap[0].normalizedAddr,
              3 * DecodedGroupBytes);
}

TEST_F(TmemSubsystemTest, SramReqFieldAudit)
{
    static_assert(std::is_standard_layout_v<SramPortReq>);

    EXPECT_EQ(offsetof(SramPortReq, header), 0);
    EXPECT_GT(offsetof(SramPortReq, addr), offsetof(SramPortReq, op));
    EXPECT_GT(offsetof(SramPortReq, layoutRow), offsetof(SramPortReq, bytes));
    EXPECT_GT(offsetof(SramPortReq, writeData),
              offsetof(SramPortReq, layoutRow));
    EXPECT_GT(offsetof(SramPortReq, clientId),
              offsetof(SramPortReq, writeData));
    EXPECT_GT(offsetof(SramPortReq, debugId),
              offsetof(SramPortReq, clientId));

    const std::size_t end_of_allowed_fields =
        offsetof(SramPortReq, debugId) + sizeof(DebugId);
    const std::size_t aligned_end =
        ((end_of_allowed_fields + alignof(SramPortReq) - 1) /
         alignof(SramPortReq)) * alignof(SramPortReq);
    EXPECT_EQ(sizeof(SramPortReq), aligned_end);
}

TEST_F(TmemSubsystemTest, TaddrLookupDecodeIgnoresHints)
{
    auto range = resolvedRange(2, 0, DecodedGroupBytes);
    range.preferredGroup = 0;
    range.groupMask = 0x1;

    const auto resp = expectRead(
        makeResolvedReq(TmemOp::Read, range, 0, MaxRequestBytes,
                        tmemLinearLayoutRow()));
    EXPECT_EQ(resp.projection.decodedGroup, 2);
    EXPECT_EQ(resp.projection.byteMap[0].decodedGroup, 2);
    EXPECT_EQ(decodedGroup(resp.projection.byteMap[0].normalizedAddr), 2);
}

TEST_F(TmemSubsystemTest, LinearProjectionReadWrite)
{
    auto write_req = makeResolvedReq(
        TmemOp::Write, resolvedRange(1, 0, DecodedGroupBytes), 256,
        MaxRequestBytes, tmemLinearLayoutRow());
    for (uint16_t i = 0; i < MaxRequestBytes; ++i) {
        write_req.writeData.data[i] = static_cast<uint8_t>(i ^ 0x3c);
    }
    expectWrite(write_req);

    const auto resp = expectRead(
        makeResolvedReq(TmemOp::Read, resolvedRange(1, 0, DecodedGroupBytes),
                        256, MaxRequestBytes, tmemLinearLayoutRow()));
    EXPECT_EQ(resp.projection.decodedGroup, 1);
    EXPECT_EQ(resp.projection.lane256, 1);
    EXPECT_EQ(resp.projection.bankMask, 0xff00);

    for (uint16_t i = 0; i < MaxRequestBytes; ++i) {
        const Addr normalized = DecodedGroupBytes + 256 + i;
        const auto &span_byte = resp.projection.byteMap[i];
        EXPECT_EQ(span_byte.containerLane, i);
        EXPECT_EQ(span_byte.normalizedAddr, normalized);
        EXPECT_EQ(span_byte.decodedGroup, decodedGroup(normalized));
        EXPECT_EQ(span_byte.bankInGroup, bankInGroup(normalized));
        EXPECT_EQ(resp.readData.data[i], static_cast<uint8_t>(i ^ 0x3c));
    }
}

TEST_F(TmemSubsystemTest, DualLaneSamePhaseGrant)
{
    const auto range = resolvedRange(0, 0, DecodedGroupBytes);
    auto low = makeResolvedReq(
        TmemOp::Read, range, 0, MaxRequestBytes, tmemLinearLayoutRow(1));
    auto high = makeResolvedReq(
        TmemOp::Read, range, 256, MaxRequestBytes, tmemLinearLayoutRow(1));

    auto first = tmem.tryAcceptResolved(low);
    EXPECT_EQ(first.status, LpuStatus::Accept);
    auto second = tmem.tryAcceptResolved(high);
    EXPECT_EQ(second.status, LpuStatus::Accept);

    auto first_resp = tmem.takeResp(TmemClientId::BackendUnitTest);
    auto second_resp = tmem.takeResp(TmemClientId::BackendUnitTest);
    ASSERT_TRUE(first_resp.has_value());
    ASSERT_TRUE(second_resp.has_value());
    EXPECT_EQ(first_resp->projection.bankMask, 0x00ff);
    EXPECT_EQ(second_resp->projection.bankMask, 0xff00);
    EXPECT_EQ(first_resp->projection.schedulePhase, 1);
    EXPECT_EQ(second_resp->projection.schedulePhase, 1);
    tmem.commitTick();
}

TEST_F(TmemSubsystemTest, DualLaneDirectionMismatchReplay)
{
    const auto range = resolvedRange(0, 0, DecodedGroupBytes);
    auto read = makeResolvedReq(
        TmemOp::Read, range, 0, MaxRequestBytes, tmemLinearLayoutRow());
    auto write = makeResolvedReq(
        TmemOp::Write, range, 256, MaxRequestBytes, tmemLinearLayoutRow());

    auto first = tmem.tryAcceptResolved(read);
    EXPECT_EQ(first.status, LpuStatus::Accept);
    auto second = tmem.tryAcceptResolved(write);
    EXPECT_EQ(second.status, LpuStatus::Replay);
    EXPECT_EQ(second.replayReason,
              TmemReplayReason::ReadWriteSubphaseConflict);
    tmem.takeResp(TmemClientId::BackendUnitTest);
    tmem.commitTick();
}

TEST(TmemSubsystemSharedStatsTest, RecordsAdmissionStatusBytesAndDualLane)
{
    statistics::Group stats_root{nullptr};
    LpuStatsRoot shared_stats{&stats_root};
    TmemSubsystem tmem{"tmem_shared_stats.test", TmemSize, nullptr,
                       &stats_root};
    tmem.setSharedStats(&shared_stats);

    const auto range = resolvedRange(0, 0, DecodedGroupBytes);
    auto low = makeResolvedReq(
        TmemOp::Read, range, 0, MaxRequestBytes, tmemLinearLayoutRow());
    auto high = makeResolvedReq(
        TmemOp::Read, range, 256, MaxRequestBytes, tmemLinearLayoutRow());

    auto admission = tmem.tryAcceptResolved(low);
    EXPECT_EQ(admission.status, LpuStatus::Accept);
    admission = tmem.tryAcceptResolved(high);
    EXPECT_EQ(admission.status, LpuStatus::Accept);
    EXPECT_EQ(shared_stats.tmem.bytesByClient[
                  static_cast<unsigned>(TmemClientId::BackendUnitTest)]
                  .value(),
              512);
    EXPECT_EQ(shared_stats.tmem.bytesByGroupDirection[0].value(), 512);

    auto low_resp = tmem.takeResp(TmemClientId::BackendUnitTest);
    auto high_resp = tmem.takeResp(TmemClientId::BackendUnitTest);
    EXPECT_TRUE(low_resp.has_value());
    EXPECT_TRUE(high_resp.has_value());
    tmem.commitTick();
    EXPECT_EQ(shared_stats.tmem.dualLaneGrants.value(), 1);

    auto write = makeResolvedReq(
        TmemOp::Write, range, 512, MaxRequestBytes, tmemLinearLayoutRow());
    admission = tmem.tryAcceptResolved(write);
    EXPECT_EQ(admission.status, LpuStatus::Accept);
    tmem.commitTick();
    EXPECT_EQ(shared_stats.tmem.bytesByGroupDirection[1].value(), 256);

    auto first = makeResolvedReq(
        TmemOp::Read, range, 0, MaxRequestBytes, tmemLinearLayoutRow(0));
    auto wrong_phase = makeResolvedReq(
        TmemOp::Read, range, 256, MaxRequestBytes, tmemLinearLayoutRow(1));
    admission = tmem.tryAcceptResolved(first);
    EXPECT_EQ(admission.status, LpuStatus::Accept);
    admission = tmem.tryAcceptResolved(wrong_phase);
    EXPECT_EQ(admission.status, LpuStatus::Replay);
    EXPECT_EQ(shared_stats.tmem.replayByReason[
                  static_cast<unsigned>(
                      TmemReplayReason::SchedulePhaseMismatch)]
                  .value(),
              1);
    tmem.takeResp(TmemClientId::BackendUnitTest);
    tmem.commitTick();

    auto bounds = makeResolvedReq(
        TmemOp::Read, resolvedRange(0, 0, 64), 48, 32,
        tmemLinearLayoutRow());
    admission = tmem.tryAcceptResolved(bounds);
    EXPECT_EQ(admission.status, LpuStatus::Reject);
    EXPECT_EQ(shared_stats.tmem.rejectByReason[
                  static_cast<unsigned>(TmemRejectReason::BoundsFault)]
                  .value(),
              1);

    TmemAccessReq unresolved;
    unresolved.header.sourceModule = "TmemSubsystemSharedStatsTest";
    unresolved.clientId = TmemClientId::BackendUnitTest;
    unresolved.bytes = 16;
    unresolved.layoutRow = tmemLinearLayoutRow();
    admission = tmem.tryAccept(unresolved);
    EXPECT_EQ(admission.status, LpuStatus::Stall);
    EXPECT_EQ(shared_stats.tmem.stallByReason[
                  static_cast<unsigned>(TmemStallReason::TaddrLookupBusy)]
                  .value(),
              1);
}

TEST_F(TmemSubsystemTest, DualLaneSchedulePhaseMismatchReplay)
{
    const auto range = resolvedRange(0, 0, DecodedGroupBytes);
    auto first_req = makeResolvedReq(
        TmemOp::Read, range, 0, MaxRequestBytes, tmemLinearLayoutRow(0));
    auto second_req = makeResolvedReq(
        TmemOp::Read, range, 256, MaxRequestBytes, tmemLinearLayoutRow(1));

    auto first = tmem.tryAcceptResolved(first_req);
    EXPECT_EQ(first.status, LpuStatus::Accept);
    auto second = tmem.tryAcceptResolved(second_req);
    EXPECT_EQ(second.status, LpuStatus::Replay);
    EXPECT_EQ(second.replayReason, TmemReplayReason::SchedulePhaseMismatch);
    tmem.takeResp(TmemClientId::BackendUnitTest);
    tmem.commitTick();
}

TEST_F(TmemSubsystemTest, LocalBankOverlapReplay)
{
    const auto range = resolvedRange(0, 0, DecodedGroupBytes);
    auto first_req = makeResolvedReq(
        TmemOp::Read, range, 0, MaxRequestBytes, tmemLinearLayoutRow());
    auto second_req = makeResolvedReq(
        TmemOp::Read, range, 0, MaxRequestBytes, tmemLinearLayoutRow());

    auto first = tmem.tryAcceptResolved(first_req);
    EXPECT_EQ(first.status, LpuStatus::Accept);
    auto second = tmem.tryAcceptResolved(second_req);
    EXPECT_EQ(second.status, LpuStatus::Replay);
    EXPECT_EQ(second.replayReason, TmemReplayReason::LocalBankOverlap);
    tmem.takeResp(TmemClientId::BackendUnitTest);
    tmem.commitTick();
}

TEST_F(TmemSubsystemTest, TcpReadCanCopyAccResultBytes)
{
    statistics::Group stats_root{nullptr};
    TAddrTable taddr{"tmem_tcp_read_acc.taddr", TmemSize, &stats_root};
    TmemSubsystem local_tmem{
        "tmem_tcp_read_acc.tmem", TmemSize, &taddr, &stats_root};
    const TAddr acc = allocTmemTaddr(taddr, TAddrClass::Acc, 256);

    TmemAccessReq drain;
    drain.header = testHeader(2);
    drain.op = TmemOp::Write;
    drain.accessKind = TmemAccessKind::MmaDWrite;
    drain.taddr = acc;
    drain.bytes = 4;
    drain.layoutRow = tmemResultCDLinearLayoutRow();
    drain.clientId = TmemClientId::MmaDDrain;
    drain.writeData.data[0] = 0x00;
    drain.writeData.data[1] = 0x00;
    drain.writeData.data[2] = 0x00;
    drain.writeData.data[3] = 0x43;
    EXPECT_EQ(local_tmem.tryAccept(drain).status, LpuStatus::Accept);
    local_tmem.commitTick();

    TmemAccessReq copy;
    copy.header = testHeader(3);
    copy.op = TmemOp::Read;
    copy.accessKind = TmemAccessKind::TcpRead;
    copy.taddr = acc;
    copy.bytes = 4;
    copy.layoutRow = tmemLinearLayoutRow();
    copy.clientId = TmemClientId::TcpEngine;
    EXPECT_EQ(local_tmem.tryAccept(copy).status, LpuStatus::Accept);

    auto resp = local_tmem.takeResp(TmemClientId::TcpEngine);
    ASSERT_TRUE(resp.has_value());
    EXPECT_EQ(resp->status, LpuStatus::DoneOk);
    EXPECT_EQ(resp->readData.data[0], 0x00);
    EXPECT_EQ(resp->readData.data[1], 0x00);
    EXPECT_EQ(resp->readData.data[2], 0x00);
    EXPECT_EQ(resp->readData.data[3], 0x43);
}

TEST_F(TmemSubsystemTest, TcpWriteStillRejectsAccClass)
{
    statistics::Group stats_root{nullptr};
    TAddrTable taddr{"tmem_tcp_write_acc.taddr", TmemSize, &stats_root};
    TmemSubsystem local_tmem{
        "tmem_tcp_write_acc.tmem", TmemSize, &taddr, &stats_root};
    const TAddr acc = allocTmemTaddr(taddr, TAddrClass::Acc, 256);

    TmemAccessReq copy;
    copy.header = testHeader(4);
    copy.op = TmemOp::Write;
    copy.accessKind = TmemAccessKind::TcpWrite;
    copy.taddr = acc;
    copy.bytes = 4;
    copy.layoutRow = tmemLinearLayoutRow();
    copy.clientId = TmemClientId::TcpEngine;
    auto admission = local_tmem.tryAccept(copy);
    EXPECT_EQ(admission.status, LpuStatus::Reject);
    EXPECT_EQ(admission.rejectReason, TmemRejectReason::ProtectionFault);
    EXPECT_EQ(admission.error, LpuErrorCode::ProtectionFault);
}

TEST_F(TmemSubsystemTest, BoundsFaultNoMutation)
{
    const auto range = resolvedRange(0, 0, 64);
    auto valid_write =
        makeResolvedReq(TmemOp::Write, range, 0, 32, tmemLinearLayoutRow());
    for (uint16_t i = 0; i < valid_write.bytes; ++i) {
        valid_write.writeData.data[i] = 0x7d;
    }
    expectWrite(valid_write);

    auto out_of_bounds =
        makeResolvedReq(TmemOp::Write, range, 48, 32, tmemLinearLayoutRow());
    for (uint16_t i = 0; i < out_of_bounds.bytes; ++i) {
        out_of_bounds.writeData.data[(48 + i) & 0xff] = 0xe1;
    }
    const auto admission = tmem.tryAcceptResolved(out_of_bounds);
    EXPECT_EQ(admission.status, LpuStatus::Reject);
    EXPECT_EQ(admission.rejectReason, TmemRejectReason::BoundsFault);
    EXPECT_FALSE(tmem.hasPendingCommit());
    EXPECT_FALSE(tmem.respReady(TmemClientId::BackendUnitTest));

    const auto resp =
        expectRead(makeResolvedReq(TmemOp::Read, range, 0, 64,
                                   tmemLinearLayoutRow()));
    for (uint16_t i = 0; i < 32; ++i) {
        EXPECT_EQ(resp.readData.data[i], 0x7d);
    }
    for (uint16_t i = 32; i < 64; ++i) {
        EXPECT_EQ(resp.readData.data[i], 0);
    }
}

TEST_F(TmemSubsystemTest, ResultSubphaseReservation)
{
    TmemResultSubphaseReq cfill;
    cfill.header.sourceModule = "TmemSubsystemTest";
    cfill.decodedGroup = 1;
    cfill.accessKind = TmemAccessKind::MmaCRead;
    cfill.schedulePhase = 2;
    cfill.cycles = 2;

    auto first = tmem.reserveResultSubphase(cfill);
    EXPECT_EQ(first.status, LpuStatus::Accept);

    TmemResultSubphaseReq ddrain = cfill;
    ddrain.accessKind = TmemAccessKind::MmaDWrite;
    auto replay = tmem.reserveResultSubphase(ddrain);
    EXPECT_EQ(replay.status, LpuStatus::Replay);
    EXPECT_EQ(replay.replayReason, TmemReplayReason::ResultSubphaseBusy);

    auto cfill_read = makeResolvedReq(
        TmemOp::Read, resolvedRange(1, 0, DecodedGroupBytes, TAddrClass::Acc),
        0, MaxRequestBytes, tmemResultCDLinearLayoutRow(2));
    cfill_read.accessKind = TmemAccessKind::MmaCRead;
    cfill_read.clientId = TmemClientId::MmaCFill;
    EXPECT_EQ(tmem.tryAcceptResolved(cfill_read).status, LpuStatus::Accept);

    auto wrong_phase = cfill_read;
    wrong_phase.tOffset = 256;
    wrong_phase.layoutRow = tmemResultCDLinearLayoutRow(3);
    auto phase_replay = tmem.tryAcceptResolved(wrong_phase);
    EXPECT_EQ(phase_replay.status, LpuStatus::Replay);
    EXPECT_EQ(phase_replay.replayReason, TmemReplayReason::ResultSubphaseBusy);
    tmem.takeResp(TmemClientId::MmaCFill);

    tmem.commitTick();
    EXPECT_TRUE(tmem.hasPendingCommit());
    tmem.commitTick();
    EXPECT_FALSE(tmem.hasPendingCommit());
}

TEST_F(TmemSubsystemTest, ResultCDServiceEnvelope512B)
{
    const auto acc_range =
        resolvedRange(1, 0, DecodedGroupBytes, TAddrClass::Acc);

    TmemResultSubphaseReq cfill;
    cfill.header.sourceModule = "TmemSubsystemTest";
    cfill.decodedGroup = 1;
    cfill.accessKind = TmemAccessKind::MmaCRead;
    cfill.schedulePhase = 3;
    cfill.cycles = 8;
    EXPECT_EQ(tmem.reserveResultSubphase(cfill).status, LpuStatus::Accept);

    uint32_t cfill_bytes = 0;
    for (uint32_t cycle = 0; cycle < 8; ++cycle) {
        auto low = makeResolvedReq(
            TmemOp::Read, acc_range, cycle * 512, MaxRequestBytes,
            tmemResultCDLinearLayoutRow(3));
        low.accessKind = TmemAccessKind::MmaCRead;
        low.clientId = TmemClientId::MmaCFill;

        auto high = low;
        high.tOffset += MaxRequestBytes;

        EXPECT_EQ(tmem.tryAcceptResolved(low).status, LpuStatus::Accept);
        EXPECT_EQ(tmem.tryAcceptResolved(high).status, LpuStatus::Accept);

        auto low_resp = tmem.takeResp(TmemClientId::MmaCFill);
        auto high_resp = tmem.takeResp(TmemClientId::MmaCFill);
        ASSERT_TRUE(low_resp.has_value());
        ASSERT_TRUE(high_resp.has_value());
        EXPECT_EQ(low_resp->projection.bankMask, 0x00ff);
        EXPECT_EQ(high_resp->projection.bankMask, 0xff00);
        EXPECT_EQ(low_resp->projection.schedulePhase, 3);
        EXPECT_EQ(high_resp->projection.schedulePhase, 3);
        cfill_bytes += low_resp->bytes + high_resp->bytes;

        tmem.commitTick();
    }
    EXPECT_EQ(cfill_bytes, 4096);
    EXPECT_FALSE(tmem.hasPendingCommit());

    TmemResultSubphaseReq ddrain = cfill;
    ddrain.accessKind = TmemAccessKind::MmaDWrite;
    ddrain.schedulePhase = 4;
    EXPECT_EQ(tmem.reserveResultSubphase(ddrain).status, LpuStatus::Accept);

    uint32_t ddrain_bytes = 0;
    for (uint32_t cycle = 0; cycle < 8; ++cycle) {
        auto low = makeResolvedReq(
            TmemOp::Write, acc_range, 4096 + cycle * 512, MaxRequestBytes,
            tmemResultCDLinearLayoutRow(4));
        low.accessKind = TmemAccessKind::MmaDWrite;
        low.clientId = TmemClientId::MmaDDrain;
        auto high = low;
        high.tOffset += MaxRequestBytes;

        for (uint16_t i = 0; i < MaxRequestBytes; ++i) {
            low.writeData.data[i] =
                static_cast<uint8_t>((cycle * 17 + i) & 0xff);
            high.writeData.data[i] =
                static_cast<uint8_t>((cycle * 19 + i + 7) & 0xff);
        }

        EXPECT_EQ(tmem.tryAcceptResolved(low).status, LpuStatus::Accept);
        EXPECT_EQ(tmem.tryAcceptResolved(high).status, LpuStatus::Accept);
        EXPECT_TRUE(tmem.hasPendingCommit());
        ddrain_bytes += low.bytes + high.bytes;

        tmem.commitTick();
    }
    EXPECT_EQ(ddrain_bytes, 4096);
    EXPECT_FALSE(tmem.hasPendingCommit());

    const auto low_check = expectRead(
        makeResolvedReq(TmemOp::Read, acc_range, 4096, MaxRequestBytes,
                        tmemResultCDLinearLayoutRow()));
    const auto high_check = expectRead(
        makeResolvedReq(TmemOp::Read, acc_range, 4096 + 7 * 512 + 256,
                        MaxRequestBytes, tmemResultCDLinearLayoutRow()));

    EXPECT_EQ(low_check.readData.data[0], 0);
    EXPECT_EQ(low_check.readData.data[255], 255);
    EXPECT_EQ(high_check.readData.data[0], static_cast<uint8_t>(7 * 19 + 7));
    EXPECT_EQ(high_check.readData.data[255],
              static_cast<uint8_t>(7 * 19 + 255 + 7));
}

TEST_F(TmemSubsystemTest, ProtectionFaultLayering)
{
    auto precise_fault = makeResolvedReq(
        TmemOp::Write, resolvedRange(0, 0, DecodedGroupBytes), 0,
        MaxRequestBytes, tmemLinearLayoutRow());
    precise_fault.accessKind = TmemAccessKind::MmaDWrite;
    precise_fault.clientId = TmemClientId::MmaDDrain;

    auto rejected = tmem.tryAcceptResolved(precise_fault);
    EXPECT_EQ(rejected.status, LpuStatus::Reject);
    EXPECT_EQ(rejected.rejectReason, TmemRejectReason::ProtectionFault);
    EXPECT_EQ(rejected.error, LpuErrorCode::ProtectionFault);
    EXPECT_FALSE(tmem.hasPendingCommit());
    EXPECT_FALSE(tmem.respReady(TmemClientId::MmaDDrain));

    auto accepted_fault = makeResolvedReq(
        TmemOp::Write,
        resolvedRange(1, 0, DecodedGroupBytes, TAddrClass::Acc), 0,
        MaxRequestBytes, tmemResultCDLinearLayoutRow());
    accepted_fault.accessKind = TmemAccessKind::MmaDWrite;
    accepted_fault.clientId = TmemClientId::MmaDDrain;
    accepted_fault.acceptedFault = LpuErrorCode::ProtectionFault;
    for (uint16_t i = 0; i < MaxRequestBytes; ++i) {
        accepted_fault.writeData.data[i] = 0xa5;
    }

    auto admission = tmem.tryAcceptResolved(accepted_fault);
    EXPECT_EQ(admission.status, LpuStatus::Accept);
    EXPECT_NE(admission.token.value, 0);
    EXPECT_TRUE(tmem.hasPendingCommit());
    ASSERT_TRUE(tmem.respReady(TmemClientId::MmaDDrain));
    auto resp = tmem.takeResp(TmemClientId::MmaDDrain);
    ASSERT_TRUE(resp.has_value());
    EXPECT_EQ(resp->status, LpuStatus::DoneErr);
    EXPECT_EQ(resp->error, LpuErrorCode::ProtectionFault);
    EXPECT_EQ(resp->projection.decodedGroup, 1);
    EXPECT_EQ(resp->projection.bankMask, 0x00ff);
    tmem.commitTick();
    EXPECT_FALSE(tmem.hasPendingCommit());

    const auto check = expectRead(
        makeResolvedReq(TmemOp::Read,
                        resolvedRange(1, 0, DecodedGroupBytes,
                                      TAddrClass::Acc),
                        0, MaxRequestBytes, tmemResultCDLinearLayoutRow()));
    for (uint16_t i = 0; i < MaxRequestBytes; ++i) {
        EXPECT_EQ(check.readData.data[i], 0);
    }
}

TEST_F(TmemSubsystemSerializationTest, CheckpointRestoresStableResponseOnce)
{
    statistics::Group sourceStatsRoot{nullptr};
    TmemSubsystem tmem{"tmem_checkpoint_source", TmemSize, nullptr,
                       &sourceStatsRoot};
    auto range = resolvedRange(0, 0, DecodedGroupBytes);

    auto write_req = makeResolvedReq(
        TmemOp::Write, range, 64, 32, tmemLinearLayoutRow());
    for (uint16_t i = 0; i < write_req.bytes; ++i) {
        write_req.writeData.data[64 + i] = static_cast<uint8_t>(0x40 + i);
    }
    EXPECT_EQ(tmem.tryAcceptResolved(write_req).status, LpuStatus::Accept);
    EXPECT_EQ(tmem.drain(), DrainState::Draining);
    tmem.commitTick();
    EXPECT_EQ(tmem.drain(), DrainState::Drained);

    auto read_req = makeResolvedReq(
        TmemOp::Read, range, 64, 32, tmemLinearLayoutRow());
    read_req.debugId.tid = 5;
    read_req.debugId.seqNum = 0x1234;
    read_req.debugId.tokenBits = 0x5678;
    read_req.debugId.descriptorId = 0x9abc;
    read_req.debugId.moduleId = 0x21;
    EXPECT_EQ(tmem.tryAcceptResolved(read_req).status, LpuStatus::Accept);
    EXPECT_TRUE(tmem.respReady(TmemClientId::BackendUnitTest));
    EXPECT_EQ(tmem.drain(), DrainState::Draining);
    tmem.commitTick();
    EXPECT_EQ(tmem.drain(), DrainState::Drained);

    {
        std::ofstream cp(getCptPath());
        Serializable::ScopedCheckpointSection scs(cp, "Tmem");
        tmem.serialize(cp);
    }

    statistics::Group restoredStatsRoot{nullptr};
    TmemSubsystem restored{"tmem_checkpoint_restored", TmemSize, nullptr,
                           &restoredStatsRoot};
    {
        CheckpointIn cp(getDirName());
        Serializable::ScopedCheckpointSection scs(cp, "Tmem");
        restored.unserialize(cp);
    }

    ASSERT_TRUE(restored.respReady(TmemClientId::BackendUnitTest));
    auto resp = restored.takeResp(TmemClientId::BackendUnitTest);
    ASSERT_TRUE(resp.has_value());
    EXPECT_EQ(resp->status, LpuStatus::DoneOk);
    EXPECT_EQ(resp->bytes, read_req.bytes);
    EXPECT_EQ(resp->projection.layoutEntry, LayoutRowId::TmemLinear);
    EXPECT_EQ(resp->projection.decodedGroup, 0);
    EXPECT_EQ(resp->projection.bankMask, 0x0004);
    EXPECT_EQ(resp->debugId.tid, read_req.debugId.tid);
    EXPECT_EQ(resp->debugId.seqNum, read_req.debugId.seqNum);
    EXPECT_EQ(resp->debugId.tokenBits, read_req.debugId.tokenBits);
    EXPECT_EQ(resp->debugId.descriptorId, read_req.debugId.descriptorId);
    EXPECT_EQ(resp->debugId.moduleId, read_req.debugId.moduleId);
    for (uint16_t i = 0; i < resp->bytes; ++i) {
        const auto &span_byte = resp->projection.byteMap[i];
        EXPECT_EQ(span_byte.containerLane, 64 + i);
        EXPECT_EQ(span_byte.normalizedAddr, 64 + i);
        EXPECT_EQ(span_byte.decodedGroup, 0);
        EXPECT_EQ(span_byte.bankInGroup, 2);
        EXPECT_EQ(resp->readData.data[64 + i],
                  static_cast<uint8_t>(0x40 + i));
    }

    EXPECT_FALSE(restored.respReady(TmemClientId::BackendUnitTest));
}

} // namespace gem5::lpu
