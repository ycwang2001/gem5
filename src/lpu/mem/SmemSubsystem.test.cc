#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <type_traits>

#include "base/statistics.hh"
#include "base/gtest/serialization_fixture.hh"
#include "lpu/common/lpu_stats.hh"
#include "lpu/mem/SmemSubsystem.hh"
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

constexpr Addr SmemBase = 0x80000000;
constexpr uint64_t SmemSize = 256 * 1024;
constexpr uint64_t BankGroupBytes = 128 * 1024;
constexpr uint64_t BankWordBytes = 16;
constexpr uint64_t BanksPerGroup = 16;
constexpr uint64_t MaxRequestBytes = 256;

SramPortReq
makeReq(SramOp op, Addr addr, uint16_t bytes, const LayoutRow &layout)
{
    SramPortReq req;
    req.header.sourceModule = "SmemSubsystemTest";
    req.header.destModule = "SmemSubsystem";
    req.header.ownership = PayloadOwnership::CopiedBytes;
    req.op = op;
    req.addr = addr;
    req.bytes = bytes;
    req.layoutRow = layout;
    req.clientId = SramClientId::BackendUnitTest;
    return req;
}

class SmemSubsystemTest : public testing::Test
{
  protected:
    statistics::Group statsRoot{nullptr};
    SmemSubsystem smem{"smem_subsystem.test", SmemBase, SmemSize,
                       &statsRoot};

    SramPortResp
    expectRead(const SramPortReq &req)
    {
        auto admission = smem.tryAcceptInternal(req);
        EXPECT_EQ(admission.status, LpuStatus::Accept);
        EXPECT_NE(admission.token.value, 0);
        auto resp = smem.takeResp(req.clientId);
        EXPECT_TRUE(resp.has_value());
        EXPECT_EQ(resp->status, LpuStatus::DoneOk);
        EXPECT_EQ(resp->bytes, req.bytes);
        smem.commitTick();
        return *resp;
    }

    void
    expectWrite(const SramPortReq &req)
    {
        auto admission = smem.tryAcceptInternal(req);
        EXPECT_EQ(admission.status, LpuStatus::Accept);
        EXPECT_NE(admission.token.value, 0);
        EXPECT_FALSE(smem.respReady(req.clientId));
        EXPECT_TRUE(smem.hasPendingCommit());
        smem.commitTick();
        EXPECT_FALSE(smem.hasPendingCommit());
    }
};

class SmemSubsystemSerializationTest : public SerializationFixture
{
};

uint8_t
linearBankGroup(Addr normalized_addr)
{
    return (normalized_addr >> 17) & 0x1;
}

uint8_t
linearBankInGroup(Addr normalized_addr)
{
    const uint64_t group_offset = normalized_addr & (BankGroupBytes - 1);
    return (group_offset >> 4) & 0xf;
}

} // namespace

TEST_F(SmemSubsystemTest, ProfileGeometry2Bg)
{
    EXPECT_EQ(smem.addrRange().start(), SmemBase);
    EXPECT_EQ(smem.addrRange().size(), SmemSize);
    EXPECT_TRUE(smem.contains(SmemBase, 1));
    EXPECT_TRUE(smem.contains(SmemBase + SmemSize - 1, 1));
    EXPECT_FALSE(smem.contains(SmemBase + SmemSize, 1));
    EXPECT_TRUE(smem.containsLocal(0, 1));
    EXPECT_TRUE(smem.containsLocal(BankGroupBytes, 1));
    EXPECT_FALSE(smem.containsLocal(SmemSize, 1));

    auto resp = expectRead(
        makeReq(SramOp::Read, 0, MaxRequestBytes, smemLinearLayoutRow()));
    EXPECT_EQ(resp.projection.layoutEntry, LayoutRowId::TdmaG2SLinear);
    EXPECT_EQ(resp.projection.homeBankGroupId, 0);
    EXPECT_EQ(resp.projection.touchedBankGroupMask, 0x1);
    EXPECT_TRUE(resp.projection.singleBankGroup);
    EXPECT_TRUE(resp.projection.peakClean);
    EXPECT_EQ(resp.projection.byteMap[0].bankInGroup, 0);
    EXPECT_EQ(resp.projection.byteMap[BankWordBytes].bankInGroup, 1);
    EXPECT_EQ(resp.projection.byteMap[MaxRequestBytes - 1].bankInGroup, 15);

    resp = expectRead(
        makeReq(SramOp::Read, BankGroupBytes, 16, smemLinearLayoutRow()));
    EXPECT_EQ(resp.projection.homeBankGroupId, 1);
    EXPECT_EQ(resp.projection.touchedBankGroupMask, 0x2);
    EXPECT_TRUE(resp.projection.singleBankGroup);
}

TEST_F(SmemSubsystemTest, SramReqFieldAudit)
{
    static_assert(std::is_standard_layout_v<SramPortReq>);

    EXPECT_EQ(offsetof(SramPortReq, header), 0);
    EXPECT_EQ(offsetof(SramPortReq, op),
              offsetof(SramPortReq, header) + sizeof(LpuReqHeader));
    EXPECT_GT(offsetof(SramPortReq, addr), offsetof(SramPortReq, op));
    EXPECT_GT(offsetof(SramPortReq, bytes), offsetof(SramPortReq, addr));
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

TEST_F(SmemSubsystemTest, LinearProjectionReadWrite)
{
    auto write_req = makeReq(
        SramOp::Write, 0, MaxRequestBytes, smemLinearLayoutRow());
    for (uint16_t i = 0; i < MaxRequestBytes; ++i) {
        write_req.writeData.data[i] = static_cast<uint8_t>(i ^ 0x5a);
    }

    expectWrite(write_req);

    const auto resp = expectRead(
        makeReq(SramOp::Read, 0, MaxRequestBytes, smemLinearLayoutRow()));

    for (uint16_t i = 0; i < MaxRequestBytes; ++i) {
        const auto &span_byte = resp.projection.byteMap[i];
        EXPECT_EQ(span_byte.containerLane, i);
        EXPECT_EQ(span_byte.normalizedAddr, i);
        EXPECT_EQ(span_byte.bankGroupId, linearBankGroup(i));
        EXPECT_EQ(span_byte.bankInGroup, linearBankInGroup(i));
        EXPECT_EQ(resp.readData.data[i], static_cast<uint8_t>(i ^ 0x5a));
    }
}

TEST_F(SmemSubsystemTest, LayoutInvalidRejectNoFifo)
{
    auto invalid = makeReq(SramOp::Read, 0, 16, LayoutRow{});
    auto admission = smem.tryAcceptInternal(invalid);
    EXPECT_EQ(admission.status, LpuStatus::Reject);
    EXPECT_EQ(admission.error, LpuErrorCode::InvalidDescriptor);
    EXPECT_EQ(admission.rejectReason, SramRejectReason::LayoutInvalid);
    EXPECT_FALSE(smem.respReady(SramClientId::BackendUnitTest));
    EXPECT_FALSE(smem.hasPendingCommit());

    auto malformed_layout = smemLinearLayoutRow();
    malformed_layout.rowBytes = 128;
    auto malformed = makeReq(SramOp::Read, 0, 16, malformed_layout);
    admission = smem.tryAcceptInternal(malformed);
    EXPECT_EQ(admission.status, LpuStatus::Reject);
    EXPECT_EQ(admission.rejectReason, SramRejectReason::LayoutInvalid);
    EXPECT_FALSE(smem.respReady(SramClientId::BackendUnitTest));
    EXPECT_FALSE(smem.hasPendingCommit());

    auto unsupported =
        makeReq(SramOp::Read, 0, 24, smemPower2Xor16LayoutRow(24, 24));
    admission = smem.tryAcceptInternal(unsupported);
    EXPECT_EQ(admission.status, LpuStatus::Reject);
    EXPECT_EQ(admission.rejectReason, SramRejectReason::LayoutInvalid);
    EXPECT_FALSE(smem.respReady(SramClientId::BackendUnitTest));
    EXPECT_FALSE(smem.hasPendingCommit());
}

TEST_F(SmemSubsystemTest, BoundsRejectNoFifo)
{
    auto out_of_bounds = makeReq(
        SramOp::Read, SmemSize - 8, 16, smemLinearLayoutRow());
    const auto admission = smem.tryAcceptInternal(out_of_bounds);
    EXPECT_EQ(admission.status, LpuStatus::Reject);
    EXPECT_EQ(admission.error, LpuErrorCode::BoundsFault);
    EXPECT_EQ(admission.rejectReason, SramRejectReason::BoundsFault);
    EXPECT_FALSE(smem.respReady(SramClientId::BackendUnitTest));
    EXPECT_FALSE(smem.hasPendingCommit());
}

TEST_F(SmemSubsystemTest, SameBankGroupReplay)
{
    auto first = makeReq(SramOp::Read, 0, 16, smemLinearLayoutRow());
    auto second = makeReq(SramOp::Read, 16, 16, smemLinearLayoutRow());

    auto first_admission = smem.tryAcceptInternal(first);
    EXPECT_EQ(first_admission.status, LpuStatus::Accept);

    const auto second_admission = smem.tryAcceptInternal(second);
    EXPECT_EQ(second_admission.status, LpuStatus::Replay);
    EXPECT_EQ(second_admission.replayReason,
              SramReplayReason::SameCycleSameBankGroup);

    auto resp = smem.takeResp(SramClientId::BackendUnitTest);
    EXPECT_TRUE(resp.has_value());
    EXPECT_FALSE(smem.respReady(SramClientId::BackendUnitTest));
    smem.commitTick();
}

TEST(SmemSubsystemSharedStatsTest, RecordsAdmissionStatusBytesAndReasons)
{
    statistics::Group stats_root{nullptr};
    LpuStatsRoot shared_stats{&stats_root};
    SmemSubsystem smem{"smem_shared_stats.test", SmemBase, SmemSize,
                       &stats_root};
    smem.setSharedStats(&shared_stats);

    auto read = makeReq(SramOp::Read, 0, 16, smemLinearLayoutRow());
    auto admission = smem.tryAcceptInternal(read);
    EXPECT_EQ(admission.status, LpuStatus::Accept);
    EXPECT_EQ(shared_stats.smem.bytesByClient[
                  static_cast<unsigned>(SramClientId::BackendUnitTest)]
                  .value(),
              16);

    auto replay = makeReq(SramOp::Read, 16, 16, smemLinearLayoutRow());
    admission = smem.tryAcceptInternal(replay);
    EXPECT_EQ(admission.status, LpuStatus::Replay);
    EXPECT_EQ(shared_stats.smem.replayByReason[
                  static_cast<unsigned>(
                      SramReplayReason::SameCycleSameBankGroup)]
                  .value(),
              1);

    auto resp = smem.takeResp(SramClientId::BackendUnitTest);
    EXPECT_TRUE(resp.has_value());
    smem.commitTick();

    auto invalid = makeReq(SramOp::Read, 0, 16, LayoutRow{});
    admission = smem.tryAcceptInternal(invalid);
    EXPECT_EQ(admission.status, LpuStatus::Reject);
    EXPECT_EQ(shared_stats.smem.rejectByReason[
                  static_cast<unsigned>(SramRejectReason::LayoutInvalid)]
                  .value(),
              1);

    auto write = makeReq(SramOp::Write, 0, 16, smemLinearLayoutRow());
    admission = smem.tryAcceptInternal(write);
    EXPECT_EQ(admission.status, LpuStatus::Accept);
    auto stalled_write = makeReq(
        SramOp::Write, BankGroupBytes, 16, smemLinearLayoutRow());
    admission = smem.tryAcceptInternal(stalled_write);
    EXPECT_EQ(admission.status, LpuStatus::Stall);
    EXPECT_EQ(shared_stats.smem.stallByReason[
                  static_cast<unsigned>(
                      SramStallReason::IngressWindowClosed)]
                  .value(),
              1);

    EXPECT_EQ(shared_stats.smem.bytesByClient[
                  static_cast<unsigned>(SramClientId::BackendUnitTest)]
                  .value(),
              80);
    smem.commitTick();
}

TEST_F(SmemSubsystemTest, MultiBankGroupHomeFifoSlow)
{
    constexpr Addr cross_group_addr = BankGroupBytes - 128;
    auto write_req = makeReq(
        SramOp::Write, cross_group_addr, MaxRequestBytes,
        smemLinearLayoutRow());

    for (uint16_t i = 0; i < MaxRequestBytes; ++i) {
        const uint8_t lane = (cross_group_addr + i) & 0xff;
        write_req.writeData.data[lane] =
            static_cast<uint8_t>((i * 17 + 3) & 0xff);
    }

    auto admission = smem.tryAcceptInternal(write_req);
    EXPECT_EQ(admission.status, LpuStatus::Accept);
    EXPECT_NE(admission.token.value, 0);
    EXPECT_FALSE(smem.respReady(SramClientId::BackendUnitTest));
    smem.commitTick();

    const auto resp = expectRead(
        makeReq(SramOp::Read, cross_group_addr, MaxRequestBytes,
                smemLinearLayoutRow()));

    EXPECT_EQ(resp.projection.layoutEntry, LayoutRowId::TdmaG2SLinear);
    EXPECT_EQ(resp.projection.homeBankGroupId, 0);
    EXPECT_EQ(resp.projection.touchedBankGroupMask, 0x3);
    EXPECT_FALSE(resp.projection.singleBankGroup);
    EXPECT_FALSE(resp.projection.peakClean);

    for (uint16_t i = 0; i < MaxRequestBytes; ++i) {
        const Addr normalized = cross_group_addr + i;
        const uint8_t lane = normalized & 0xff;
        const auto &span_byte = resp.projection.byteMap[i];
        EXPECT_EQ(span_byte.containerLane, lane);
        EXPECT_EQ(span_byte.normalizedAddr, normalized);
        EXPECT_EQ(span_byte.bankGroupId, i < 128 ? 0 : 1);
        EXPECT_EQ(span_byte.bankInGroup, linearBankInGroup(normalized));
        EXPECT_EQ(resp.readData.data[lane],
                  static_cast<uint8_t>((i * 17 + 3) & 0xff));
    }
}

TEST_F(SmemSubsystemSerializationTest, CheckpointRestoresStableResponseOnce)
{
    statistics::Group sourceStatsRoot{nullptr};
    SmemSubsystem smem{"smem_checkpoint_source", SmemBase, SmemSize,
                       &sourceStatsRoot};
    auto write_req = makeReq(SramOp::Write, 64, 32, smemLinearLayoutRow());
    for (uint16_t i = 0; i < write_req.bytes; ++i) {
        write_req.writeData.data[64 + i] = static_cast<uint8_t>(0xa0 + i);
    }

    auto admission = smem.tryAcceptInternal(write_req);
    EXPECT_EQ(admission.status, LpuStatus::Accept);
    EXPECT_TRUE(smem.hasPendingCommit());
    EXPECT_EQ(smem.drain(), DrainState::Draining);
    smem.commitTick();
    EXPECT_EQ(smem.drain(), DrainState::Drained);

    auto read_req = makeReq(SramOp::Read, 64, 32, smemLinearLayoutRow());
    read_req.debugId.tid = 3;
    read_req.debugId.seqNum = 0x4567;
    read_req.debugId.tokenBits = 0x89ab;
    read_req.debugId.descriptorId = 0xcdef;
    read_req.debugId.moduleId = 0x12;

    admission = smem.tryAcceptInternal(read_req);
    EXPECT_EQ(admission.status, LpuStatus::Accept);
    EXPECT_TRUE(smem.respReady(SramClientId::BackendUnitTest));
    EXPECT_EQ(smem.drain(), DrainState::Drained);

    {
        std::ofstream cp(getCptPath());
        Serializable::ScopedCheckpointSection scs(cp, "Smem");
        smem.serialize(cp);
    }

    statistics::Group restoredStatsRoot{nullptr};
    SmemSubsystem restored{"smem_checkpoint_restored", SmemBase, SmemSize,
                           &restoredStatsRoot};
    {
        CheckpointIn cp(getDirName());
        Serializable::ScopedCheckpointSection scs(cp, "Smem");
        restored.unserialize(cp);
    }

    EXPECT_TRUE(restored.respReady(SramClientId::BackendUnitTest));
    auto resp = restored.takeResp(SramClientId::BackendUnitTest);
    ASSERT_TRUE(resp.has_value());
    EXPECT_EQ(resp->status, LpuStatus::DoneOk);
    EXPECT_EQ(resp->bytes, read_req.bytes);
    EXPECT_EQ(resp->clientId, SramClientId::BackendUnitTest);
    EXPECT_EQ(resp->projection.layoutEntry, LayoutRowId::TdmaG2SLinear);
    EXPECT_EQ(resp->projection.homeBankGroupId, 0);
    EXPECT_EQ(resp->projection.touchedBankGroupMask, 0x1);
    EXPECT_TRUE(resp->projection.singleBankGroup);
    EXPECT_FALSE(resp->projection.peakClean);
    EXPECT_EQ(resp->debugId.tid, read_req.debugId.tid);
    EXPECT_EQ(resp->debugId.seqNum, read_req.debugId.seqNum);
    EXPECT_EQ(resp->debugId.tokenBits, read_req.debugId.tokenBits);
    EXPECT_EQ(resp->debugId.descriptorId, read_req.debugId.descriptorId);
    EXPECT_EQ(resp->debugId.moduleId, read_req.debugId.moduleId);

    for (uint16_t i = 0; i < resp->bytes; ++i) {
        const auto &span_byte = resp->projection.byteMap[i];
        EXPECT_EQ(span_byte.containerLane, 64 + i);
        EXPECT_EQ(span_byte.normalizedAddr, 64 + i);
        EXPECT_EQ(span_byte.bankGroupId, 0);
        EXPECT_EQ(span_byte.bankInGroup, linearBankInGroup(64 + i));
        EXPECT_EQ(resp->readData.data[64 + i], static_cast<uint8_t>(0xa0 + i));
    }

    EXPECT_FALSE(restored.respReady(SramClientId::BackendUnitTest));
    EXPECT_FALSE(restored.takeResp(SramClientId::BackendUnitTest).has_value());
}

TEST_F(SmemSubsystemTest, RightRowChunkSwizzledProjection)
{
    const auto xor_resp = expectRead(
        makeReq(SramOp::Read, 0, 64, smemPower2Xor16LayoutRow(64, 64)));

    EXPECT_EQ(xor_resp.projection.layoutEntry,
              LayoutRowId::TdmaG2SPower2Xor16);
    EXPECT_EQ(xor_resp.projection.homeBankGroupId, 0);
    EXPECT_EQ(xor_resp.projection.touchedBankGroupMask, 0x1);
    EXPECT_TRUE(xor_resp.projection.singleBankGroup);
    EXPECT_FALSE(xor_resp.projection.peakClean);

    for (uint16_t i = 0; i < xor_resp.projection.bytes; ++i) {
        const uint64_t col_chunk = i / BankWordBytes;
        const uint64_t word_byte = i % BankWordBytes;
        const uint64_t rotate = BanksPerGroup / (64 / BankWordBytes);
        const uint64_t bank = (col_chunk * rotate) % BanksPerGroup;
        const auto &span_byte = xor_resp.projection.byteMap[i];
        EXPECT_EQ(span_byte.containerLane, i);
        EXPECT_EQ(span_byte.bankGroupId, 0);
        EXPECT_EQ(span_byte.bankInGroup, bank);
        EXPECT_EQ(span_byte.normalizedAddr, bank * BankWordBytes + word_byte);
    }

    const auto phase_resp = expectRead(
        makeReq(SramOp::Read, 0, 192, smemChunkPhase12LayoutRow(192, 192)));

    EXPECT_EQ(phase_resp.projection.layoutEntry,
              LayoutRowId::TdmaG2SChunkPhase12);
    EXPECT_EQ(phase_resp.projection.homeBankGroupId, 0);
    EXPECT_EQ(phase_resp.projection.touchedBankGroupMask, 0x1);
    EXPECT_TRUE(phase_resp.projection.singleBankGroup);
    EXPECT_FALSE(phase_resp.projection.peakClean);

    for (uint16_t i = 0; i < phase_resp.projection.bytes; ++i) {
        const uint64_t col_chunk = i / BankWordBytes;
        const uint64_t word_byte = i % BankWordBytes;
        const uint64_t bank = (3 * col_chunk) % BanksPerGroup;
        const auto &span_byte = phase_resp.projection.byteMap[i];
        EXPECT_EQ(span_byte.containerLane, i);
        EXPECT_EQ(span_byte.bankGroupId, 0);
        EXPECT_EQ(span_byte.bankInGroup, bank);
        EXPECT_EQ(span_byte.normalizedAddr, bank * BankWordBytes + word_byte);
    }
}

} // namespace gem5::lpu
