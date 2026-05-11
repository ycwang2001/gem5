#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <vector>

#include "base/gtest/cur_tick_fake.hh"
#include "base/gtest/serialization_fixture.hh"
#include "base/statistics.hh"
#include "lpu/frontend/TensorFrontEnd.hh"
#include "lpu/common/lpu_trace.hh"
#include "lpu/mem/SmemSubsystem.hh"
#include "lpu/sched/TensorScheduler.hh"
#include "lpu/state/reg_group_scoreboard.hh"
#include "sim/root.hh"

namespace gem5
{

Root *Root::_root = nullptr;

} // namespace gem5

namespace gem5::lpu
{

GTestTickHandler tickHandler;

class TensorFrontEndSerializationTest : public SerializationFixture
{
};

namespace
{

constexpr Addr SmemBase = 0x40000000;
constexpr Addr DescriptorAddr = SmemBase + 0x100;

void
storeLe32(std::vector<uint8_t> &bytes, std::size_t offset, uint32_t value)
{
    bytes[offset] = value & 0xff;
    bytes[offset + 1] = (value >> 8) & 0xff;
    bytes[offset + 2] = (value >> 16) & 0xff;
    bytes[offset + 3] = (value >> 24) & 0xff;
}

LpuReqHeader
header()
{
    LpuReqHeader hdr;
    hdr.sourceModule = "TensorFrontEndTest";
    hdr.destModule = "TensorFrontEnd";
    hdr.contextId = 1;
    hdr.tid = 0;
    hdr.seqNum = 0x88;
    hdr.debugId.tid = 0;
    hdr.debugId.seqNum = 0x88;
    hdr.debugId.descriptorId = DescriptorAddr;
    return hdr;
}

void
writeSmem(SmemSubsystem &smem, Addr local_addr,
          const std::vector<uint8_t> &bytes)
{
    SramPortReq req;
    req.header.sourceModule = "TensorFrontEndTest";
    req.op = SramOp::Write;
    req.addr = local_addr;
    req.bytes = bytes.size();
    req.layoutRow = smemLinearLayoutRow();
    req.clientId = SramClientId::BackendUnitTest;
    for (uint16_t i = 0; i < bytes.size(); ++i) {
        req.writeData.data[(local_addr + i) & 0xff] = bytes[i];
    }
    auto admission = smem.tryAcceptInternal(req);
    ASSERT_EQ(admission.status, LpuStatus::Accept);
    smem.commitTick();
}

std::vector<uint8_t>
tcpDescriptor(uint32_t saddr, TAddr taddr, uint16_t elems)
{
    std::vector<uint8_t> bytes(32, 0);
    storeLe32(bytes, 0x00, 0x02 | (0x01 << 8) | (0x20 << 16));
    storeLe32(bytes, 0x04, 0);
    storeLe32(bytes, 0x08, saddr);
    storeLe32(bytes, 0x0c, taddr.bits);
    storeLe32(bytes, 0x10, 0);
    storeLe32(bytes, 0x14, elems);
    storeLe32(bytes, 0x18, 0);
    storeLe32(bytes, 0x1c, 1);
    return bytes;
}

std::vector<uint8_t>
mmaDescriptor(uint32_t a_saddr, uint32_t b_saddr, TAddr d_taddr)
{
    std::vector<uint8_t> bytes(64, 0);
    storeLe32(bytes, 0x00, 0x10 | (0x01 << 8) | (0x40 << 16));
    storeLe32(bytes, 0x04, 0x0100);
    storeLe32(bytes, 0x0c, a_saddr);
    storeLe32(bytes, 0x14, b_saddr);
    storeLe32(bytes, 0x18, d_taddr.bits);
    storeLe32(bytes, 0x20, 256);
    storeLe32(bytes, 0x24, 256);
    storeLe32(bytes, 0x28, 256);
    return bytes;
}

Token
publishedToken(const TensorFrontEndAcceptResp &resp)
{
    EXPECT_TRUE(resp.publishedToken.validBits());
    return resp.publishedToken;
}

} // namespace

TEST(TensorFrontEndTest, TcpAcceptPublishesSchedulerGrant)
{
    statistics::Group statsRoot{nullptr};
    CompletionTable completion{"tfe_test.completion", 64, &statsRoot};
    TensorScheduler scheduler{"tfe_test.sched", 4, 4, 4, 4, &statsRoot};
    SmemSubsystem smem{"tfe_test.smem", SmemBase, 256 * 1024, &statsRoot};
    RegGroupScoreboard regGroups{"tfe_test.reg_groups", &statsRoot};
    TensorFrontEnd tfe{
        "tfe_test.tfe", completion, scheduler, smem, regGroups, 4};

    TAddrBits taddr_bits;
    taddr_bits.slot = 1;
    taddr_bits.epoch = 1;
    taddr_bits.classTag = TAddrClass::Data;
    taddr_bits.kind = 1;
    const TAddr taddr = encodeTAddr(taddr_bits);
    writeSmem(smem, DescriptorAddr - SmemBase, tcpDescriptor(0x200, taddr, 8));

    TensorFrontEndTcpReq req;
    req.header = header();
    req.robKey = RobKey{0, 0x88};
    req.engine = CompletionEngine::Tcp;
    req.o3.descriptorWord = DescriptorAddr;
    req.o3.contextId = 1;

    auto accept = tfe.acceptTcp(req);
    ASSERT_EQ(accept.status, LpuStatus::Accept);
    completion.evaluate();
    completion.commitTick();
    scheduler.commitTick();
    smem.commitTick();

    auto publish = tfe.finalizePublishedTcp(req, publishedToken(accept));
    ASSERT_EQ(publish.status, LpuStatus::Accept);
    scheduler.commitTick();

    auto grant = scheduler.grantsForThisCycle();
    ASSERT_TRUE(grant.valid);
    EXPECT_EQ(grant.grantClass, GrantClass::TcpIssue);
    ASSERT_TRUE(std::holds_alternative<TcpQueueEntry>(grant.payload));
    const auto entry = std::get<TcpQueueEntry>(grant.payload);
    EXPECT_EQ(entry.token.bits, publish.publishedToken.bits);
    EXPECT_EQ(entry.descriptorId, DescriptorAddr);
    EXPECT_EQ(entry.desc.dir, TcpDirection::SmemToTmem);
    EXPECT_EQ(entry.desc.saddr, 0x200);
    EXPECT_EQ(entry.desc.taddr.bits, taddr.bits);
    EXPECT_EQ(entry.desc.elemCount, 8);
    EXPECT_EQ(entry.desc.dtype, TcpDType::U8);
}

TEST(TensorFrontEndTest, MmaAcceptPublishesSchedulerGrant)
{
    statistics::Group statsRoot{nullptr};
    CompletionTable completion{"tfe_mma_test.completion", 64, &statsRoot};
    TensorScheduler scheduler{"tfe_mma_test.sched", 4, 4, 4, 4, &statsRoot};
    SmemSubsystem smem{"tfe_mma_test.smem", SmemBase, 256 * 1024,
                       &statsRoot};
    RegGroupScoreboard regGroups{"tfe_mma_test.reg_groups", &statsRoot};
    TensorFrontEnd tfe{
        "tfe_mma_test.tfe", completion, scheduler, smem, regGroups, 4};

    TAddrBits taddr_bits;
    taddr_bits.slot = 1;
    taddr_bits.epoch = 1;
    taddr_bits.classTag = TAddrClass::Acc;
    taddr_bits.kind = 1;
    const TAddr d_taddr = encodeTAddr(taddr_bits);
    writeSmem(smem, 0x1000, std::vector<uint8_t>(256, 0));
    writeSmem(smem, 0x1100, std::vector<uint8_t>(256, 0));
    writeSmem(smem, 0x2000, std::vector<uint8_t>(256, 0));
    writeSmem(smem, 0x2100, std::vector<uint8_t>(256, 0));
    writeSmem(smem, DescriptorAddr - SmemBase,
              mmaDescriptor(0x1000, 0x2000, d_taddr));

    TensorFrontEndMmaReq req;
    req.header = header();
    req.robKey = RobKey{0, 0x88};
    req.engine = CompletionEngine::Mma;
    req.o3.descriptorWord = DescriptorAddr;
    req.o3.contextId = 1;

    auto accept = tfe.acceptMma(req);
    ASSERT_EQ(accept.status, LpuStatus::Accept);
    completion.evaluate();
    completion.commitTick();
    scheduler.commitTick();
    smem.commitTick();

    auto publish = tfe.finalizePublishedMma(req, publishedToken(accept));
    ASSERT_EQ(publish.status, LpuStatus::Accept);
    scheduler.commitTick();

    auto grant = scheduler.grantsForThisCycle();
    ASSERT_TRUE(grant.valid);
    EXPECT_EQ(grant.grantClass, GrantClass::MmaArray);
    ASSERT_TRUE(std::holds_alternative<MmaArrayReq>(grant.payload));
    const auto array_req = std::get<MmaArrayReq>(grant.payload);
    const auto entry = array_req.entry;
    EXPECT_EQ(entry.token.bits, publish.publishedToken.bits);
    EXPECT_EQ(entry.descriptorId, DescriptorAddr);
    EXPECT_EQ(entry.desc.shapeId, 0x0100);
    EXPECT_EQ(entry.desc.dotKind, DotKind::BF16);
    EXPECT_EQ(entry.desc.accMode, MmaAccMode::Overwrite);
    EXPECT_EQ(entry.desc.aSource, TensorSpace::Smem);
    EXPECT_EQ(entry.desc.bSource, TensorSpace::Smem);
    EXPECT_EQ(entry.desc.aSaddr, 0x1000);
    EXPECT_EQ(entry.desc.bSaddr, 0x2000);
    EXPECT_EQ(entry.desc.dTaddr.bits, d_taddr.bits);
    EXPECT_EQ(entry.desc.layoutA.layoutRowId, LayoutRowId::TdmaG2SLinear);
    EXPECT_EQ(entry.desc.layoutD.layoutRowId, LayoutRowId::TmemResultCDLinear);
}

TEST(TensorFrontEndTest, TcpAcceptEmitsDescriptorAndUopTrace)
{
    statistics::Group statsRoot{nullptr};
    LpuStatsRoot sharedStats{&statsRoot};
    LpuTraceSink traceSink{
        makeLpuTraceConfig(true, "jsonl", true, false, 8)};
    sharedStats.setTraceSink(&traceSink);
    CompletionTable completion{"tfe_trace.completion", 64, &statsRoot};
    TensorScheduler scheduler{"tfe_trace.sched", 4, 4, 4, 4, &statsRoot};
    SmemSubsystem smem{"tfe_trace.smem", SmemBase, 256 * 1024, &statsRoot};
    RegGroupScoreboard regGroups{"tfe_trace.reg_groups", &statsRoot};
    TensorFrontEnd tfe{
        "tfe_trace.tfe", completion, scheduler, smem, regGroups, 4};
    completion.setSharedStats(&sharedStats);
    tfe.setSharedStats(&sharedStats);

    TAddrBits taddr_bits;
    taddr_bits.slot = 1;
    taddr_bits.epoch = 1;
    taddr_bits.classTag = TAddrClass::Data;
    taddr_bits.kind = 1;
    const TAddr taddr = encodeTAddr(taddr_bits);
    writeSmem(smem, DescriptorAddr - SmemBase, tcpDescriptor(0x200, taddr, 8));
    smem.setSharedStats(&sharedStats);

    TensorFrontEndTcpReq req;
    req.header = header();
    req.robKey = RobKey{0, 0x88};
    req.engine = CompletionEngine::Tcp;
    req.o3.descriptorWord = DescriptorAddr;
    req.o3.contextId = 1;

    auto accept = tfe.acceptTcp(req);
    ASSERT_EQ(accept.status, LpuStatus::Accept);

    EXPECT_EQ(traceSink.emitted(), 3);
    EXPECT_EQ(traceSink.dropped(), 0);
    EXPECT_EQ(sharedStats.trace.recordsEmitted.value(), 3);
    EXPECT_EQ(sharedStats.trace.recordsDropped.value(), 0);
}

TEST(TensorFrontEndTest, UnsupportedTcpTupleRejectsBeforeToken)
{
    statistics::Group statsRoot{nullptr};
    CompletionTable completion{"tfe_reject.completion", 64, &statsRoot};
    TensorScheduler scheduler{"tfe_reject.sched", 4, 4, 4, 4, &statsRoot};
    SmemSubsystem smem{"tfe_reject.smem", SmemBase, 256 * 1024, &statsRoot};
    RegGroupScoreboard regGroups{"tfe_reject.reg_groups", &statsRoot};
    TensorFrontEnd tfe{
        "tfe_reject.tfe", completion, scheduler, smem, regGroups, 4};

    TAddrBits taddr_bits;
    taddr_bits.slot = 1;
    taddr_bits.epoch = 1;
    taddr_bits.classTag = TAddrClass::Data;
    taddr_bits.kind = 1;
    auto desc = tcpDescriptor(0x200, encodeTAddr(taddr_bits), 8);
    storeLe32(desc, 0x1c, 2);
    writeSmem(smem, DescriptorAddr - SmemBase, desc);

    TensorFrontEndTcpReq req;
    req.header = header();
    req.robKey = RobKey{0, 0x88};
    req.engine = CompletionEngine::Tcp;
    req.o3.descriptorWord = DescriptorAddr;
    req.o3.contextId = 1;

    auto accept = tfe.acceptTcp(req);
    EXPECT_EQ(accept.status, LpuStatus::Reject);
    EXPECT_FALSE(accept.publishedToken.validBits());
    EXPECT_FALSE(scheduler.grantsForThisCycle().valid);
}

TEST_F(TensorFrontEndSerializationTest, CheckpointRestoresPendingTcpPublish)
{
    tickHandler.setCurTick(0);
    statistics::Group stats_root{nullptr};
    CompletionTable completion{
        "tfe_checkpoint.completion", 64, &stats_root};
    TensorScheduler scheduler{
        "tfe_checkpoint.sched", 4, 4, 4, 4, &stats_root};
    SmemSubsystem smem{
        "tfe_checkpoint.smem", SmemBase, 256 * 1024, &stats_root};
    RegGroupScoreboard regGroups{"tfe_checkpoint.reg_groups", &stats_root};
    TensorFrontEnd tfe{
        "tfe_checkpoint.tfe", completion, scheduler, smem, regGroups, 4};

    TAddrBits taddr_bits;
    taddr_bits.slot = 1;
    taddr_bits.epoch = 1;
    taddr_bits.classTag = TAddrClass::Data;
    taddr_bits.kind = 1;
    const TAddr taddr = encodeTAddr(taddr_bits);
    writeSmem(smem, DescriptorAddr - SmemBase,
              tcpDescriptor(0x240, taddr, 8));
    TAddrBits second_taddr_bits;
    second_taddr_bits.slot = 2;
    second_taddr_bits.epoch = 1;
    second_taddr_bits.classTag = TAddrClass::Data;
    second_taddr_bits.kind = 1;
    const TAddr second_taddr = encodeTAddr(second_taddr_bits);
    constexpr Addr SecondDescriptorAddr = DescriptorAddr + 0x20;
    writeSmem(smem, SecondDescriptorAddr - SmemBase,
              tcpDescriptor(0x280, second_taddr, 16));

    TensorFrontEndTcpReq req;
    req.header = header();
    req.robKey = RobKey{0, 0x88};
    req.engine = CompletionEngine::Tcp;
    req.resourceMask = 0x3;
    req.visibilityReleaseMask = 0x1;
    req.reuseReleaseMask = 0x2;
    req.o3.descriptorWord = DescriptorAddr;
    req.o3.contextId = 1;

    auto accept = tfe.acceptTcp(req);
    ASSERT_EQ(accept.status, LpuStatus::Accept);
    const Token token = publishedToken(accept);
    completion.evaluate();
    completion.commitTick();
    scheduler.commitTick();
    smem.commitTick();
    tickHandler.setCurTick(1);
    TensorFrontEndTcpReq second_req = req;
    second_req.header.seqNum = 0x89;
    second_req.header.debugId.seqNum = 0x89;
    second_req.header.debugId.descriptorId = SecondDescriptorAddr;
    second_req.robKey = RobKey{0, 0x89};
    second_req.o3.descriptorWord = SecondDescriptorAddr;
    second_req.resourceMask = 0xc;
    second_req.visibilityReleaseMask = 0x4;
    second_req.reuseReleaseMask = 0x8;
    auto second_accept = tfe.acceptTcp(second_req);
    ASSERT_EQ(second_accept.status, LpuStatus::Accept);
    const Token second_token = publishedToken(second_accept);
    EXPECT_TRUE(tfe.hasSerializableState());
    EXPECT_FALSE(scheduler.grantsForThisCycle().valid);

    completion.evaluate();
    completion.commitTick();
    scheduler.commitTick();
    ASSERT_TRUE(completion.peekToken(token).valid);
    EXPECT_FALSE(scheduler.grantsForThisCycle().valid);

    {
        std::ofstream cp(getCptPath());
        {
            Serializable::ScopedCheckpointSection scs(cp, "CompletionTable");
            completion.serialize(cp);
        }
        {
            Serializable::ScopedCheckpointSection scs(cp, "TensorScheduler");
            scheduler.serialize(cp);
        }
        {
            Serializable::ScopedCheckpointSection scs(cp, "TensorFrontEnd");
            tfe.serialize(cp);
        }
    }

    statistics::Group restored_stats{nullptr};
    CompletionTable restored_completion{
        "tfe_checkpoint_restored.completion", 64, &restored_stats};
    TensorScheduler restored_scheduler{
        "tfe_checkpoint_restored.sched", 4, 4, 4, 4, &restored_stats};
    SmemSubsystem restored_smem{
        "tfe_checkpoint_restored.smem", SmemBase, 256 * 1024,
        &restored_stats};
    RegGroupScoreboard restored_reg_groups{
        "tfe_checkpoint_restored.reg_groups", &restored_stats};
    TensorFrontEnd restored_tfe{
        "tfe_checkpoint_restored.tfe", restored_completion,
        restored_scheduler, restored_smem, restored_reg_groups, 4};
    {
        CheckpointIn cp(getDirName());
        {
            Serializable::ScopedCheckpointSection scs(cp, "CompletionTable");
            restored_completion.unserialize(cp);
        }
        {
            Serializable::ScopedCheckpointSection scs(cp, "TensorScheduler");
            restored_scheduler.unserialize(cp);
        }
        {
            Serializable::ScopedCheckpointSection scs(cp, "TensorFrontEnd");
            restored_tfe.unserialize(cp);
        }
    }

    ASSERT_TRUE(restored_completion.peekToken(token).valid);
    ASSERT_TRUE(restored_completion.peekToken(second_token).valid);
    EXPECT_TRUE(restored_tfe.hasSerializableState());
    EXPECT_FALSE(restored_scheduler.grantsForThisCycle().valid);
    EXPECT_EQ(restored_tfe.lastAcceptedDescriptorDigest(),
              tfe.lastAcceptedDescriptorDigest());

    auto second_finalize =
        restored_tfe.finalizePublishedTcp(second_req, second_token);
    ASSERT_EQ(second_finalize.status, LpuStatus::Accept);
    EXPECT_EQ(second_finalize.publishedToken.bits, second_token.bits);
    EXPECT_TRUE(restored_tfe.hasSerializableState());

    auto second_grant = restored_scheduler.grantsForThisCycle();
    ASSERT_TRUE(second_grant.valid);
    EXPECT_EQ(second_grant.grantClass, GrantClass::TcpIssue);
    EXPECT_EQ(second_grant.token.bits, second_token.bits);
    ASSERT_TRUE(std::holds_alternative<TcpQueueEntry>(second_grant.payload));
    const auto second_entry = std::get<TcpQueueEntry>(second_grant.payload);
    EXPECT_EQ(second_entry.token.bits, second_token.bits);
    EXPECT_EQ(second_entry.descriptorId, SecondDescriptorAddr);
    EXPECT_EQ(second_entry.desc.saddr, 0x280);
    EXPECT_EQ(second_entry.desc.taddr.bits, second_taddr.bits);
    EXPECT_EQ(second_entry.desc.elemCount, 16);
    EXPECT_EQ(restored_tfe.lastAcceptedDescriptorDigest(),
              second_entry.descriptorDigest);
    SchedulerGrantResult second_result;
    second_result.header.sourceModule = "TensorFrontEndTest";
    second_result.attemptId = second_grant.attemptId;
    second_result.token = second_grant.token;
    second_result.grantClass = second_grant.grantClass;
    second_result.status = LpuStatus::Accept;
    second_result.debugId = second_grant.debugId;
    restored_scheduler.reportGrantResult(second_result);
    restored_scheduler.commitTick();

    auto finalize = restored_tfe.finalizePublishedTcp(req, token);
    ASSERT_EQ(finalize.status, LpuStatus::Accept);
    EXPECT_EQ(finalize.publishedToken.bits, token.bits);
    EXPECT_FALSE(restored_tfe.hasSerializableState());

    auto grant = restored_scheduler.grantsForThisCycle();
    ASSERT_TRUE(grant.valid);
    EXPECT_EQ(grant.grantClass, GrantClass::TcpIssue);
    EXPECT_EQ(grant.token.bits, token.bits);
    ASSERT_TRUE(std::holds_alternative<TcpQueueEntry>(grant.payload));
    const auto entry = std::get<TcpQueueEntry>(grant.payload);
    EXPECT_EQ(entry.token.bits, token.bits);
    EXPECT_EQ(entry.descriptorId, DescriptorAddr);
    EXPECT_EQ(entry.descriptorDigest,
              restored_tfe.lastAcceptedDescriptorDigest());
    EXPECT_EQ(entry.desc.dir, TcpDirection::SmemToTmem);
    EXPECT_EQ(entry.desc.saddr, 0x240);
    EXPECT_EQ(entry.desc.taddr.bits, taddr.bits);
    EXPECT_EQ(entry.desc.elemCount, 8);
    EXPECT_EQ(entry.desc.dtype, TcpDType::U8);
}

} // namespace gem5::lpu
