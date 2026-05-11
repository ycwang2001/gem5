#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "base/gtest/cur_tick_fake.hh"
#include "base/statistics.hh"
#include "lpu/frontend/TensorFrontEnd.hh"
#include "lpu/common/lpu_trace.hh"
#include "lpu/mem/SmemSubsystem.hh"
#include "lpu/sched/TensorScheduler.hh"
#include "sim/root.hh"

namespace gem5
{

Root *Root::_root = nullptr;

} // namespace gem5

namespace gem5::lpu
{

GTestTickHandler tickHandler;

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
    TensorFrontEnd tfe{"tfe_test.tfe", completion, scheduler, smem, 4};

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
    TensorFrontEnd tfe{"tfe_trace.tfe", completion, scheduler, smem, 4};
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
    TensorFrontEnd tfe{"tfe_reject.tfe", completion, scheduler, smem, 4};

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

} // namespace gem5::lpu
