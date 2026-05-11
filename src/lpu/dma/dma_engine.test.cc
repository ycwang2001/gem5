#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <fstream>
#include <vector>

#include "base/gtest/cur_tick_fake.hh"
#include "base/gtest/serialization_fixture.hh"
#include "base/statistics.hh"
#include "lpu/common/lpu_stats.hh"
#include "lpu/dma/dma_engine.hh"
#include "mem/packet.hh"
#include "sim/root.hh"

namespace gem5
{

Root *Root::_root = nullptr;

} // namespace gem5

namespace gem5::lpu
{

GTestTickHandler tickHandler;

class DmaEngineSerializationTest : public SerializationFixture
{
};

namespace
{

class FakeGmemResponsePort : public ResponsePort
{
  public:
    explicit FakeGmemResponsePort(const std::string &name)
        : ResponsePort(name)
    {
    }

    AddrRangeList getAddrRanges() const override
    {
        return {AddrRange(0, MaxAddr)};
    }

    bool recvTimingReq(PacketPtr pkt) override
    {
        if (blockNext) {
            blockedPkt = pkt;
            blockNext = false;
            return false;
        }
        received.push_back(pkt);
        return true;
    }

    Tick recvAtomic(PacketPtr pkt) override
    {
        panic("FakeGmemResponsePort does not support atomic access: %s\n",
              pkt->print().c_str());
    }

    void recvFunctional(PacketPtr pkt) override
    {
        panic("FakeGmemResponsePort does not support functional access: %s\n",
              pkt->print().c_str());
    }

    void recvRespRetry() override
    {
        panic("FakeGmemResponsePort did not expect response retry\n");
    }

    void sendRetry()
    {
        sendRetryReq();
    }

    void sendReadResp(std::size_t index, const std::vector<uint8_t> &bytes)
    {
        ASSERT_LT(index, received.size());
        PacketPtr pkt = received[index];
        ASSERT_TRUE(pkt->needsResponse());
        ASSERT_TRUE(pkt->isRead());
        pkt->makeTimingResponse();
        pkt->setData(bytes.data());
        ASSERT_TRUE(sendTimingResp(pkt));
        received.erase(received.begin() + index);
    }

    void sendWriteResp(std::size_t index)
    {
        ASSERT_LT(index, received.size());
        PacketPtr pkt = received[index];
        ASSERT_TRUE(pkt->needsResponse());
        ASSERT_TRUE(pkt->isWrite());
        pkt->makeTimingResponse();
        ASSERT_TRUE(sendTimingResp(pkt));
        received.erase(received.begin() + index);
    }

    void sendErrorResp(std::size_t index)
    {
        ASSERT_LT(index, received.size());
        PacketPtr pkt = received[index];
        pkt->makeTimingResponse();
        pkt->setBadAddress();
        ASSERT_TRUE(sendTimingResp(pkt));
        received.erase(received.begin() + index);
    }

    bool blockNext = false;
    PacketPtr blockedPkt = nullptr;
    std::vector<PacketPtr> received;
};

CompletionUpdateResp
acceptCompletion(const CompletionUpdateReq &req)
{
    CompletionUpdateResp resp;
    resp.header.sourceModule = "CompletionTableStub";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Accept;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Accept;
    resp.debugId = req.header.debugId;
    return resp;
}

Token
token()
{
    return Token{encodeToken(TokenBits{CompletionEngine::Dma, 1, 1, 0, 0})};
}

DmaQueueEntry
makeEntry(DmaQueueEntry::Direction dir, Addr gaddr, uint32_t saddr,
          uint16_t x_count, uint16_t y_count)
{
    DmaQueueEntry entry;
    entry.header.sourceModule = "DmaEngineTest";
    entry.token = token();
    entry.descriptorId = 0x44;
    entry.desc.dir = dir;
    entry.desc.gaddr = gaddr;
    entry.desc.saddr = saddr;
    entry.desc.xCount = x_count;
    entry.desc.yCount = y_count;
    entry.desc.gStride = x_count;
    entry.desc.sStride = x_count;
    entry.desc.layoutRow = smemLinearLayoutRow();
    entry.desc.swizzleMode = SwizzleMode::Linear;
    return entry;
}

std::vector<uint8_t>
readSmem(SmemSubsystem &smem, Addr addr, uint16_t bytes)
{
    SramPortReq req;
    req.header.sourceModule = "DmaEngineTest";
    req.op = SramOp::Read;
    req.addr = addr;
    req.bytes = bytes;
    req.layoutRow = smemLinearLayoutRow();
    req.clientId = SramClientId::BackendUnitTest;
    auto admission = smem.tryAcceptInternal(req);
    EXPECT_EQ(admission.status, LpuStatus::Accept);
    auto resp = smem.takeResp(SramClientId::BackendUnitTest);
    EXPECT_TRUE(resp.has_value());
    std::vector<uint8_t> out(bytes, 0);
    for (uint16_t i = 0; i < resp->projection.bytes; ++i) {
        const auto &span = resp->projection.byteMap[i];
        out[i] = resp->readData.data[span.containerLane];
    }
    return out;
}

void
writeSmem(SmemSubsystem &smem, Addr addr, const std::vector<uint8_t> &bytes)
{
    SramPortReq req;
    req.header.sourceModule = "DmaEngineTest";
    req.op = SramOp::Write;
    req.addr = addr;
    req.bytes = bytes.size();
    req.layoutRow = smemLinearLayoutRow();
    req.clientId = SramClientId::BackendUnitTest;
    for (uint16_t i = 0; i < bytes.size(); ++i) {
        req.writeData.data[(addr + i) & 0xff] = bytes[i];
    }
    auto admission = smem.tryAcceptInternal(req);
    ASSERT_EQ(admission.status, LpuStatus::Accept);
    smem.commitTick();
}

} // namespace

TEST(DmaEngineTest, DmaBeatize2dRows)
{
    statistics::Group statsRoot{nullptr};
    SmemSubsystem smem{"dma_beatize.smem", 0x40000000, 256 * 1024,
                       &statsRoot};
    DmaEngine dma{"dma_beatize", smem, acceptCompletion,
                  Request::funcRequestorId, 4, &statsRoot};

    auto entry = makeEntry(
        DmaQueueEntry::Direction::GmemToSmem, 0x1000, 0, 300, 2);
    entry.desc.gStride = 512;
    entry.desc.sStride = 512;
    EXPECT_EQ(dma.tryAccept(entry), LpuStatus::Accept);
    EXPECT_EQ(dma.beatPlanDepth(), 4);
}

TEST(DmaEngineTest, DmaRequestPortRetryOrdering)
{
    statistics::Group statsRoot{nullptr};
    SmemSubsystem smem{"dma_retry.smem", 0x40000000, 256 * 1024, &statsRoot};
    DmaEngine dma{"dma_retry", smem, acceptCompletion,
                  Request::funcRequestorId, 4, &statsRoot};
    FakeGmemResponsePort gmem{"dma_retry.gmem"};
    dma.getGmemPort().bind(gmem);
    gmem.blockNext = true;

    auto entry = makeEntry(
        DmaQueueEntry::Direction::GmemToSmem, 0x1000, 0, 64, 1);
    ASSERT_EQ(dma.tryAccept(entry), LpuStatus::Accept);
    dma.evaluate();
    EXPECT_TRUE(dma.retryPending());
    EXPECT_TRUE(gmem.received.empty());
    EXPECT_NE(gmem.blockedPkt, nullptr);

    dma.evaluate();
    EXPECT_TRUE(gmem.received.empty());
    gmem.sendRetry();
    dma.evaluate();
    EXPECT_EQ(gmem.received.size(), 1);
    EXPECT_EQ(gmem.received.front(), gmem.blockedPkt);
    EXPECT_EQ(dma.beatPlanDepth(), 0);
    dma.evaluate();
    EXPECT_EQ(gmem.received.size(), 1);
}

TEST(DmaEngineTest, DmaS2gRetryRetiresWriteBeatOnce)
{
    statistics::Group statsRoot{nullptr};
    SmemSubsystem smem{"dma_s2g_retry.smem", 0x40000000, 256 * 1024,
                       &statsRoot};
    DmaEngine dma{"dma_s2g_retry", smem, acceptCompletion,
                  Request::funcRequestorId, 4, &statsRoot};
    FakeGmemResponsePort gmem{"dma_s2g_retry.gmem"};
    dma.getGmemPort().bind(gmem);
    gmem.blockNext = true;

    writeSmem(smem, 64, std::vector<uint8_t>{1, 2, 3, 4});
    auto entry = makeEntry(
        DmaQueueEntry::Direction::SmemToGmem, 0x2000, 64, 4, 1);
    ASSERT_EQ(dma.tryAccept(entry), LpuStatus::Accept);
    dma.evaluate();
    EXPECT_TRUE(dma.retryPending());
    EXPECT_TRUE(gmem.received.empty());
    EXPECT_NE(gmem.blockedPkt, nullptr);

    gmem.sendRetry();
    dma.evaluate();
    EXPECT_EQ(gmem.received.size(), 1);
    EXPECT_EQ(gmem.received.front(), gmem.blockedPkt);
    dma.evaluate();
    EXPECT_EQ(gmem.received.size(), 1);
}

TEST(DmaEngineTest, DmaOutstandingLimitBlocksIssue)
{
    statistics::Group statsRoot{nullptr};
    SmemSubsystem smem{"dma_limit.smem", 0x40000000, 256 * 1024, &statsRoot};
    DmaEngine dma{"dma_limit", smem, acceptCompletion,
                  Request::funcRequestorId, 2, &statsRoot};
    FakeGmemResponsePort gmem{"dma_limit.gmem"};
    dma.getGmemPort().bind(gmem);

    auto entry = makeEntry(
        DmaQueueEntry::Direction::GmemToSmem, 0x1000, 0, 256, 3);
    entry.desc.gStride = 256;
    entry.desc.sStride = 256;
    ASSERT_EQ(dma.tryAccept(entry), LpuStatus::Accept);
    dma.evaluate();
    EXPECT_EQ(gmem.received.size(), 2);
    EXPECT_EQ(dma.outstandingGmemCount(), 2);
    EXPECT_EQ(dma.beatPlanDepth(), 1);
}

TEST(DmaEngineTest, DmaPeerAcceptedPacketBlocksDrain)
{
    statistics::Group statsRoot{nullptr};
    SmemSubsystem smem{"dma_drain.smem", 0x40000000, 256 * 1024,
                       &statsRoot};
    DmaEngine dma{"dma_drain", smem, acceptCompletion,
                  Request::funcRequestorId, 4, &statsRoot};
    FakeGmemResponsePort gmem{"dma_drain.gmem"};
    dma.getGmemPort().bind(gmem);

    auto entry = makeEntry(
        DmaQueueEntry::Direction::GmemToSmem, 0x1000, 128, 32, 1);
    ASSERT_EQ(dma.tryAccept(entry), LpuStatus::Accept);
    dma.evaluate();
    ASSERT_EQ(gmem.received.size(), 1);
    EXPECT_TRUE(dma.hasPeerOwnedTimingPackets());
    EXPECT_EQ(dma.drain(), DrainState::Draining);

    std::vector<uint8_t> pattern(32, 0x5a);
    gmem.sendReadResp(0, pattern);
    dma.evaluate();
    EXPECT_EQ(dma.drain(), DrainState::Draining);
    smem.commitTick();
    dma.evaluate();
    dma.commitTick();

    EXPECT_FALSE(dma.hasPeerOwnedTimingPackets());
    EXPECT_FALSE(dma.hasSerializableLiveState());
    EXPECT_EQ(dma.drain(), DrainState::Drained);
}

TEST_F(DmaEngineSerializationTest, CheckpointRestoresIdleEngine)
{
    statistics::Group sourceStats{nullptr};
    SmemSubsystem smem{"dma_idle_checkpoint.smem", 0x40000000,
                       256 * 1024, &sourceStats};
    DmaEngine dma{"dma_idle_checkpoint", smem, acceptCompletion,
                  Request::funcRequestorId, 4, &sourceStats};

    ASSERT_FALSE(dma.busy());
    ASSERT_FALSE(dma.retryPending());
    ASSERT_EQ(dma.outstandingGmemCount(), 0);
    ASSERT_EQ(dma.drain(), DrainState::Drained);

    {
        std::ofstream cp(getCptPath());
        Serializable::ScopedCheckpointSection scs(cp, "DmaEngine");
        dma.serialize(cp);
    }

    statistics::Group restoredStats{nullptr};
    SmemSubsystem restoredSmem{"dma_idle_checkpoint_restored.smem",
                               0x40000000, 256 * 1024, &restoredStats};
    DmaEngine restored{"dma_idle_checkpoint_restored", restoredSmem,
                       acceptCompletion, Request::funcRequestorId, 4,
                       &restoredStats};
    {
        CheckpointIn cp(getDirName());
        Serializable::ScopedCheckpointSection scs(cp, "DmaEngine");
        restored.unserialize(cp);
    }

    EXPECT_FALSE(restored.busy());
    EXPECT_FALSE(restored.retryPending());
    EXPECT_EQ(restored.outstandingGmemCount(), 0);
    EXPECT_EQ(restored.drain(), DrainState::Drained);
}

TEST_F(DmaEngineSerializationTest, CheckpointRestoresQueuedGmemResponse)
{
    statistics::Group sourceStats{nullptr};
    SmemSubsystem smem{"dma_response_checkpoint.smem", 0x40000000,
                       256 * 1024, &sourceStats};
    std::vector<CompletionUpdateReq> updates;
    DmaEngine dma{
        "dma_response_checkpoint", smem,
        [&updates](const CompletionUpdateReq &req) {
            updates.push_back(req);
            return acceptCompletion(req);
        },
        Request::funcRequestorId, 4, &sourceStats};
    FakeGmemResponsePort gmem{"dma_response_checkpoint.gmem"};
    dma.getGmemPort().bind(gmem);

    auto entry = makeEntry(
        DmaQueueEntry::Direction::GmemToSmem, 0x1000, 128, 32, 1);
    ASSERT_EQ(dma.tryAccept(entry), LpuStatus::Accept);
    dma.evaluate();
    dma.commitTick();
    ASSERT_EQ(gmem.received.size(), 1);

    std::vector<uint8_t> pattern(32, 0);
    for (uint8_t i = 0; i < pattern.size(); ++i) {
        pattern[i] = static_cast<uint8_t>(0xc0 + i);
    }
    gmem.sendReadResp(0, pattern);
    ASSERT_FALSE(dma.hasPeerOwnedTimingPackets());
    ASSERT_TRUE(dma.hasSerializableLiveState());
    ASSERT_EQ(dma.drain(), DrainState::Drained);

    {
        std::ofstream cp(getCptPath());
        Serializable::ScopedCheckpointSection scs(cp, "DmaEngine");
        dma.serialize(cp);
    }

    statistics::Group restoredStats{nullptr};
    SmemSubsystem restoredSmem{"dma_response_checkpoint_restored.smem",
                               0x40000000, 256 * 1024, &restoredStats};
    std::vector<CompletionUpdateReq> restoredUpdates;
    DmaEngine restored{
        "dma_response_checkpoint_restored", restoredSmem,
        [&restoredUpdates](const CompletionUpdateReq &req) {
            restoredUpdates.push_back(req);
            return acceptCompletion(req);
        },
        Request::funcRequestorId, 4, &restoredStats};
    {
        CheckpointIn cp(getDirName());
        Serializable::ScopedCheckpointSection scs(cp, "DmaEngine");
        restored.unserialize(cp);
    }

    ASSERT_TRUE(restored.busy());
    ASSERT_TRUE(restored.hasSerializableLiveState());
    ASSERT_EQ(restored.drain(), DrainState::Drained);

    restored.evaluate();
    EXPECT_EQ(restored.drain(), DrainState::Draining);
    restoredSmem.commitTick();
    restored.evaluate();
    restored.commitTick();

    EXPECT_FALSE(restored.busy());
    EXPECT_FALSE(restored.hasSerializableLiveState());
    EXPECT_EQ(restored.drain(), DrainState::Drained);
    EXPECT_EQ(readSmem(restoredSmem, 128, 32), pattern);
    ASSERT_EQ(restoredUpdates.size(), 2);
    EXPECT_EQ(restoredUpdates[0].kind, CompletionUpdateKind::ExecDone);
    EXPECT_EQ(restoredUpdates[1].kind, CompletionUpdateKind::VisDoneOk);
}

TEST(DmaEngineTest, DmaG2sMaterializesSmemBytes)
{
    statistics::Group statsRoot{nullptr};
    LpuStatsRoot sharedStats{&statsRoot};
    SmemSubsystem smem{"dma_g2s.smem", 0x40000000, 256 * 1024, &statsRoot};
    DmaEngine dma{"dma_g2s", smem, acceptCompletion,
                  Request::funcRequestorId, 4, &statsRoot};
    dma.setSharedStats(&sharedStats);
    FakeGmemResponsePort gmem{"dma_g2s.gmem"};
    dma.getGmemPort().bind(gmem);

    auto entry = makeEntry(
        DmaQueueEntry::Direction::GmemToSmem, 0x1000, 128, 32, 1);
    ASSERT_EQ(dma.tryAccept(entry), LpuStatus::Accept);
    dma.evaluate();
    ASSERT_EQ(gmem.received.size(), 1);

    std::vector<uint8_t> pattern(32, 0);
    for (uint8_t i = 0; i < pattern.size(); ++i) {
        pattern[i] = static_cast<uint8_t>(0xa0 + i);
    }
    gmem.sendReadResp(0, pattern);
    dma.evaluate();
    smem.commitTick();
    dma.evaluate();
    dma.commitTick();

    EXPECT_EQ(readSmem(smem, 128, 32), pattern);
    EXPECT_EQ(sharedStats.dma.bytesByDirection[
                  static_cast<unsigned>(LpuEngineDirection::Dir0)].value(),
              32);
}

TEST(DmaEngineTest, DmaS2gPacketContainsSmemBytes)
{
    statistics::Group statsRoot{nullptr};
    LpuStatsRoot sharedStats{&statsRoot};
    SmemSubsystem smem{"dma_s2g.smem", 0x40000000, 256 * 1024, &statsRoot};
    DmaEngine dma{"dma_s2g", smem, acceptCompletion,
                  Request::funcRequestorId, 4, &statsRoot};
    dma.setSharedStats(&sharedStats);
    FakeGmemResponsePort gmem{"dma_s2g.gmem"};
    dma.getGmemPort().bind(gmem);

    std::vector<uint8_t> pattern(16, 0);
    for (uint8_t i = 0; i < pattern.size(); ++i) {
        pattern[i] = static_cast<uint8_t>(0x10 + i);
    }
    writeSmem(smem, 64, pattern);

    auto entry = makeEntry(
        DmaQueueEntry::Direction::SmemToGmem, 0x2000, 64, 16, 1);
    ASSERT_EQ(dma.tryAccept(entry), LpuStatus::Accept);
    dma.evaluate();
    ASSERT_EQ(gmem.received.size(), 1);
    ASSERT_TRUE(gmem.received.front()->isWrite());
    std::vector<uint8_t> sent(16, 0);
    std::copy_n(gmem.received.front()->getConstPtr<uint8_t>(), 16,
                sent.begin());
    EXPECT_EQ(sent, pattern);
    dma.commitTick();
    EXPECT_EQ(sharedStats.dma.bytesByDirection[
                  static_cast<unsigned>(LpuEngineDirection::Dir1)].value(),
              16);
}

TEST(DmaEngineTest, DmaAsyncFaultNoO3Squash)
{
    statistics::Group statsRoot{nullptr};
    SmemSubsystem smem{"dma_fault.smem", 0x40000000, 256 * 1024, &statsRoot};
    DmaFaultRecord observed;
    DmaEngine dma{
        "dma_fault", smem,
        [&observed](const CompletionUpdateReq &req) {
            if (req.kind == CompletionUpdateKind::RuntimeErrorPendingVis ||
                req.kind == CompletionUpdateKind::VisDoneErr) {
                observed.latched = true;
                observed.error = req.errcode;
            }
            return acceptCompletion(req);
        },
        Request::funcRequestorId, 4, &statsRoot};
    FakeGmemResponsePort gmem{"dma_fault.gmem"};
    dma.getGmemPort().bind(gmem);

    auto entry = makeEntry(
        DmaQueueEntry::Direction::GmemToSmem, 0x1000, 0, 16, 1);
    ASSERT_EQ(dma.tryAccept(entry), LpuStatus::Accept);
    dma.evaluate();
    ASSERT_EQ(gmem.received.size(), 1);
    gmem.sendErrorResp(0);
    dma.evaluate();
    EXPECT_TRUE(observed.latched);
    EXPECT_EQ(observed.error, LpuErrorCode::BoundsFault);
}

} // namespace gem5::lpu
