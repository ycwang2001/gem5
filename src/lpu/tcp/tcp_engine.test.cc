#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <vector>

#include "base/gtest/serialization_fixture.hh"
#include "base/statistics.hh"
#include "lpu/common/lpu_stats.hh"
#include "lpu/tcp/tcp_engine.hh"
#include "sim/root.hh"

namespace gem5
{

Root *Root::_root = nullptr;

} // namespace gem5

namespace gem5::lpu
{

namespace
{

constexpr uint64_t TmemSize = 256 * 1024;

Token
token(uint16_t slot)
{
    TokenBits bits;
    bits.engine = CompletionEngine::Tcp;
    bits.slot = slot;
    bits.epoch = 1;
    return Token{encodeToken(bits)};
}

LpuReqHeader
header(Token tok)
{
    LpuReqHeader hdr;
    hdr.sourceModule = "TcpEngineTest";
    hdr.destModule = "TcpEngine";
    hdr.contextId = 1;
    hdr.tid = 0;
    hdr.seqNum = tok.bits;
    hdr.debugId.tid = 0;
    hdr.debugId.seqNum = tok.bits;
    hdr.debugId.tokenBits = tok.bits;
    return hdr;
}

std::vector<uint8_t>
readSmem(SmemSubsystem &smem, Addr addr, uint16_t bytes)
{
    SramPortReq req;
    req.header.sourceModule = "TcpEngineTest";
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
    req.header.sourceModule = "TcpEngineTest";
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

std::vector<uint8_t>
readTmem(TmemSubsystem &tmem, TAddr taddr, uint32_t offset, uint16_t bytes)
{
    TmemAccessReq req;
    req.header = header(token(99));
    req.op = TmemOp::Read;
    req.accessKind = TmemAccessKind::TcpRead;
    req.taddr = taddr;
    req.tOffset = offset;
    req.bytes = bytes;
    req.layoutRow = tmemLinearLayoutRow();
    req.clientId = TmemClientId::BackendUnitTest;
    auto admission = tmem.tryAccept(req);
    EXPECT_EQ(admission.status, LpuStatus::Accept);
    auto resp = tmem.takeResp(TmemClientId::BackendUnitTest);
    EXPECT_TRUE(resp.has_value());
    std::vector<uint8_t> out(bytes, 0);
    for (uint16_t i = 0; i < resp->projection.bytes; ++i) {
        const auto &span = resp->projection.byteMap[i];
        out[i] = resp->readData.data[span.containerLane];
    }
    return out;
}

void
writeTmem(TmemSubsystem &tmem, TAddr taddr, const std::vector<uint8_t> &bytes)
{
    TmemAccessReq req;
    req.header = header(token(98));
    req.op = TmemOp::Write;
    req.accessKind = TmemAccessKind::TcpWrite;
    req.taddr = taddr;
    req.bytes = bytes.size();
    req.layoutRow = tmemLinearLayoutRow();
    req.clientId = TmemClientId::BackendUnitTest;
    for (uint16_t i = 0; i < bytes.size(); ++i) {
        req.writeData.data[i] = bytes[i];
    }
    auto admission = tmem.tryAccept(req);
    ASSERT_EQ(admission.status, LpuStatus::Accept);
    tmem.commitTick();
}

void
commitTaddrControl(TAddrTable &taddr)
{
    taddr.evaluate();
    taddr.commitTick();
}

TAddr
allocTcpTaddr(TAddrTable &taddr, Token tok, uint32_t bytes)
{
    TAddrAllocReq req;
    req.header = header(tok);
    req.header.destModule = "TAddrTable";
    req.requestWord = 0;
    while ((32U << (req.requestWord & 0xf)) < bytes) {
        ++req.requestWord;
    }
    req.allocClass = TAddrClass::Data;
    auto resp = taddr.tryAllocAtRobHead(req);
    EXPECT_EQ(resp.status, LpuStatus::Accept);
    EXPECT_TRUE(resp.taddr.validBits());
    commitTaddrControl(taddr);
    return resp.taddr;
}

TcpQueueEntry
makeTcpEntry(Token tok, TAddr addr, TcpDirection dir, uint32_t saddr,
             uint16_t elem_count)
{
    TcpQueueEntry entry;
    entry.header = header(tok);
    entry.token = tok;
    entry.descriptorId = 0x2000;
    entry.desc.dir = dir;
    entry.desc.saddr = saddr;
    entry.desc.taddr = addr;
    entry.desc.tOffset = 0;
    entry.desc.elemCount = elem_count;
    entry.desc.dtype = TcpDType::U8;
    entry.desc.layoutKind = LayoutKind::Normal;
    entry.desc.swizzleMode = SwizzleMode::Linear;
    entry.desc.packetMode = PacketMode::Linear;
    entry.desc.packetPhaseMode = PacketPhaseMode::None;
    entry.desc.atomSizeBytes = 1;
    entry.desc.packMode = TcpPackMode::None;
    entry.desc.repeatCount = 1;
    entry.desc.smemLayoutRow = smemLinearLayoutRow();
    entry.desc.tmemLayoutRow = tmemLinearLayoutRow();
    return entry;
}

bool
sawCompletion(const std::vector<CompletionUpdateReq> &updates,
              CompletionUpdateKind kind, LpuErrorCode error)
{
    for (const auto &update : updates) {
        if (update.kind == kind && update.errcode == error) {
            return true;
        }
    }
    return false;
}

class TcpEngineTest : public testing::Test
{
  protected:
    statistics::Group statsRoot{nullptr};
    LpuStatsRoot sharedStats{&statsRoot};
    SmemSubsystem smem{"tcp.smem", 0x40000000, 256 * 1024, &statsRoot};
    TAddrTable taddr{"tcp.taddr", TmemSize, &statsRoot};
    TmemSubsystem tmem{"tcp.tmem", TmemSize, &taddr, &statsRoot};
    std::vector<CompletionUpdateReq> completionUpdates;
    TcpEngine engine{
        "tcp.engine", smem, tmem,
        [this](const CompletionUpdateReq &req) {
            completionUpdates.push_back(req);
            CompletionUpdateResp resp;
            resp.status = LpuStatus::Accept;
            resp.header.status = LpuStatus::Accept;
            resp.debugId = req.header.debugId;
            return resp;
        },
        &statsRoot};

    void
    SetUp() override
    {
        smem.setSharedStats(&sharedStats);
        tmem.setSharedStats(&sharedStats);
        engine.setSharedStats(&sharedStats);
    }

    void
    commitControlModules()
    {
        commitTaddrControl(taddr);
    }

    TAddr
    allocTaddr(Token tok, uint32_t bytes)
    {
        return allocTcpTaddr(taddr, tok, bytes);
    }

    TcpQueueEntry
    makeEntry(Token tok, TAddr addr, TcpDirection dir, uint32_t saddr,
              uint16_t elem_count)
    {
        return makeTcpEntry(tok, addr, dir, saddr, elem_count);
    }

    void
    runTicks(unsigned cycles = 8)
    {
        for (unsigned i = 0; i < cycles; ++i) {
            smem.evaluate();
            smem.commitTick();
            tmem.evaluate();
            tmem.commitTick();
            engine.evaluate();
            engine.commitTick();
        }
    }

    bool
    sawCompletion(CompletionUpdateKind kind, LpuErrorCode error) const
    {
        return gem5::lpu::sawCompletion(completionUpdates, kind, error);
    }
};

class TcpEngineSerializationTest : public SerializationFixture
{
};

} // namespace

TEST_F(TcpEngineTest, LinearS2tMovesSmemBytesToTmem)
{
    const auto tok = token(1);
    const auto addr = allocTaddr(tok, 64);
    std::vector<uint8_t> pattern{0x10, 0x11, 0x12, 0x13,
                                 0x14, 0x15, 0x16, 0x17};
    writeSmem(smem, 64, pattern);

    auto entry = makeEntry(tok, addr, TcpDirection::SmemToTmem, 64, 8);
    ASSERT_EQ(engine.tryAccept(entry), LpuStatus::Accept);
    runTicks();

    EXPECT_EQ(readTmem(tmem, addr, 0, 8), pattern);
    EXPECT_EQ(sharedStats.tcp.bytesByDirection[
                  static_cast<unsigned>(LpuEngineDirection::Dir0)].value(),
              8);
    EXPECT_TRUE(sawCompletion(CompletionUpdateKind::ExecDone,
                              LpuErrorCode::None));
    EXPECT_TRUE(sawCompletion(CompletionUpdateKind::VisDoneOk,
                              LpuErrorCode::None));
}

TEST_F(TcpEngineTest, LinearRoundtripTmemToSmem)
{
    const auto tok = token(2);
    const auto addr = allocTaddr(tok, 64);
    std::vector<uint8_t> pattern{0xa0, 0xa1, 0xa2, 0xa3,
                                 0xa4, 0xa5, 0xa6, 0xa7};
    writeTmem(tmem, addr, pattern);

    auto entry = makeEntry(tok, addr, TcpDirection::TmemToSmem, 128, 8);
    ASSERT_EQ(engine.tryAccept(entry), LpuStatus::Accept);
    runTicks();

    EXPECT_EQ(readSmem(smem, 128, 8), pattern);
    EXPECT_EQ(sharedStats.tcp.bytesByDirection[
                  static_cast<unsigned>(LpuEngineDirection::Dir1)].value(),
              8);
    EXPECT_TRUE(sawCompletion(CompletionUpdateKind::ExecDone,
                              LpuErrorCode::None));
    EXPECT_TRUE(sawCompletion(CompletionUpdateKind::VisDoneOk,
                              LpuErrorCode::None));
}

TEST_F(TcpEngineTest, SwizzleTransformWritesDestinationBytes)
{
    const auto tok = token(3);
    const auto addr = allocTaddr(tok, 64);
    std::vector<uint8_t> pattern{0x01, 0x02, 0x03, 0x04};
    writeSmem(smem, 192, pattern);

    auto entry = makeEntry(tok, addr, TcpDirection::SmemToTmem, 192, 4);
    entry.desc.dtype = TcpDType::U16;
    entry.desc.elemCount = 2;
    entry.desc.atomSizeBytes = 4;
    entry.desc.layoutKind = LayoutKind::RightRowChunkSwizzled;
    entry.desc.swizzleMode = SwizzleMode::Power2Xor16;
    ASSERT_EQ(engine.tryAccept(entry), LpuStatus::Accept);
    runTicks();

    std::vector<uint8_t> expected{0x03, 0x04, 0x01, 0x02};
    EXPECT_EQ(readTmem(tmem, addr, 0, 4), expected);
}

TEST_F(TcpEngineTest, Pack2x16WritesPackedTmemBytes)
{
    const auto tok = token(9);
    const auto addr = allocTaddr(tok, 64);
    std::vector<uint8_t> pattern{0x01, 0x02, 0x03, 0x04,
                                 0x05, 0x06, 0x07, 0x08};
    writeSmem(smem, 384, pattern);

    auto entry = makeEntry(tok, addr, TcpDirection::SmemToTmem, 384, 4);
    entry.desc.dtype = TcpDType::U16;
    entry.desc.packMode = TcpPackMode::Pack2x16To32;
    ASSERT_EQ(engine.tryAccept(entry), LpuStatus::Accept);
    runTicks();

    EXPECT_EQ(readTmem(tmem, addr, 0, 8), pattern);
}

TEST_F(TcpEngineTest, Unpack32WritesSmemBytes)
{
    const auto tok = token(10);
    const auto addr = allocTaddr(tok, 64);
    std::vector<uint8_t> pattern{0x11, 0x12, 0x13, 0x14,
                                 0x15, 0x16, 0x17, 0x18};
    writeTmem(tmem, addr, pattern);

    auto entry = makeEntry(tok, addr, TcpDirection::TmemToSmem, 448, 4);
    entry.desc.dtype = TcpDType::U16;
    entry.desc.packMode = TcpPackMode::Unpack32To2x16;
    ASSERT_EQ(engine.tryAccept(entry), LpuStatus::Accept);
    runTicks();

    EXPECT_EQ(readSmem(smem, 448, 8), pattern);
}

TEST_F(TcpEngineTest, PackModeRejectsIllegalDirectionBeforeAccept)
{
    const auto tok = token(4);
    const auto addr = allocTaddr(tok, 64);
    auto entry = makeEntry(tok, addr, TcpDirection::TmemToSmem, 0, 4);
    entry.desc.dtype = TcpDType::U16;
    entry.desc.packMode = TcpPackMode::Pack2x16To32;

    EXPECT_EQ(engine.tryAccept(entry), LpuStatus::Reject);
    EXPECT_FALSE(engine.busy());
}

TEST_F(TcpEngineTest, InvalidLayoutRejectsBeforeAccept)
{
    const auto tok = token(8);
    const auto addr = allocTaddr(tok, 64);
    auto entry = makeEntry(tok, addr, TcpDirection::SmemToTmem, 0, 4);
    entry.desc.smemLayoutRow.layoutRowId = LayoutRowId::Invalid;

    EXPECT_EQ(engine.tryAccept(entry), LpuStatus::Reject);
    EXPECT_FALSE(engine.busy());
}

TEST_F(TcpEngineTest, SplitAndRepeatRejectBeforeAccept)
{
    const auto tok = token(11);
    const auto addr = allocTaddr(tok, 64);
    auto split = makeEntry(tok, addr, TcpDirection::SmemToTmem, 0, 4);
    split.desc.splitEnable = true;
    split.desc.halfSplitOffset = 2;
    EXPECT_EQ(engine.tryAccept(split), LpuStatus::Reject);

    auto repeat = makeEntry(tok, addr, TcpDirection::SmemToTmem, 0, 4);
    repeat.desc.repeatCount = 2;
    EXPECT_EQ(engine.tryAccept(repeat), LpuStatus::Reject);
    EXPECT_FALSE(engine.busy());
}

TEST_F(TcpEngineTest, DestinationReplayKeepsPayloadStable)
{
    const auto tok = token(5);
    const auto addr = allocTaddr(tok, 64);
    std::vector<uint8_t> pattern{0x51, 0x52, 0x53, 0x54};
    writeSmem(smem, 0, pattern);

    auto entry = makeEntry(tok, addr, TcpDirection::SmemToTmem, 0, 4);
    ASSERT_EQ(engine.tryAccept(entry), LpuStatus::Accept);

    TmemAccessReq blocker;
    blocker.header = header(tok);
    blocker.op = TmemOp::Read;
    blocker.accessKind = TmemAccessKind::TcpRead;
    blocker.taddr = addr;
    blocker.bytes = 4;
    blocker.layoutRow = tmemLinearLayoutRow();
    blocker.clientId = TmemClientId::BackendUnitTest;
    ASSERT_EQ(tmem.tryAccept(blocker).status, LpuStatus::Accept);

    engine.evaluate();
    EXPECT_TRUE(engine.busy());
    tmem.takeResp(TmemClientId::BackendUnitTest);
    tmem.commitTick();
    runTicks();

    EXPECT_EQ(readTmem(tmem, addr, 0, 4), pattern);
}

TEST_F(TcpEngineTest, RuntimeTmemFaultCompletesDoneErrNoSquashPath)
{
    const auto tok = token(6);
    const auto addr = allocTaddr(tok, 64);
    std::vector<uint8_t> pattern{0x31, 0x32, 0x33, 0x34};
    writeSmem(smem, 256, pattern);

    auto entry = makeEntry(tok, addr, TcpDirection::SmemToTmem, 256, 4);
    entry.desc.tOffset = 128;
    ASSERT_EQ(engine.tryAccept(entry), LpuStatus::Accept);
    runTicks();

    EXPECT_TRUE(sawCompletion(CompletionUpdateKind::RuntimeErrorPendingVis,
                              LpuErrorCode::BoundsFault));
    EXPECT_TRUE(sawCompletion(CompletionUpdateKind::VisDoneErr,
                              LpuErrorCode::BoundsFault));
}

TEST_F(TcpEngineTest, SchedulerGrantCarriesNormalizedTcpTuple)
{
    const auto tok = token(7);
    const auto addr = allocTaddr(tok, 64);
    std::vector<uint8_t> pattern{0x71, 0x72, 0x73, 0x74};
    writeSmem(smem, 320, pattern);

    auto entry = makeEntry(tok, addr, TcpDirection::SmemToTmem, 320, 4);
    SchedulerGrant grant;
    grant.valid = true;
    grant.grantClass = GrantClass::TcpIssue;
    grant.attemptId = 10;
    grant.token = tok;
    grant.header.sourceModule = "TensorScheduler";
    grant.header.destModule = "TcpEngine";
    grant.header.tid = 0;
    grant.header.contextId = 1;
    grant.header.seqNum = tok.bits;
    grant.header.debugId = header(tok).debugId;
    grant.debugId = grant.header.debugId;
    grant.payload = entry;

    EXPECT_EQ(engine.tryAcceptGrant(grant), LpuStatus::Accept);
    runTicks();
    EXPECT_EQ(readTmem(tmem, addr, 0, 4), pattern);
}

TEST_F(TcpEngineSerializationTest, CheckpointRestoresIdleEngine)
{
    statistics::Group stats_root{nullptr};
    LpuStatsRoot shared_stats{&stats_root};
    SmemSubsystem smem{
        "tcp_checkpoint_source.smem", 0x40000000, 256 * 1024,
        &stats_root};
    TAddrTable taddr{
        "tcp_checkpoint_source.taddr", TmemSize, &stats_root};
    TmemSubsystem tmem{
        "tcp_checkpoint_source.tmem", TmemSize, &taddr, &stats_root};
    std::vector<CompletionUpdateReq> updates;
    TcpEngine engine{
        "tcp_checkpoint_source.engine", smem, tmem,
        [&updates](const CompletionUpdateReq &req) {
            updates.push_back(req);
            CompletionUpdateResp resp;
            resp.status = LpuStatus::Accept;
            resp.header.status = LpuStatus::Accept;
            resp.debugId = req.header.debugId;
            return resp;
        },
        &stats_root};
    smem.setSharedStats(&shared_stats);
    tmem.setSharedStats(&shared_stats);
    engine.setSharedStats(&shared_stats);

    ASSERT_FALSE(engine.busy());
    ASSERT_FALSE(engine.hasSerializableLiveState());
    ASSERT_EQ(engine.drain(), DrainState::Drained);
    ASSERT_TRUE(updates.empty());

    {
        std::ofstream cp(getCptPath());
        Serializable::ScopedCheckpointSection scs(cp, "TcpEngine");
        engine.serialize(cp);
    }

    statistics::Group restored_stats{nullptr};
    LpuStatsRoot restored_shared_stats{&restored_stats};
    SmemSubsystem restored_smem{
        "tcp_checkpoint_restored.smem", 0x40000000, 256 * 1024,
        &restored_stats};
    TAddrTable restored_taddr{
        "tcp_checkpoint_restored.taddr", TmemSize, &restored_stats};
    TmemSubsystem restored_tmem{
        "tcp_checkpoint_restored.tmem", TmemSize, &restored_taddr,
        &restored_stats};
    std::vector<CompletionUpdateReq> restored_updates;
    TcpEngine restored{
        "tcp_checkpoint_restored.engine", restored_smem, restored_tmem,
        [&restored_updates](const CompletionUpdateReq &req) {
            restored_updates.push_back(req);
            CompletionUpdateResp resp;
            resp.status = LpuStatus::Accept;
            resp.header.status = LpuStatus::Accept;
            resp.debugId = req.header.debugId;
            return resp;
        },
        &restored_stats};
    restored_smem.setSharedStats(&restored_shared_stats);
    restored_tmem.setSharedStats(&restored_shared_stats);
    restored.setSharedStats(&restored_shared_stats);

    {
        CheckpointIn cp(getDirName());
        Serializable::ScopedCheckpointSection scs(cp, "TcpEngine");
        restored.unserialize(cp);
    }

    EXPECT_FALSE(restored.busy());
    EXPECT_FALSE(restored.hasSerializableLiveState());
    EXPECT_EQ(restored.drain(), DrainState::Drained);
    EXPECT_TRUE(restored_updates.empty());
}

TEST_F(TcpEngineSerializationTest, CheckpointRestoresDestReplayPayload)
{
    statistics::Group stats_root{nullptr};
    LpuStatsRoot shared_stats{&stats_root};
    SmemSubsystem smem{
        "tcp_active_checkpoint_source.smem", 0x40000000, 256 * 1024,
        &stats_root};
    TAddrTable taddr{
        "tcp_active_checkpoint_source.taddr", TmemSize, &stats_root};
    TmemSubsystem tmem{
        "tcp_active_checkpoint_source.tmem", TmemSize, &taddr,
        &stats_root};
    std::vector<CompletionUpdateReq> updates;
    TcpEngine engine{
        "tcp_active_checkpoint_source.engine", smem, tmem,
        [&updates](const CompletionUpdateReq &req) {
            updates.push_back(req);
            CompletionUpdateResp resp;
            resp.status = LpuStatus::Accept;
            resp.header.status = LpuStatus::Accept;
            resp.debugId = req.header.debugId;
            return resp;
        },
        &stats_root};
    smem.setSharedStats(&shared_stats);
    tmem.setSharedStats(&shared_stats);
    engine.setSharedStats(&shared_stats);

    const auto tok = token(12);
    const auto addr = allocTcpTaddr(taddr, tok, 64);
    ASSERT_TRUE(addr.validBits());
    const std::vector<uint8_t> pattern{0x91, 0x92, 0x93, 0x94};
    writeSmem(smem, 64, pattern);
    auto entry = makeTcpEntry(tok, addr, TcpDirection::SmemToTmem, 64, 4);
    ASSERT_EQ(engine.tryAccept(entry), LpuStatus::Accept);

    TmemAccessReq blocker;
    blocker.header = header(tok);
    blocker.op = TmemOp::Read;
    blocker.accessKind = TmemAccessKind::TcpRead;
    blocker.taddr = addr;
    blocker.bytes = 4;
    blocker.layoutRow = tmemLinearLayoutRow();
    blocker.clientId = TmemClientId::BackendUnitTest;
    ASSERT_EQ(tmem.tryAccept(blocker).status, LpuStatus::Accept);

    engine.evaluate();
    ASSERT_TRUE(engine.busy());
    ASSERT_EQ(engine.destQueueDepth(), 1);
    engine.commitTick();
    ASSERT_EQ(engine.drain(), DrainState::Drained);

    {
        std::ofstream cp(getCptPath());
        Serializable::ScopedCheckpointSection scs(cp, "TcpEngine");
        engine.serialize(cp);
    }

    statistics::Group restored_stats{nullptr};
    LpuStatsRoot restored_shared_stats{&restored_stats};
    SmemSubsystem restored_smem{
        "tcp_active_checkpoint_restored.smem", 0x40000000, 256 * 1024,
        &restored_stats};
    TAddrTable restored_taddr{
        "tcp_active_checkpoint_restored.taddr", TmemSize, &restored_stats};
    TmemSubsystem restored_tmem{
        "tcp_active_checkpoint_restored.tmem", TmemSize, &restored_taddr,
        &restored_stats};
    std::vector<CompletionUpdateReq> restored_updates;
    TcpEngine restored{
        "tcp_active_checkpoint_restored.engine", restored_smem, restored_tmem,
        [&restored_updates](const CompletionUpdateReq &req) {
            restored_updates.push_back(req);
            CompletionUpdateResp resp;
            resp.status = LpuStatus::Accept;
            resp.header.status = LpuStatus::Accept;
            resp.debugId = req.header.debugId;
            return resp;
        },
        &restored_stats};
    restored_smem.setSharedStats(&restored_shared_stats);
    restored_tmem.setSharedStats(&restored_shared_stats);
    restored.setSharedStats(&restored_shared_stats);
    const auto restored_addr = allocTcpTaddr(restored_taddr, tok, 64);
    ASSERT_EQ(restored_addr.bits, addr.bits);

    {
        CheckpointIn cp(getDirName());
        Serializable::ScopedCheckpointSection scs(cp, "TcpEngine");
        restored.unserialize(cp);
    }

    ASSERT_TRUE(restored.busy());
    ASSERT_EQ(restored.destQueueDepth(), 1);
    ASSERT_EQ(restored.drain(), DrainState::Drained);
    for (unsigned i = 0; i < 8; ++i) {
        restored_smem.evaluate();
        restored_smem.commitTick();
        restored_tmem.evaluate();
        restored_tmem.commitTick();
        restored.evaluate();
        restored.commitTick();
    }

    EXPECT_EQ(readTmem(restored_tmem, restored_addr, 0, 4), pattern);
    EXPECT_TRUE(sawCompletion(restored_updates, CompletionUpdateKind::ExecDone,
                              LpuErrorCode::None));
    EXPECT_TRUE(sawCompletion(restored_updates, CompletionUpdateKind::VisDoneOk,
                              LpuErrorCode::None));
}

} // namespace gem5::lpu
