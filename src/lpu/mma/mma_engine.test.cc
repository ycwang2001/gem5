#include "lpu/mma/mma_engine.hh"

#include <fstream>
#include <vector>

#include <gtest/gtest.h>

#include "base/gtest/serialization_fixture.hh"
#include "lpu/backend/reference_functional_backend.hh"
#include "lpu/common/lpu_stats.hh"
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
constexpr uint32_t M64OutputBytes = 16 * 1024;

Token
token(uint16_t slot)
{
    return Token{encodeToken(TokenBits{CompletionEngine::Mma, slot, 1, 0, 0})};
}

LpuReqHeader
header(Token tok)
{
    LpuReqHeader header;
    header.sourceModule = "MmaEngineTest";
    header.destModule = "MmaEngine";
    header.lifetime = PayloadLifetime::UntilTerminal;
    header.ownership = PayloadOwnership::CopiedBytes;
    header.debugId.tokenBits = tok.bits;
    return header;
}

uint16_t
bf16(float value)
{
    return floatToBf16Bits(value, RoundingMode::Rne);
}

void
writeLe16(std::vector<uint8_t> &bytes, uint32_t offset, uint16_t value)
{
    bytes[offset] = static_cast<uint8_t>(value & 0xffU);
    bytes[offset + 1] = static_cast<uint8_t>((value >> 8) & 0xffU);
}

uint32_t
readLe32(const std::vector<uint8_t> &bytes, uint32_t offset)
{
    return static_cast<uint32_t>(bytes[offset]) |
        (static_cast<uint32_t>(bytes[offset + 1]) << 8) |
        (static_cast<uint32_t>(bytes[offset + 2]) << 16) |
        (static_cast<uint32_t>(bytes[offset + 3]) << 24);
}

void
writeFp32(std::vector<uint8_t> &bytes, uint32_t offset, float value)
{
    const auto bits = floatToBits(value);
    bytes[offset] = static_cast<uint8_t>(bits & 0xffU);
    bytes[offset + 1] = static_cast<uint8_t>((bits >> 8) & 0xffU);
    bytes[offset + 2] = static_cast<uint8_t>((bits >> 16) & 0xffU);
    bytes[offset + 3] = static_cast<uint8_t>((bits >> 24) & 0xffU);
}

float
readFp32(const std::vector<uint8_t> &bytes, uint32_t offset)
{
    return bitsToFloat(readLe32(bytes, offset));
}

void
writeSmem(SmemSubsystem &smem, uint32_t addr, const std::vector<uint8_t> &bytes)
{
    for (uint32_t offset = 0; offset < bytes.size(); offset += 256) {
        SramPortReq req;
        req.header.sourceModule = "MmaEngineTest";
        req.op = SramOp::Write;
        req.addr = addr + offset;
        req.bytes = std::min<uint32_t>(256, bytes.size() - offset);
        req.layoutRow = smemLinearLayoutRow();
        req.clientId = SramClientId::BackendUnitTest;
        for (uint16_t i = 0; i < req.bytes; ++i) {
            req.writeData.data[((addr + offset) + i) & 0xff] =
                bytes[offset + i];
        }
        ASSERT_EQ(smem.tryAcceptInternal(req).status, LpuStatus::Accept);
        smem.commitTick();
    }
}

std::vector<uint8_t>
readTmem(TmemSubsystem &tmem, TAddr taddr, uint32_t offset, uint16_t bytes,
         uint32_t alloc_size = M64OutputBytes)
{
    ResolvedTmemRange range;
    range.taddr = taddr;
    range.epoch = decodeTAddr(taddr).epoch;
    range.allocClass = decodeTAddr(taddr).classTag;
    range.baseWindow = range.allocClass == TAddrClass::Acc ? 1 : 0;
    range.baseOffset = 0;
    range.sizeBytes = alloc_size;
    range.roleHint = TAddrRoleHint::OAcc;
    range.groupMask = 0x0f;

    std::vector<uint8_t> out(bytes);
    for (uint32_t beat_offset = 0; beat_offset < bytes; beat_offset += 256) {
        TmemResolvedReq req;
        req.header.sourceModule = "MmaEngineTest";
        req.op = TmemOp::Read;
        req.accessKind = TmemAccessKind::BackendUnitTest;
        req.range = range;
        req.tOffset = offset + beat_offset;
        req.bytes = std::min<uint32_t>(256, bytes - beat_offset);
        req.layoutRow = tmemResultCDLinearLayoutRow();
        req.clientId = TmemClientId::BackendUnitTest;
        EXPECT_EQ(tmem.tryAcceptResolved(req).status, LpuStatus::Accept);
        auto resp = tmem.takeResp(TmemClientId::BackendUnitTest);
        EXPECT_TRUE(resp);
        if (!resp) {
            continue;
        }
        for (uint16_t i = 0; i < resp->projection.bytes; ++i) {
            out[beat_offset + i] =
                resp->readData.data[
                    resp->projection.byteMap[i].containerLane];
        }
        tmem.evaluate();
        tmem.commitTick();
    }
    return out;
}

void
writeTmem(TmemSubsystem &tmem, TAddr taddr, const std::vector<uint8_t> &bytes)
{
    ResolvedTmemRange range;
    range.taddr = taddr;
    range.epoch = decodeTAddr(taddr).epoch;
    range.allocClass = decodeTAddr(taddr).classTag;
    range.baseWindow = range.allocClass == TAddrClass::Acc ? 1 : 0;
    range.baseOffset = 0;
    range.sizeBytes = bytes.size();
    range.roleHint = TAddrRoleHint::OAcc;
    range.groupMask = 0x0f;

    for (uint32_t offset = 0; offset < bytes.size(); offset += 256) {
        TmemResolvedReq req;
        req.header.sourceModule = "MmaEngineTest";
        req.op = TmemOp::Write;
        req.accessKind = TmemAccessKind::BackendUnitTest;
        req.range = range;
        req.tOffset = offset;
        req.bytes = std::min<uint32_t>(256, bytes.size() - offset);
        req.layoutRow = tmemResultCDLinearLayoutRow();
        req.clientId = TmemClientId::BackendUnitTest;
        for (uint16_t i = 0; i < req.bytes; ++i) {
            req.writeData.data[i] = bytes[offset + i];
        }
        ASSERT_EQ(tmem.tryAcceptResolved(req).status, LpuStatus::Accept);
        tmem.commitTick();
    }
}

void
commitTaddr(TAddrTable &taddr)
{
    taddr.evaluate();
    taddr.commitTick();
}

TAddr
allocMmaTaddr(
    TAddrTable &taddr, Token tok, uint32_t bytes,
    TAddrClass alloc_class = TAddrClass::Acc)
{
    TAddrAllocReq req;
    req.header = header(tok);
    req.requestWord = static_cast<uint64_t>(alloc_class) << 4;
    while ((32U << (req.requestWord & 0xf)) < bytes) {
        ++req.requestWord;
    }
    req.allocClass = alloc_class;
    auto resp = taddr.tryAllocAtRobHead(req);
    EXPECT_EQ(resp.status, LpuStatus::Accept);
    commitTaddr(taddr);
    return resp.taddr;
}

MmaQueueEntry
makeMmaEntry(
    Token tok, TAddr daddr, MmaAccMode acc_mode = MmaAccMode::Overwrite)
{
    MmaQueueEntry entry;
    entry.header = header(tok);
    entry.token = tok;
    entry.descriptorId = 0x3000;
    entry.desc.shapeId = 0x0100;
    entry.desc.dotKind = DotKind::BF16;
    entry.desc.accMode = acc_mode;
    entry.desc.aSource = TensorSpace::Smem;
    entry.desc.bSource = TensorSpace::Smem;
    entry.desc.aSaddr = 0x1000;
    entry.desc.bSaddr = 0x2000;
    entry.desc.dTaddr = daddr;
    entry.desc.dOffset = 0;
    entry.desc.layoutA = smemLinearLayoutRow();
    entry.desc.layoutB = smemLinearLayoutRow();
    entry.desc.layoutD = tmemResultCDLinearLayoutRow();
    return entry;
}

void
runMmaTicks(
    SmemSubsystem &smem, TmemSubsystem &tmem, MmaEngine &engine,
    unsigned cycles)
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

class MmaEngineTest : public testing::Test
{
  protected:
    statistics::Group statsRoot{nullptr};
    LpuStatsRoot sharedStats{&statsRoot};
    SmemSubsystem smem{"mma.smem", 0x40000000, 256 * 1024, &statsRoot};
    TAddrTable taddr{"mma.taddr", TmemSize, &statsRoot};
    TmemSubsystem tmem{"mma.tmem", TmemSize, &taddr, &statsRoot};
    ReferenceFunctionalBackend backend;
    std::vector<CompletionUpdateReq> completionUpdates;
    MmaEngine engine{
        "mma.engine", smem, tmem, backend,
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
        engine.setSharedStats(&sharedStats);
    }

    void
    commitControlModules()
    {
        commitTaddr(taddr);
    }

    TAddr
    allocTaddr(
        Token tok, uint32_t bytes,
        TAddrClass alloc_class = TAddrClass::Acc)
    {
        return allocMmaTaddr(taddr, tok, bytes, alloc_class);
    }

    MmaQueueEntry
    entry(Token tok, TAddr daddr, MmaAccMode acc_mode = MmaAccMode::Overwrite)
    {
        return makeMmaEntry(tok, daddr, acc_mode);
    }

    void
    runTicks(unsigned cycles = 500)
    {
        runMmaTicks(smem, tmem, engine, cycles);
    }
};

class MmaEngineSerializationTest : public SerializationFixture
{
};

} // namespace

TEST(ShapeTemplateTest, SupportedSetIsExactV12)
{
    EXPECT_EQ(v12ShapeTemplates.size(), 7);
    EXPECT_TRUE(findShapeTemplate(0x0100));
    EXPECT_TRUE(findShapeTemplate(0x0101));
    EXPECT_TRUE(findShapeTemplate(0x0102));
    EXPECT_TRUE(findShapeTemplate(0x0200));
    EXPECT_TRUE(findShapeTemplate(0x0201));
    EXPECT_TRUE(findShapeTemplate(0x0202));
    EXPECT_TRUE(findShapeTemplate(0x0203));
    EXPECT_FALSE(findShapeTemplate(0x9999));
}

TEST_F(MmaEngineTest, BackendResultWrittenToDAndTmem)
{
    const auto tok = token(1);
    const auto daddr = allocTaddr(tok, M64OutputBytes);
    std::vector<uint8_t> a(512);
    std::vector<uint8_t> b(512);
    for (uint16_t i = 0; i < 256; ++i) {
        writeLe16(a, i * 2, bf16(1.0f));
        writeLe16(b, i * 2, bf16(2.0f));
    }
    writeSmem(smem, 0x1000, a);
    writeSmem(smem, 0x2000, b);

    ASSERT_EQ(engine.tryAccept(entry(tok, daddr)), LpuStatus::Accept);
    runTicks();

    EXPECT_FALSE(engine.busy());
    ASSERT_EQ(backend.mmaCalls(), 64);
    EXPECT_EQ(sharedStats.mma.microtilesIssued.value(), 64);
    EXPECT_EQ(sharedStats.mma.m64WindowSlipByReason[
                  static_cast<unsigned>(LpuM64SlipReason::None)].value(),
              1);
    const auto result = readTmem(tmem, daddr, 0, 1024);
    EXPECT_EQ(readFp32(result, 0), 128.0f);
    EXPECT_EQ(readFp32(result, 1020), 128.0f);
    const auto last_tile = readTmem(tmem, daddr, 15 * 1024, 1024);
    EXPECT_EQ(readFp32(last_tile, 0), 128.0f);
}

TEST_F(MmaEngineTest, AccumulateReadsExactCBytes)
{
    const auto tok = token(2);
    const auto daddr = allocTaddr(tok, M64OutputBytes);
    std::vector<uint8_t> a(512);
    std::vector<uint8_t> b(512);
    std::vector<uint8_t> c(M64OutputBytes);
    for (uint16_t i = 0; i < 256; ++i) {
        writeLe16(a, i * 2, bf16(1.0f));
        writeLe16(b, i * 2, bf16(1.0f));
    }
    for (uint32_t i = 0; i < M64OutputBytes / 4; ++i) {
        writeFp32(c, i * 4, 3.0f);
    }
    writeSmem(smem, 0x1000, a);
    writeSmem(smem, 0x2000, b);
    writeTmem(tmem, daddr, c);

    ASSERT_EQ(engine.tryAccept(entry(tok, daddr, MmaAccMode::Accumulate)),
              LpuStatus::Accept);
    runTicks();

    const auto result = readTmem(tmem, daddr, 0, 1024);
    EXPECT_EQ(readFp32(result, 0), 67.0f);
}

TEST_F(MmaEngineTest, RowScaleAccumulateMath)
{
    const auto tok = token(3);
    const auto daddr = allocTaddr(tok, M64OutputBytes);
    std::vector<uint8_t> a(512);
    std::vector<uint8_t> b(512);
    std::vector<uint8_t> c(M64OutputBytes);
    std::vector<uint8_t> alpha(256);
    for (uint16_t i = 0; i < 256; ++i) {
        writeLe16(a, i * 2, bf16(1.0f));
        writeLe16(b, i * 2, bf16(1.0f));
    }
    for (uint32_t i = 0; i < M64OutputBytes / 4; ++i) {
        writeFp32(c, i * 4, 4.0f);
    }
    for (uint16_t row = 0; row < 64; ++row) {
        writeFp32(alpha, row * 4, static_cast<float>(row));
    }
    writeSmem(smem, 0x1000, a);
    writeSmem(smem, 0x2000, b);
    writeSmem(smem, 0x3000, alpha);
    writeTmem(tmem, daddr, c);
    auto q = entry(tok, daddr, MmaAccMode::RowScaleAccumulate);
    q.desc.rowScalePtr = 0x3000;

    ASSERT_EQ(engine.tryAccept(q), LpuStatus::Accept);
    runTicks();

    const auto result = readTmem(tmem, daddr, 0, 1024);
    EXPECT_EQ(readFp32(result, 0), 64.0f);
    EXPECT_EQ(readFp32(result, 3 * 16 * 4), 76.0f);
    const auto m3 = readTmem(tmem, daddr, 12 * 1024, 1024);
    EXPECT_EQ(readFp32(m3, 0), 256.0f);
}

TEST_F(MmaEngineTest, UnsupportedShapeRejectsBeforeAccept)
{
    const auto tok = token(4);
    const auto daddr = allocTaddr(tok, M64OutputBytes);
    auto q = entry(tok, daddr);
    q.desc.shapeId = 0x9999;

    EXPECT_EQ(engine.tryAccept(q), LpuStatus::Reject);
    EXPECT_FALSE(engine.busy());
}

TEST_F(MmaEngineTest, SchedulerGrantCarriesTypedMmaEntry)
{
    const auto tok = token(5);
    const auto daddr = allocTaddr(tok, M64OutputBytes);
    std::vector<uint8_t> a(512);
    std::vector<uint8_t> b(512);
    for (uint16_t i = 0; i < 256; ++i) {
        writeLe16(a, i * 2, bf16(1.0f));
        writeLe16(b, i * 2, bf16(1.0f));
    }
    writeSmem(smem, 0x1000, a);
    writeSmem(smem, 0x2000, b);

    SchedulerGrant grant;
    grant.valid = true;
    grant.grantClass = GrantClass::MmaArray;
    grant.token = tok;
    grant.debugId.tokenBits = tok.bits;
    MmaArrayReq req;
    req.token = tok;
    req.entry = entry(tok, daddr);
    grant.payload = req;

    EXPECT_EQ(engine.tryAcceptGrant(grant), LpuStatus::Accept);
    runTicks();
    EXPECT_FALSE(engine.busy());
    EXPECT_EQ(backend.mmaCalls(), 64);
}

TEST_F(MmaEngineTest, NonM64TemplateRunsAllMicrotiles)
{
    const auto tok = token(6);
    const auto daddr = allocTaddr(tok, M64OutputBytes);
    std::vector<uint8_t> a(512);
    std::vector<uint8_t> b(512);
    for (uint16_t i = 0; i < 256; ++i) {
        writeLe16(a, i * 2, bf16(1.0f));
        writeLe16(b, i * 2, bf16(1.0f));
    }
    writeSmem(smem, 0x1000, a);
    writeSmem(smem, 0x2000, b);
    auto q = entry(tok, daddr);
    q.desc.shapeId = 0x0203;

    ASSERT_EQ(engine.tryAccept(q), LpuStatus::Accept);
    runTicks();

    EXPECT_FALSE(engine.busy());
    EXPECT_EQ(backend.mmaCalls(), 16);
    const auto result = readTmem(tmem, daddr, 7 * 1024, 1024);
    EXPECT_EQ(readFp32(result, 0), 32.0f);
}

TEST_F(MmaEngineSerializationTest, CheckpointRestoresIdleEngine)
{
    statistics::Group stats_root{nullptr};
    LpuStatsRoot shared_stats{&stats_root};
    SmemSubsystem smem{
        "mma_checkpoint_source.smem", 0x40000000, 256 * 1024,
        &stats_root};
    TAddrTable taddr{
        "mma_checkpoint_source.taddr", TmemSize, &stats_root};
    TmemSubsystem tmem{
        "mma_checkpoint_source.tmem", TmemSize, &taddr,
        &stats_root};
    ReferenceFunctionalBackend backend;
    std::vector<CompletionUpdateReq> updates;
    MmaEngine engine{
        "mma_checkpoint_source.engine", smem, tmem, backend,
        [&updates](const CompletionUpdateReq &req) {
            updates.push_back(req);
            CompletionUpdateResp resp;
            resp.status = LpuStatus::Accept;
            resp.header.status = LpuStatus::Accept;
            resp.debugId = req.header.debugId;
            return resp;
        },
        &stats_root};
    engine.setSharedStats(&shared_stats);

    ASSERT_FALSE(engine.busy());
    ASSERT_FALSE(engine.hasSerializableLiveState());
    ASSERT_EQ(engine.drain(), DrainState::Drained);
    ASSERT_EQ(engine.validASlots(), 0);
    ASSERT_EQ(engine.validBSlots(), 0);
    ASSERT_EQ(engine.validDBanks(), 0);
    ASSERT_TRUE(updates.empty());

    {
        std::ofstream cp(getCptPath());
        Serializable::ScopedCheckpointSection scs(cp, "MmaEngine");
        engine.serialize(cp);
    }

    statistics::Group restored_stats{nullptr};
    LpuStatsRoot restored_shared_stats{&restored_stats};
    SmemSubsystem restored_smem{
        "mma_checkpoint_restored.smem", 0x40000000, 256 * 1024,
        &restored_stats};
    TAddrTable restored_taddr{
        "mma_checkpoint_restored.taddr", TmemSize, &restored_stats};
    TmemSubsystem restored_tmem{
        "mma_checkpoint_restored.tmem", TmemSize, &restored_taddr,
        &restored_stats};
    ReferenceFunctionalBackend restored_backend;
    std::vector<CompletionUpdateReq> restored_updates;
    MmaEngine restored{
        "mma_checkpoint_restored.engine", restored_smem, restored_tmem,
        restored_backend,
        [&restored_updates](const CompletionUpdateReq &req) {
            restored_updates.push_back(req);
            CompletionUpdateResp resp;
            resp.status = LpuStatus::Accept;
            resp.header.status = LpuStatus::Accept;
            resp.debugId = req.header.debugId;
            return resp;
        },
        &restored_stats};
    restored.setSharedStats(&restored_shared_stats);

    {
        CheckpointIn cp(getDirName());
        Serializable::ScopedCheckpointSection scs(cp, "MmaEngine");
        restored.unserialize(cp);
    }

    EXPECT_FALSE(restored.busy());
    EXPECT_FALSE(restored.hasSerializableLiveState());
    EXPECT_EQ(restored.drain(), DrainState::Drained);
    EXPECT_EQ(restored.validASlots(), 0);
    EXPECT_EQ(restored.validBSlots(), 0);
    EXPECT_EQ(restored.validDBanks(), 0);
    EXPECT_TRUE(restored_updates.empty());
}

TEST_F(MmaEngineSerializationTest, CheckpointRestoresActiveBackendPayload)
{
    statistics::Group stats_root{nullptr};
    LpuStatsRoot shared_stats{&stats_root};
    SmemSubsystem smem{
        "mma_active_checkpoint_source.smem", 0x40000000, 256 * 1024,
        &stats_root};
    TAddrTable taddr{
        "mma_active_checkpoint_source.taddr", TmemSize, &stats_root};
    TmemSubsystem tmem{
        "mma_active_checkpoint_source.tmem", TmemSize, &taddr,
        &stats_root};
    ReferenceFunctionalBackend backend;
    std::vector<CompletionUpdateReq> updates;
    MmaEngine engine{
        "mma_active_checkpoint_source.engine", smem, tmem, backend,
        [&updates](const CompletionUpdateReq &req) {
            updates.push_back(req);
            CompletionUpdateResp resp;
            resp.status = LpuStatus::Accept;
            resp.header.status = LpuStatus::Accept;
            resp.debugId = req.header.debugId;
            return resp;
        },
        &stats_root};
    engine.setSharedStats(&shared_stats);

    const auto tok = token(9);
    const auto daddr = allocMmaTaddr(taddr, tok, M64OutputBytes);
    std::vector<uint8_t> a(512);
    std::vector<uint8_t> b(512);
    for (uint16_t i = 0; i < 256; ++i) {
        writeLe16(a, i * 2, bf16(1.0f));
        writeLe16(b, i * 2, bf16(2.0f));
    }
    writeSmem(smem, 0x1000, a);
    writeSmem(smem, 0x2000, b);

    ASSERT_EQ(engine.tryAccept(makeMmaEntry(tok, daddr)), LpuStatus::Accept);
    runMmaTicks(smem, tmem, engine, 5);
    ASSERT_TRUE(engine.busy());
    ASSERT_TRUE(engine.hasSerializableLiveState());
    ASSERT_EQ(backend.mmaCalls(), 1);
    ASSERT_EQ(engine.validASlots(), 1);
    ASSERT_EQ(engine.validBSlots(), 1);
    ASSERT_EQ(engine.validDBanks(), 4);
    ASSERT_EQ(engine.drain(), DrainState::Drained);
    ASSERT_TRUE(updates.empty());

    {
        std::ofstream cp(getCptPath());
        Serializable::ScopedCheckpointSection scs(cp, "MmaEngine");
        engine.serialize(cp);
    }

    statistics::Group restored_stats{nullptr};
    LpuStatsRoot restored_shared_stats{&restored_stats};
    SmemSubsystem restored_smem{
        "mma_active_checkpoint_restored.smem", 0x40000000, 256 * 1024,
        &restored_stats};
    TAddrTable restored_taddr{
        "mma_active_checkpoint_restored.taddr", TmemSize, &restored_stats};
    TmemSubsystem restored_tmem{
        "mma_active_checkpoint_restored.tmem", TmemSize, &restored_taddr,
        &restored_stats};
    ReferenceFunctionalBackend restored_backend;
    std::vector<CompletionUpdateReq> restored_updates;
    MmaEngine restored{
        "mma_active_checkpoint_restored.engine", restored_smem,
        restored_tmem, restored_backend,
        [&restored_updates](const CompletionUpdateReq &req) {
            restored_updates.push_back(req);
            CompletionUpdateResp resp;
            resp.status = LpuStatus::Accept;
            resp.header.status = LpuStatus::Accept;
            resp.debugId = req.header.debugId;
            return resp;
        },
        &restored_stats};
    restored.setSharedStats(&restored_shared_stats);

    const auto restored_daddr = allocMmaTaddr(
        restored_taddr, tok, M64OutputBytes);
    ASSERT_EQ(restored_daddr.bits, daddr.bits);

    {
        CheckpointIn cp(getDirName());
        Serializable::ScopedCheckpointSection scs(cp, "MmaEngine");
        restored.unserialize(cp);
    }

    ASSERT_TRUE(restored.busy());
    ASSERT_TRUE(restored.hasSerializableLiveState());
    ASSERT_EQ(restored.validASlots(), 1);
    ASSERT_EQ(restored.validBSlots(), 1);
    ASSERT_EQ(restored.validDBanks(), 4);
    ASSERT_EQ(restored.drain(), DrainState::Drained);

    runMmaTicks(restored_smem, restored_tmem, restored, 500);

    EXPECT_FALSE(restored.busy());
    EXPECT_FALSE(restored.hasSerializableLiveState());
    EXPECT_EQ(restored.drain(), DrainState::Drained);
    EXPECT_EQ(restored_backend.mmaCalls(), 63);
    const auto result = readTmem(restored_tmem, restored_daddr, 0, 1024);
    EXPECT_EQ(readFp32(result, 0), 128.0f);
    EXPECT_EQ(readFp32(result, 1020), 128.0f);
    const auto last_tile = readTmem(
        restored_tmem, restored_daddr, 15 * 1024, 1024);
    EXPECT_EQ(readFp32(last_tile, 0), 128.0f);
    ASSERT_EQ(restored_updates.size(), 2);
    EXPECT_EQ(restored_updates[0].kind, CompletionUpdateKind::ExecDone);
    EXPECT_EQ(restored_updates[1].kind, CompletionUpdateKind::VisDoneOk);
}

} // namespace gem5::lpu
