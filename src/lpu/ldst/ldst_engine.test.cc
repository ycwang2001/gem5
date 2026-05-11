#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <vector>

#include "base/gtest/serialization_fixture.hh"
#include "base/statistics.hh"
#include "lpu/common/lpu_stats.hh"
#include "lpu/ldst/ldst_engine.hh"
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
    bits.engine = CompletionEngine::Ldst;
    bits.slot = slot;
    bits.epoch = 1;
    return Token{encodeToken(bits)};
}

LpuReqHeader
header(Token tok)
{
    LpuReqHeader hdr;
    hdr.sourceModule = "LdstEngineTest";
    hdr.destModule = "LdstEngine";
    hdr.contextId = 1;
    hdr.tid = 0;
    hdr.seqNum = tok.bits;
    hdr.debugId.tid = 0;
    hdr.debugId.seqNum = tok.bits;
    hdr.debugId.tokenBits = tok.bits;
    return hdr;
}

LdstQueueEntry
makeEntry(
    Token tok, TAddr taddr, RegGroupReservation reservation,
    LdstDirection dir)
{
    LdstQueueEntry entry;
    entry.header = header(tok);
    entry.token = tok;
    entry.descriptorId = 0x1000;
    entry.desc.dir = dir;
    entry.desc.taddr = taddr;
    entry.desc.tOffset = 0;
    entry.desc.elemCount = 8;
    entry.desc.dtype = LdstDType::U8;
    entry.desc.elemStride = 1;
    entry.vrfSchema.vbase = reservation.coverage.bits == 0x6 ? 1 : 0;
    entry.vrfSchema.firstReg = 0;
    entry.vrfSchema.regCount = 1;
    entry.vrfSchema.elemCount = 8;
    entry.vrfSchema.dtype = LdstDType::U8;
    entry.vrfSchema.bytesPerElement = 1;
    entry.vrfSchema.vlenBytes = 8;
    entry.reservation = reservation;
    return entry;
}

void
commitControlModules(TAddrTable &taddr, RegGroupScoreboard &reg_group)
{
    taddr.evaluate();
    taddr.commitTick();
    reg_group.evaluate();
    reg_group.commitTick();
}

TAddr
allocLdstTaddr(
    TAddrTable &taddr, RegGroupScoreboard &reg_group, Token tok,
    uint32_t bytes)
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
    commitControlModules(taddr, reg_group);
    return resp.taddr;
}

RegGroupReservation
acquireLdstRegGroup(
    TAddrTable &taddr, RegGroupScoreboard &reg_group, Token tok,
    RegGroupTensorOp op, uint8_t first_reg, uint8_t regs)
{
    RegGroupAcquireReq acquire;
    acquire.header = header(tok);
    acquire.header.destModule = "RegGroupScoreboard";
    acquire.acceptId = tok.bits;
    acquire.provisionalToken = tok;
    acquire.op = op;
    acquire.regSpec.vbase = first_reg;
    acquire.regSpec.elemCount = regs * 8;
    acquire.regSpec.elemBytes = 1;
    acquire.regSpec.vlenBytes = 8;
    acquire.coverage.bits = ((1u << regs) - 1u) << first_reg;
    auto acquire_resp = reg_group.tryAcquireTensor(acquire);
    EXPECT_EQ(acquire_resp.status, LpuStatus::Accept);

    RegGroupCommitAcceptReq commit;
    commit.header = acquire.header;
    commit.acceptId = acquire.acceptId;
    commit.provisionalToken = tok;
    commit.reservation = acquire_resp.reservation;
    auto commit_resp = reg_group.commitAccept(commit);
    EXPECT_EQ(commit_resp.status, LpuStatus::Accept);
    commitControlModules(taddr, reg_group);
    return acquire_resp.reservation;
}

void
markLdstSourceCaptured(
    TAddrTable &taddr, RegGroupScoreboard &reg_group, Token tok,
    const RegGroupReservation &reservation)
{
    RegGroupReleaseReq req;
    req.header = header(tok);
    req.header.destModule = "RegGroupScoreboard";
    req.token = tok;
    req.op = reservation.op;
    req.coverage = reservation.coverage;
    req.debugId = reservation.debugId;
    auto resp = reg_group.notifySourceCaptured(req);
    ASSERT_EQ(resp.status, LpuStatus::Accept);
    commitControlModules(taddr, reg_group);
}

std::vector<uint8_t>
readTmemBytes(TmemSubsystem &tmem, Token tok, TAddr taddr, uint16_t bytes)
{
    TmemAccessReq read;
    read.header = header(tok);
    read.op = TmemOp::Read;
    read.accessKind = TmemAccessKind::TldRead;
    read.taddr = taddr;
    read.bytes = bytes;
    read.layoutRow = tmemLinearLayoutRow();
    read.clientId = TmemClientId::BackendUnitTest;
    EXPECT_EQ(tmem.tryAccept(read).status, LpuStatus::Accept);
    auto resp = tmem.takeResp(TmemClientId::BackendUnitTest);
    EXPECT_TRUE(resp.has_value());
    std::vector<uint8_t> out(bytes, 0);
    if (!resp) {
        return out;
    }
    for (uint16_t i = 0; i < resp->projection.bytes; ++i) {
        const auto &span = resp->projection.byteMap[i];
        out[i] = resp->readData.data[span.containerLane];
    }
    return out;
}

class LdstEngineTest : public testing::Test
{
  protected:
    statistics::Group statsRoot{nullptr};
    LpuStatsRoot sharedStats{&statsRoot};
    TAddrTable taddr{"ldst.taddr", TmemSize, &statsRoot};
    TmemSubsystem tmem{"ldst.tmem", TmemSize, &taddr, &statsRoot};
    RegGroupScoreboard regGroup{"ldst.reggroup", &statsRoot};
    SimpleVrfAccess vrf{8};
    std::vector<CompletionUpdateReq> completionUpdates;
    LdstEngine engine{
        "ldst.engine", tmem, regGroup,
        [this](const CompletionUpdateReq &req) {
            completionUpdates.push_back(req);
            CompletionUpdateResp resp;
            resp.status = LpuStatus::Accept;
            resp.header.status = LpuStatus::Accept;
            resp.debugId = req.header.debugId;
            return resp;
        },
        vrf, &statsRoot};

    void
    SetUp() override
    {
        tmem.setSharedStats(&sharedStats);
        engine.setSharedStats(&sharedStats);
    }

    void
    commitControlModules()
    {
        gem5::lpu::commitControlModules(taddr, regGroup);
    }

    TAddr
    allocTaddr(Token tok, uint32_t bytes)
    {
        return allocLdstTaddr(taddr, regGroup, tok, bytes);
    }

    RegGroupReservation
    acquireRegGroup(Token tok, RegGroupTensorOp op, uint8_t first_reg,
                    uint8_t regs)
    {
        return acquireLdstRegGroup(
            taddr, regGroup, tok, op, first_reg, regs);
    }

    void
    runTicks(unsigned cycles = 8)
    {
        for (unsigned i = 0; i < cycles; ++i) {
            tmem.evaluate();
            tmem.commitTick();
            regGroup.evaluate();
            regGroup.commitTick();
            engine.evaluate();
            engine.commitTick();
            regGroup.evaluate();
            regGroup.commitTick();
        }
    }

    bool
    sawCompletion(CompletionUpdateKind kind, LpuErrorCode error) const
    {
        for (const auto &update : completionUpdates) {
            if (update.kind == kind && update.errcode == error) {
                return true;
            }
        }
        return false;
    }
};

class LdstEngineSerializationTest : public SerializationFixture
{
};

} // namespace

TEST_F(LdstEngineTest, TldWritesVrfPayloadAndReleases)
{
    const auto tok = token(1);
    const auto addr = allocTaddr(tok, 64);
    auto reservation = acquireRegGroup(tok, RegGroupTensorOp::Tld, 0, 1);

    TmemAccessReq write;
    write.header = header(tok);
    write.op = TmemOp::Write;
    write.accessKind = TmemAccessKind::TstWrite;
    write.taddr = addr;
    write.bytes = 8;
    write.layoutRow = tmemLinearLayoutRow();
    write.clientId = TmemClientId::BackendUnitTest;
    for (uint8_t i = 0; i < 8; ++i) {
        write.writeData.data[i] = 0xa0 + i;
    }
    EXPECT_EQ(tmem.tryAccept(write).status, LpuStatus::Accept);
    tmem.evaluate();
    tmem.commitTick();

    auto entry = makeEntry(tok, addr, reservation, LdstDirection::TmemToVrf);
    EXPECT_EQ(engine.tryAccept(entry), LpuStatus::Accept);
    runTicks();

    const auto reg = vrf.regBytes(0);
    ASSERT_EQ(reg.size(), 8);
    for (uint8_t i = 0; i < 8; ++i) {
        EXPECT_EQ(reg[i], 0xa0 + i);
    }
    EXPECT_EQ(sharedStats.ldst.bytesByDirection[
                  static_cast<unsigned>(LpuEngineDirection::Dir0)].value(),
              8);
    EXPECT_TRUE(regGroup.activeLockSnapshot().empty());
    EXPECT_TRUE(sawCompletion(CompletionUpdateKind::ExecDone,
                              LpuErrorCode::None));
    EXPECT_TRUE(sawCompletion(CompletionUpdateKind::VisDoneOk,
                              LpuErrorCode::None));
}

TEST_F(LdstEngineTest, TldReadsProjectedTmemPayload)
{
    const auto tok = token(1);
    (void)allocTaddr(tok, 32);
    const auto addr = allocTaddr(tok, 64);
    auto reservation = acquireRegGroup(tok, RegGroupTensorOp::Tld, 0, 1);

    TmemAccessReq write;
    write.header = header(tok);
    write.op = TmemOp::Write;
    write.accessKind = TmemAccessKind::TstWrite;
    write.taddr = addr;
    write.bytes = 8;
    write.layoutRow = tmemLinearLayoutRow();
    write.clientId = TmemClientId::BackendUnitTest;
    write.linearWriteData = true;
    for (uint8_t i = 0; i < 8; ++i) {
        write.writeData.data[i] = 0xb0 + i;
    }
    EXPECT_EQ(tmem.tryAccept(write).status, LpuStatus::Accept);
    tmem.evaluate();
    tmem.commitTick();

    auto entry = makeEntry(tok, addr, reservation, LdstDirection::TmemToVrf);
    EXPECT_EQ(engine.tryAccept(entry), LpuStatus::Accept);
    runTicks();

    const auto reg = vrf.regBytes(0);
    ASSERT_EQ(reg.size(), 8);
    for (uint8_t i = 0; i < 8; ++i) {
        EXPECT_EQ(reg[i], 0xb0 + i);
    }
}

TEST_F(LdstEngineTest, TstCapturesVrfOnceAndWritesTmem)
{
    const auto tok = token(1);
    const auto addr = allocTaddr(tok, 64);
    auto reservation = acquireRegGroup(tok, RegGroupTensorOp::Tst, 0, 1);

    vrf.setRegBytes(0, {0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17});
    auto entry = makeEntry(tok, addr, reservation, LdstDirection::VrfToTmem);
    EXPECT_EQ(engine.tryAccept(entry), LpuStatus::Accept);
    engine.evaluate();
    engine.commitTick();
    vrf.setRegBytes(0, {0xee, 0xee, 0xee, 0xee, 0xee, 0xee, 0xee, 0xee});
    runTicks();

    TmemAccessReq read;
    read.header = header(tok);
    read.op = TmemOp::Read;
    read.accessKind = TmemAccessKind::TldRead;
    read.taddr = addr;
    read.bytes = 8;
    read.layoutRow = tmemLinearLayoutRow();
    read.clientId = TmemClientId::BackendUnitTest;
    EXPECT_EQ(tmem.tryAccept(read).status, LpuStatus::Accept);
    auto resp = tmem.takeResp(TmemClientId::BackendUnitTest);
    ASSERT_TRUE(resp.has_value());
    for (uint8_t i = 0; i < 8; ++i) {
        EXPECT_EQ(resp->readData.data[i], 0x10 + i);
    }
    EXPECT_EQ(sharedStats.ldst.bytesByDirection[
                  static_cast<unsigned>(LpuEngineDirection::Dir1)].value(),
              8);
    EXPECT_TRUE(regGroup.activeLockSnapshot().empty());
    EXPECT_TRUE(sawCompletion(CompletionUpdateKind::ExecDone,
                              LpuErrorCode::None));
    EXPECT_TRUE(sawCompletion(CompletionUpdateKind::VisDoneOk,
                              LpuErrorCode::None));
}

TEST_F(LdstEngineTest, TstWritesProjectedTmemPayload)
{
    const auto tok = token(1);
    (void)allocTaddr(tok, 32);
    const auto addr = allocTaddr(tok, 64);
    auto reservation = acquireRegGroup(tok, RegGroupTensorOp::Tst, 0, 1);

    vrf.setRegBytes(0, {0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27});
    auto entry = makeEntry(tok, addr, reservation, LdstDirection::VrfToTmem);
    EXPECT_EQ(engine.tryAccept(entry), LpuStatus::Accept);
    runTicks();

    EXPECT_EQ(readTmemBytes(tmem, tok, addr, 8),
              (std::vector<uint8_t>{0x20, 0x21, 0x22, 0x23,
                                    0x24, 0x25, 0x26, 0x27}));
}

TEST_F(LdstEngineTest, RuntimeTmemFaultCompletesDoneErrNoSquashPath)
{
    const auto tok = token(1);
    const auto addr = allocTaddr(tok, 64);
    auto reservation = acquireRegGroup(tok, RegGroupTensorOp::Tld, 0, 1);

    auto entry = makeEntry(tok, addr, reservation, LdstDirection::TmemToVrf);
    entry.desc.tOffset = 128;
    EXPECT_EQ(engine.tryAccept(entry), LpuStatus::Accept);
    runTicks();

    EXPECT_TRUE(sawCompletion(CompletionUpdateKind::RuntimeErrorPendingVis,
                              LpuErrorCode::BoundsFault));
    EXPECT_TRUE(sawCompletion(CompletionUpdateKind::VisDoneErr,
                              LpuErrorCode::BoundsFault));
    EXPECT_TRUE(regGroup.activeLockSnapshot().empty());
}

TEST_F(LdstEngineSerializationTest, CheckpointRestoresIdleEngine)
{
    statistics::Group stats_root{nullptr};
    LpuStatsRoot shared_stats{&stats_root};
    TAddrTable taddr{
        "ldst_checkpoint_source.taddr", TmemSize, &stats_root};
    TmemSubsystem tmem{
        "ldst_checkpoint_source.tmem", TmemSize, &taddr,
        &stats_root};
    RegGroupScoreboard reg_group{
        "ldst_checkpoint_source.reggroup", &stats_root};
    SimpleVrfAccess vrf{8};
    std::vector<CompletionUpdateReq> updates;
    LdstEngine engine{
        "ldst_checkpoint_source.engine", tmem, reg_group,
        [&updates](const CompletionUpdateReq &req) {
            updates.push_back(req);
            CompletionUpdateResp resp;
            resp.status = LpuStatus::Accept;
            resp.header.status = LpuStatus::Accept;
            resp.debugId = req.header.debugId;
            return resp;
        },
        vrf, &stats_root};
    tmem.setSharedStats(&shared_stats);
    engine.setSharedStats(&shared_stats);

    ASSERT_FALSE(engine.busy());
    ASSERT_FALSE(engine.hasSerializableLiveState());
    ASSERT_EQ(engine.drain(), DrainState::Drained);
    ASSERT_TRUE(reg_group.activeLockSnapshot().empty());
    ASSERT_TRUE(updates.empty());

    {
        std::ofstream cp(getCptPath());
        Serializable::ScopedCheckpointSection scs(cp, "LdstEngine");
        engine.serialize(cp);
    }

    statistics::Group restored_stats{nullptr};
    LpuStatsRoot restored_shared_stats{&restored_stats};
    TAddrTable restored_taddr{
        "ldst_checkpoint_restored.taddr", TmemSize, &restored_stats};
    TmemSubsystem restored_tmem{
        "ldst_checkpoint_restored.tmem", TmemSize, &restored_taddr,
        &restored_stats};
    RegGroupScoreboard restored_reg_group{
        "ldst_checkpoint_restored.reggroup", &restored_stats};
    SimpleVrfAccess restored_vrf{8};
    std::vector<CompletionUpdateReq> restored_updates;
    LdstEngine restored{
        "ldst_checkpoint_restored.engine", restored_tmem,
        restored_reg_group,
        [&restored_updates](const CompletionUpdateReq &req) {
            restored_updates.push_back(req);
            CompletionUpdateResp resp;
            resp.status = LpuStatus::Accept;
            resp.header.status = LpuStatus::Accept;
            resp.debugId = req.header.debugId;
            return resp;
        },
        restored_vrf, &restored_stats};
    restored_tmem.setSharedStats(&restored_shared_stats);
    restored.setSharedStats(&restored_shared_stats);

    {
        CheckpointIn cp(getDirName());
        Serializable::ScopedCheckpointSection scs(cp, "LdstEngine");
        restored.unserialize(cp);
    }

    EXPECT_FALSE(restored.busy());
    EXPECT_FALSE(restored.hasSerializableLiveState());
    EXPECT_EQ(restored.drain(), DrainState::Drained);
    EXPECT_TRUE(restored_reg_group.activeLockSnapshot().empty());
    EXPECT_TRUE(restored_updates.empty());
}

TEST_F(LdstEngineSerializationTest, CheckpointRestoresCapturedTstPayload)
{
    statistics::Group stats_root{nullptr};
    LpuStatsRoot shared_stats{&stats_root};
    TAddrTable taddr{
        "ldst_tst_checkpoint_source.taddr", TmemSize, &stats_root};
    TmemSubsystem tmem{
        "ldst_tst_checkpoint_source.tmem", TmemSize, &taddr,
        &stats_root};
    RegGroupScoreboard reg_group{
        "ldst_tst_checkpoint_source.reggroup", &stats_root};
    SimpleVrfAccess vrf{8};
    std::vector<CompletionUpdateReq> updates;
    LdstEngine engine{
        "ldst_tst_checkpoint_source.engine", tmem, reg_group,
        [&updates](const CompletionUpdateReq &req) {
            updates.push_back(req);
            CompletionUpdateResp resp;
            resp.status = LpuStatus::Accept;
            resp.header.status = LpuStatus::Accept;
            resp.debugId = req.header.debugId;
            return resp;
        },
        vrf, &stats_root};
    tmem.setSharedStats(&shared_stats);
    engine.setSharedStats(&shared_stats);

    const auto tok = token(9);
    const auto addr = allocLdstTaddr(taddr, reg_group, tok, 64);
    auto reservation = acquireLdstRegGroup(
        taddr, reg_group, tok, RegGroupTensorOp::Tst, 0, 1);
    const std::vector<uint8_t> pattern{
        0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38};
    vrf.setRegBytes(0, pattern);

    TmemAccessReq blocker;
    blocker.header = header(tok);
    blocker.op = TmemOp::Read;
    blocker.accessKind = TmemAccessKind::TldRead;
    blocker.taddr = addr;
    blocker.bytes = 8;
    blocker.layoutRow = tmemLinearLayoutRow();
    blocker.clientId = TmemClientId::BackendUnitTest;
    ASSERT_EQ(tmem.tryAccept(blocker).status, LpuStatus::Accept);

    auto entry = makeEntry(tok, addr, reservation, LdstDirection::VrfToTmem);
    ASSERT_EQ(engine.tryAccept(entry), LpuStatus::Accept);
    engine.evaluate();
    engine.commitTick();
    ASSERT_TRUE(engine.busy());
    ASSERT_TRUE(engine.activeVisibility().sourceCaptured);
    ASSERT_FALSE(engine.activeVisibility().tmemWriteVisible);
    ASSERT_EQ(engine.drain(), DrainState::Draining);

    ASSERT_TRUE(tmem.takeResp(TmemClientId::BackendUnitTest).has_value());
    tmem.commitTick();
    commitControlModules(taddr, reg_group);
    ASSERT_EQ(engine.drain(), DrainState::Drained);

    {
        std::ofstream cp(getCptPath());
        Serializable::ScopedCheckpointSection scs(cp, "LdstEngine");
        engine.serialize(cp);
    }

    statistics::Group restored_stats{nullptr};
    LpuStatsRoot restored_shared_stats{&restored_stats};
    TAddrTable restored_taddr{
        "ldst_tst_checkpoint_restored.taddr", TmemSize, &restored_stats};
    TmemSubsystem restored_tmem{
        "ldst_tst_checkpoint_restored.tmem", TmemSize, &restored_taddr,
        &restored_stats};
    RegGroupScoreboard restored_reg_group{
        "ldst_tst_checkpoint_restored.reggroup", &restored_stats};
    SimpleVrfAccess restored_vrf{8};
    std::vector<CompletionUpdateReq> restored_updates;
    LdstEngine restored{
        "ldst_tst_checkpoint_restored.engine", restored_tmem,
        restored_reg_group,
        [&restored_updates](const CompletionUpdateReq &req) {
            restored_updates.push_back(req);
            CompletionUpdateResp resp;
            resp.status = LpuStatus::Accept;
            resp.header.status = LpuStatus::Accept;
            resp.debugId = req.header.debugId;
            return resp;
        },
        restored_vrf, &restored_stats};
    restored_tmem.setSharedStats(&restored_shared_stats);
    restored.setSharedStats(&restored_shared_stats);

    const auto restored_addr = allocLdstTaddr(
        restored_taddr, restored_reg_group, tok, 64);
    ASSERT_EQ(restored_addr.bits, addr.bits);
    auto restored_reservation = acquireLdstRegGroup(
        restored_taddr, restored_reg_group, tok, RegGroupTensorOp::Tst, 0, 1);
    markLdstSourceCaptured(
        restored_taddr, restored_reg_group, tok, restored_reservation);
    restored_vrf.setRegBytes(
        0, {0xee, 0xee, 0xee, 0xee, 0xee, 0xee, 0xee, 0xee});

    {
        CheckpointIn cp(getDirName());
        Serializable::ScopedCheckpointSection scs(cp, "LdstEngine");
        restored.unserialize(cp);
    }

    ASSERT_TRUE(restored.busy());
    ASSERT_TRUE(restored.activeVisibility().sourceCaptured);
    ASSERT_EQ(restored.drain(), DrainState::Drained);

    restored.evaluate();
    ASSERT_EQ(restored.drain(), DrainState::Draining);
    restored_tmem.commitTick();
    restored.evaluate();
    restored.commitTick();
    commitControlModules(restored_taddr, restored_reg_group);

    EXPECT_FALSE(restored.busy());
    EXPECT_FALSE(restored.hasSerializableLiveState());
    EXPECT_EQ(restored.drain(), DrainState::Drained);
    EXPECT_EQ(readTmemBytes(restored_tmem, tok, restored_addr, 8), pattern);
    ASSERT_EQ(restored_updates.size(), 2);
    EXPECT_EQ(restored_updates[0].kind, CompletionUpdateKind::ExecDone);
    EXPECT_EQ(restored_updates[1].kind, CompletionUpdateKind::VisDoneOk);
}

} // namespace gem5::lpu
