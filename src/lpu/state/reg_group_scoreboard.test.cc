#include <gtest/gtest.h>

#include <fstream>

#include "base/gtest/serialization_fixture.hh"
#include "base/statistics.hh"
#include "lpu/common/lpu_stats.hh"
#include "lpu/state/reg_group_scoreboard.hh"
#include "sim/root.hh"

namespace gem5
{

Root *Root::_root = nullptr;

} // namespace gem5

namespace gem5::lpu
{

class RegGroupScoreboardSerializationTest : public SerializationFixture
{
};

namespace
{

Token
token(CompletionEngine engine, uint16_t slot)
{
    return Token{encodeToken(TokenBits{engine, slot, 1, 0, 0})};
}

TensorLdstRegSpec
tensorSpec(uint8_t vbase, uint32_t elems, uint8_t elem_bytes = 4)
{
    TensorLdstRegSpec spec;
    spec.vbase = vbase;
    spec.elemCount = elems;
    spec.elemBytes = elem_bytes;
    spec.vlenBytes = 64;
    return spec;
}

RegGroupAcquireReq
acquireReq(Token tok, RegGroupTensorOp op, const TensorLdstRegSpec &spec)
{
    RegGroupAcquireReq req;
    req.header.sourceModule = "RegGroupScoreboardTest";
    req.header.destModule = "RegGroupScoreboard";
    req.header.seqNum = decodeToken(tok).slot;
    req.acceptId = decodeToken(tok).slot;
    req.provisionalToken = tok;
    req.op = op;
    req.regSpec = spec;
    return req;
}

RegGroupCommitAcceptReq
commitReq(const RegGroupAcquireResp &resp)
{
    RegGroupCommitAcceptReq req;
    req.header.sourceModule = "RegGroupScoreboardTest";
    req.acceptId = resp.reservation.acceptId;
    req.provisionalToken = resp.reservation.provisionalToken;
    req.reservation = resp.reservation;
    return req;
}

void
commitAcquire(RegGroupScoreboard &scoreboard, const RegGroupAcquireResp &resp)
{
    ASSERT_EQ(resp.status, LpuStatus::Accept);
    ASSERT_EQ(scoreboard.commitAccept(commitReq(resp)).status,
              LpuStatus::Accept);
    scoreboard.commitTick();
}

RvvIssueCheckReq
rvvReq(uint8_t reg, int8_t vlmul, bool vm = true)
{
    RvvIssueCheckReq req;
    req.header.sourceModule = "RegGroupScoreboardTest";
    req.rvvSeqNum = 99;
    req.regSpec.operands.push_back({reg, RvvAccessKind::ReadWrite, false});
    req.regSpec.vlmul = vlmul;
    req.regSpec.vm = vm;
    req.regSpec.vlenBytes = 64;
    return req;
}

} // namespace

TEST(RegGroupScoreboardTest, TensorCoverageVbaseAlignment)
{
    statistics::Group statsRoot{nullptr};
    RegGroupScoreboard scoreboard{"reggroup_coverage", &statsRoot};

    EXPECT_EQ(scoreboard.computeTensorCoverage(tensorSpec(4, 16)).bits,
              0x10u);
    EXPECT_EQ(scoreboard.computeTensorCoverage(tensorSpec(4, 32)).bits,
              0x30u);
    EXPECT_EQ(scoreboard.computeTensorCoverage(tensorSpec(4, 33)).bits,
              0x70u);
    EXPECT_EQ(scoreboard.computeTensorCoverage(tensorSpec(31, 33)).bits,
              0u);
}

TEST(RegGroupScoreboardTest, TensorLdstIgnoresCurrentVtype)
{
    statistics::Group statsRoot{nullptr};
    RegGroupScoreboard scoreboard{"reggroup_vtype", &statsRoot};

    auto base = tensorSpec(8, 96, 4);
    auto first = scoreboard.computeTensorCoverage(base);
    base.laneOrder = 3;
    base.packOrUnpackExpandsCoverage = false;
    auto second = scoreboard.computeTensorCoverage(base);
    EXPECT_EQ(first.bits, second.bits);
}

TEST(RegGroupScoreboardTest, StateTransitions)
{
    statistics::Group statsRoot{nullptr};
    RegGroupScoreboard scoreboard{"reggroup_state", &statsRoot};
    const auto tld = token(CompletionEngine::Ldst, 1);

    commitAcquire(scoreboard, scoreboard.tryAcquireTensor(
        acquireReq(tld, RegGroupTensorOp::Tld, tensorSpec(4, 32))));
    ASSERT_EQ(scoreboard.activeLockSnapshot().size(), 1);
    EXPECT_EQ(scoreboard.activeLockSnapshot()[0].state,
              RegGroupState::PendingTensorDst);

    RegGroupReleaseReq write_visible;
    write_visible.header.sourceModule = "RegGroupScoreboardTest";
    write_visible.token = tld;
    write_visible.op = RegGroupTensorOp::Tld;
    write_visible.coverage.bits = 0x30;
    EXPECT_EQ(scoreboard.notifyVrfWriteVisible(write_visible).status,
              LpuStatus::Accept);
    scoreboard.commitTick();
    EXPECT_EQ(scoreboard.activeLockSnapshot().size(), 1);

    EXPECT_EQ(scoreboard.releaseOnLdstVisDone(write_visible).status,
              LpuStatus::Accept);
    scoreboard.commitTick();
    EXPECT_TRUE(scoreboard.activeLockSnapshot().empty());

    const auto tst = token(CompletionEngine::Ldst, 2);
    commitAcquire(scoreboard, scoreboard.tryAcquireTensor(
        acquireReq(tst, RegGroupTensorOp::Tst, tensorSpec(8, 16))));
    RegGroupReleaseReq capture;
    capture.header.sourceModule = "RegGroupScoreboardTest";
    capture.token = tst;
    capture.op = RegGroupTensorOp::Tst;
    capture.coverage.bits = 0x100;
    EXPECT_EQ(scoreboard.notifySourceCaptured(capture).status,
              LpuStatus::Accept);
    scoreboard.commitTick();
    ASSERT_EQ(scoreboard.activeLockSnapshot().size(), 1);
    EXPECT_EQ(scoreboard.activeLockSnapshot()[0].state,
              RegGroupState::TensorSrcCaptured);
    EXPECT_EQ(scoreboard.releaseOnLdstVisDone(capture).status,
              LpuStatus::Accept);
    scoreboard.commitTick();
    EXPECT_TRUE(scoreboard.activeLockSnapshot().empty());
}

TEST(RegGroupScoreboardTest, AcquireReturnsCommitReservation)
{
    statistics::Group statsRoot{nullptr};
    RegGroupScoreboard scoreboard{"reggroup_reservation", &statsRoot};
    auto resp = scoreboard.tryAcquireTensor(
        acquireReq(token(CompletionEngine::Ldst, 3),
                   RegGroupTensorOp::Tld, tensorSpec(12, 16)));
    ASSERT_EQ(resp.status, LpuStatus::Accept);
    EXPECT_EQ(resp.reservation.acceptId, 3);
    EXPECT_EQ(resp.reservation.coverage.bits, resp.coverage.bits);
    EXPECT_EQ(scoreboard.commitAccept(commitReq(resp)).status,
              LpuStatus::Accept);
}

TEST(RegGroupScoreboardTest, SameTickTensorAcquireConflict)
{
    statistics::Group statsRoot{nullptr};
    LpuStatsRoot sharedStats{&statsRoot};
    RegGroupScoreboard scoreboard{"reggroup_same_tick", &statsRoot};
    scoreboard.setSharedStats(&sharedStats);

    auto first = scoreboard.tryAcquireTensor(
        acquireReq(token(CompletionEngine::Ldst, 4),
                   RegGroupTensorOp::Tld, tensorSpec(12, 16)));
    ASSERT_EQ(first.status, LpuStatus::Accept);

    auto overlap = scoreboard.tryAcquireTensor(
        acquireReq(token(CompletionEngine::Ldst, 5),
                   RegGroupTensorOp::Tst, tensorSpec(12, 16)));
    EXPECT_EQ(overlap.status, LpuStatus::Stall);
    ASSERT_EQ(overlap.conflicts.size(), 1);
    EXPECT_EQ(overlap.conflicts[0].blockingState,
              RegGroupState::PendingTensorDst);
    EXPECT_EQ(sharedStats.reggroup.stallByReason[
                  static_cast<unsigned>(
                      LpuRegGroupStallReason::PendingTensorDst)].value(),
              1);
    EXPECT_EQ(sharedStats.o3.regGroupScoreboardStalls.value(), 1);

    auto retry = scoreboard.tryAcquireTensor(
        acquireReq(token(CompletionEngine::Ldst, 4),
                   RegGroupTensorOp::Tld, tensorSpec(12, 16)));
    EXPECT_EQ(retry.status, LpuStatus::Accept);
    EXPECT_EQ(retry.reservation.coverage.bits, first.reservation.coverage.bits);
}

TEST(RegGroupScoreboardTest, LmulAndMaskConflicts)
{
    statistics::Group statsRoot{nullptr};
    LpuStatsRoot sharedStats{&statsRoot};
    RegGroupScoreboard scoreboard{"reggroup_lmul", &statsRoot};
    scoreboard.setSharedStats(&sharedStats);
    commitAcquire(scoreboard, scoreboard.tryAcquireTensor(
        acquireReq(token(CompletionEngine::Ldst, 4),
                   RegGroupTensorOp::Tld, tensorSpec(10, 16))));

    auto lmul = scoreboard.checkRvvIssue(rvvReq(8, 2));
    EXPECT_EQ(lmul.status, LpuStatus::Stall);
    ASSERT_EQ(lmul.conflicts.size(), 1);
    EXPECT_EQ(lmul.conflicts[0].overlap.bits, 1u << 10);
    EXPECT_EQ(sharedStats.reggroup.stallByReason[
                  static_cast<unsigned>(
                      LpuRegGroupStallReason::PendingTensorDst)].value(),
              1);
    EXPECT_EQ(sharedStats.reggroup.stallByReason[
                  static_cast<unsigned>(
                      LpuRegGroupStallReason::LmulOverlap)].value(),
              1);

    commitAcquire(scoreboard, scoreboard.tryAcquireTensor(
        acquireReq(token(CompletionEngine::Ldst, 5),
                   RegGroupTensorOp::Tst, tensorSpec(0, 16))));
    auto masked = scoreboard.checkRvvIssue(rvvReq(16, 0, false));
    EXPECT_EQ(masked.status, LpuStatus::Stall);
    EXPECT_NE(masked.coverage.bits & 0x1, 0u);
    EXPECT_EQ(sharedStats.reggroup.stallByReason[
                  static_cast<unsigned>(
                      LpuRegGroupStallReason::PendingTensorSrc)].value(),
              1);
    EXPECT_EQ(sharedStats.reggroup.stallByReason[
                  static_cast<unsigned>(
                      LpuRegGroupStallReason::MaskOverlap)].value(),
              1);
    EXPECT_EQ(sharedStats.o3.regGroupScoreboardStalls.value(), 2);
}

TEST(RegGroupScoreboardTest, TldRvvReadAndWriteStall)
{
    statistics::Group statsRoot{nullptr};
    RegGroupScoreboard scoreboard{"reggroup_tld_stall", &statsRoot};
    commitAcquire(scoreboard, scoreboard.tryAcquireTensor(
        acquireReq(token(CompletionEngine::Ldst, 6),
                   RegGroupTensorOp::Tld, tensorSpec(6, 16))));

    auto read = scoreboard.checkRvvIssue(rvvReq(6, 0));
    EXPECT_EQ(read.status, LpuStatus::Stall);
    EXPECT_EQ(read.conflicts[0].blockingState,
              RegGroupState::PendingTensorDst);

    RvvIssueCheckReq write = rvvReq(6, 0);
    write.regSpec.operands[0].access = RvvAccessKind::Write;
    auto write_resp = scoreboard.checkRvvIssue(write);
    EXPECT_EQ(write_resp.status, LpuStatus::Stall);
}

TEST(RegGroupScoreboardTest, TstSourceStallsUntilVisDone)
{
    statistics::Group statsRoot{nullptr};
    RegGroupScoreboard scoreboard{"reggroup_tst_stall", &statsRoot};
    const auto tok = token(CompletionEngine::Ldst, 7);
    commitAcquire(scoreboard, scoreboard.tryAcquireTensor(
        acquireReq(tok, RegGroupTensorOp::Tst, tensorSpec(14, 16))));

    RegGroupReleaseReq capture;
    capture.header.sourceModule = "RegGroupScoreboardTest";
    capture.token = tok;
    capture.op = RegGroupTensorOp::Tst;
    capture.coverage.bits = 1u << 14;
    EXPECT_EQ(scoreboard.notifySourceCaptured(capture).status,
              LpuStatus::Accept);
    scoreboard.commitTick();

    auto blocked = scoreboard.checkRvvIssue(rvvReq(14, 0));
    EXPECT_EQ(blocked.status, LpuStatus::Stall);
    EXPECT_EQ(blocked.conflicts[0].blockingState,
              RegGroupState::TensorSrcCaptured);

    EXPECT_EQ(scoreboard.releaseOnLdstVisDone(capture).status,
              LpuStatus::Accept);
    scoreboard.commitTick();
    EXPECT_EQ(scoreboard.checkRvvIssue(rvvReq(14, 0)).status,
              LpuStatus::Accept);
}

TEST(RegGroupScoreboardTest, TstNoImplicitV0Mask)
{
    statistics::Group statsRoot{nullptr};
    RegGroupScoreboard scoreboard{"reggroup_no_v0", &statsRoot};
    commitAcquire(scoreboard, scoreboard.tryAcquireTensor(
        acquireReq(token(CompletionEngine::Ldst, 8),
                   RegGroupTensorOp::Tst, tensorSpec(4, 16))));

    auto masked = scoreboard.checkRvvIssue(rvvReq(16, 0, false));
    EXPECT_EQ(masked.status, LpuStatus::Accept);
}

TEST_F(RegGroupScoreboardSerializationTest, CheckpointRestoresCapturedSourceLock)
{
    statistics::Group source_stats{nullptr};
    RegGroupScoreboard scoreboard{
        "reggroup_checkpoint_source", &source_stats};

    const auto tok = token(CompletionEngine::Ldst, 9);
    commitAcquire(scoreboard, scoreboard.tryAcquireTensor(
        acquireReq(tok, RegGroupTensorOp::Tst, tensorSpec(14, 16))));

    RegGroupReleaseReq capture;
    capture.header.sourceModule = "RegGroupScoreboardTest";
    capture.token = tok;
    capture.op = RegGroupTensorOp::Tst;
    capture.coverage.bits = 1u << 14;
    EXPECT_EQ(scoreboard.notifySourceCaptured(capture).status,
              LpuStatus::Accept);
    scoreboard.commitTick();

    auto locks = scoreboard.activeLockSnapshot();
    ASSERT_EQ(locks.size(), 1);
    EXPECT_EQ(locks[0].token.bits, tok.bits);
    EXPECT_EQ(locks[0].state, RegGroupState::TensorSrcCaptured);
    EXPECT_TRUE(locks[0].sourceCaptured);
    EXPECT_TRUE(scoreboard.hasSerializableLiveState());
    EXPECT_EQ(scoreboard.drain(), DrainState::Drained);

    {
        std::ofstream cp(getCptPath());
        Serializable::ScopedCheckpointSection scs(cp, "RegGroupScoreboard");
        scoreboard.serialize(cp);
    }

    statistics::Group restored_stats{nullptr};
    RegGroupScoreboard restored{
        "reggroup_checkpoint_restored", &restored_stats};
    {
        CheckpointIn cp(getDirName());
        Serializable::ScopedCheckpointSection scs(cp, "RegGroupScoreboard");
        restored.unserialize(cp);
    }

    locks = restored.activeLockSnapshot();
    ASSERT_EQ(locks.size(), 1);
    EXPECT_EQ(locks[0].token.bits, tok.bits);
    EXPECT_EQ(locks[0].coverage.bits, 1u << 14);
    EXPECT_EQ(locks[0].state, RegGroupState::TensorSrcCaptured);
    EXPECT_TRUE(locks[0].sourceCaptured);
    EXPECT_TRUE(restored.hasSerializableLiveState());
    EXPECT_EQ(restored.drain(), DrainState::Drained);

    auto blocked = restored.checkRvvIssue(rvvReq(14, 0));
    EXPECT_EQ(blocked.status, LpuStatus::Stall);
    ASSERT_EQ(blocked.conflicts.size(), 1);
    EXPECT_EQ(blocked.conflicts[0].blockingToken.bits, tok.bits);
    EXPECT_EQ(blocked.conflicts[0].blockingState,
              RegGroupState::TensorSrcCaptured);

    auto released = restored.releaseOnLdstVisDone(capture);
    EXPECT_EQ(released.status, LpuStatus::Accept);
    EXPECT_EQ(released.released.bits, 1u << 14);
    restored.commitTick();
    EXPECT_TRUE(restored.activeLockSnapshot().empty());
    EXPECT_FALSE(restored.hasSerializableLiveState());

    EXPECT_EQ(restored.checkRvvIssue(rvvReq(14, 0)).status,
              LpuStatus::Accept);
}

} // namespace gem5::lpu
