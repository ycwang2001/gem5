#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>

#include "base/gtest/serialization_fixture.hh"
#include "base/statistics.hh"
#include "lpu/state/range_scoreboard.hh"
#include "sim/root.hh"

namespace gem5
{

Root *Root::_root = nullptr;

} // namespace gem5

namespace gem5::lpu
{

class RangeScoreboardSerializationTest : public SerializationFixture
{
};

namespace
{

Token
token(CompletionEngine engine, uint16_t slot)
{
    return Token{encodeToken(TokenBits{engine, slot, 1, 0, 0})};
}

TensorRange
smem(uint64_t base, uint64_t size)
{
    TensorRange range;
    range.space = TensorRangeSpace::Smem;
    range.base = base;
    range.sizeBytes = size;
    return range;
}

TensorRange
tmem(uint64_t base, uint64_t size)
{
    TensorRange range;
    range.space = TensorRangeSpace::Tmem;
    range.base = base;
    range.sizeBytes = size;
    range.taddr.bits = 0x11001;
    range.taddrSlot = 1;
    range.taddrEpoch = 1;
    return range;
}

TensorRange
vrf(uint8_t first, uint8_t count)
{
    TensorRange range;
    range.space = TensorRangeSpace::Vrf;
    range.vrfFirstReg = first;
    range.vrfRegCount = count;
    range.sizeBytes = count * 256;
    return range;
}

RangeAcquireReq
acquireReq(
    Token tok, std::vector<TensorRange> sources,
    std::vector<TensorRange> dests, bool accumulate = false)
{
    RangeAcquireReq req;
    req.header.sourceModule = "RangeScoreboardTest";
    req.header.destModule = "RangeScoreboard";
    req.header.ownership = PayloadOwnership::CopiedBytes;
    req.header.seqNum = decodeToken(tok).slot;
    req.acceptId = decodeToken(tok).slot;
    req.provisionalToken = tok;
    req.sources = std::move(sources);
    req.destinations = std::move(dests);
    req.accumulateDest = accumulate;
    return req;
}

RangeCommitAcceptReq
commitReq(const RangeAcquireResp &resp)
{
    RangeCommitAcceptReq req;
    req.header.sourceModule = "RangeScoreboardTest";
    req.header.destModule = "RangeScoreboard";
    req.acceptId = resp.reservation.acceptId;
    req.provisionalToken = resp.reservation.provisionalToken;
    req.reservation = resp.reservation;
    return req;
}

void
commitAcquire(RangeScoreboard &scoreboard, const RangeAcquireResp &resp)
{
    ASSERT_EQ(resp.status, LpuStatus::Accept);
    auto committed = scoreboard.commitAccept(commitReq(resp));
    ASSERT_EQ(committed.status, LpuStatus::Accept);
    scoreboard.commitTick();
}

} // namespace

TEST(RangeScoreboardTest, RawWarWawMatrix)
{
    {
        statistics::Group statsRoot{nullptr};
        RangeScoreboard scoreboard{"raw", &statsRoot};
        commitAcquire(scoreboard,
                      scoreboard.tryAcquire(
                          acquireReq(token(CompletionEngine::Dma, 1), {},
                                     {smem(0x1000, 256)})));
        auto blocked = scoreboard.tryAcquire(
            acquireReq(token(CompletionEngine::Tcp, 2),
                       {smem(0x1080, 64)}, {}));
        EXPECT_EQ(blocked.status, LpuStatus::Stall);
        ASSERT_EQ(blocked.conflicts.size(), 1);
        EXPECT_EQ(blocked.conflicts[0].hazard, RangeHazardKind::RAW);
    }

    {
        statistics::Group statsRoot{nullptr};
        RangeScoreboard scoreboard{"war", &statsRoot};
        commitAcquire(scoreboard,
                      scoreboard.tryAcquire(
                          acquireReq(token(CompletionEngine::Tcp, 3),
                                     {tmem(0x2000, 128)}, {})));
        auto blocked = scoreboard.tryAcquire(
            acquireReq(token(CompletionEngine::Dma, 4), {},
                       {tmem(0x2040, 64)}));
        EXPECT_EQ(blocked.status, LpuStatus::Stall);
        ASSERT_EQ(blocked.conflicts.size(), 1);
        EXPECT_EQ(blocked.conflicts[0].hazard, RangeHazardKind::WAR);
    }

    {
        statistics::Group statsRoot{nullptr};
        RangeScoreboard scoreboard{"waw", &statsRoot};
        commitAcquire(scoreboard,
                      scoreboard.tryAcquire(
                          acquireReq(token(CompletionEngine::Ldst, 5), {},
                                     {vrf(4, 4)})));
        auto blocked = scoreboard.tryAcquire(
            acquireReq(token(CompletionEngine::Mma, 6), {}, {vrf(6, 2)}));
        EXPECT_EQ(blocked.status, LpuStatus::Stall);
        ASSERT_EQ(blocked.conflicts.size(), 1);
        EXPECT_EQ(blocked.conflicts[0].hazard, RangeHazardKind::WAW);
    }
}

TEST(RangeScoreboardTest, IndependentMmaOverlapsNoConflict)
{
    statistics::Group statsRoot{nullptr};
    RangeScoreboard scoreboard{"independent", &statsRoot};

    commitAcquire(scoreboard,
                  scoreboard.tryAcquire(
                      acquireReq(token(CompletionEngine::Mma, 1),
                                 {smem(0x1000, 128)}, {tmem(0x4000, 128)})));
    auto overlap_read = scoreboard.tryAcquire(
        acquireReq(token(CompletionEngine::Mma, 2),
                   {smem(0x1040, 64)}, {}));
    EXPECT_EQ(overlap_read.status, LpuStatus::Accept);

    auto non_overlap_write = scoreboard.tryAcquire(
        acquireReq(token(CompletionEngine::Mma, 3),
                   {}, {tmem(0x5000, 128)}));
    EXPECT_EQ(non_overlap_write.status, LpuStatus::Accept);
}

TEST(RangeScoreboardTest, ReleaseRequiresVisDone)
{
    statistics::Group statsRoot{nullptr};
    RangeScoreboard scoreboard{"release", &statsRoot};
    const auto tok = token(CompletionEngine::Dma, 7);
    commitAcquire(scoreboard,
                  scoreboard.tryAcquire(
                      acquireReq(tok, {}, {smem(0x3000, 256)})));

    RangeReleaseReq exec_done;
    exec_done.header.sourceModule = "RangeScoreboardTest";
    exec_done.token = tok;
    exec_done.tokenVisDone = false;
    auto stalled = scoreboard.releaseOnVisDone(exec_done);
    EXPECT_EQ(stalled.status, LpuStatus::Stall);
    EXPECT_EQ(scoreboard.peekLocks(TensorRangeSpace::Smem).size(), 1);

    exec_done.tokenVisDone = true;
    auto released = scoreboard.releaseOnVisDone(exec_done);
    EXPECT_EQ(released.status, LpuStatus::Accept);
    EXPECT_EQ(released.releasedLocks, 1);
    scoreboard.commitTick();
    EXPECT_TRUE(scoreboard.peekLocks(TensorRangeSpace::Smem).empty());
}

TEST(RangeScoreboardTest, AbortPreservesAtomicAcquire)
{
    statistics::Group statsRoot{nullptr};
    RangeScoreboard scoreboard{"abort", &statsRoot};

    auto accepted = scoreboard.tryAcquire(
        acquireReq(token(CompletionEngine::Tcp, 8), {}, {smem(0x8000, 128)}));
    ASSERT_EQ(accepted.status, LpuStatus::Accept);
    RangeAbortAcceptReq abort;
    abort.header.sourceModule = "RangeScoreboardTest";
    abort.acceptId = accepted.reservation.acceptId;
    abort.provisionalToken = accepted.reservation.provisionalToken;
    abort.reservation = accepted.reservation;
    abort.reason = TfeReservationAbortReason::Reject;
    EXPECT_EQ(scoreboard.abortAccept(abort).status, LpuStatus::Accept);
    scoreboard.commitTick();
    EXPECT_TRUE(scoreboard.peekLocks(TensorRangeSpace::Smem).empty());

    auto writer = scoreboard.tryAcquire(
        acquireReq(token(CompletionEngine::Tcp, 9), {}, {smem(0x8040, 64)}));
    EXPECT_EQ(writer.status, LpuStatus::Accept);
}

TEST(RangeScoreboardTest, AccumulateWaitsForVisibleOrBypass)
{
    statistics::Group statsRoot{nullptr};
    RangeScoreboard scoreboard{"accumulate", &statsRoot};
    const auto first = token(CompletionEngine::Mma, 10);
    const auto range = tmem(0x9000, 256);
    commitAcquire(scoreboard,
                  scoreboard.tryAcquire(
                      acquireReq(first, {}, {range}, true)));

    auto blocked = scoreboard.tryAcquire(
        acquireReq(token(CompletionEngine::Mma, 11), {}, {range}, true));
    EXPECT_EQ(blocked.status, LpuStatus::Stall);
    ASSERT_EQ(blocked.conflicts.size(), 1);
    EXPECT_EQ(blocked.conflicts[0].hazard,
              RangeHazardKind::SameOutputAccumulate);

    RangeBypassReq bypass;
    bypass.header.sourceModule = "RangeScoreboardTest";
    bypass.producerToken = first;
    bypass.range = range;
    bypass.kind = RangeBypassKind::StableDAccumulator;
    bypass.consumerClass = "MMA";
    bypass.stableUntilVisDone = true;
    EXPECT_EQ(scoreboard.markBypassVisible(bypass).status, LpuStatus::Accept);
    scoreboard.commitTick();

    auto successor = scoreboard.tryAcquire(
        acquireReq(token(CompletionEngine::Mma, 12), {}, {range}, true));
    EXPECT_EQ(successor.status, LpuStatus::Accept);
}

TEST(RangeScoreboardTest, MalformedOverflowReject)
{
    statistics::Group statsRoot{nullptr};
    RangeScoreboard scoreboard{"malformed", &statsRoot};

    auto zero = scoreboard.tryAcquire(
        acquireReq(token(CompletionEngine::Dma, 13), {},
                   {smem(0x1000, 0)}));
    EXPECT_EQ(zero.status, LpuStatus::Reject);
    EXPECT_EQ(zero.error, LpuErrorCode::InvalidDescriptor);

    auto overflow = scoreboard.tryAcquire(
        acquireReq(token(CompletionEngine::Dma, 14), {},
                   {smem(UINT64_MAX - 16, 64)}));
    EXPECT_EQ(overflow.status, LpuStatus::Reject);
    EXPECT_EQ(overflow.error, LpuErrorCode::InvalidDescriptor);
    EXPECT_TRUE(scoreboard.peekLocks(TensorRangeSpace::Smem).empty());
}

TEST_F(RangeScoreboardSerializationTest, CheckpointRestoresLiveHazardLock)
{
    statistics::Group source_stats{nullptr};
    RangeScoreboard scoreboard{"range_checkpoint_source", &source_stats};

    const auto producer = token(CompletionEngine::Dma, 15);
    commitAcquire(scoreboard,
                  scoreboard.tryAcquire(
                      acquireReq(producer, {}, {smem(0x2000, 256)})));

    auto locks = scoreboard.peekLocks(TensorRangeSpace::Smem);
    ASSERT_EQ(locks.size(), 1);
    EXPECT_EQ(locks[0].token.bits, producer.bits);
    EXPECT_EQ(locks[0].range.base, 0x2000);
    EXPECT_EQ(locks[0].range.sizeBytes, 256);
    EXPECT_EQ(locks[0].access, RangeAccess::Write);
    EXPECT_TRUE(scoreboard.hasSerializableLiveState());
    EXPECT_EQ(scoreboard.drain(), DrainState::Drained);

    {
        std::ofstream cp(getCptPath());
        Serializable::ScopedCheckpointSection scs(cp, "RangeScoreboard");
        scoreboard.serialize(cp);
    }

    statistics::Group restored_stats{nullptr};
    RangeScoreboard restored{
        "range_checkpoint_restored", &restored_stats};
    {
        CheckpointIn cp(getDirName());
        Serializable::ScopedCheckpointSection scs(cp, "RangeScoreboard");
        restored.unserialize(cp);
    }

    locks = restored.peekLocks(TensorRangeSpace::Smem);
    ASSERT_EQ(locks.size(), 1);
    EXPECT_EQ(locks[0].token.bits, producer.bits);
    EXPECT_EQ(locks[0].range.base, 0x2000);
    EXPECT_EQ(locks[0].range.sizeBytes, 256);
    EXPECT_EQ(locks[0].access, RangeAccess::Write);
    EXPECT_TRUE(restored.hasSerializableLiveState());
    EXPECT_EQ(restored.drain(), DrainState::Drained);

    auto blocked = restored.tryAcquire(
        acquireReq(token(CompletionEngine::Tcp, 16),
                   {smem(0x2080, 64)}, {}));
    EXPECT_EQ(blocked.status, LpuStatus::Stall);
    ASSERT_EQ(blocked.conflicts.size(), 1);
    EXPECT_EQ(blocked.conflicts[0].blockingToken.bits, producer.bits);
    EXPECT_EQ(blocked.conflicts[0].hazard, RangeHazardKind::RAW);

    RangeReleaseReq release;
    release.header.sourceModule = "RangeScoreboardTest";
    release.token = producer;
    release.tokenVisDone = true;
    auto released = restored.releaseOnVisDone(release);
    EXPECT_EQ(released.status, LpuStatus::Accept);
    EXPECT_EQ(released.releasedLocks, 1);
    restored.commitTick();
    EXPECT_TRUE(restored.peekLocks(TensorRangeSpace::Smem).empty());
    EXPECT_FALSE(restored.hasSerializableLiveState());

    auto allowed = restored.tryAcquire(
        acquireReq(token(CompletionEngine::Tcp, 17),
                   {smem(0x2080, 64)}, {}));
    EXPECT_EQ(allowed.status, LpuStatus::Accept);
}

} // namespace gem5::lpu
