#include <gtest/gtest.h>

#include <fstream>

#include "base/gtest/serialization_fixture.hh"
#include "base/statistics.hh"
#include "lpu/sched/TensorScheduler.hh"
#include "sim/root.hh"

namespace gem5
{

Root *Root::_root = nullptr;

} // namespace gem5

namespace gem5::lpu
{

class TensorSchedulerSerializationTest : public SerializationFixture
{
};

namespace
{

Token
token(CompletionEngine engine, uint16_t slot)
{
    return Token{encodeToken(TokenBits{engine, slot, 1, 0, 0})};
}

NormalizedTensorUop
uop(Token tok, TensorUopClass queue_class, GrantClass grant_class)
{
    NormalizedTensorUop work;
    work.header.sourceModule = "TensorSchedulerTest";
    work.token = tok;
    work.uopClass = queue_class;
    work.preferredGrant = grant_class;
    work.debugId.tokenBits = tok.bits;
    work.debugId.descriptorId = decodeToken(tok).slot;
    work.payload = DmaQueueEntry{work.debugId.descriptorId};
    if (queue_class == TensorUopClass::Tcp) {
        work.payload = TcpQueueEntry{work.debugId.descriptorId};
    } else if (queue_class == TensorUopClass::Ldst) {
        LdstQueueEntry entry;
        entry.descriptorId = work.debugId.descriptorId;
        entry.token = tok;
        entry.header = work.header;
        work.payload = entry;
    } else if (queue_class == TensorUopClass::Mma) {
        work.payload = MmaQueueEntry{work.debugId.descriptorId};
    } else if (queue_class == TensorUopClass::DescriptorFetch) {
        work.payload = DescriptorFetchWork{0x1000, 64};
    }
    return work;
}

SchedulerQueueReserveResp
reserve(TensorScheduler &scheduler, const NormalizedTensorUop &work)
{
    SchedulerQueueReserveReq req;
    req.header.sourceModule = "TensorSchedulerTest";
    req.acceptId = decodeToken(work.token).slot;
    req.provisionalToken = work.token;
    req.queueClass = work.uopClass;
    req.debugId = work.debugId;
    return scheduler.reserveQueue(req);
}

void
commitAndPublish(TensorScheduler &scheduler, const NormalizedTensorUop &work)
{
    auto reserved = reserve(scheduler, work);
    ASSERT_EQ(reserved.status, LpuStatus::Accept);
    SchedulerCommitAcceptReq commit;
    commit.header.sourceModule = "TensorSchedulerTest";
    commit.reservation = reserved.reservation;
    commit.uop = work;
    commit.debugId = work.debugId;
    ASSERT_EQ(scheduler.commitAccept(commit).status, LpuStatus::Accept);
    SchedulerReleaseAfterPublishReq publish;
    publish.header.sourceModule = "TensorSchedulerTest";
    publish.reservation = reserved.reservation;
    publish.publishedToken = work.token;
    publish.debugId = work.debugId;
    EXPECT_EQ(scheduler.releaseAfterTokenPublish(publish).status,
              LpuStatus::Accept);
}

void
acceptGrant(TensorScheduler &scheduler, const SchedulerGrant &grant)
{
    ASSERT_TRUE(grant.valid);
    SchedulerGrantResult result;
    result.header.sourceModule = "TensorSchedulerTest";
    result.attemptId = grant.attemptId;
    result.token = grant.token;
    result.grantClass = grant.grantClass;
    result.status = LpuStatus::Accept;
    result.debugId = grant.debugId;
    scheduler.reportGrantResult(result);
    scheduler.commitTick();
}

} // namespace

TEST(TensorSchedulerTest, SchedulerPriorityOrder)
{
    statistics::Group statsRoot{nullptr};
    TensorScheduler scheduler{"sched_priority", 4, 4, 4, 4, &statsRoot};

    commitAndPublish(
        scheduler, uop(token(CompletionEngine::Dma, 1),
                       TensorUopClass::Dma, GrantClass::DmaIssue));
    commitAndPublish(
        scheduler, uop(token(CompletionEngine::Tcp, 2),
                       TensorUopClass::Tcp, GrantClass::TcpIssue));
    commitAndPublish(
        scheduler, uop(token(CompletionEngine::Ldst, 3),
                       TensorUopClass::Ldst, GrantClass::LdstIssue));
    commitAndPublish(
        scheduler, uop(token(CompletionEngine::Mma, 4),
                       TensorUopClass::Mma, GrantClass::MmaArray));
    commitAndPublish(
        scheduler, uop(token(CompletionEngine::Mma, 5),
                       TensorUopClass::Mma, GrantClass::ResultSubphase));
    commitAndPublish(
        scheduler, uop(token(CompletionEngine::Mma, 6),
                       TensorUopClass::Mma, GrantClass::OperandRefill));
    commitAndPublish(
        scheduler, uop(token(CompletionEngine::Other, 7),
                       TensorUopClass::DescriptorFetch,
                       GrantClass::DescriptorFetch));

    EngineDoneEvent done;
    done.header.sourceModule = "TensorSchedulerTest";
    done.token = token(CompletionEngine::Mma, 8);
    done.execDone = true;
    done.visDone = false;
    done.rangeDigest = 0x55;
    scheduler.reportEngineDone(done);
    scheduler.commitTick();

    const GrantClass expected[] = {
        GrantClass::VisibilityDrain,
        GrantClass::MmaArray,
        GrantClass::ResultSubphase,
        GrantClass::OperandRefill,
        GrantClass::DmaIssue,
        GrantClass::TcpIssue,
        GrantClass::LdstIssue,
        GrantClass::DescriptorFetch,
    };
    for (auto grant_class : expected) {
        auto grant = scheduler.grantsForThisCycle();
        ASSERT_TRUE(grant.valid);
        EXPECT_EQ(grant.grantClass, grant_class);
        acceptGrant(scheduler, grant);
    }
}

TEST(TensorSchedulerTest, SchedulerQueueReserveCommitAbort)
{
    statistics::Group statsRoot{nullptr};
    TensorScheduler scheduler{"sched_reserve", 1, 1, 1, 1, &statsRoot};
    auto first = uop(token(CompletionEngine::Dma, 1),
                     TensorUopClass::Dma, GrantClass::DmaIssue);
    auto second = uop(token(CompletionEngine::Dma, 2),
                      TensorUopClass::Dma, GrantClass::DmaIssue);

    auto reserved = reserve(scheduler, first);
    ASSERT_EQ(reserved.status, LpuStatus::Accept);
    EXPECT_EQ(reserve(scheduler, second).status, LpuStatus::Stall);

    SchedulerAbortAcceptReq abort;
    abort.header.sourceModule = "TensorSchedulerTest";
    abort.reservation = reserved.reservation;
    abort.reason = TfeReservationAbortReason::Reject;
    EXPECT_EQ(scheduler.abortAccept(abort).status, LpuStatus::Accept);
    EXPECT_EQ(reserve(scheduler, second).status, LpuStatus::Accept);
}

TEST(TensorSchedulerTest, SchedulerHoldVsReplayIdentity)
{
    statistics::Group statsRoot{nullptr};
    TensorScheduler scheduler{"sched_replay", 4, 4, 4, 4, &statsRoot};
    auto waiting = uop(token(CompletionEngine::Mma, 1),
                       TensorUopClass::Mma, GrantClass::MmaArray);
    waiting.ready = false;
    waiting.notReadyReason = SchedulerBlockReason::RangeHazard;
    commitAndPublish(scheduler, waiting);

    auto dma = uop(token(CompletionEngine::Dma, 2),
                   TensorUopClass::Dma, GrantClass::DmaIssue);
    commitAndPublish(scheduler, dma);

    auto grant = scheduler.grantsForThisCycle();
    ASSERT_TRUE(grant.valid);
    EXPECT_EQ(grant.grantClass, GrantClass::DmaIssue);
    EXPECT_EQ(scheduler.replayDepth(GrantClass::DmaIssue), 0);

    ReplayEvent replay;
    replay.header.sourceModule = "TensorSchedulerTest";
    replay.attemptId = grant.attemptId;
    replay.token = grant.token;
    replay.grantClass = grant.grantClass;
    replay.reason = SchedulerBlockReason::SmemBankCredit;
    replay.debugId = grant.debugId;
    scheduler.reportReplay(replay);
    scheduler.commitTick();
    ASSERT_EQ(scheduler.replayDepth(GrantClass::DmaIssue), 1);

    auto replayed = scheduler.grantsForThisCycle();
    ASSERT_TRUE(replayed.valid);
    EXPECT_EQ(replayed.attemptId, grant.attemptId);
    EXPECT_EQ(replayed.token.bits, grant.token.bits);
}

TEST(TensorSchedulerTest, SchedulerNoStateWriteInEvaluate)
{
    statistics::Group statsRoot{nullptr};
    TensorScheduler scheduler{"sched_digest", 4, 4, 4, 4, &statsRoot};
    commitAndPublish(
        scheduler, uop(token(CompletionEngine::Tcp, 3),
                       TensorUopClass::Tcp, GrantClass::TcpIssue));
    const auto before = scheduler.stateDigest();
    scheduler.evaluate();
    const auto after = scheduler.stateDigest();
    EXPECT_EQ(before, after);
}

TEST(TensorSchedulerTest, SchedulerResourceBundleAllOrNone)
{
    statistics::Group statsRoot{nullptr};
    TensorScheduler scheduler{"sched_credit", 0, 1, 1, 1, &statsRoot};
    auto dma = uop(token(CompletionEngine::Dma, 4),
                   TensorUopClass::Dma, GrantClass::DmaIssue);
    EXPECT_EQ(reserve(scheduler, dma).status, LpuStatus::Stall);
    EXPECT_EQ(scheduler.queueDepth(TensorUopClass::Dma), 0);
    EXPECT_FALSE(scheduler.grantsForThisCycle().valid);
}

TEST(TensorSchedulerTest, SchedulerReplayReasonPassthrough)
{
    statistics::Group statsRoot{nullptr};
    TensorScheduler scheduler{"sched_reason", 4, 4, 4, 4, &statsRoot};
    auto tcp = uop(token(CompletionEngine::Tcp, 5),
                   TensorUopClass::Tcp, GrantClass::TcpIssue);
    commitAndPublish(scheduler, tcp);
    auto grant = scheduler.grantsForThisCycle();
    ASSERT_TRUE(grant.valid);

    SchedulerGrantResult result;
    result.header.sourceModule = "TensorSchedulerTest";
    result.attemptId = grant.attemptId;
    result.token = grant.token;
    result.grantClass = grant.grantClass;
    result.status = LpuStatus::Replay;
    result.reason = SchedulerBlockReason::TmemDecodedGroupCredit;
    result.debugId = grant.debugId;
    scheduler.reportGrantResult(result);
    scheduler.commitTick();

    auto replayed = scheduler.grantsForThisCycle();
    ASSERT_TRUE(replayed.valid);
    EXPECT_EQ(replayed.grantClass, GrantClass::TcpIssue);
    EXPECT_EQ(replayed.attemptId, grant.attemptId);
}

TEST_F(TensorSchedulerSerializationTest, CheckpointRestoresQueueAndReplay)
{
    statistics::Group source_stats{nullptr};
    TensorScheduler scheduler{"sched_checkpoint_source", 4, 4, 4, 4,
                              &source_stats};
    auto dma = uop(token(CompletionEngine::Dma, 6),
                   TensorUopClass::Dma, GrantClass::DmaIssue);
    dma.sourceRanges = 0x1234;
    dma.destRanges = 0x5678;
    dma.regGroups = 0x9;
    commitAndPublish(scheduler, dma);

    auto grant = scheduler.grantsForThisCycle();
    ASSERT_TRUE(grant.valid);
    ASSERT_EQ(grant.grantClass, GrantClass::DmaIssue);

    ReplayEvent replay;
    replay.header.sourceModule = "TensorSchedulerTest";
    replay.attemptId = grant.attemptId;
    replay.token = grant.token;
    replay.grantClass = grant.grantClass;
    replay.reason = SchedulerBlockReason::SmemBankCredit;
    replay.debugId = grant.debugId;
    scheduler.reportReplay(replay);
    scheduler.commitTick();

    ASSERT_EQ(scheduler.queueDepth(TensorUopClass::Dma), 1);
    ASSERT_EQ(scheduler.replayDepth(GrantClass::DmaIssue), 1);
    ASSERT_TRUE(scheduler.hasSerializableLiveState());
    ASSERT_EQ(scheduler.drain(), DrainState::Drained);
    const auto digest_before = scheduler.stateDigest();

    {
        std::ofstream cp(getCptPath());
        Serializable::ScopedCheckpointSection scs(cp, "TensorScheduler");
        scheduler.serialize(cp);
    }

    statistics::Group restored_stats{nullptr};
    TensorScheduler restored{"sched_checkpoint_restored", 4, 4, 4, 4,
                             &restored_stats};
    {
        CheckpointIn cp(getDirName());
        Serializable::ScopedCheckpointSection scs(cp, "TensorScheduler");
        restored.unserialize(cp);
    }

    EXPECT_EQ(restored.stateDigest(), digest_before);
    EXPECT_EQ(restored.queueDepth(TensorUopClass::Dma), 1);
    EXPECT_EQ(restored.replayDepth(GrantClass::DmaIssue), 1);
    EXPECT_TRUE(restored.hasSerializableLiveState());
    EXPECT_EQ(restored.drain(), DrainState::Drained);

    auto replayed = restored.grantsForThisCycle();
    ASSERT_TRUE(replayed.valid);
    EXPECT_EQ(replayed.grantClass, GrantClass::DmaIssue);
    EXPECT_EQ(replayed.attemptId, grant.attemptId);
    EXPECT_EQ(replayed.token.bits, grant.token.bits);
    EXPECT_EQ(replayed.debugId.tokenBits, grant.token.bits);

    acceptGrant(restored, replayed);

    EXPECT_EQ(restored.queueDepth(TensorUopClass::Dma), 0);
    EXPECT_EQ(restored.replayDepth(GrantClass::DmaIssue), 0);
    EXPECT_FALSE(restored.hasSerializableLiveState());
}

} // namespace gem5::lpu
