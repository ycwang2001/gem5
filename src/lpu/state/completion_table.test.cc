#include <gtest/gtest.h>

#include "base/gtest/cur_tick_fake.hh"
#include "base/statistics.hh"
#include "lpu/common/lpu_stats.hh"
#include "lpu/common/lpu_trace.hh"
#include "lpu/state/completion_table.hh"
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

LpuReqHeader
header(InstSeqNum seq)
{
    LpuReqHeader hdr;
    hdr.sourceModule = "CompletionTableTest";
    hdr.destModule = "CompletionTable";
    hdr.contextId = 1;
    hdr.tid = 0;
    hdr.seqNum = seq;
    hdr.debugId.tid = 0;
    hdr.debugId.seqNum = seq;
    return hdr;
}

void
commitCycle(CompletionTable &table)
{
    table.evaluate();
    table.commitTick();
}

CompletionReserveResp
reserve(
    CompletionTable &table, TfeAcceptId accept_id, InstSeqNum seq,
    CompletionEngine engine)
{
    CompletionReserveReq req;
    req.header = header(seq);
    req.acceptId = accept_id;
    req.robKey = RobKey{0, seq};
    req.engine = engine;
    return table.reserveAccept(req);
}

CompletionCommitAcceptResp
commitAccept(
    CompletionTable &table, const CompletionReservation &reservation,
    InstSeqNum seq)
{
    CompletionCommitAcceptReq req;
    req.header = header(seq);
    req.acceptId = reservation.acceptId;
    req.robKey = RobKey{0, seq};
    req.provisionalToken = reservation.provisionalToken;
    req.reservation = reservation;
    req.downstreamReservationsCommitted = true;
    req.debugId = reservation.debugId;
    return table.commitAccept(req);
}

CompletionUpdateResp
update(
    CompletionTable &table, Token token, CompletionUpdateKind kind,
    InstSeqNum seq, LpuErrorCode errcode = LpuErrorCode::None)
{
    CompletionUpdateReq req;
    req.header = header(seq);
    req.token = token;
    req.kind = kind;
    req.errcode = errcode;
    return table.tryUpdate(req);
}

CompletionQueryResp
query(CompletionTable &table, Token token, InstSeqNum seq)
{
    CompletionQueryReq req;
    req.header = header(seq);
    req.token = token;
    req.observeTerminal = true;
    return table.query(req);
}

} // namespace

TEST(CompletionTableStatsTest, SharedStatsRecordsLifecycleOnce)
{
    statistics::Group stats_parent{nullptr};
    LpuStatsRoot shared_stats{&stats_parent};
    LpuTraceSink trace_sink{
        makeLpuTraceConfig(true, "jsonl", true, false, 16)};
    shared_stats.setTraceSink(&trace_sink);
    CompletionTable table{"completion_stats", 8, &stats_parent};
    table.setSharedStats(&shared_stats);

    tickHandler.setCurTick(1);
    auto first_reserve = reserve(table, 1, 10, CompletionEngine::Tcp);
    ASSERT_EQ(first_reserve.status, LpuStatus::Accept);
    auto second_reserve = reserve(table, 2, 11, CompletionEngine::Dma);
    ASSERT_EQ(second_reserve.status, LpuStatus::Accept);

    auto first_commit =
        commitAccept(table, first_reserve.reservation, 10);
    ASSERT_EQ(first_commit.status, LpuStatus::Accept);
    auto second_commit =
        commitAccept(table, second_reserve.reservation, 11);
    ASSERT_EQ(second_commit.status, LpuStatus::Accept);
    commitCycle(table);

    EXPECT_EQ(shared_stats.token.allocated.value(), 2);

    auto busy = query(table, first_commit.publishedToken, 10);
    ASSERT_EQ(busy.status, LpuStatus::Accept);
    EXPECT_FALSE(busy.terminalVisible);
    commitCycle(table);
    EXPECT_EQ(shared_stats.o3.tqueryBusy.value(), 1);

    tickHandler.setCurTick(10);
    auto first_exec = update(
        table, first_commit.publishedToken, CompletionUpdateKind::ExecDone,
        10);
    ASSERT_EQ(first_exec.status, LpuStatus::Accept);
    commitCycle(table);

    tickHandler.setCurTick(17);
    auto first_vis = update(
        table, first_commit.publishedToken, CompletionUpdateKind::VisDoneOk,
        10);
    ASSERT_EQ(first_vis.status, LpuStatus::Accept);
    commitCycle(table);

    auto done = query(table, first_commit.publishedToken, 10);
    ASSERT_EQ(done.status, LpuStatus::DoneOk);
    EXPECT_TRUE(done.observedThisCycle);
    commitCycle(table);

    EXPECT_EQ(shared_stats.token.execDone.value(), 1);
    EXPECT_EQ(shared_stats.token.visDone.value(), 1);
    EXPECT_EQ(shared_stats.token.observed.value(), 1);
    EXPECT_EQ(shared_stats.token.reusable.value(), 1);
    EXPECT_EQ(shared_stats.o3.tqueryTerminalObserve.value(), 1);

    tickHandler.setCurTick(20);
    auto second_exec = update(
        table, second_commit.publishedToken, CompletionUpdateKind::ExecDone,
        11);
    ASSERT_EQ(second_exec.status, LpuStatus::Accept);
    commitCycle(table);

    tickHandler.setCurTick(24);
    auto second_vis = update(
        table, second_commit.publishedToken, CompletionUpdateKind::VisDoneErr,
        11, LpuErrorCode::AsyncRuntimeFault);
    ASSERT_EQ(second_vis.status, LpuStatus::Accept);
    commitCycle(table);

    EXPECT_EQ(shared_stats.token.execDone.value(), 2);
    EXPECT_EQ(shared_stats.token.visDone.value(), 2);
    EXPECT_EQ(shared_stats.token.doneErr.value(), 1);
    EXPECT_EQ(shared_stats.asyncFaultsByModule[
                  static_cast<unsigned>(LpuAsyncFaultModule::Dma)].value(),
              1);
    EXPECT_EQ(shared_stats.o3.asyncFaultsNoSquash.value(), 1);
    EXPECT_GT(shared_stats.trace.recordsEmitted.value(), 0);
    EXPECT_EQ(shared_stats.trace.recordsDropped.value(), 0);
    EXPECT_EQ(trace_sink.dropped(), 0);
}

} // namespace gem5::lpu
