#include <gtest/gtest.h>

#include "base/statistics.hh"
#include "lpu/common/lpu_stats.hh"
#include "lpu/common/lpu_trace.hh"
#include "sim/root.hh"

namespace gem5
{

Root *Root::_root = nullptr;

} // namespace gem5

namespace gem5::lpu
{

namespace
{

XtmO3Command
xtmCommand(XtmOpcode opcode)
{
    XtmO3Command cmd;
    cmd.opcode = opcode;
    cmd.tid = 0;
    cmd.seqNum = 42;
    return cmd;
}

LpuTraceRecord
traceRecord()
{
    LpuTraceRecord record;
    record.event.module = "LpuStatsTraceTest";
    record.event.event = "token_allocated";
    record.event.cycle = 10;
    record.event.debugId.tid = 0;
    record.event.debugId.seqNum = 42;
    record.event.status = LpuStatus::Accept;
    record.event.payloadBytes = 16;
    record.event.payloadDigest = 0x1234;
    record.payloadPreviewBytes = 4;
    record.payloadPreview[0] = 0xaa;
    return record;
}

} // namespace

TEST(LpuStatsRootTest, RequiredCountersCanBeRecorded)
{
    statistics::Group stats_parent{nullptr};
    LpuStatsRoot stats{&stats_parent};
    const auto cmd = xtmCommand(XtmOpcode::Tcp);

    stats.recordO3CommitAttempt(cmd);
    stats.recordRobHeadRetry(
        cmd, XtmCommitStallReason::CompletionSlotUnavailable);
    stats.recordRobHeadRetry(
        cmd, XtmCommitStallReason::TokenBusy);
    stats.recordO3Accept(cmd, Token{encodeToken(
        TokenBits{CompletionEngine::Tcp, 1, 1, 0, 0})});
    stats.recordSyncReject(cmd);
    stats.recordPreAcceptSquash();
    stats.recordTokenLifecycle(
        Token{1}, LpuTokenTransition::Allocated);
    stats.recordTokenLifecycle(
        Token{1}, LpuTokenTransition::ExecDone);
    stats.recordTokenLifecycle(
        Token{1}, LpuTokenTransition::VisDone, 7);
    stats.recordTokenLifecycle(
        Token{1}, LpuTokenTransition::DoneErr);
    stats.recordTokenLifecycle(
        Token{1}, LpuTokenTransition::Observed);
    stats.recordTokenLifecycle(
        Token{1}, LpuTokenTransition::Reusable);
    stats.recordSramAdmission(
        LpuSramSpace::Smem, 1, LpuStatus::Replay, 2, 32);
    stats.recordSramAdmission(
        LpuSramSpace::Tmem, 1, LpuStatus::Reject, 3, 64);
    stats.recordTmemGroupDirectionBytes(2, LpuEngineDirection::Dir1, 512);
    stats.recordRegGroupStall(4);
    stats.recordEngineBytes(
        LpuEngineKind::Dma, LpuEngineDirection::Dir0, 128);
    stats.recordEngineBytes(
        LpuEngineKind::Tcp, LpuEngineDirection::Dir1, 256);
    stats.recordGmemRetry();
    stats.recordMmaMicrotileIssue();
    stats.recordM64ActiveStart(100);
    stats.recordM64ActiveStart(164, LpuM64SlipReason::SchedulerFairness);
    stats.recordAsyncFault(LpuAsyncFaultModule::Tcp);

    EXPECT_EQ(stats.o3.xtmIssued.value(), 1);
    EXPECT_EQ(stats.o3.xtmRobHeadRetries.value(), 2);
    EXPECT_EQ(stats.o3.commitStallAccept.value(), 1);
    EXPECT_EQ(stats.o3.commitStallTwait.value(), 1);
    EXPECT_EQ(stats.o3.xtmAccepted.value(), 1);
    EXPECT_EQ(stats.o3.tokenAllocAtAccept.value(), 1);
    EXPECT_EQ(stats.o3.xtmSquashedBeforeAccept.value(), 1);
    EXPECT_EQ(stats.o3.squashedPreAcceptXtm.value(), 1);
    EXPECT_EQ(stats.token.allocated.value(), 1);
    EXPECT_EQ(stats.token.execDone.value(), 1);
    EXPECT_EQ(stats.token.visDone.value(), 1);
    EXPECT_EQ(stats.token.doneErr.value(), 1);
    EXPECT_EQ(stats.token.observed.value(), 1);
    EXPECT_EQ(stats.token.reusable.value(), 1);
    EXPECT_EQ(stats.smem.bytesByClient[1].value(), 32);
    EXPECT_EQ(stats.smem.replayByReason[2].value(), 1);
    EXPECT_EQ(stats.tmem.bytesByClient[1].value(), 64);
    EXPECT_EQ(stats.tmem.rejectByReason[3].value(), 1);
    EXPECT_EQ(stats.tmem.bytesByGroupDirection[5].value(), 512);
    EXPECT_EQ(stats.reggroup.stallByReason[4].value(), 1);
    EXPECT_EQ(stats.dma.bytesByDirection[0].value(), 128);
    EXPECT_EQ(stats.tcp.bytesByDirection[1].value(), 256);
    EXPECT_EQ(stats.dma.gmemRetries.value(), 1);
    EXPECT_EQ(stats.mma.microtilesIssued.value(), 1);
    EXPECT_EQ(stats.asyncFaultsByModule[
                  static_cast<unsigned>(LpuAsyncFaultModule::Tcp)].value(),
              1);
    EXPECT_EQ(stats.o3.asyncFaultsNoSquash.value(), 1);
}

TEST(LpuStatsRootTest, O3EventsEmitTrace)
{
    statistics::Group stats_parent{nullptr};
    LpuStatsRoot stats{&stats_parent};
    LpuTraceSink trace_sink{
        makeLpuTraceConfig(true, "jsonl", true, false, 8)};
    stats.setTraceSink(&trace_sink);

    const auto cmd = xtmCommand(XtmOpcode::Tcp);
    const Token token{encodeToken(
        TokenBits{CompletionEngine::Tcp, 2, 1, 0, 0})};

    stats.recordO3CommitAttempt(cmd);
    stats.recordRobHeadRetry(
        cmd, XtmCommitStallReason::CompletionSlotUnavailable);
    stats.recordO3Accept(cmd, token);
    stats.recordSyncReject(cmd);
    stats.recordPreAcceptSquash(cmd);

    EXPECT_EQ(stats.o3.xtmIssued.value(), 1);
    EXPECT_EQ(stats.o3.xtmRobHeadRetries.value(), 1);
    EXPECT_EQ(stats.o3.xtmAccepted.value(), 1);
    EXPECT_EQ(stats.o3.tokenAllocAtAccept.value(), 1);
    EXPECT_EQ(stats.o3.xtmSquashedBeforeAccept.value(), 1);
    EXPECT_EQ(stats.o3.squashedPreAcceptXtm.value(), 1);
    EXPECT_EQ(stats.o3.syncRejectByOpcode[
                  static_cast<unsigned>(XtmOpcode::Tcp)].value(),
              1);
    EXPECT_EQ(trace_sink.emitted(), 5);
    EXPECT_EQ(trace_sink.dropped(), 0);
    EXPECT_EQ(stats.trace.recordsEmitted.value(), 5);
    EXPECT_EQ(stats.trace.recordsDropped.value(), 0);
}

TEST(LpuStatsRootTest, TokenLifecycleEmitsTrace)
{
    statistics::Group stats_parent{nullptr};
    LpuStatsRoot stats{&stats_parent};
    LpuTraceSink trace_sink{
        makeLpuTraceConfig(true, "jsonl", true, false, 4)};
    stats.setTraceSink(&trace_sink);

    DebugId debug_id;
    debug_id.tid = 0;
    debug_id.seqNum = 7;
    const Token token{encodeToken(
        TokenBits{CompletionEngine::Tcp, 3, 1, 0, 0})};

    stats.recordTokenLifecycle(
        token, LpuTokenTransition::Allocated, 0, debug_id, 42);

    EXPECT_EQ(stats.token.allocated.value(), 1);
    EXPECT_EQ(trace_sink.emitted(), 1);
    EXPECT_EQ(trace_sink.dropped(), 0);
    EXPECT_EQ(stats.trace.recordsEmitted.value(), 1);
    EXPECT_EQ(stats.trace.recordsDropped.value(), 0);
}

TEST(LpuStatsRootTest, AsyncFaultEmitsTrace)
{
    statistics::Group stats_parent{nullptr};
    LpuStatsRoot stats{&stats_parent};
    LpuTraceSink trace_sink{
        makeLpuTraceConfig(true, "jsonl", true, false, 4)};
    stats.setTraceSink(&trace_sink);

    DebugId debug_id;
    debug_id.tid = 0;
    debug_id.seqNum = 8;
    const Token token{encodeToken(
        TokenBits{CompletionEngine::Dma, 4, 1, 0, 0})};

    stats.recordAsyncFault(
        LpuAsyncFaultModule::Dma, token, debug_id, 55,
        LpuErrorCode::AsyncRuntimeFault);

    EXPECT_EQ(stats.asyncFaultsByModule[
                  static_cast<unsigned>(LpuAsyncFaultModule::Dma)].value(),
              1);
    EXPECT_EQ(stats.o3.asyncFaultsNoSquash.value(), 1);
    EXPECT_EQ(trace_sink.emitted(), 1);
    EXPECT_EQ(trace_sink.dropped(), 0);
    EXPECT_EQ(stats.trace.recordsEmitted.value(), 1);
    EXPECT_EQ(stats.trace.recordsDropped.value(), 0);
}

TEST(LpuStatsRootTest, ModuleStatsEmitTrace)
{
    statistics::Group stats_parent{nullptr};
    LpuStatsRoot stats{&stats_parent};
    LpuTraceSink trace_sink{
        makeLpuTraceConfig(true, "jsonl", true, false, 16)};
    stats.setTraceSink(&trace_sink);

    const Token token{encodeToken(
        TokenBits{CompletionEngine::Mma, 5, 2, 0, 0})};
    DebugId debug_id;
    debug_id.tid = 0;
    debug_id.seqNum = 9;
    debug_id.tokenBits = token.bits;
    debug_id.descriptorId = 0xfeed;

    stats.recordSramAdmission(
        LpuSramSpace::Smem, 1, LpuStatus::Accept, 0, 32,
        debug_id, 10);
    stats.recordSramAdmission(
        LpuSramSpace::Tmem, 2, LpuStatus::Replay, 3, 64,
        debug_id, 11);
    stats.recordRegGroupStall(4, debug_id, true, 12);
    stats.recordEngineBytes(
        LpuEngineKind::Dma, LpuEngineDirection::Dir0, 128,
        debug_id, 13);
    stats.recordEngineBytes(
        LpuEngineKind::Tcp, LpuEngineDirection::Dir1, 256,
        debug_id, 14);
    stats.recordEngineBytes(
        LpuEngineKind::Ldst, LpuEngineDirection::Dir0, 512,
        debug_id, 15);
    stats.recordMmaMicrotileIssue(debug_id, 16, 2048);
    stats.recordM64ActiveStart(100, debug_id);
    stats.recordM64ActiveStart(
        164, debug_id, LpuM64SlipReason::SchedulerFairness);

    EXPECT_EQ(stats.smem.bytesByClient[1].value(), 32);
    EXPECT_EQ(stats.tmem.bytesByClient[2].value(), 64);
    EXPECT_EQ(stats.tmem.replayByReason[3].value(), 1);
    EXPECT_EQ(stats.reggroup.stallByReason[4].value(), 1);
    EXPECT_EQ(stats.dma.bytesByDirection[0].value(), 128);
    EXPECT_EQ(stats.tcp.bytesByDirection[1].value(), 256);
    EXPECT_EQ(stats.ldst.bytesByDirection[0].value(), 512);
    EXPECT_EQ(stats.mma.microtilesIssued.value(), 1);
    EXPECT_EQ(trace_sink.emitted(), 8);
    EXPECT_EQ(trace_sink.dropped(), 0);
    EXPECT_EQ(stats.trace.recordsEmitted.value(), 8);
    EXPECT_EQ(stats.trace.recordsDropped.value(), 0);
}

TEST(LpuTraceSinkTest, NonBlockingDropAndConfigScrub)
{
    auto config = makeLpuTraceConfig(true, "jsonl", false, false, 1);
    LpuTraceSink sink{config};

    auto first = sink.emitTrace(traceRecord());
    EXPECT_EQ(first.status, LpuStatus::DoneOk);
    EXPECT_EQ(first.acceptedRecords, 1);
    EXPECT_EQ(first.droppedRecords, 0);
    EXPECT_EQ(sink.emitted(), 1);
    EXPECT_EQ(sink.dropped(), 0);
    EXPECT_EQ(sink.nextSeq(), 1);
    EXPECT_EQ(sink.drain(), DrainState::Draining);

    auto second = sink.emitTrace(traceRecord());
    EXPECT_EQ(second.acceptedRecords, 0);
    EXPECT_EQ(second.droppedRecords, 1);
    EXPECT_EQ(sink.dropped(), 1);
    EXPECT_EQ(sink.nextSeq(), 2);

    EXPECT_TRUE(sink.flush());
    EXPECT_EQ(sink.drain(), DrainState::Drained);
}

TEST(LpuTraceSinkTest, RejectsMissingRequiredFields)
{
    auto config = makeLpuTraceConfig(true, "jsonl", true, false, 2);
    LpuTraceSink sink{config};

    auto missing_debug = traceRecord();
    missing_debug.event.debugId = {};
    auto resp = sink.emitTrace(missing_debug);

    EXPECT_EQ(resp.status, LpuStatus::Reject);
    EXPECT_EQ(resp.error, LpuErrorCode::InvalidDescriptor);
    EXPECT_EQ(resp.acceptedRecords, 0);
    EXPECT_EQ(resp.droppedRecords, 1);
    EXPECT_EQ(sink.emitted(), 0);
    EXPECT_EQ(sink.dropped(), 1);
    EXPECT_EQ(sink.nextSeq(), 1);
    EXPECT_EQ(sink.drain(), DrainState::Drained);
}

} // namespace gem5::lpu
