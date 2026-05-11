#include <gtest/gtest.h>

#include <fstream>

#include "base/gtest/serialization_fixture.hh"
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

class LpuTraceSinkSerializationTest : public SerializationFixture
{
};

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
    record.event.tid = 0;
    record.event.seqNum = 42;
    record.event.debugId.tid = 0;
    record.event.debugId.seqNum = 42;
    record.event.header.sourceModule = "LpuStatsTraceTest";
    record.event.header.destModule = "LpuTraceSink";
    record.event.header.tid = record.event.debugId.tid;
    record.event.header.seqNum = record.event.debugId.seqNum;
    record.event.header.debugId = record.event.debugId;
    record.event.status = LpuStatus::Accept;
    record.event.payloadBytes = 16;
    record.event.payloadDigest = 0x1234;
    record.payloadPreviewBytes = 4;
    record.payloadPreview[0] = 0xaa;
    return record;
}

void
expectTraceEvent(const LpuTraceRecord &record, const char *event)
{
    ASSERT_NE(record.event.module, nullptr);
    ASSERT_NE(record.event.event, nullptr);
    EXPECT_STREQ(record.event.event, event);
    EXPECT_NE(record.event.debugId.tid, InvalidThreadID);
    EXPECT_EQ(record.event.tid, record.event.debugId.tid);
    EXPECT_EQ(record.event.seqNum, record.event.debugId.seqNum);
    EXPECT_NE(record.event.header.sourceModule, nullptr);
    EXPECT_NE(record.event.header.destModule, nullptr);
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

TEST(LpuStatsRootTest, ResetClearsCheckpointAndTraceCounters)
{
    statistics::Group stats_parent{nullptr};
    LpuStatsRoot stats{&stats_parent};

    LpuTraceSinkResp trace_resp;
    trace_resp.acceptedRecords = 3;
    trace_resp.droppedRecords = 2;

    stats.recordCheckpointSerialize();
    stats.recordCheckpointUnserialize();
    stats.recordCheckpointRestoreValidationFailure();
    stats.recordTraceResult(trace_resp);

    ASSERT_EQ(stats.checkpoint.serializeCount.value(), 1);
    ASSERT_EQ(stats.checkpoint.unserializeCount.value(), 1);
    ASSERT_EQ(stats.checkpoint.restoreValidationFailures.value(), 1);
    ASSERT_EQ(stats.trace.recordsEmitted.value(), 3);
    ASSERT_EQ(stats.trace.recordsDropped.value(), 2);

    stats_parent.resetStats();

    EXPECT_EQ(stats.checkpoint.serializeCount.value(), 0);
    EXPECT_EQ(stats.checkpoint.unserializeCount.value(), 0);
    EXPECT_EQ(stats.checkpoint.restoreValidationFailures.value(), 0);
    EXPECT_EQ(stats.trace.recordsEmitted.value(), 0);
    EXPECT_EQ(stats.trace.recordsDropped.value(), 0);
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
    ASSERT_EQ(trace_sink.queuedRecords(), 5);
    expectTraceEvent(trace_sink.queuedRecord(0), "o3_commit_attempt");
    expectTraceEvent(trace_sink.queuedRecord(1), "o3_retry");
    expectTraceEvent(trace_sink.queuedRecord(2), "o3_accept");
    expectTraceEvent(trace_sink.queuedRecord(3), "o3_sync_fault");
    expectTraceEvent(trace_sink.queuedRecord(4), "o3_pre_accept_squash");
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
    ASSERT_EQ(trace_sink.queuedRecords(), 1);
    expectTraceEvent(trace_sink.queuedRecord(0), "token_allocated");
    EXPECT_EQ(trace_sink.queuedRecord(0).event.token.bits, token.bits);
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
    ASSERT_EQ(trace_sink.queuedRecords(), 1);
    expectTraceEvent(trace_sink.queuedRecord(0), "async_fault");
    EXPECT_EQ(trace_sink.queuedRecord(0).event.token.bits, token.bits);
    EXPECT_EQ(trace_sink.queuedRecord(0).event.error,
              LpuErrorCode::AsyncRuntimeFault);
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
    ASSERT_EQ(trace_sink.queuedRecords(), 8);
    expectTraceEvent(trace_sink.queuedRecord(0), "sram_accept");
    expectTraceEvent(trace_sink.queuedRecord(1), "sram_replay");
    expectTraceEvent(trace_sink.queuedRecord(2), "reggroup_stall");
    expectTraceEvent(trace_sink.queuedRecord(3), "dma_beat");
    expectTraceEvent(trace_sink.queuedRecord(4), "tcp_beat");
    expectTraceEvent(trace_sink.queuedRecord(5), "ldst_vrf_beat");
    expectTraceEvent(trace_sink.queuedRecord(6), "mma_microtile_issue");
    expectTraceEvent(trace_sink.queuedRecord(7), "m64_active_start_interval");
    EXPECT_EQ(trace_sink.queuedRecord(0).event.payloadBytes, 32);
    EXPECT_EQ(trace_sink.queuedRecord(1).event.retryReason, 3);
    EXPECT_EQ(trace_sink.queuedRecord(2).event.stallReason, 4);
    EXPECT_EQ(trace_sink.queuedRecord(7).event.payloadBytes, 64);
    EXPECT_EQ(stats.trace.recordsEmitted.value(), 8);
    EXPECT_EQ(stats.trace.recordsDropped.value(), 0);
}

TEST(LpuTraceSinkTest, RequiredEventsHaveSchemaFields)
{
    auto config = makeLpuTraceConfig(true, "jsonl", true, false, 32);
    LpuTraceSink sink{config};

    const char *events[] = {
        "o3_commit_attempt",
        "o3_retry",
        "o3_accept",
        "o3_sync_fault",
        "o3_pre_accept_squash",
        "descriptor_snapshot",
        "uop_accept",
        "token_allocated",
        "token_exec_done",
        "token_vis_done",
        "token_done_err",
        "token_observed",
        "token_reusable",
        "sram_accept",
        "sram_replay",
        "sram_stall",
        "sram_reject",
        "dma_beat",
        "tcp_beat",
        "ldst_vrf_beat",
        "reggroup_stall",
        "mma_microtile_issue",
        "m64_active_start_interval",
        "async_fault",
    };

    for (const auto *event : events) {
        auto record = traceRecord();
        record.event.event = event;
        auto resp = sink.emitTrace(record);
        EXPECT_EQ(resp.status, LpuStatus::DoneOk);
        EXPECT_EQ(resp.acceptedRecords, 1);
    }

    ASSERT_EQ(sink.queuedRecords(), std::size(events));
    for (std::size_t i = 0; i < std::size(events); ++i) {
        expectTraceEvent(sink.queuedRecord(i), events[i]);
    }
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

TEST(LpuTraceSinkTest, CheckpointDrainFlushesNonSerializedRecords)
{
    auto config = makeLpuTraceConfig(true, "jsonl", true, false, 2);
    LpuTraceSink sink{config};

    auto resp = sink.emitTrace(traceRecord());
    ASSERT_EQ(resp.status, LpuStatus::DoneOk);
    ASSERT_EQ(sink.queuedRecords(), 1);
    ASSERT_EQ(sink.drain(), DrainState::Draining);

    EXPECT_TRUE(sink.flushForCheckpointDrain());

    EXPECT_EQ(sink.queuedRecords(), 0);
    EXPECT_EQ(sink.drain(), DrainState::Drained);
    EXPECT_EQ(sink.emitted(), 1);
    EXPECT_EQ(sink.nextSeq(), 1);
}

TEST(LpuTraceSinkTest, CheckpointDrainPreservesSerializedRecords)
{
    auto config = makeLpuTraceConfig(true, "jsonl", true, false, 2);
    config.serializeQueuedTraceRecords = true;
    LpuTraceSink sink{config};

    auto resp = sink.emitTrace(traceRecord());
    ASSERT_EQ(resp.status, LpuStatus::DoneOk);
    ASSERT_EQ(sink.queuedRecords(), 1);

    EXPECT_TRUE(sink.flushForCheckpointDrain());

    EXPECT_EQ(sink.queuedRecords(), 1);
    EXPECT_EQ(sink.drain(), DrainState::Drained);
    expectTraceEvent(sink.queuedRecord(0), "token_allocated");
}

TEST_F(LpuTraceSinkSerializationTest, CheckpointRestoresQueuedRecords)
{
    auto config = makeLpuTraceConfig(true, "jsonl", true, false, 4);
    config.serializeQueuedTraceRecords = true;
    LpuTraceSink sink{config};

    auto first = traceRecord();
    first.event.event = "token_allocated";
    first.event.token.bits = 0x123;
    first.event.epoch = 7;
    first.event.queueDepth = 2;
    auto second = traceRecord();
    second.event.event = "async_fault";
    second.event.status = LpuStatus::DoneErr;
    second.event.error = LpuErrorCode::AsyncRuntimeFault;
    second.event.payloadBytes = 64;

    ASSERT_EQ(sink.emitTrace(first).status, LpuStatus::DoneOk);
    ASSERT_EQ(sink.emitTrace(second).status, LpuStatus::DoneOk);
    ASSERT_EQ(sink.queuedRecords(), 2);
    ASSERT_EQ(sink.drain(), DrainState::Drained);

    {
        std::ofstream cp(getCptPath());
        Serializable::ScopedCheckpointSection scs(cp, "Trace");
        sink.serialize(cp);
    }

    LpuTraceSink restored{config};
    {
        CheckpointIn cp(getDirName());
        Serializable::ScopedCheckpointSection scs(cp, "Trace");
        restored.unserialize(cp);
    }

    EXPECT_EQ(restored.nextSeq(), 2);
    EXPECT_EQ(restored.emitted(), 2);
    EXPECT_EQ(restored.dropped(), 0);
    ASSERT_EQ(restored.queuedRecords(), 2);
    EXPECT_EQ(restored.drain(), DrainState::Drained);
    expectTraceEvent(restored.queuedRecord(0), "token_allocated");
    expectTraceEvent(restored.queuedRecord(1), "async_fault");
    EXPECT_EQ(restored.queuedRecord(0).event.token.bits, 0x123);
    EXPECT_EQ(restored.queuedRecord(0).event.epoch, 7);
    EXPECT_EQ(restored.queuedRecord(0).event.queueDepth, 2);
    EXPECT_EQ(restored.queuedRecord(1).event.error,
              LpuErrorCode::AsyncRuntimeFault);
    EXPECT_EQ(restored.queuedRecord(1).event.payloadBytes, 64);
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
