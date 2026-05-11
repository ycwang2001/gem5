#ifndef __LPU_LDST_LDST_ENGINE_HH__
#define __LPU_LDST_LDST_ENGINE_HH__

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "base/statistics.hh"
#include "lpu/common/LpuClockedModule.hh"
#include "lpu/common/lpu_stats.hh"
#include "lpu/ldst/vrf_access_if.hh"
#include "lpu/mem/TmemSubsystem.hh"
#include "lpu/sched/TensorScheduler.hh"
#include "lpu/state/completion_table.hh"
#include "lpu/state/reg_group_scoreboard.hh"
#include "lpu/state/taddr_table.hh"
#include "sim/drain.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

struct LdstBeatCursor
{
    uint16_t issuedBytes = 0;
    uint16_t completedBytes = 0;
    uint32_t replayCount = 0;
};

struct LdstFaultRecord
{
    LpuErrorCode error = LpuErrorCode::None;
    bool latched = false;
};

struct LdstVisibilityState
{
    bool sourceCaptured = false;
    bool vrfWriteIssued = false;
    bool vrfWriteVisible = false;
    bool tmemWriteVisible = false;
    bool regGroupReleased = false;
    bool completionExecDone = false;
    bool completionVisDone = false;
};

class LdstEngine : public LpuClockedModule
{
  public:
    LdstEngine(
        const std::string &name, TmemSubsystem &tmem,
        RegGroupScoreboard &reg_group, CompletionTable &completion,
        VrfAccessIf &vrf, statistics::Group *stats_parent);
    LdstEngine(
        const std::string &name, TmemSubsystem &tmem,
        RegGroupScoreboard &reg_group,
        std::function<CompletionUpdateResp(const CompletionUpdateReq &)>
            completion_update,
        VrfAccessIf &vrf, statistics::Group *stats_parent);

    LpuStatus tryAccept(const LdstQueueEntry &entry);
    LpuStatus tryAcceptGrant(const SchedulerGrant &grant);
    void setSharedStats(LpuStatsRoot *stats_root);
    bool busy() const;
    bool hasSerializableLiveState() const;
    Token activeToken() const;
    LdstFaultRecord activeFault() const;
    LdstVisibilityState activeVisibility() const;

    void evaluate() override;
    void commitTick() override;
    DrainState drain() override;
    void serialize(CheckpointOut &cp) const override;
    void unserialize(CheckpointIn &cp) override;

  private:
    enum class Stage : uint8_t
    {
        Idle,
        TldTmemRead,
        TldVrfWrite,
        TldVisible,
        TstSourceCapture,
        TstTmemWrite,
        TstVisible,
        Terminal
    };

    struct WorkItem
    {
        LdstQueueEntry entry;
        Stage stage = Stage::Idle;
        uint64_t attemptId = 0;
        LdstBeatCursor cursor;
        LdstFaultRecord fault;
        LdstVisibilityState visibility;
        VrfReadPayload captured;
        VrfWritePayload writePayload;
        VrfWriteToken writeToken;
        std::vector<uint8_t> tmemBytes;
    };

    struct CommitDelta
    {
        uint64_t acceptedTld = 0;
        uint64_t acceptedTst = 0;
        uint64_t tldBytes = 0;
        uint64_t tstBytes = 0;
        uint64_t vrfReadBytes = 0;
        uint64_t vrfWriteBytes = 0;
        uint64_t asyncFaults = 0;
        uint64_t tmemReplays = 0;
        DebugId debugId;
        bool hasDebugId = false;
    };

    struct PendingCommit
    {
        bool active = false;
        CommitDelta stats;
    };

    struct LdstStats : public statistics::Group
    {
        explicit LdstStats(statistics::Group *parent);

        statistics::Vector acceptedByDir;
        statistics::Scalar tldBytes;
        statistics::Scalar tstBytes;
        statistics::Scalar tmemReplay;
        statistics::Scalar vrfReadBytes;
        statistics::Scalar vrfWriteBytes;
        statistics::Scalar asyncFaults;
    };

    static bool validEntry(const LdstQueueEntry &entry);
    static uint16_t transferBytes(const LdstQueueEntry &entry);
    static std::vector<uint8_t> mapTmemToVrf(
        const LdstQueueEntry &entry, const BytePayload256 &payload);
    static BytePayload256 mapVrfToTmem(
        const LdstQueueEntry &entry, const VrfReadPayload &payload);
    static LpuErrorCode preflightError(const LdstQueueEntry &entry);

    void ensureCommitBundle();
    void applyStats(const CommitDelta &delta);
    void latchFault(LpuErrorCode error);
    LpuReqHeader engineHeader(const char *dest) const;
    TmemAccessReq makeTmemReq(TmemOp op) const;
    RegGroupReleaseReq makeRegGroupReleaseReq(bool error_state) const;
    CompletionUpdateReq makeCompletionUpdateReq(
        CompletionUpdateKind kind, LpuErrorCode error) const;
    bool releaseRegGroup(bool error_state);
    bool markCompletionExecDone();
    bool markCompletionVisDone();
    void finishIfTerminalReady();
    void evaluateTld();
    void evaluateTst();

    std::string engineName;
    TmemSubsystem &tmem;
    RegGroupScoreboard &regGroup;
    std::function<CompletionUpdateResp(const CompletionUpdateReq &)>
        completionUpdate;
    VrfAccessIf &vrf;
    std::optional<WorkItem> active;
    PendingCommit pendingCommit;
    LdstStats stats;
    LpuStatsRoot *sharedStats = nullptr;
};

} // namespace gem5::lpu

#endif // __LPU_LDST_LDST_ENGINE_HH__
