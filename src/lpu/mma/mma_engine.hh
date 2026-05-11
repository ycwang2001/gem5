#ifndef __LPU_MMA_MMA_ENGINE_HH__
#define __LPU_MMA_MMA_ENGINE_HH__

#include <cstdint>
#include <array>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "base/statistics.hh"
#include "lpu/backend/tensor_functional_backend.hh"
#include "lpu/common/LpuClockedModule.hh"
#include "lpu/common/lpu_stats.hh"
#include "lpu/mem/SmemSubsystem.hh"
#include "lpu/mem/TmemSubsystem.hh"
#include "lpu/mma/d_accumulator.hh"
#include "lpu/mma/operand_buffers.hh"
#include "lpu/mma/shape_template.hh"
#include "lpu/state/completion_table.hh"
#include "sim/drain.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

class MmaEngine : public LpuClockedModule
{
  public:
    MmaEngine(
        const std::string &name, SmemSubsystem &smem, TmemSubsystem &tmem,
        TensorFunctionalBackend &backend, CompletionTable &completion,
        statistics::Group *stats_parent);
    MmaEngine(
        const std::string &name, SmemSubsystem &smem, TmemSubsystem &tmem,
        TensorFunctionalBackend &backend,
        std::function<CompletionUpdateResp(const CompletionUpdateReq &)>
            completion_update,
        statistics::Group *stats_parent);

    LpuStatus tryAccept(const MmaQueueEntry &entry);
    LpuStatus tryAcceptGrant(const SchedulerGrant &grant);
    void setSharedStats(LpuStatsRoot *stats_root);

    bool busy() const;
    bool hasSerializableLiveState() const;
    Token activeToken() const;
    uint8_t validASlots() const { return buffers.validASlots(); }
    uint8_t validBSlots() const { return buffers.validBSlots(); }
    uint8_t validDBanks() const { return dacc.validBanks(); }
    const BytePayload1024 *dTile(uint8_t bank, uint8_t tile) const;

    void evaluate() override;
    void commitTick() override;
    DrainState drain() override;
    void serialize(CheckpointOut &cp) const override;
    void unserialize(CheckpointIn &cp) override;

  private:
    static constexpr uint8_t maxDWindowBanks = 4;

    enum class Stage : uint8_t
    {
        Idle,
        RefillA,
        RefillB,
        FillC,
        Backend,
        DrainD,
        Terminal
    };

    struct WorkItem
    {
        MmaQueueEntry entry;
        ShapeTemplate shape;
        Stage stage = Stage::Idle;
        BytePayload512 aPayload;
        BytePayload512 bPayload;
        BytePayload1024 cPayload;
        BytePayload1024 dPayload;
        std::array<std::array<uint8_t, 64>, maxDWindowBanks>
            rowScalePayloads = {};
        std::vector<uint8_t> rowScaleBytes;
        uint8_t aBeat = 0;
        uint8_t bBeat = 0;
        uint8_t cBeat = 0;
        uint8_t dBeat = 0;
        bool rowScaleLoaded = false;
        uint8_t aSlot = 0;
        uint8_t bSlot = 0;
        std::array<uint8_t, 4> dBanks = {};
        uint8_t dBankCount = 0;
        uint8_t mWindowBase = 0;
        uint8_t fillBankIndex = 0;
        uint8_t fillTileIndex = 0;
        uint8_t rowScaleBankIndex = 0;
        uint8_t backendM = 0;
        uint8_t backendN = 0;
        uint8_t backendK = 0;
        uint8_t drainBankIndex = 0;
        uint8_t drainTileIndex = 0;
        bool execDone = false;
        bool visDone = false;
        bool faultLatched = false;
        LpuErrorCode fault = LpuErrorCode::None;
        uint32_t replayCount = 0;
    };

    struct CommitDelta
    {
        uint64_t accepted = 0;
        uint64_t microtiles = 0;
        uint64_t aBytes = 0;
        uint64_t bBytes = 0;
        uint64_t cFillBytes = 0;
        uint64_t dDrainBytes = 0;
        uint64_t backendCalls = 0;
        uint64_t m64ActiveStarts = 0;
        uint64_t asyncFaults = 0;
        DebugId debugId;
        bool hasDebugId = false;
    };

    struct PendingCommit
    {
        bool active = false;
        CommitDelta stats;
    };

    struct MmaStats : public statistics::Group
    {
        explicit MmaStats(statistics::Group *parent);

        statistics::Scalar accepted;
        statistics::Scalar microtilesIssued;
        statistics::Scalar aRefillBytes;
        statistics::Scalar bRefillBytes;
        statistics::Scalar cFillBytes;
        statistics::Scalar dDrainBytes;
        statistics::Scalar backendCalls;
        statistics::Scalar asyncFaults;
    };

    static constexpr uint16_t operandBytes = 512;
    static constexpr uint16_t dTileBytes = 1024;
    static constexpr uint16_t tmemBeatBytes = 256;

    static bool legalEntry(const MmaQueueEntry &entry);
    void ensureCommitBundle();
    void applyStats(const CommitDelta &delta, Tick commit_cycle);
    void latchFault(LpuErrorCode error);
    LpuReqHeader engineHeader(const char *dest) const;
    SramPortReq makeSmemRead(uint32_t saddr, SramClientId client) const;
    TmemAccessReq makeTmemReq(
        TmemOp op, TmemAccessKind kind, TmemClientId client,
        uint32_t tile_offset, uint16_t beat_offset, uint16_t bytes) const;
    CompletionUpdateReq makeCompletionUpdateReq(
        CompletionUpdateKind kind, LpuErrorCode error) const;
    bool allocateDWindow(WorkItem &work);
    bool startNextDWindow();
    uint32_t dTileOffset(uint8_t bank_index, uint8_t tile_index) const;
    bool markExecDone();
    bool markVisDone();
    bool refillA();
    bool refillB();
    bool fillC();
    bool runBackend();
    bool drainD();
    void finishIfTerminalReady();

    std::string engineName;
    SmemSubsystem &smem;
    TmemSubsystem &tmem;
    TensorFunctionalBackend &backend;
    std::function<CompletionUpdateResp(const CompletionUpdateReq &)>
        completionUpdate;
    OperandBuffers buffers;
    DAccumulator dacc;
    std::optional<WorkItem> active;
    PendingCommit pendingCommit;
    MmaStats stats;
    Tick statsCycle = 0;
    bool hasM64FastPathStart = false;
    Tick nextM64FastPathStart = 0;
    LpuStatsRoot *sharedStats = nullptr;
};

} // namespace gem5::lpu

#endif // __LPU_MMA_MMA_ENGINE_HH__
