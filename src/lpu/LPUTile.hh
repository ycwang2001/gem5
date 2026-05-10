#ifndef __LPU_LPU_TILE_HH__
#define __LPU_LPU_TILE_HH__

#include <cstdint>
#include <memory>
#include <string>

#include "base/addr_range.hh"
#include "base/statistics.hh"
#include "cpu/o3/dyn_inst_ptr.hh"
#include "lpu/Xtm.hh"
#include "mem/port.hh"
#include "mem/tport.hh"
#include "params/LPUTile.hh"
#include "sim/clocked_object.hh"

namespace gem5
{

class System;

namespace lpu
{

class CompletionTable;
class DmaEngine;
class LdstEngine;
class LpuO3Bridge;
class MmaEngine;
class RangeScoreboard;
class TensorFunctionalBackend;
class RegGroupScoreboard;
struct RvvRegGroupConflictSummary;
class SimpleVrfAccess;
class TensorScheduler;
class SmemSubsystem;
class TcpEngine;
class TAddrTable;
class TensorFrontEnd;
class TmemSubsystem;

class LPUTile : public ClockedObject
{
  public:
    PARAMS(LPUTile);

    explicit LPUTile(const Params &p);
    ~LPUTile() override;

    void init() override;
    void startup() override;
    Port &getPort(const std::string &if_name,
                  PortID idx = InvalidPortID) override;

    AddrRangeList getSmemAddrRanges() const;

    DrainState drain() override;
    void drainResume() override;
    void serialize(CheckpointOut &cp) const override;
    void unserialize(CheckpointIn &cp) override;
    XtmO3Response tryExecuteAtRobHead(const XtmO3Command &cmd);
    bool canIssueRvv(
        const o3::DynInstPtr &inst,
        RvvRegGroupConflictSummary *why = nullptr) const;
    void squashXtmYoungerThan(
        ThreadID tid, InstSeqNum seq_num, uint64_t squashed_xtm);
    void notifyXtmDynInstExecuted(ThreadID tid, InstSeqNum seq_num);

  private:
    friend class LpuO3Bridge;

    class CpuSidePort : public SimpleTimingPort
    {
      public:
        CpuSidePort(const std::string &name, LPUTile &tile);

      protected:
        Tick recvAtomic(PacketPtr pkt) override;
        void recvFunctional(PacketPtr pkt) override;
        AddrRangeList getAddrRanges() const override;

      private:
        LPUTile &tile;
    };

    struct O3Stats : public statistics::Group
    {
        explicit O3Stats(statistics::Group *parent);

        statistics::Scalar xtmIssued;
        statistics::Scalar xtmAccepted;
        statistics::Scalar xtmRetries;
        statistics::Scalar commitStallAccept;
        statistics::Scalar xtmSquashed;
        statistics::Scalar preAcceptSquash;
    };

    struct MmaStats : public statistics::Group
    {
        explicit MmaStats(statistics::Group *parent);

        statistics::Scalar microtilesIssued;
        statistics::Scalar m64ActiveStarts;
    };

    struct DrainStats : public statistics::Group
    {
        explicit DrainStats(statistics::Group *parent);

        statistics::Scalar requests;
    };

    struct CheckpointStats : public statistics::Group
    {
        explicit CheckpointStats(statistics::Group *parent);

        statistics::Scalar serializeCount;
        statistics::Scalar unserializeCount;
        statistics::Scalar restoreValidationFailures;
    };

    struct TraceStats : public statistics::Group
    {
        explicit TraceStats(statistics::Group *parent);

        statistics::Scalar recordsEmitted;
        statistics::Scalar recordsDropped;
    };

    struct LpuStatsRoot
    {
        explicit LpuStatsRoot(statistics::Group *parent);

        O3Stats o3;
        MmaStats mma;
        DrainStats drain;
        CheckpointStats checkpoint;
        TraceStats trace;
    };

    void validateParams(const Params &p) const;
    void scheduleTickIfNeeded();
    void scheduleTickForRestoredWork();
    void processTick();

    static constexpr uint32_t checkpointSchemaVersion = 4;
    static constexpr uint64_t expectedLocalBytes = 256 * 1024;
    static constexpr uint64_t smemAccessGranularity = 256;
    static constexpr uint64_t expectedCompletionEntries = 64;

    System *system;
    CpuSidePort cpuSidePort;
    EventFunctionWrapper tickEvent;
    std::unique_ptr<CompletionTable> completionTable;
    std::unique_ptr<TAddrTable> taddrTable;
    std::unique_ptr<RangeScoreboard> rangeScoreboard;
    std::unique_ptr<RegGroupScoreboard> regGroupScoreboard;
    std::unique_ptr<TensorScheduler> tensorScheduler;
    std::unique_ptr<SmemSubsystem> smemSubsystem;
    std::unique_ptr<TmemSubsystem> tmemSubsystem;
    std::unique_ptr<SimpleVrfAccess> vrfAccess;
    std::unique_ptr<DmaEngine> dmaEngine;
    std::unique_ptr<TensorFunctionalBackend> functionalBackendImpl;
    std::unique_ptr<TcpEngine> tcpEngine;
    std::unique_ptr<LdstEngine> ldstEngine;
    std::unique_ptr<MmaEngine> mmaEngine;
    std::unique_ptr<TensorFrontEnd> tensorFrontEnd;
    std::unique_ptr<LpuO3Bridge> o3Bridge;

    Addr smemBase;
    uint64_t smemSize;
    uint64_t tmemSize;
    uint64_t completionEntries;
    uint64_t dmaQueueEntries;
    uint64_t tcpQueueEntries;
    uint64_t ldstQueueEntries;
    uint64_t mmaQueueEntries;
    uint64_t maxOutstandingGmemPackets;
    std::string smemProfile;
    std::string tmemProfile;
    std::string functionalBackend;
    std::string gmemRequestorName;
    std::string traceFormat;
    bool m64FastPath;
    bool enableTrace;
    bool traceIncludePayloadDigest;
    bool traceIncludePayloadPreview;
    uint64_t traceMaxQueuedRecords;
    RequestorID gmemRequestorId;
    LpuStatsRoot stats;
};

} // namespace lpu
} // namespace gem5

#endif // __LPU_LPU_TILE_HH__
