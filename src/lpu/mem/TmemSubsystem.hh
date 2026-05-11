#ifndef __LPU_MEM_TMEM_SUBSYSTEM_HH__
#define __LPU_MEM_TMEM_SUBSYSTEM_HH__

#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <vector>

#include "base/statistics.hh"
#include "base/types.hh"
#include "lpu/common/LpuTypes.hh"
#include "lpu/common/lpu_stats.hh"
#include "lpu/mem/SmemSubsystem.hh"
#include "lpu/state/taddr_table.hh"
#include "lpu/state/token.hh"
#include "sim/drain.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

enum class TmemClientId : uint8_t
{
    TcpEngine,
    LdstEngine,
    MmaARefill,
    MmaCFill,
    MmaDDrain,
    BackendUnitTest,
    NumClients
};

enum class TmemOp : uint8_t
{
    Read,
    Write
};

enum class TmemAccessKind : uint8_t
{
    TcpRead,
    TcpWrite,
    TldRead,
    TstWrite,
    MmaARead,
    MmaCRead,
    MmaDWrite,
    BackendUnitTest
};

enum class TmemRejectReason : uint8_t
{
    None,
    LayoutInvalid,
    StaleTAddr,
    BoundsFault,
    ProtectionFault,
    UnsupportedClass,
    UnsupportedAccessKind,
    InternalInvariant,
    NumReasons
};

enum class TmemReplayReason : uint8_t
{
    None,
    SameDecodedGroupConflict,
    DirectionMismatch,
    SchedulePhaseMismatch,
    LocalBankOverlap,
    ReadWriteSubphaseConflict,
    ResultSubphaseBusy,
    NumReasons
};

enum class TmemStallReason : uint8_t
{
    None,
    TaddrLookupBusy,
    TaddrRefUnavailable,
    IngressWindowClosed,
    DecodedGroupFifoFull,
    ResultReservationFull,
    DrainInProgress,
    NumReasons
};

struct ResolvedTmemRange
{
    TAddr taddr;
    uint32_t epoch = 0;
    ContextID ownerCtx = InvalidContextID;
    TAddrClass allocClass = TAddrClass::Data;
    uint8_t baseWindow = 0;
    uint32_t baseOffset = 0;
    uint32_t sizeBytes = 0;
    TAddrRoleHint roleHint = TAddrRoleHint::Generic;
    uint8_t setId = 0;
    uint8_t preferredGroup = 0;
    uint8_t groupMask = 0;
};

struct TmemAccessReq
{
    LpuReqHeader header;
    TmemOp op = TmemOp::Read;
    TmemAccessKind accessKind = TmemAccessKind::BackendUnitTest;
    TAddr taddr;
    uint32_t tOffset = 0;
    uint16_t bytes = 0;
    LayoutRow layoutRow;
    BytePayload256 writeData;
    bool linearWriteData = false;
    TmemClientId clientId = TmemClientId::BackendUnitTest;
    LpuErrorCode acceptedFault = LpuErrorCode::None;
    DebugId debugId;
};

struct TmemResolvedReq
{
    LpuReqHeader header;
    TmemOp op = TmemOp::Read;
    TmemAccessKind accessKind = TmemAccessKind::BackendUnitTest;
    ResolvedTmemRange range;
    uint32_t tOffset = 0;
    uint16_t bytes = 0;
    LayoutRow layoutRow;
    BytePayload256 writeData;
    bool linearWriteData = false;
    TmemClientId clientId = TmemClientId::BackendUnitTest;
    LpuErrorCode acceptedFault = LpuErrorCode::None;
    DebugId debugId;
};

struct TmemDecode
{
    Addr normalizedAddr = 0;
    uint8_t decodedGroup = 0;
    uint32_t groupOffset = 0;
    uint8_t bankInGroup = 0;
    uint8_t lane256 = 0;
    uint16_t bankMask = 0;
};

struct TmemSpanByte
{
    Addr normalizedAddr = 0;
    uint8_t containerLane = 0;
    uint8_t decodedGroup = 0;
    uint8_t lane256 = 0;
    uint8_t bankInGroup = 0;
};

struct TmemSpanProjection
{
    std::array<TmemSpanByte, 256> byteMap = {};
    LayoutRowId layoutEntry = LayoutRowId::Invalid;
    uint16_t bytes = 0;
    uint8_t decodedGroup = 0;
    uint8_t lane256 = 0;
    uint16_t bankMask = 0;
    uint8_t schedulePhase = 0;
    bool singleDecodedGroup = true;
    bool peakClean = false;
};

struct TmemAdmission
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Reject;
    LpuErrorCode error = LpuErrorCode::None;
    TmemRejectReason rejectReason = TmemRejectReason::None;
    TmemReplayReason replayReason = TmemReplayReason::None;
    TmemStallReason stallReason = TmemStallReason::None;
    SramClientToken token;
    Tick retryAfter = 0;
    DebugId debugId;
};

struct TmemAccessResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::DoneOk;
    LpuErrorCode error = LpuErrorCode::None;
    BytePayload256 readData;
    uint16_t bytes = 0;
    TmemClientId clientId = TmemClientId::BackendUnitTest;
    TmemDecode decode;
    LayoutRow layoutRow;
    TmemSpanProjection projection;
    uint8_t subBeatIndex = 0;
    uint8_t subBeatCount = 1;
    DebugId debugId;
};

struct TmemResultSubphaseReq
{
    LpuReqHeader header;
    Token token;
    uint8_t decodedGroup = 0;
    TmemAccessKind accessKind = TmemAccessKind::MmaCRead;
    uint8_t schedulePhase = 0;
    uint16_t cycles = 0;
    DebugId debugId;
};

LayoutRow tmemLinearLayoutRow(uint8_t schedule_phase = 0);
LayoutRow tmemResultCDLinearLayoutRow(uint8_t schedule_phase = 0);

class TmemSubsystem
{
  public:
    TmemSubsystem(
        const std::string &name, uint64_t size, TAddrTable *taddr_table,
        statistics::Group *stats_parent);

    uint64_t capacity() const { return tmemSize; }
    bool containsNormalized(Addr normalized_addr, uint64_t size) const;

    TmemAdmission tryAccept(const TmemAccessReq &req);
    TmemAdmission tryAcceptResolved(const TmemResolvedReq &req);
    TmemAdmission reserveResultSubphase(const TmemResultSubphaseReq &req);
    void setSharedStats(LpuStatsRoot *stats_root);
    bool respReady(TmemClientId client) const;
    std::optional<TmemAccessResp> takeResp(TmemClientId client);

    bool hasPendingCommit() const;
    void evaluate();
    void commitTick();
    DrainState drain() const;
    void serialize(CheckpointOut &cp) const;
    void unserialize(CheckpointIn &cp);

  private:
    static constexpr uint64_t capacityBytes = 256 * 1024;
    static constexpr uint64_t decodedGroupBytes = 64 * 1024;
    static constexpr uint64_t bankWordBytes = 32;
    static constexpr uint8_t decodedGroups = 4;
    static constexpr uint8_t banksPerGroup = 16;
    static constexpr uint8_t serviceLanesPerGroup = 2;
    static constexpr uint16_t maxRequestBytes = 256;
    static constexpr unsigned numClients =
        static_cast<unsigned>(TmemClientId::NumClients);
    static constexpr unsigned numRejectReasons =
        static_cast<unsigned>(TmemRejectReason::NumReasons);
    static constexpr unsigned numReplayReasons =
        static_cast<unsigned>(TmemReplayReason::NumReasons);
    static constexpr unsigned numStallReasons =
        static_cast<unsigned>(TmemStallReason::NumReasons);

    struct PendingWrite
    {
        TmemResolvedReq req;
        TmemSpanProjection projection;
    };

    struct GrantState
    {
        bool valid = false;
        TmemOp op = TmemOp::Read;
        uint8_t schedulePhase = 0;
        uint16_t bankMask = 0;
        uint8_t acceptedCount = 0;
    };

    struct ResultSubphaseState
    {
        bool valid = false;
        TmemOp op = TmemOp::Read;
        uint8_t schedulePhase = 0;
        uint16_t remainingCycles = 0;
    };

    struct TmemStats : public statistics::Group
    {
        explicit TmemStats(statistics::Group *parent);

        statistics::Scalar reqAccepts;
        statistics::Vector reqRejectsByReason;
        statistics::Vector reqReplaysByReason;
        statistics::Vector reqStallsByReason;
        statistics::Scalar respDoneOk;
        statistics::Scalar respDoneErr;
        statistics::Vector bytesReadByClient;
        statistics::Vector bytesWrittenByClient;
        statistics::Vector bytesByGroupDirection;
        statistics::Scalar dualLaneGrants;
        statistics::Scalar singleLaneGrants;
        statistics::Scalar cFillBytes;
        statistics::Scalar dDrainBytes;
    };

    uint64_t clientIndex(TmemClientId client) const;
    TAddrClass requiredClass(TmemAccessKind access_kind) const;
    bool accessKindAllowed(
        TmemAccessKind access_kind, TmemOp op, TAddrClass alloc_class) const;
    bool layoutSupported(const LayoutRow &row) const;
    bool projectRequest(
        Addr normalized_base, const LayoutRow &row, uint16_t bytes,
        TmemSpanProjection &projection) const;
    void decodeByte(Addr normalized_addr, TmemSpanByte &span_byte) const;
    TmemAdmission acceptAdmission(const TmemResolvedReq &req);
    TmemAdmission rejectAdmission(
        const TmemResolvedReq &req, TmemRejectReason reason,
        LpuErrorCode error) const;
    TmemAdmission replayAdmission(
        const TmemResolvedReq &req, TmemReplayReason reason) const;
    TmemAdmission stallAdmission(
        const LpuReqHeader &header, TmemClientId client,
        TmemStallReason reason, const DebugId &debug_id) const;
    TmemAccessResp makeResponse(
        const TmemResolvedReq &req,
        const TmemSpanProjection &projection) const;
    TmemAccessResp makeErrorResponse(
        const TmemResolvedReq &req,
        const TmemSpanProjection &projection) const;
    void commitWrite(
        const TmemResolvedReq &req,
        const TmemSpanProjection &projection);
    void enqueueResp(TmemAccessResp &&resp);
    void applyRejectStat(TmemRejectReason reason);
    void applyReplayStat(TmemReplayReason reason);
    void applyStallStat(TmemStallReason reason);
    void recordSharedAdmission(
        const TmemResolvedReq &req, LpuStatus status, uint16_t reason);

    std::string subsystemName;
    uint64_t tmemSize = 0;
    TAddrTable *taddrTable = nullptr;
    std::vector<uint8_t> bytes;
    std::array<std::deque<TmemAccessResp>, numClients> respFifos;
    std::vector<PendingWrite> pendingWrites;
    std::array<GrantState, decodedGroups> grantsThisTick = {};
    std::array<ResultSubphaseState, decodedGroups> resultSubphases = {};
    uint64_t nextToken = 1;
    uint64_t traceSeq = 0;
    TmemStats stats;
    LpuStatsRoot *sharedStats = nullptr;
};

} // namespace gem5::lpu

#endif // __LPU_MEM_TMEM_SUBSYSTEM_HH__
