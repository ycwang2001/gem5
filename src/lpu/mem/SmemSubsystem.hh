#ifndef __LPU_MEM_SMEM_SUBSYSTEM_HH__
#define __LPU_MEM_SMEM_SUBSYSTEM_HH__

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <vector>

#include "base/statistics.hh"
#include "base/addr_range.hh"
#include "base/types.hh"
#include "lpu/common/LpuTypes.hh"
#include "lpu/common/lpu_stats.hh"
#include "mem/packet.hh"
#include "sim/drain.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

enum class SramOp : uint8_t
{
    Read,
    Write
};

enum class SramClientId : uint8_t
{
    CpuLoadStore,
    DescriptorFetch,
    DmaEngine,
    TcpEngine,
    MmaARefill,
    MmaBRefill,
    BackendUnitTest,
    NumClients
};

enum class LayoutKind : uint8_t
{
    Normal,
    RightRowChunkSwizzled
};

enum class SwizzleMode : uint8_t
{
    Linear,
    Power2Xor16,
    ChunkPhase12
};

enum class PacketMode : uint8_t
{
    Linear,
    Packet256B,
    Packet192B
};

enum class PacketPhaseMode : uint8_t
{
    None,
    Phase12
};

enum class LayoutRowId : uint8_t
{
    Invalid,
    TdmaG2SLinear,
    TdmaG2SPower2Xor16,
    TdmaG2SChunkPhase12,
    TmemLinear,
    TmemVectorRowPacketSwizzled,
    TmemMatrixRowPacketSwizzled,
    TmemResultCDLinear
};

enum class SramRejectReason : uint8_t
{
    None,
    LayoutInvalid,
    BoundsFault,
    ProtectionFault,
    UnsupportedCpuPacket,
    InternalInvariant,
    NumReasons
};

enum class SramReplayReason : uint8_t
{
    None,
    SameCycleSameBankGroup,
    BankPhaseConflict,
    PartialWriteMaskConflict,
    NumReasons
};

enum class SramStallReason : uint8_t
{
    None,
    IngressWindowClosed,
    BankGroupFifoFull,
    DescriptorFenceDrainActive,
    CpuRetryBlocked,
    DrainInProgress,
    NumReasons
};

struct LayoutRow
{
    LayoutRowId layoutRowId = LayoutRowId::Invalid;
    LayoutKind layoutKind = LayoutKind::Normal;
    SwizzleMode swizzleMode = SwizzleMode::Linear;
    PacketMode packetMode = PacketMode::Linear;
    PacketPhaseMode packetPhaseMode = PacketPhaseMode::None;
    uint8_t schedulePhase = 0;
    uint16_t atomSizeBytes = 1;
    uint16_t rowBytes = 1;
    uint32_t rowStride = 0;
    uint32_t panelStride = 0;
    bool affectsSourceContract = false;
    bool affectsBeatization = false;
    bool affectsSinkLayout = true;
};

struct BytePayload256
{
    std::array<uint8_t, 256> data = {};
};

struct SramSpanByte
{
    uint8_t containerLane = 0;
    Addr normalizedAddr = 0;
    uint8_t bankGroupId = 0;
    uint8_t bankInGroup = 0;
};

struct SramSpanProjection
{
    std::array<SramSpanByte, 256> byteMap = {};
    LayoutRowId layoutEntry = LayoutRowId::Invalid;
    uint16_t bytes = 0;
    uint8_t homeBankGroupId = 0;
    uint8_t touchedBankGroupMask = 0;
    bool singleBankGroup = true;
    bool peakClean = false;
};

struct SramClientToken
{
    uint64_t value = 0;
};

struct SramPortReq
{
    LpuReqHeader header;
    SramOp op = SramOp::Read;
    Addr addr = 0;
    uint16_t bytes = 0;
    LayoutRow layoutRow;
    BytePayload256 writeData;
    SramClientId clientId = SramClientId::BackendUnitTest;
    DebugId debugId;
};

struct SramAdmission
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Reject;
    LpuErrorCode error = LpuErrorCode::None;
    SramRejectReason rejectReason = SramRejectReason::None;
    SramReplayReason replayReason = SramReplayReason::None;
    SramStallReason stallReason = SramStallReason::None;
    SramClientToken token;
    Tick retryAfter = 0;
    DebugId debugId;
};

struct SramPortResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::DoneOk;
    LpuErrorCode error = LpuErrorCode::None;
    BytePayload256 readData;
    uint16_t bytes = 0;
    SramClientId clientId = SramClientId::BackendUnitTest;
    SramSpanProjection projection;
    DebugId debugId;
};

LayoutRow smemLinearLayoutRow();
LayoutRow smemPower2Xor16LayoutRow(uint16_t row_bytes, uint32_t row_stride);
LayoutRow smemChunkPhase12LayoutRow(uint16_t row_bytes, uint32_t row_stride);

class SmemSubsystem
{
  public:
    SmemSubsystem(
        const std::string &name, Addr base, uint64_t size,
        statistics::Group *stats_parent);

    AddrRange addrRange() const;
    bool contains(Addr addr, uint64_t size) const;
    bool containsLocal(Addr local_addr, uint64_t size) const;

    Tick accessCpuPacket(PacketPtr pkt);
    void accessFunctional(PacketPtr pkt);
    SramAdmission tryAcceptInternal(const SramPortReq &req);
    void setSharedStats(LpuStatsRoot *stats_root);
    bool respReady(SramClientId client) const;
    std::optional<SramPortResp> takeResp(SramClientId client);
    LpuStatus readDescriptor(
        Addr desc_addr, std::size_t size, std::vector<uint8_t> &out,
        LpuErrorCode &error, const DebugId &debug_id);
    LpuStatus beginTfenceDesc(const LpuReqHeader &header);

    bool hasPendingCommit() const;
    void evaluate();
    void commitTick();
    DrainState drain() const;
    void serialize(CheckpointOut &cp) const;
    void unserialize(CheckpointIn &cp);

  private:
    static constexpr uint64_t capacityBytes = 256 * 1024;
    static constexpr uint64_t bankGroupBytes = 128 * 1024;
    static constexpr uint64_t bankWordBytes = 16;
    static constexpr uint8_t bankGroups = 2;
    static constexpr uint8_t banksPerGroup = 16;
    static constexpr uint16_t maxRequestBytes = 256;
    static constexpr unsigned numClients =
        static_cast<unsigned>(SramClientId::NumClients);
    static constexpr unsigned numRejectReasons =
        static_cast<unsigned>(SramRejectReason::NumReasons);
    static constexpr unsigned numReplayReasons =
        static_cast<unsigned>(SramReplayReason::NumReasons);
    static constexpr unsigned numStallReasons =
        static_cast<unsigned>(SramStallReason::NumReasons);

    enum class PacketAccessResult : uint8_t
    {
        Ok,
        BadAddress,
        BadCommand
    };

    struct PendingWrite
    {
        bool valid = false;
        SramPortReq req;
        SramSpanProjection projection;
    };

    struct SmemStats : public statistics::Group
    {
        explicit SmemStats(statistics::Group *parent);

        statistics::Scalar reqAccepts;
        statistics::Vector reqRejectsByReason;
        statistics::Vector reqReplaysByReason;
        statistics::Vector reqStallsByReason;
        statistics::Scalar respDoneOk;
        statistics::Scalar respDoneErr;
        statistics::Vector bytesReadByClient;
        statistics::Vector bytesWrittenByClient;
        statistics::Scalar cpuLoadBytes;
        statistics::Scalar cpuStoreBytes;
        statistics::Scalar descriptorFetchBytes;
        statistics::Scalar tfenceDescDrains;
        statistics::Scalar peakCleanAccepts;
        statistics::Scalar slowPathAccepts;
    };

    Addr localOffset(Addr addr) const;
    PacketAccessResult servicePacket(PacketPtr pkt);
    void makeErrorResponse(PacketPtr pkt, PacketAccessResult result) const;
    PacketAccessResult serviceCpuRead(PacketPtr pkt);
    PacketAccessResult serviceCpuWrite(PacketPtr pkt);
    void commitCpuSynchronousWrite();
    SramAdmission rejectAdmission(
        const SramPortReq &req, SramRejectReason reason,
        LpuErrorCode error) const;
    bool layoutSupported(const LayoutRow &row) const;
    bool projectRequest(
        const SramPortReq &req, SramSpanProjection &projection) const;
    bool projectByte(
        const LayoutRow &row, Addr base_addr, uint16_t logical_byte,
        SramSpanByte &span_byte) const;
    SramPortResp makeResponse(
        const SramPortReq &req, const SramSpanProjection &projection) const;
    void commitWrite(const SramPortReq &req,
                     const SramSpanProjection &projection);
    void enqueueResp(SramPortResp &&resp);
    void applyRejectStat(SramRejectReason reason);
    void applyReplayStat(SramReplayReason reason);
    void applyStallStat(SramStallReason reason);
    void recordSharedAdmission(
        const SramPortReq &req, LpuStatus status, uint16_t reason);
    uint64_t clientIndex(SramClientId client) const;

    std::string subsystemName;
    Addr smemBase = 0;
    uint64_t smemSize = 0;
    std::vector<uint8_t> bytes;
    std::array<std::deque<SramPortResp>, numClients> respFifos;
    PendingWrite pendingWrite;
    uint64_t nextToken = 1;
    uint8_t acceptedBankGroupMaskThisTick = 0;
    uint64_t traceSeq = 0;
    SmemStats stats;
    LpuStatsRoot *sharedStats = nullptr;
};

} // namespace gem5::lpu

#endif // __LPU_MEM_SMEM_SUBSYSTEM_HH__
