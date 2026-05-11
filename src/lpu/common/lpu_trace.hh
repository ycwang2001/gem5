#ifndef __LPU_COMMON_LPU_TRACE_HH__
#define __LPU_COMMON_LPU_TRACE_HH__

#include <array>
#include <cstdint>
#include <deque>
#include <string>

#include "base/types.hh"
#include "lpu/common/LpuTypes.hh"
#include "lpu/state/token.hh"
#include "sim/drain.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

enum class LpuTraceFormat : uint8_t
{
    Csv,
    JsonLines
};

struct LpuTraceConfig
{
    bool enableCsv = false;
    bool enableJson = false;
    bool includePayloadDigest = true;
    bool includePayloadPreview = false;
    bool serializeQueuedTraceRecords = false;
    uint32_t maxPayloadPreviewBytes = 32;
    uint32_t maxQueuedRecords = 4096;
};

struct LpuStatsEvent
{
    LpuReqHeader header;
    Tick cycle = 0;
    const char *module = nullptr;
    const char *event = nullptr;
    ThreadID tid = InvalidThreadID;
    InstSeqNum seqNum = 0;
    DebugId debugId;
    Token token;
    uint32_t epoch = 0;
    uint64_t descriptorId = 0;
    LpuStatus status = LpuStatus::Reject;
    LpuErrorCode error = LpuErrorCode::None;
    uint64_t payloadBytes = 0;
    uint64_t payloadDigest = 0;
    uint16_t retryReason = 0;
    uint16_t stallReason = 0;
    uint32_t queueDepth = 0;
};

struct LpuTraceRecord
{
    static constexpr uint32_t schemaVersion = 1;

    uint64_t traceSeq = 0;
    LpuStatsEvent event;
    std::array<uint8_t, 32> payloadPreview = {};
    uint8_t payloadPreviewBytes = 0;
};

struct LpuTraceSinkResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::DoneOk;
    uint64_t acceptedRecords = 0;
    uint64_t droppedRecords = 0;
    LpuErrorCode error = LpuErrorCode::None;
};

class LpuTraceSink : public Serializable
{
  public:
    explicit LpuTraceSink(const LpuTraceConfig &cfg);

    LpuTraceSinkResp emitTrace(const LpuTraceRecord &record);
    bool flush();
    bool flushForCheckpointDrain();
    DrainState drain() const;
    bool hasQueuedRecords() const;

    uint64_t nextSeq() const { return nextTraceSeq; }
    uint64_t emitted() const { return emittedRecords; }
    uint64_t dropped() const { return droppedRecords; }
    uint64_t csvDropCount() const { return csvDropped; }
    uint64_t jsonDropCount() const { return jsonDropped; }
    std::size_t queuedRecords() const { return queue.size(); }
    const LpuTraceRecord &queuedRecord(std::size_t index) const;

    void serialize(CheckpointOut &cp) const override;
    void unserialize(CheckpointIn &cp) override;

  private:
    struct RestoredStringStorage
    {
        std::string module;
        std::string event;
        std::string sourceModule;
        std::string destModule;
        std::string copyMovePolicy;
    };

    bool validateRecord(const LpuTraceRecord &record) const;
    void accountDroppedRecord(LpuTraceSinkResp &resp);
    void bindRestoredStrings(LpuTraceRecord &record,
                             RestoredStringStorage &strings);

    LpuTraceConfig config;
    uint64_t nextTraceSeq = 0;
    uint64_t emittedRecords = 0;
    uint64_t droppedRecords = 0;
    uint64_t csvDropped = 0;
    uint64_t jsonDropped = 0;
    std::deque<LpuTraceRecord> queue;
    std::deque<RestoredStringStorage> restoredStrings;
};

LpuTraceConfig makeLpuTraceConfig(
    bool enabled, const std::string &format, bool include_payload_digest,
    bool include_payload_preview, uint32_t max_queued_records);

} // namespace gem5::lpu

#endif // __LPU_COMMON_LPU_TRACE_HH__
