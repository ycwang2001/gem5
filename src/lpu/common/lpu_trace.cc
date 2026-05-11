#include "lpu/common/lpu_trace.hh"

#include <algorithm>
#include <vector>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/LpuTrace.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

LpuTraceConfig
makeLpuTraceConfig(
    bool enabled, const std::string &format, bool include_payload_digest,
    bool include_payload_preview, uint32_t max_queued_records)
{
    LpuTraceConfig config;
    config.enableCsv = enabled && format == "csv";
    config.enableJson = enabled && format == "jsonl";
    config.includePayloadDigest = include_payload_digest;
    config.includePayloadPreview = include_payload_preview;
    config.maxQueuedRecords = max_queued_records;
    return config;
}

LpuTraceSink::LpuTraceSink(const LpuTraceConfig &cfg)
    : config(cfg)
{
}

LpuTraceSinkResp
LpuTraceSink::emitTrace(const LpuTraceRecord &record)
{
    LpuTraceSinkResp resp;
    resp.header.sourceModule = "LpuTraceSink";
    resp.header.destModule = record.event.module;
    resp.header.status = LpuStatus::DoneOk;
    resp.header.error = LpuErrorCode::None;

    const bool enabled = config.enableCsv || config.enableJson;
    if (!enabled) {
        ++droppedRecords;
        if (config.enableCsv) {
            ++csvDropped;
        } else {
            ++jsonDropped;
        }
        resp.droppedRecords = 1;
        return resp;
    }

    if (queue.size() >= config.maxQueuedRecords) {
        ++droppedRecords;
        if (config.enableCsv) {
            ++csvDropped;
        }
        if (config.enableJson) {
            ++jsonDropped;
        }
        resp.droppedRecords = 1;
        return resp;
    }

    LpuTraceRecord copy = record;
    copy.traceSeq = nextTraceSeq++;
    if (!config.includePayloadPreview) {
        copy.payloadPreviewBytes = 0;
    } else {
        copy.payloadPreviewBytes = std::min<uint8_t>(
            copy.payloadPreviewBytes,
            static_cast<uint8_t>(std::min<uint32_t>(
                config.maxPayloadPreviewBytes, copy.payloadPreview.size())));
    }
    if (!config.includePayloadDigest) {
        copy.event.payloadDigest = 0;
    }
    queue.push_back(copy);
    ++emittedRecords;
    resp.acceptedRecords = 1;

    DPRINTF(LpuTrace,
            "trace queued seq=%llu module=%s event=%s token=%#llx "
            "bytes=%llu status=%u error=%u\n",
            static_cast<unsigned long long>(copy.traceSeq),
            copy.event.module ? copy.event.module : "",
            copy.event.event ? copy.event.event : "",
            static_cast<unsigned long long>(copy.event.token.bits),
            static_cast<unsigned long long>(copy.event.payloadBytes),
            static_cast<unsigned>(copy.event.status),
            static_cast<unsigned>(copy.event.error));
    return resp;
}

bool
LpuTraceSink::flush()
{
    queue.clear();
    return true;
}

DrainState
LpuTraceSink::drain() const
{
    return queue.empty() ? DrainState::Drained : DrainState::Draining;
}

bool
LpuTraceSink::hasQueuedRecords() const
{
    return !queue.empty();
}

void
LpuTraceSink::serialize(CheckpointOut &cp) const
{
    uint64_t traceSeq = nextTraceSeq;
    uint64_t emitted = emittedRecords;
    uint64_t dropped = droppedRecords;
    uint64_t csvDrop = csvDropped;
    uint64_t jsonDrop = jsonDropped;
    uint64_t queuedRecords = config.serializeQueuedTraceRecords ?
        queue.size() : 0;

    paramOut(cp, "lpuTraceNextSeq", traceSeq);
    paramOut(cp, "lpuTraceEmitted", emitted);
    paramOut(cp, "lpuTraceDropped", dropped);
    paramOut(cp, "lpuTraceCsvDropped", csvDrop);
    paramOut(cp, "lpuTraceJsonDropped", jsonDrop);
    paramOut(cp, "lpuTraceQueuedRecords", queuedRecords);
    if (queuedRecords != 0) {
        std::vector<uint64_t> schemaVersions;
        std::vector<uint64_t> seqs;
        schemaVersions.reserve(queue.size());
        seqs.reserve(queue.size());
        for (const auto &record : queue) {
            schemaVersions.push_back(LpuTraceRecord::schemaVersion);
            seqs.push_back(record.traceSeq);
        }
        arrayParamOut(cp, "lpuTraceQueuedSchema", schemaVersions);
        arrayParamOut(cp, "lpuTraceQueuedSeq", seqs);
    }
}

void
LpuTraceSink::unserialize(CheckpointIn &cp)
{
    uint64_t traceSeq = 0;
    uint64_t emitted = 0;
    uint64_t dropped = 0;
    uint64_t csvDrop = 0;
    uint64_t jsonDrop = 0;
    uint64_t queuedRecords = 0;

    paramIn(cp, "lpuTraceNextSeq", traceSeq);
    paramIn(cp, "lpuTraceEmitted", emitted);
    paramIn(cp, "lpuTraceDropped", dropped);
    paramIn(cp, "lpuTraceCsvDropped", csvDrop);
    paramIn(cp, "lpuTraceJsonDropped", jsonDrop);
    paramIn(cp, "lpuTraceQueuedRecords", queuedRecords);

    queue.clear();
    if (queuedRecords != 0) {
        std::vector<uint64_t> schemaVersions;
        std::vector<uint64_t> seqs;
        arrayParamIn(cp, "lpuTraceQueuedSchema", schemaVersions);
        arrayParamIn(cp, "lpuTraceQueuedSeq", seqs);
        fatal_if(schemaVersions.size() != queuedRecords ||
                 seqs.size() != queuedRecords,
                 "LPU trace checkpoint queued arrays have inconsistent "
                 "sizes\n");
        for (uint64_t version : schemaVersions) {
            fatal_if(version > LpuTraceRecord::schemaVersion,
                     "LPU trace checkpoint schema %llu is newer than %u\n",
                     static_cast<unsigned long long>(version),
                     LpuTraceRecord::schemaVersion);
        }
    }

    nextTraceSeq = traceSeq;
    emittedRecords = emitted;
    droppedRecords = dropped;
    csvDropped = csvDrop;
    jsonDropped = jsonDrop;
}

} // namespace gem5::lpu
