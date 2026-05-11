#include "lpu/common/lpu_trace.hh"

#include <algorithm>
#include <vector>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/LpuTrace.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

namespace
{

bool
missingString(const char *value)
{
    return value == nullptr || value[0] == '\0';
}

bool
hasDebugId(const DebugId &debug_id)
{
    return debug_id.tid != InvalidThreadID;
}

template <class Enum>
uint64_t
enumValue(Enum value)
{
    return static_cast<uint64_t>(value);
}

template <class Enum>
Enum
enumFromValue(uint64_t value)
{
    return static_cast<Enum>(value);
}

} // namespace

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

bool
LpuTraceSink::validateRecord(const LpuTraceRecord &record) const
{
    return !missingString(record.event.module) &&
        !missingString(record.event.event) &&
        hasDebugId(record.event.debugId);
}

void
LpuTraceSink::accountDroppedRecord(LpuTraceSinkResp &resp)
{
    ++nextTraceSeq;
    ++droppedRecords;
    if (config.enableCsv) {
        ++csvDropped;
    }
    if (config.enableJson || (!config.enableCsv && !config.enableJson)) {
        ++jsonDropped;
    }
    resp.droppedRecords = 1;
}

LpuTraceSinkResp
LpuTraceSink::emitTrace(const LpuTraceRecord &record)
{
    LpuTraceSinkResp resp;
    resp.header.sourceModule = "LpuTraceSink";
    resp.header.destModule = record.event.module;
    resp.header.lifetime = PayloadLifetime::EvaluateOnly;
    resp.header.ownership = PayloadOwnership::CopiedBytes;
    resp.header.copyMovePolicy = "bounded-preview-copy";
    resp.header.tid = record.event.tid;
    resp.header.seqNum = record.event.seqNum;
    resp.header.debugId = record.event.debugId;
    resp.header.status = LpuStatus::DoneOk;
    resp.header.error = LpuErrorCode::None;

    if (!validateRecord(record)) {
        accountDroppedRecord(resp);
        resp.status = LpuStatus::Reject;
        resp.error = LpuErrorCode::InvalidDescriptor;
        resp.header.status = resp.status;
        resp.header.error = resp.error;
        return resp;
    }

    const bool enabled = config.enableCsv || config.enableJson;
    if (!enabled) {
        accountDroppedRecord(resp);
        return resp;
    }

    if (queue.size() >= config.maxQueuedRecords) {
        accountDroppedRecord(resp);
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
    restoredStrings.clear();
    return true;
}

bool
LpuTraceSink::flushForCheckpointDrain()
{
    if (config.serializeQueuedTraceRecords) {
        return true;
    }
    return flush();
}

DrainState
LpuTraceSink::drain() const
{
    if (config.serializeQueuedTraceRecords) {
        return DrainState::Drained;
    }
    return queue.empty() ? DrainState::Drained : DrainState::Draining;
}

bool
LpuTraceSink::hasQueuedRecords() const
{
    return !queue.empty();
}

const LpuTraceRecord &
LpuTraceSink::queuedRecord(std::size_t index) const
{
    fatal_if(index >= queue.size(),
             "LPU trace queued record index %zu out of range %zu\n",
             index, queue.size());
    return queue[index];
}

void
LpuTraceSink::bindRestoredStrings(
    LpuTraceRecord &record, RestoredStringStorage &strings)
{
    record.event.module = strings.module.c_str();
    record.event.event = strings.event.c_str();
    record.event.header.sourceModule = strings.sourceModule.c_str();
    record.event.header.destModule = strings.destModule.c_str();
    record.event.header.copyMovePolicy = strings.copyMovePolicy.c_str();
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
        std::vector<std::string> modules;
        std::vector<std::string> events;
        std::vector<std::string> sourceModules;
        std::vector<std::string> destModules;
        std::vector<std::string> copyMovePolicies;
        std::vector<uint64_t> headerLifetimes;
        std::vector<uint64_t> headerOwnerships;
        std::vector<uint64_t> cycles;
        std::vector<uint64_t> tids;
        std::vector<uint64_t> contextIds;
        std::vector<uint64_t> seqNums;
        std::vector<uint64_t> debugTids;
        std::vector<uint64_t> debugSeqNums;
        std::vector<uint64_t> debugTokenBits;
        std::vector<uint64_t> debugDescriptorIds;
        std::vector<uint64_t> debugModuleIds;
        std::vector<uint64_t> tokenBits;
        std::vector<uint64_t> epochs;
        std::vector<uint64_t> descriptorIds;
        std::vector<uint64_t> statuses;
        std::vector<uint64_t> errors;
        std::vector<uint64_t> payloadBytes;
        std::vector<uint64_t> payloadDigests;
        std::vector<uint64_t> retryReasons;
        std::vector<uint64_t> stallReasons;
        std::vector<uint64_t> queueDepths;
        std::vector<uint64_t> previewBytes;
        schemaVersions.reserve(queue.size());
        seqs.reserve(queue.size());
        modules.reserve(queue.size());
        events.reserve(queue.size());
        sourceModules.reserve(queue.size());
        destModules.reserve(queue.size());
        copyMovePolicies.reserve(queue.size());
        headerLifetimes.reserve(queue.size());
        headerOwnerships.reserve(queue.size());
        cycles.reserve(queue.size());
        tids.reserve(queue.size());
        contextIds.reserve(queue.size());
        seqNums.reserve(queue.size());
        debugTids.reserve(queue.size());
        debugSeqNums.reserve(queue.size());
        debugTokenBits.reserve(queue.size());
        debugDescriptorIds.reserve(queue.size());
        debugModuleIds.reserve(queue.size());
        tokenBits.reserve(queue.size());
        epochs.reserve(queue.size());
        descriptorIds.reserve(queue.size());
        statuses.reserve(queue.size());
        errors.reserve(queue.size());
        payloadBytes.reserve(queue.size());
        payloadDigests.reserve(queue.size());
        retryReasons.reserve(queue.size());
        stallReasons.reserve(queue.size());
        queueDepths.reserve(queue.size());
        previewBytes.reserve(queue.size());
        for (const auto &record : queue) {
            schemaVersions.push_back(LpuTraceRecord::schemaVersion);
            seqs.push_back(record.traceSeq);
            modules.emplace_back(
                record.event.module ? record.event.module : "");
            events.emplace_back(record.event.event ? record.event.event : "");
            sourceModules.emplace_back(
                record.event.header.sourceModule ?
                record.event.header.sourceModule : "");
            destModules.emplace_back(
                record.event.header.destModule ?
                record.event.header.destModule : "");
            copyMovePolicies.emplace_back(
                record.event.header.copyMovePolicy ?
                record.event.header.copyMovePolicy : "");
            headerLifetimes.push_back(
                enumValue(record.event.header.lifetime));
            headerOwnerships.push_back(
                enumValue(record.event.header.ownership));
            cycles.push_back(record.event.cycle);
            tids.push_back(record.event.tid);
            contextIds.push_back(record.event.header.contextId);
            seqNums.push_back(record.event.seqNum);
            debugTids.push_back(record.event.debugId.tid);
            debugSeqNums.push_back(record.event.debugId.seqNum);
            debugTokenBits.push_back(record.event.debugId.tokenBits);
            debugDescriptorIds.push_back(record.event.debugId.descriptorId);
            debugModuleIds.push_back(record.event.debugId.moduleId);
            tokenBits.push_back(record.event.token.bits);
            epochs.push_back(record.event.epoch);
            descriptorIds.push_back(record.event.descriptorId);
            statuses.push_back(enumValue(record.event.status));
            errors.push_back(enumValue(record.event.error));
            payloadBytes.push_back(record.event.payloadBytes);
            payloadDigests.push_back(record.event.payloadDigest);
            retryReasons.push_back(record.event.retryReason);
            stallReasons.push_back(record.event.stallReason);
            queueDepths.push_back(record.event.queueDepth);
            previewBytes.push_back(record.payloadPreviewBytes);
        }
        arrayParamOut(cp, "lpuTraceQueuedSchema", schemaVersions);
        arrayParamOut(cp, "lpuTraceQueuedSeq", seqs);
        arrayParamOut(cp, "lpuTraceQueuedModule", modules);
        arrayParamOut(cp, "lpuTraceQueuedEvent", events);
        arrayParamOut(cp, "lpuTraceQueuedSourceModule", sourceModules);
        arrayParamOut(cp, "lpuTraceQueuedDestModule", destModules);
        arrayParamOut(cp, "lpuTraceQueuedCopyMovePolicy", copyMovePolicies);
        arrayParamOut(cp, "lpuTraceQueuedHeaderLifetime", headerLifetimes);
        arrayParamOut(cp, "lpuTraceQueuedHeaderOwnership", headerOwnerships);
        arrayParamOut(cp, "lpuTraceQueuedCycle", cycles);
        arrayParamOut(cp, "lpuTraceQueuedTid", tids);
        arrayParamOut(cp, "lpuTraceQueuedContextId", contextIds);
        arrayParamOut(cp, "lpuTraceQueuedSeqNum", seqNums);
        arrayParamOut(cp, "lpuTraceQueuedDebugTid", debugTids);
        arrayParamOut(cp, "lpuTraceQueuedDebugSeqNum", debugSeqNums);
        arrayParamOut(cp, "lpuTraceQueuedDebugTokenBits", debugTokenBits);
        arrayParamOut(
            cp, "lpuTraceQueuedDebugDescriptorId", debugDescriptorIds);
        arrayParamOut(cp, "lpuTraceQueuedDebugModuleId", debugModuleIds);
        arrayParamOut(cp, "lpuTraceQueuedTokenBits", tokenBits);
        arrayParamOut(cp, "lpuTraceQueuedEpoch", epochs);
        arrayParamOut(cp, "lpuTraceQueuedDescriptorId", descriptorIds);
        arrayParamOut(cp, "lpuTraceQueuedStatus", statuses);
        arrayParamOut(cp, "lpuTraceQueuedError", errors);
        arrayParamOut(cp, "lpuTraceQueuedPayloadBytes", payloadBytes);
        arrayParamOut(cp, "lpuTraceQueuedPayloadDigest", payloadDigests);
        arrayParamOut(cp, "lpuTraceQueuedRetryReason", retryReasons);
        arrayParamOut(cp, "lpuTraceQueuedStallReason", stallReasons);
        arrayParamOut(cp, "lpuTraceQueuedQueueDepth", queueDepths);
        arrayParamOut(cp, "lpuTraceQueuedPreviewBytes", previewBytes);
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
    restoredStrings.clear();
    if (queuedRecords != 0) {
        std::vector<uint64_t> schemaVersions;
        std::vector<uint64_t> seqs;
        std::vector<std::string> modules;
        std::vector<std::string> events;
        std::vector<std::string> sourceModules;
        std::vector<std::string> destModules;
        std::vector<std::string> copyMovePolicies;
        std::vector<uint64_t> headerLifetimes;
        std::vector<uint64_t> headerOwnerships;
        std::vector<uint64_t> cycles;
        std::vector<uint64_t> tids;
        std::vector<uint64_t> contextIds;
        std::vector<uint64_t> seqNums;
        std::vector<uint64_t> debugTids;
        std::vector<uint64_t> debugSeqNums;
        std::vector<uint64_t> debugTokenBits;
        std::vector<uint64_t> debugDescriptorIds;
        std::vector<uint64_t> debugModuleIds;
        std::vector<uint64_t> tokenBits;
        std::vector<uint64_t> epochs;
        std::vector<uint64_t> descriptorIds;
        std::vector<uint64_t> statuses;
        std::vector<uint64_t> errors;
        std::vector<uint64_t> payloadBytes;
        std::vector<uint64_t> payloadDigests;
        std::vector<uint64_t> retryReasons;
        std::vector<uint64_t> stallReasons;
        std::vector<uint64_t> queueDepths;
        std::vector<uint64_t> previewBytes;
        arrayParamIn(cp, "lpuTraceQueuedSchema", schemaVersions);
        arrayParamIn(cp, "lpuTraceQueuedSeq", seqs);
        arrayParamIn(cp, "lpuTraceQueuedModule", modules);
        arrayParamIn(cp, "lpuTraceQueuedEvent", events);
        arrayParamIn(cp, "lpuTraceQueuedSourceModule", sourceModules);
        arrayParamIn(cp, "lpuTraceQueuedDestModule", destModules);
        arrayParamIn(cp, "lpuTraceQueuedCopyMovePolicy", copyMovePolicies);
        arrayParamIn(cp, "lpuTraceQueuedHeaderLifetime", headerLifetimes);
        arrayParamIn(cp, "lpuTraceQueuedHeaderOwnership", headerOwnerships);
        arrayParamIn(cp, "lpuTraceQueuedCycle", cycles);
        arrayParamIn(cp, "lpuTraceQueuedTid", tids);
        arrayParamIn(cp, "lpuTraceQueuedContextId", contextIds);
        arrayParamIn(cp, "lpuTraceQueuedSeqNum", seqNums);
        arrayParamIn(cp, "lpuTraceQueuedDebugTid", debugTids);
        arrayParamIn(cp, "lpuTraceQueuedDebugSeqNum", debugSeqNums);
        arrayParamIn(cp, "lpuTraceQueuedDebugTokenBits", debugTokenBits);
        arrayParamIn(
            cp, "lpuTraceQueuedDebugDescriptorId", debugDescriptorIds);
        arrayParamIn(cp, "lpuTraceQueuedDebugModuleId", debugModuleIds);
        arrayParamIn(cp, "lpuTraceQueuedTokenBits", tokenBits);
        arrayParamIn(cp, "lpuTraceQueuedEpoch", epochs);
        arrayParamIn(cp, "lpuTraceQueuedDescriptorId", descriptorIds);
        arrayParamIn(cp, "lpuTraceQueuedStatus", statuses);
        arrayParamIn(cp, "lpuTraceQueuedError", errors);
        arrayParamIn(cp, "lpuTraceQueuedPayloadBytes", payloadBytes);
        arrayParamIn(cp, "lpuTraceQueuedPayloadDigest", payloadDigests);
        arrayParamIn(cp, "lpuTraceQueuedRetryReason", retryReasons);
        arrayParamIn(cp, "lpuTraceQueuedStallReason", stallReasons);
        arrayParamIn(cp, "lpuTraceQueuedQueueDepth", queueDepths);
        arrayParamIn(cp, "lpuTraceQueuedPreviewBytes", previewBytes);
        fatal_if(schemaVersions.size() != queuedRecords ||
                 seqs.size() != queuedRecords ||
                 modules.size() != queuedRecords ||
                 events.size() != queuedRecords ||
                 sourceModules.size() != queuedRecords ||
                 destModules.size() != queuedRecords ||
                 copyMovePolicies.size() != queuedRecords ||
                 headerLifetimes.size() != queuedRecords ||
                 headerOwnerships.size() != queuedRecords ||
                 cycles.size() != queuedRecords ||
                 tids.size() != queuedRecords ||
                 contextIds.size() != queuedRecords ||
                 seqNums.size() != queuedRecords ||
                 debugTids.size() != queuedRecords ||
                 debugSeqNums.size() != queuedRecords ||
                 debugTokenBits.size() != queuedRecords ||
                 debugDescriptorIds.size() != queuedRecords ||
                 debugModuleIds.size() != queuedRecords ||
                 tokenBits.size() != queuedRecords ||
                 epochs.size() != queuedRecords ||
                 descriptorIds.size() != queuedRecords ||
                 statuses.size() != queuedRecords ||
                 errors.size() != queuedRecords ||
                 payloadBytes.size() != queuedRecords ||
                 payloadDigests.size() != queuedRecords ||
                 retryReasons.size() != queuedRecords ||
                 stallReasons.size() != queuedRecords ||
                 queueDepths.size() != queuedRecords ||
                 previewBytes.size() != queuedRecords,
                 "LPU trace checkpoint queued arrays have inconsistent "
                 "sizes\n");
        for (uint64_t index = 0; index < queuedRecords; ++index) {
            const uint64_t version = schemaVersions[index];
            fatal_if(version > LpuTraceRecord::schemaVersion,
                     "LPU trace checkpoint schema %llu is newer than %u\n",
                     static_cast<unsigned long long>(version),
                     LpuTraceRecord::schemaVersion);
            restoredStrings.push_back({
                modules[index],
                events[index],
                sourceModules[index],
                destModules[index],
                copyMovePolicies[index],
            });
            LpuTraceRecord record;
            record.traceSeq = seqs[index];
            auto &event = record.event;
            auto &header = event.header;
            header.lifetime =
                enumFromValue<PayloadLifetime>(headerLifetimes[index]);
            header.ownership =
                enumFromValue<PayloadOwnership>(headerOwnerships[index]);
            header.tid = tids[index];
            header.contextId = contextIds[index];
            header.seqNum = seqNums[index];
            header.debugId.tid = debugTids[index];
            header.debugId.seqNum = debugSeqNums[index];
            header.debugId.tokenBits = debugTokenBits[index];
            header.debugId.descriptorId = debugDescriptorIds[index];
            header.debugId.moduleId =
                static_cast<uint32_t>(debugModuleIds[index]);
            event.cycle = cycles[index];
            event.tid = tids[index];
            event.seqNum = seqNums[index];
            event.debugId = header.debugId;
            event.token.bits = tokenBits[index];
            event.epoch = static_cast<uint32_t>(epochs[index]);
            event.descriptorId = descriptorIds[index];
            event.status = enumFromValue<LpuStatus>(statuses[index]);
            event.error = enumFromValue<LpuErrorCode>(errors[index]);
            event.payloadBytes = payloadBytes[index];
            event.payloadDigest = payloadDigests[index];
            event.retryReason = static_cast<uint16_t>(retryReasons[index]);
            event.stallReason = static_cast<uint16_t>(stallReasons[index]);
            event.queueDepth = static_cast<uint32_t>(queueDepths[index]);
            record.payloadPreviewBytes =
                static_cast<uint8_t>(previewBytes[index]);
            bindRestoredStrings(record, restoredStrings.back());
            fatal_if(!validateRecord(record),
                     "LPU trace checkpoint restored invalid queued record\n");
            queue.push_back(record);
        }
    }

    nextTraceSeq = traceSeq;
    emittedRecords = emitted;
    droppedRecords = dropped;
    csvDropped = csvDrop;
    jsonDropped = jsonDrop;
}

} // namespace gem5::lpu
