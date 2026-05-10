#include "lpu/backend/reference_functional_backend.hh"

#include <algorithm>
#include <cstring>

#include "sim/serialize.hh"

namespace gem5::lpu
{

namespace
{

constexpr uint16_t microtileM = 16;
constexpr uint16_t microtileN = 16;
constexpr uint16_t microtileK = 16;
constexpr uint16_t elementBytes = 2;
constexpr uint16_t fp32Bytes = 4;

uint16_t
readLe16(const uint8_t *ptr)
{
    return static_cast<uint16_t>(ptr[0]) |
        (static_cast<uint16_t>(ptr[1]) << 8);
}

uint32_t
readLe32(const uint8_t *ptr)
{
    return static_cast<uint32_t>(ptr[0]) |
        (static_cast<uint32_t>(ptr[1]) << 8) |
        (static_cast<uint32_t>(ptr[2]) << 16) |
        (static_cast<uint32_t>(ptr[3]) << 24);
}

void
writeLe32(uint8_t *ptr, uint32_t value)
{
    ptr[0] = static_cast<uint8_t>(value & 0xffU);
    ptr[1] = static_cast<uint8_t>((value >> 8) & 0xffU);
    ptr[2] = static_cast<uint8_t>((value >> 16) & 0xffU);
    ptr[3] = static_cast<uint8_t>((value >> 24) & 0xffU);
}

float
readFp32(const uint8_t *ptr)
{
    return bitsToFloat(readLe32(ptr));
}

void
writeFp32(uint8_t *ptr, float value)
{
    writeLe32(ptr, floatToBits(value));
}

float
inputElement(
    const BytePayload512 &payload, TensorDataType dtype, uint16_t row,
    uint16_t col)
{
    const auto offset = (row * microtileK + col) * elementBytes;
    const auto bits = readLe16(&payload.data[offset]);
    if (dtype == TensorDataType::BF16) {
        return bf16BitsToFloat(bits);
    }
    if (dtype == TensorDataType::FP16) {
        return fp16BitsToFloat(bits);
    }
    return 0.0f;
}

FunctionalStatus
validateMmaReq(const MmaFunctionalRequest &req)
{
    if (req.accDtype != TensorDataType::FP32) {
        return functionalError(
            FunctionalStatusCode::Unsupported,
            LpuErrorCode::UnsupportedShape,
            "MMA reference backend only supports FP32 accumulator payloads");
    }
    if (req.dotKind == DotKind::BF16 &&
        (req.aDtype != TensorDataType::BF16 ||
         req.bDtype != TensorDataType::BF16)) {
        return functionalError(
            FunctionalStatusCode::Unsupported,
            LpuErrorCode::UnsupportedShape,
            "BF16 dot kind requires BF16 A and B payloads");
    }
    if (req.dotKind == DotKind::FP16 &&
        (req.aDtype != TensorDataType::FP16 ||
         req.bDtype != TensorDataType::FP16)) {
        return functionalError(
            FunctionalStatusCode::Unsupported,
            LpuErrorCode::UnsupportedShape,
            "FP16 dot kind requires FP16 A and B payloads");
    }
    if (req.accMode == MmaAccMode::RowScaleAccumulate &&
        req.rowScaleBytes.size() != microtileM * fp32Bytes) {
        return functionalError(
            FunctionalStatusCode::InvalidPayload,
            LpuErrorCode::InvalidDescriptor,
            "row-scale accumulate requires 16 FP32 alpha values");
    }
    return functionalOk();
}

void
prepareRespHeader(const LpuReqHeader &req_header, LpuRespHeader &resp_header,
                  const char *source)
{
    resp_header.sourceModule = source;
    resp_header.destModule = req_header.sourceModule;
    resp_header.lifetime = PayloadLifetime::UntilTerminal;
    resp_header.ownership = PayloadOwnership::MovedBytes;
    resp_header.copyMovePolicy = "move-functional-result";
    resp_header.tid = req_header.tid;
    resp_header.contextId = req_header.contextId;
    resp_header.seqNum = req_header.seqNum;
    resp_header.debugId = req_header.debugId;
    resp_header.status = LpuStatus::DoneOk;
    resp_header.error = LpuErrorCode::None;
}

uint64_t
capabilityHash()
{
    uint64_t hash = 0xcbf29ce484222325ULL;
    auto mix = [&hash](uint64_t value) {
        hash ^= value;
        hash *= 0x100000001b3ULL;
    };
    mix(static_cast<uint64_t>(FunctionalBackendMode::DeterministicReference));
    mix(static_cast<uint64_t>(DotKind::BF16));
    mix(static_cast<uint64_t>(DotKind::FP16));
    mix(microtileM);
    mix(microtileN);
    mix(microtileK);
    return hash;
}

} // namespace

ReferenceFunctionalBackend::ReferenceFunctionalBackend(
    FunctionalBackendMode backend_mode, GoldenCompareConfig compare_config)
    : mode(backend_mode), compareConfig(compare_config)
{
    backendCaps.deterministic =
        mode == FunctionalBackendMode::DeterministicReference;
    backendCaps.supportsMma = mode != FunctionalBackendMode::NullCompileSmoke;
    backendCaps.supportsTcp = mode != FunctionalBackendMode::NullCompileSmoke;
    backendCaps.supportsLdst = mode != FunctionalBackendMode::NullCompileSmoke;
    backendCaps.abiVersion = 1;
    backendCaps.capabilityHash = capabilityHash();
}

BackendCaps
ReferenceFunctionalBackend::caps() const
{
    return backendCaps;
}

FunctionalStatus
ReferenceFunctionalBackend::runMma(
    const MmaFunctionalRequest &req, MmaFunctionalResponse &resp)
{
    resp = {};
    prepareRespHeader(req.header, resp.header, "ReferenceFunctionalBackend");
    resp.ownership = PayloadOwnership::MovedBytes;

    ++stats.mmaCalls;
    stats.bytesIn += req.aBytes.data.size() + req.bBytes.data.size() +
        req.cOrDInitialBytes.data.size() + req.rowScaleBytes.size();
    if (backendCaps.deterministic) {
        ++stats.deterministicModeCalls;
    }

    if (mode == FunctionalBackendMode::NullCompileSmoke) {
        resp.status = functionalError(
            FunctionalStatusCode::Unsupported,
            LpuErrorCode::UnsupportedOpcode,
            "null compile-smoke backend cannot execute MMA");
        resp.header.status = LpuStatus::DoneErr;
        resp.header.error = resp.status.error;
        ++stats.failures;
        return resp.status;
    }

    resp.status = validateMmaReq(req);
    if (!resp.status.ok()) {
        resp.header.status = LpuStatus::DoneErr;
        resp.header.error = resp.status.error;
        ++stats.failures;
        return resp.status;
    }

    for (uint16_t m = 0; m < microtileM; ++m) {
        float alpha = 1.0f;
        if (req.accMode == MmaAccMode::RowScaleAccumulate) {
            alpha = readFp32(&req.rowScaleBytes[m * fp32Bytes]);
        }
        for (uint16_t n = 0; n < microtileN; ++n) {
            float sum = 0.0f;
            for (uint16_t k = 0; k < microtileK; ++k) {
                const float a = inputElement(req.aBytes, req.aDtype, m, k);
                const float b = inputElement(req.bBytes, req.bDtype, k, n);
                sum += a * b;
            }

            const auto out_offset = (m * microtileN + n) * fp32Bytes;
            if (req.accMode == MmaAccMode::Accumulate) {
                sum += readFp32(&req.cOrDInitialBytes.data[out_offset]);
            } else if (req.accMode == MmaAccMode::RowScaleAccumulate) {
                sum += readFp32(&req.cOrDInitialBytes.data[out_offset]) *
                    alpha;
            }
            writeFp32(&resp.dResultBytes.data[out_offset], sum);
        }
    }

    stats.bytesOut += resp.dResultBytes.data.size();
    return resp.status;
}

FunctionalStatus
ReferenceFunctionalBackend::runTcp(
    const TcpFunctionalRequest &req, TcpFunctionalResponse &resp)
{
    resp = {};
    prepareRespHeader(req.header, resp.header, "ReferenceFunctionalBackend");
    ++stats.tcpCalls;
    stats.bytesIn += req.sourceBytes.size();

    if (mode == FunctionalBackendMode::NullCompileSmoke) {
        resp.status = functionalError(
            FunctionalStatusCode::Unsupported,
            LpuErrorCode::UnsupportedOpcode,
            "null compile-smoke backend cannot execute TCP helper");
        resp.header.status = LpuStatus::DoneErr;
        resp.header.error = resp.status.error;
        ++stats.failures;
        return resp.status;
    }

    resp.status = functionalOk();
    resp.destBytes = req.sourceBytes;
    resp.ownership = PayloadOwnership::MovedBytes;
    stats.bytesOut += resp.destBytes.size();
    return resp.status;
}

FunctionalStatus
ReferenceFunctionalBackend::runLdst(
    const LdstFunctionalRequest &req, LdstFunctionalResponse &resp)
{
    resp = {};
    prepareRespHeader(req.header, resp.header, "ReferenceFunctionalBackend");
    ++stats.ldstCalls;
    stats.bytesIn += req.sourceBytes.size();

    if (mode == FunctionalBackendMode::NullCompileSmoke) {
        resp.status = functionalError(
            FunctionalStatusCode::Unsupported,
            LpuErrorCode::UnsupportedOpcode,
            "null compile-smoke backend cannot execute LDST helper");
        resp.header.status = LpuStatus::DoneErr;
        resp.header.error = resp.status.error;
        ++stats.failures;
        return resp.status;
    }

    resp.status = functionalOk();
    resp.schema = req.schema;
    resp.destBytes = req.sourceBytes;
    resp.ownership = PayloadOwnership::MovedBytes;
    stats.bytesOut += resp.destBytes.size();
    return resp.status;
}

GoldenCompareRecord
ReferenceFunctionalBackend::compareGolden(
    const FunctionalCompareRequest &req,
    const FunctionalCompareResponse &resp)
{
    (void)resp;
    GoldenCompareRecord record;
    record.compared = req.policy.enabled || compareConfig.enabled;
    if (!record.compared) {
        return record;
    }

    ++stats.goldenCompares;
    const auto common = std::min(req.referenceBytes.size(),
                                 req.candidateBytes.size());
    for (std::size_t i = 0; i < common; ++i) {
        if (req.referenceBytes[i] != req.candidateBytes[i]) {
            if (record.mismatchCount == 0) {
                record.firstMismatch = static_cast<uint32_t>(i);
                record.expected = req.referenceBytes[i];
                record.actual = req.candidateBytes[i];
            }
            ++record.mismatchCount;
        }
    }
    record.mismatchCount += static_cast<uint32_t>(
        req.referenceBytes.size() > req.candidateBytes.size() ?
        req.referenceBytes.size() - req.candidateBytes.size() :
        req.candidateBytes.size() - req.referenceBytes.size());
    record.matched = record.mismatchCount == 0;
    if (!record.matched) {
        ++stats.goldenMismatches;
    }
    return record;
}

void
ReferenceFunctionalBackend::serialize(CheckpointOut &cp) const
{
    const uint8_t mode_value = static_cast<uint8_t>(mode);
    const bool compare_enabled = compareConfig.enabled;
    const bool compare_strict = compareConfig.strict;
    paramOut(cp, "backendMode", mode_value);
    paramOut(cp, "backendAbiVersion", backendCaps.abiVersion);
    paramOut(cp, "backendCapabilityHash", backendCaps.capabilityHash);
    paramOut(cp, "backendCompareEnabled", compare_enabled);
    paramOut(cp, "backendCompareStrict", compare_strict);
    paramOut(cp, "backendCompareMaxMismatchRecords",
             compareConfig.maxMismatchRecords);
}

void
ReferenceFunctionalBackend::unserialize(CheckpointIn &cp)
{
    uint8_t mode_value = 0;
    uint32_t abi_version = 0;
    uint64_t restored_hash = 0;
    bool compare_enabled = false;
    bool compare_strict = false;
    uint32_t max_records = 0;
    paramIn(cp, "backendMode", mode_value);
    paramIn(cp, "backendAbiVersion", abi_version);
    paramIn(cp, "backendCapabilityHash", restored_hash);
    paramIn(cp, "backendCompareEnabled", compare_enabled);
    paramIn(cp, "backendCompareStrict", compare_strict);
    paramIn(cp, "backendCompareMaxMismatchRecords", max_records);

    fatal_if(abi_version != backendCaps.abiVersion ||
             restored_hash != backendCaps.capabilityHash,
             "ReferenceFunctionalBackend restore caps mismatch: "
             "abi=%u hash=%#llx expected abi=%u hash=%#llx\n",
             abi_version, static_cast<unsigned long long>(restored_hash),
             backendCaps.abiVersion,
             static_cast<unsigned long long>(backendCaps.capabilityHash));

    mode = static_cast<FunctionalBackendMode>(mode_value);
    compareConfig.enabled = compare_enabled;
    compareConfig.strict = compare_strict;
    compareConfig.maxMismatchRecords = max_records;
}

} // namespace gem5::lpu
