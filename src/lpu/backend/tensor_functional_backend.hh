#ifndef __LPU_BACKEND_TENSOR_FUNCTIONAL_BACKEND_HH__
#define __LPU_BACKEND_TENSOR_FUNCTIONAL_BACKEND_HH__

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "lpu/backend/tensor_dtype.hh"
#include "lpu/common/LpuTypes.hh"
#include "lpu/ldst/vrf_access_if.hh"
#include "lpu/sched/TensorScheduler.hh"
#include "lpu/state/token.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

struct BytePayload512
{
    std::array<uint8_t, 512> data = {};
};

struct BytePayload1024
{
    std::array<uint8_t, 1024> data = {};
};

enum class FunctionalBackendMode : uint8_t
{
    NullCompileSmoke,
    DeterministicReference,
    ExternalCollaborator
};

enum class FunctionalStatusCode : uint8_t
{
    Ok,
    Unsupported,
    InvalidPayload,
    NumericFailure,
    AdapterFailure,
    Timeout
};

enum class DotKind : uint8_t
{
    BF16,
    FP16
};

enum class MmaAccMode : uint8_t
{
    Overwrite,
    Accumulate,
    RowScaleAccumulate
};

struct FunctionalStatus
{
    FunctionalStatusCode code = FunctionalStatusCode::Ok;
    LpuErrorCode error = LpuErrorCode::None;
    std::string detail;

    bool ok() const { return code == FunctionalStatusCode::Ok; }
};

struct BackendCaps
{
    bool deterministic = true;
    bool supportsMma = true;
    bool supportsTcp = true;
    bool supportsLdst = true;
    uint32_t abiVersion = 1;
    uint64_t capabilityHash = 0;
};

struct GoldenCompareConfig
{
    bool enabled = false;
    bool strict = false;
    uint32_t maxMismatchRecords = 8;
};

struct GoldenCompareRecord
{
    bool compared = false;
    bool matched = true;
    uint32_t mismatchCount = 0;
    uint32_t firstMismatch = 0;
    uint8_t expected = 0;
    uint8_t actual = 0;
};

struct MicrotileIndex
{
    uint16_t m = 0;
    uint16_t n = 0;
    uint16_t k = 0;
};

struct MmaFunctionalRequest
{
    LpuReqHeader header;
    Token token;
    uint16_t shapeId = 0;
    MicrotileIndex microtile;
    DotKind dotKind = DotKind::BF16;
    MmaAccMode accMode = MmaAccMode::Overwrite;
    TensorDataType aDtype = TensorDataType::BF16;
    TensorDataType bDtype = TensorDataType::BF16;
    TensorDataType accDtype = TensorDataType::FP32;
    BytePayload512 aBytes;
    BytePayload512 bBytes;
    BytePayload1024 cOrDInitialBytes;
    std::vector<uint8_t> rowScaleBytes;
    RoundingMode rounding = RoundingMode::Rne;
    DebugId debugId;
};

struct MmaFunctionalResponse
{
    LpuRespHeader header;
    FunctionalStatus status;
    BytePayload1024 dResultBytes;
    PayloadOwnership ownership = PayloadOwnership::MovedBytes;
    GoldenCompareRecord compare;
};

struct TcpFunctionalRequest
{
    LpuReqHeader header;
    TcpDescriptorSnapshot desc;
    std::vector<uint8_t> sourceBytes;
    DebugId debugId;
};

struct TcpFunctionalResponse
{
    LpuRespHeader header;
    FunctionalStatus status;
    std::vector<uint8_t> destBytes;
    PayloadOwnership ownership = PayloadOwnership::MovedBytes;
};

struct LdstFunctionalRequest
{
    LpuReqHeader header;
    LdstQueueEntry::DescriptorSnapshot desc;
    VrfPayloadSchema schema;
    std::vector<uint8_t> sourceBytes;
    DebugId debugId;
};

struct LdstFunctionalResponse
{
    LpuRespHeader header;
    FunctionalStatus status;
    VrfPayloadSchema schema;
    std::vector<uint8_t> destBytes;
    PayloadOwnership ownership = PayloadOwnership::MovedBytes;
    GoldenCompareRecord compare;
};

struct FunctionalCompareRequest
{
    enum class Op : uint8_t
    {
        Mma,
        Tcp,
        Ldst
    };

    LpuReqHeader header;
    Op op = Op::Mma;
    DebugId debugId;
    std::vector<uint8_t> referenceBytes;
    std::vector<uint8_t> candidateBytes;
    GoldenCompareConfig policy;
};

struct FunctionalCompareResponse
{
    LpuRespHeader header;
    FunctionalStatus status;
    std::vector<uint8_t> resultBytes;
};

class TensorFunctionalBackend
{
  public:
    virtual ~TensorFunctionalBackend() = default;

    virtual BackendCaps caps() const = 0;
    virtual FunctionalStatus runMma(
        const MmaFunctionalRequest &req,
        MmaFunctionalResponse &resp) = 0;
    virtual FunctionalStatus runTcp(
        const TcpFunctionalRequest &req,
        TcpFunctionalResponse &resp) = 0;
    virtual FunctionalStatus runLdst(
        const LdstFunctionalRequest &req,
        LdstFunctionalResponse &resp) = 0;
    virtual GoldenCompareRecord compareGolden(
        const FunctionalCompareRequest &req,
        const FunctionalCompareResponse &resp) = 0;
    virtual void serialize(CheckpointOut &cp) const = 0;
    virtual void unserialize(CheckpointIn &cp) = 0;
};

FunctionalStatus functionalOk();
FunctionalStatus functionalError(
    FunctionalStatusCode code, LpuErrorCode error, const std::string &detail);

} // namespace gem5::lpu

#endif // __LPU_BACKEND_TENSOR_FUNCTIONAL_BACKEND_HH__
