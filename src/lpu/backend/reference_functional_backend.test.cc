#include "lpu/backend/reference_functional_backend.hh"

#include <cmath>
#include <vector>

#include <gtest/gtest.h>

namespace gem5::lpu
{
namespace
{

uint32_t
readLe32(const uint8_t *ptr)
{
    return static_cast<uint32_t>(ptr[0]) |
        (static_cast<uint32_t>(ptr[1]) << 8) |
        (static_cast<uint32_t>(ptr[2]) << 16) |
        (static_cast<uint32_t>(ptr[3]) << 24);
}

void
writeLe16(uint8_t *ptr, uint16_t value)
{
    ptr[0] = static_cast<uint8_t>(value & 0xffU);
    ptr[1] = static_cast<uint8_t>((value >> 8) & 0xffU);
}

void
writeLe32(uint8_t *ptr, uint32_t value)
{
    ptr[0] = static_cast<uint8_t>(value & 0xffU);
    ptr[1] = static_cast<uint8_t>((value >> 8) & 0xffU);
    ptr[2] = static_cast<uint8_t>((value >> 16) & 0xffU);
    ptr[3] = static_cast<uint8_t>((value >> 24) & 0xffU);
}

void
writeFp32(uint8_t *ptr, float value)
{
    writeLe32(ptr, floatToBits(value));
}

float
readFp32(const uint8_t *ptr)
{
    return bitsToFloat(readLe32(ptr));
}

LpuReqHeader
header()
{
    LpuReqHeader req;
    req.sourceModule = "BackendTest";
    req.destModule = "ReferenceFunctionalBackend";
    req.ownership = PayloadOwnership::CopiedBytes;
    req.lifetime = PayloadLifetime::UntilTerminal;
    req.debugId.tokenBits = 0x10;
    return req;
}

Token
token(uint16_t id)
{
    return Token{encodeToken(TokenBits{CompletionEngine::Mma, id, 1, 0, 0})};
}

MmaFunctionalRequest
bf16MmaReq(float a_value, float b_value, float c_value = 0.0f,
           MmaAccMode acc_mode = MmaAccMode::Overwrite)
{
    MmaFunctionalRequest req;
    req.header = header();
    req.token = token(1);
    req.shapeId = 1;
    req.dotKind = DotKind::BF16;
    req.accMode = acc_mode;
    req.aDtype = TensorDataType::BF16;
    req.bDtype = TensorDataType::BF16;
    req.accDtype = TensorDataType::FP32;
    const auto a_bits = floatToBf16Bits(a_value, RoundingMode::Rne);
    const auto b_bits = floatToBf16Bits(b_value, RoundingMode::Rne);
    for (uint16_t i = 0; i < 256; ++i) {
        writeLe16(&req.aBytes.data[i * 2], a_bits);
        writeLe16(&req.bBytes.data[i * 2], b_bits);
        writeFp32(&req.cOrDInitialBytes.data[i * 4], c_value);
    }
    return req;
}

MmaFunctionalRequest
fp16MmaReq()
{
    MmaFunctionalRequest req;
    req.header = header();
    req.token = token(2);
    req.shapeId = 2;
    req.dotKind = DotKind::FP16;
    req.accMode = MmaAccMode::Overwrite;
    req.aDtype = TensorDataType::FP16;
    req.bDtype = TensorDataType::FP16;
    req.accDtype = TensorDataType::FP32;
    const auto one = floatToFp16Bits(1.0f, RoundingMode::Rne);
    const auto half = floatToFp16Bits(0.5f, RoundingMode::Rne);
    for (uint16_t i = 0; i < 256; ++i) {
        writeLe16(&req.aBytes.data[i * 2], one);
        writeLe16(&req.bBytes.data[i * 2], half);
    }
    return req;
}

} // namespace

TEST(TensorDTypeTest, Bf16ConversionExact)
{
    EXPECT_EQ(floatToBf16Bits(1.0f, RoundingMode::Rne), 0x3f80);
    EXPECT_EQ(floatToBf16Bits(-2.0f, RoundingMode::Rne), 0xc000);
    EXPECT_EQ(floatToBits(bf16BitsToFloat(0x3fc0)), 0x3fc00000U);
}

TEST(TensorDTypeTest, Fp16ConversionFixtures)
{
    EXPECT_EQ(floatToFp16Bits(1.0f, RoundingMode::Rne), 0x3c00);
    EXPECT_EQ(floatToFp16Bits(-2.0f, RoundingMode::Rne), 0xc000);
    EXPECT_EQ(floatToFp16Bits(65504.0f, RoundingMode::Rne), 0x7bff);
    EXPECT_EQ(floatToBits(fp16BitsToFloat(0x3c00)), floatToBits(1.0f));
    EXPECT_EQ(floatToBits(fp16BitsToFloat(0x3800)), floatToBits(0.5f));
}

TEST(ReferenceFunctionalBackendTest, Bf16MicrotileSchemaAndMath)
{
    ReferenceFunctionalBackend backend;
    auto req = bf16MmaReq(1.0f, 2.0f);
    MmaFunctionalResponse resp;

    const auto status = backend.runMma(req, resp);

    ASSERT_TRUE(status.ok());
    EXPECT_EQ(resp.ownership, PayloadOwnership::MovedBytes);
    EXPECT_EQ(resp.dResultBytes.data.size(), 1024);
    EXPECT_EQ(readFp32(&resp.dResultBytes.data[0]), 32.0f);
    EXPECT_EQ(readFp32(&resp.dResultBytes.data[15 * 16 * 4 + 15 * 4]),
              32.0f);
    EXPECT_EQ(backend.mmaCalls(), 1);
}

TEST(ReferenceFunctionalBackendTest, Fp16MicrotileDeterministic)
{
    ReferenceFunctionalBackend backend;
    auto req = fp16MmaReq();
    MmaFunctionalResponse first;
    MmaFunctionalResponse second;

    ASSERT_TRUE(backend.runMma(req, first).ok());
    ASSERT_TRUE(backend.runMma(req, second).ok());

    EXPECT_EQ(first.dResultBytes.data, second.dResultBytes.data);
    EXPECT_EQ(readFp32(&first.dResultBytes.data[0]), 8.0f);
}

TEST(ReferenceFunctionalBackendTest, RowScaleAccumulateReference)
{
    ReferenceFunctionalBackend backend;
    auto req = bf16MmaReq(1.0f, 1.0f, 4.0f,
                          MmaAccMode::RowScaleAccumulate);
    req.rowScaleBytes.resize(16 * 4);
    for (uint16_t row = 0; row < 16; ++row) {
        writeFp32(&req.rowScaleBytes[row * 4], static_cast<float>(row));
    }
    MmaFunctionalResponse resp;

    ASSERT_TRUE(backend.runMma(req, resp).ok());

    EXPECT_EQ(readFp32(&resp.dResultBytes.data[0]), 16.0f);
    EXPECT_EQ(readFp32(&resp.dResultBytes.data[3 * 16 * 4]), 28.0f);
}

TEST(ReferenceFunctionalBackendTest, RejectsUnsupportedLowPrecisionTuple)
{
    ReferenceFunctionalBackend backend;
    auto req = bf16MmaReq(1.0f, 1.0f);
    req.aDtype = TensorDataType::U8;
    MmaFunctionalResponse resp;

    const auto status = backend.runMma(req, resp);

    EXPECT_EQ(status.code, FunctionalStatusCode::Unsupported);
    EXPECT_EQ(status.error, LpuErrorCode::UnsupportedShape);
    EXPECT_EQ(resp.header.status, LpuStatus::DoneErr);
}

TEST(ReferenceFunctionalBackendTest, TcpAndLdstHelpersReturnOwnedBytes)
{
    ReferenceFunctionalBackend backend;
    TcpFunctionalRequest tcp_req;
    tcp_req.header = header();
    tcp_req.sourceBytes = {0x10, 0x11, 0x12};
    TcpFunctionalResponse tcp_resp;
    ASSERT_TRUE(backend.runTcp(tcp_req, tcp_resp).ok());
    EXPECT_EQ(tcp_resp.destBytes, tcp_req.sourceBytes);
    EXPECT_EQ(tcp_resp.ownership, PayloadOwnership::MovedBytes);

    LdstFunctionalRequest ldst_req;
    ldst_req.header = header();
    ldst_req.schema.elemCount = 4;
    ldst_req.sourceBytes = {0x20, 0x21, 0x22, 0x23};
    LdstFunctionalResponse ldst_resp;
    ASSERT_TRUE(backend.runLdst(ldst_req, ldst_resp).ok());
    EXPECT_EQ(ldst_resp.destBytes, ldst_req.sourceBytes);
    EXPECT_EQ(ldst_resp.schema.elemCount, ldst_req.schema.elemCount);
}

TEST(ReferenceFunctionalBackendTest, GoldenMismatchRecord)
{
    GoldenCompareConfig config;
    config.enabled = true;
    ReferenceFunctionalBackend backend(
        FunctionalBackendMode::DeterministicReference, config);
    FunctionalCompareRequest req;
    req.policy.enabled = true;
    req.referenceBytes = {1, 2, 3};
    req.candidateBytes = {1, 9, 3, 4};
    FunctionalCompareResponse resp;

    const auto record = backend.compareGolden(req, resp);

    EXPECT_TRUE(record.compared);
    EXPECT_FALSE(record.matched);
    EXPECT_EQ(record.mismatchCount, 2);
    EXPECT_EQ(record.firstMismatch, 1);
    EXPECT_EQ(record.expected, 2);
    EXPECT_EQ(record.actual, 9);
    EXPECT_EQ(backend.goldenCompares(), 1);
    EXPECT_EQ(backend.goldenMismatches(), 1);
}

} // namespace gem5::lpu
