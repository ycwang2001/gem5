#include "lpu/backend/tensor_dtype.hh"

#include <cstring>
#include <limits>

namespace gem5::lpu
{

namespace
{

constexpr uint32_t signMask32 = 0x80000000U;
constexpr uint32_t expMask32 = 0x7f800000U;
constexpr uint32_t fracMask32 = 0x007fffffU;

uint16_t
roundMantissaRne(uint32_t value, unsigned shift)
{
    const uint32_t truncated = value >> shift;
    const uint32_t mask = (1U << shift) - 1U;
    const uint32_t remainder = value & mask;
    const uint32_t halfway = 1U << (shift - 1);
    const bool round_up = remainder > halfway ||
        (remainder == halfway && (truncated & 1U) != 0);
    return static_cast<uint16_t>(truncated + (round_up ? 1U : 0U));
}

} // namespace

uint32_t
floatToBits(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float
bitsToFloat(uint32_t bits)
{
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

float
bf16BitsToFloat(uint16_t bits)
{
    return bitsToFloat(static_cast<uint32_t>(bits) << 16);
}

uint16_t
floatToBf16Bits(float value, RoundingMode rounding)
{
    (void)rounding;
    const uint32_t bits = floatToBits(value);
    const uint32_t lsb = (bits >> 16) & 1U;
    const uint32_t rounded = bits + 0x7fffU + lsb;
    return static_cast<uint16_t>(rounded >> 16);
}

float
fp16BitsToFloat(uint16_t bits)
{
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000U) << 16;
    uint32_t exp = (bits >> 10) & 0x1fU;
    uint32_t frac = bits & 0x03ffU;

    if (exp == 0) {
        if (frac == 0) {
            return bitsToFloat(sign);
        }
        int shift = 0;
        while ((frac & 0x0400U) == 0) {
            frac <<= 1;
            ++shift;
        }
        frac &= 0x03ffU;
        exp = static_cast<uint32_t>(127 - 15 - shift);
        return bitsToFloat(sign | (exp << 23) | (frac << 13));
    }

    if (exp == 0x1fU) {
        return bitsToFloat(sign | expMask32 | (frac << 13));
    }

    exp = exp + (127 - 15);
    return bitsToFloat(sign | (exp << 23) | (frac << 13));
}

uint16_t
floatToFp16Bits(float value, RoundingMode rounding)
{
    (void)rounding;
    const uint32_t bits = floatToBits(value);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000U);
    const int exp = static_cast<int>((bits & expMask32) >> 23) - 127;
    const uint32_t frac = bits & fracMask32;

    if ((bits & expMask32) == expMask32) {
        if (frac == 0) {
            return sign | 0x7c00U;
        }
        return sign | 0x7c00U | static_cast<uint16_t>(frac >> 13) | 1U;
    }

    if (exp > 15) {
        return sign | 0x7c00U;
    }

    if (exp >= -14) {
        const uint32_t half_exp = static_cast<uint32_t>(exp + 15);
        const uint16_t half_frac = roundMantissaRne(frac, 13);
        if (half_frac == 0x400U) {
            return sign | static_cast<uint16_t>((half_exp + 1U) << 10);
        }
        return sign | static_cast<uint16_t>(half_exp << 10) | half_frac;
    }

    if (exp < -24) {
        return sign;
    }

    const uint32_t mantissa = frac | 0x00800000U;
    const unsigned shift = static_cast<unsigned>(-exp - 1);
    return sign | roundMantissaRne(mantissa, shift + 13);
}

} // namespace gem5::lpu
