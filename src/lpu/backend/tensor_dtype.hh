#ifndef __LPU_BACKEND_TENSOR_DTYPE_HH__
#define __LPU_BACKEND_TENSOR_DTYPE_HH__

#include <cstdint>

namespace gem5::lpu
{

enum class TensorDataType : uint8_t
{
    U8,
    U16,
    U32,
    U64,
    BF16,
    FP16,
    FP32
};

enum class RoundingMode : uint8_t
{
    Rne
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

float bf16BitsToFloat(uint16_t bits);
float fp16BitsToFloat(uint16_t bits);
uint16_t floatToBf16Bits(float value, RoundingMode rounding);
uint16_t floatToFp16Bits(float value, RoundingMode rounding);
uint32_t floatToBits(float value);
float bitsToFloat(uint32_t bits);

} // namespace gem5::lpu

#endif // __LPU_BACKEND_TENSOR_DTYPE_HH__
