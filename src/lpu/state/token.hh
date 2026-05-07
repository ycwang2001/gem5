#ifndef __LPU_STATE_TOKEN_HH__
#define __LPU_STATE_TOKEN_HH__

#include <cstdint>

#include "lpu/common/LpuTypes.hh"

namespace gem5::lpu
{

enum class CompletionEngine : uint8_t
{
    Invalid = 0,
    Dma = 1,
    Tcp = 2,
    Mma = 3,
    Ldst = 4,
    Other = 255
};

struct Token
{
    uint64_t bits = 0;

    bool validBits() const { return bits != 0; }
};

struct TokenBits
{
    CompletionEngine engine = CompletionEngine::Invalid;
    uint16_t slot = 0;
    uint16_t epoch = 0;
    uint8_t flags = 0;
    uint16_t profileTag = 0;
};

inline uint64_t
encodeToken(const TokenBits &parts)
{
    return static_cast<uint64_t>(parts.engine) |
        (static_cast<uint64_t>(parts.slot) << 8) |
        (static_cast<uint64_t>(parts.epoch) << 24) |
        (static_cast<uint64_t>(parts.flags) << 40) |
        (static_cast<uint64_t>(parts.profileTag) << 48);
}

inline TokenBits
decodeToken(Token token)
{
    TokenBits parts;
    parts.engine = static_cast<CompletionEngine>(token.bits & 0xff);
    parts.slot = static_cast<uint16_t>((token.bits >> 8) & 0xffff);
    parts.epoch = static_cast<uint16_t>((token.bits >> 24) & 0xffff);
    parts.flags = static_cast<uint8_t>((token.bits >> 40) & 0xff);
    parts.profileTag = static_cast<uint16_t>((token.bits >> 48) & 0xffff);
    return parts;
}

} // namespace gem5::lpu

#endif // __LPU_STATE_TOKEN_HH__
