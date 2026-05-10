#ifndef __LPU_MMA_D_ACCUMULATOR_HH__
#define __LPU_MMA_D_ACCUMULATOR_HH__

#include <array>
#include <bitset>
#include <cstdint>

#include "lpu/backend/tensor_functional_backend.hh"
#include "lpu/state/token.hh"

namespace gem5::lpu
{

struct DAccBank
{
    bool valid = false;
    Token owner;
    uint8_t bank = 0;
    std::array<BytePayload1024, 4> tiles = {};
    std::bitset<4> finalTile;
};

class DAccumulator
{
  public:
    static constexpr uint8_t bankCount = 4;
    static constexpr uint8_t tilesPerBank = 4;

    bool allocate(Token owner, uint8_t *bank_out = nullptr);
    bool writeTile(uint8_t bank, uint8_t tile, const BytePayload1024 &payload);
    const BytePayload1024 *tile(uint8_t bank, uint8_t tile) const;
    void clearBank(uint8_t bank);
    void release(Token owner);
    uint8_t validBanks() const;

  private:
    std::array<DAccBank, bankCount> banks = {};
};

} // namespace gem5::lpu

#endif // __LPU_MMA_D_ACCUMULATOR_HH__
