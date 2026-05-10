#ifndef __LPU_MMA_OPERAND_BUFFERS_HH__
#define __LPU_MMA_OPERAND_BUFFERS_HH__

#include <array>
#include <cstdint>
#include <optional>

#include "lpu/backend/tensor_functional_backend.hh"
#include "lpu/state/token.hh"

namespace gem5::lpu
{

struct ABufSlot
{
    bool valid = false;
    Token owner;
    uint8_t slot = 0;
    BytePayload512 payload;
};

struct BBufSlot
{
    bool valid = false;
    Token owner;
    uint8_t slot = 0;
    BytePayload512 payload;
};

class OperandBuffers
{
  public:
    static constexpr uint8_t aSlotCount = 8;
    static constexpr uint8_t bSlotCount = 32;

    bool allocateA(Token owner, const BytePayload512 &payload,
                   uint8_t *slot_out = nullptr);
    bool allocateB(Token owner, const BytePayload512 &payload,
                   uint8_t *slot_out = nullptr);
    const ABufSlot *aSlot(uint8_t slot) const;
    const BBufSlot *bSlot(uint8_t slot) const;
    void release(Token owner);
    uint8_t validASlots() const;
    uint8_t validBSlots() const;

  private:
    std::array<ABufSlot, aSlotCount> aSlots = {};
    std::array<BBufSlot, bSlotCount> bSlots = {};
};

} // namespace gem5::lpu

#endif // __LPU_MMA_OPERAND_BUFFERS_HH__
