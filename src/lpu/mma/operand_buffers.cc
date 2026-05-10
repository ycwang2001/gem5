#include "lpu/mma/operand_buffers.hh"

namespace gem5::lpu
{

bool
OperandBuffers::allocateA(
    Token owner, const BytePayload512 &payload, uint8_t *slot_out)
{
    for (uint8_t i = 0; i < aSlots.size(); ++i) {
        auto &slot = aSlots[i];
        if (!slot.valid) {
            slot.valid = true;
            slot.owner = owner;
            slot.slot = i;
            slot.payload = payload;
            if (slot_out != nullptr) {
                *slot_out = i;
            }
            return true;
        }
    }
    return false;
}

bool
OperandBuffers::allocateB(
    Token owner, const BytePayload512 &payload, uint8_t *slot_out)
{
    for (uint8_t i = 0; i < bSlots.size(); ++i) {
        auto &slot = bSlots[i];
        if (!slot.valid) {
            slot.valid = true;
            slot.owner = owner;
            slot.slot = i;
            slot.payload = payload;
            if (slot_out != nullptr) {
                *slot_out = i;
            }
            return true;
        }
    }
    return false;
}

const ABufSlot *
OperandBuffers::aSlot(uint8_t slot) const
{
    return slot < aSlots.size() && aSlots[slot].valid ? &aSlots[slot] :
        nullptr;
}

const BBufSlot *
OperandBuffers::bSlot(uint8_t slot) const
{
    return slot < bSlots.size() && bSlots[slot].valid ? &bSlots[slot] :
        nullptr;
}

void
OperandBuffers::release(Token owner)
{
    for (auto &slot : aSlots) {
        if (slot.valid && slot.owner.bits == owner.bits) {
            slot = ABufSlot{};
        }
    }
    for (auto &slot : bSlots) {
        if (slot.valid && slot.owner.bits == owner.bits) {
            slot = BBufSlot{};
        }
    }
}

uint8_t
OperandBuffers::validASlots() const
{
    uint8_t count = 0;
    for (const auto &slot : aSlots) {
        count += slot.valid ? 1 : 0;
    }
    return count;
}

uint8_t
OperandBuffers::validBSlots() const
{
    uint8_t count = 0;
    for (const auto &slot : bSlots) {
        count += slot.valid ? 1 : 0;
    }
    return count;
}

} // namespace gem5::lpu
