#include "lpu/mma/d_accumulator.hh"

namespace gem5::lpu
{

bool
DAccumulator::allocate(Token owner, uint8_t *bank_out)
{
    for (uint8_t i = 0; i < banks.size(); ++i) {
        auto &bank = banks[i];
        if (!bank.valid) {
            bank = DAccBank{};
            bank.valid = true;
            bank.owner = owner;
            bank.bank = i;
            if (bank_out != nullptr) {
                *bank_out = i;
            }
            return true;
        }
    }
    return false;
}

bool
DAccumulator::writeTile(
    uint8_t bank, uint8_t tile_id, const BytePayload1024 &payload)
{
    if (bank >= banks.size() || tile_id >= tilesPerBank ||
        !banks[bank].valid) {
        return false;
    }
    banks[bank].tiles[tile_id] = payload;
    banks[bank].finalTile.set(tile_id);
    return true;
}

const BytePayload1024 *
DAccumulator::tile(uint8_t bank, uint8_t tile_id) const
{
    if (bank >= banks.size() || tile_id >= tilesPerBank ||
        !banks[bank].valid || !banks[bank].finalTile.test(tile_id)) {
        return nullptr;
    }
    return &banks[bank].tiles[tile_id];
}

void
DAccumulator::clearBank(uint8_t bank)
{
    if (bank < banks.size() && banks[bank].valid) {
        const auto owner = banks[bank].owner;
        banks[bank] = DAccBank{};
        banks[bank].valid = true;
        banks[bank].owner = owner;
        banks[bank].bank = bank;
    }
}

void
DAccumulator::release(Token owner)
{
    for (auto &bank : banks) {
        if (bank.valid && bank.owner.bits == owner.bits) {
            bank = DAccBank{};
        }
    }
}

uint8_t
DAccumulator::validBanks() const
{
    uint8_t count = 0;
    for (const auto &bank : banks) {
        count += bank.valid ? 1 : 0;
    }
    return count;
}

} // namespace gem5::lpu
