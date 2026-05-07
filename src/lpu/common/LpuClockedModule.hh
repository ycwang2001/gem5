#ifndef __LPU_COMMON_LPU_CLOCKED_MODULE_HH__
#define __LPU_COMMON_LPU_CLOCKED_MODULE_HH__

#include "sim/drain.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

class LpuClockedModule
{
  public:
    virtual ~LpuClockedModule();

    virtual void evaluate() = 0;
    virtual void commitTick() = 0;
    virtual DrainState drain() = 0;
    virtual void serialize(CheckpointOut &cp) const = 0;
    virtual void unserialize(CheckpointIn &cp) = 0;
};

} // namespace gem5::lpu

#endif // __LPU_COMMON_LPU_CLOCKED_MODULE_HH__
