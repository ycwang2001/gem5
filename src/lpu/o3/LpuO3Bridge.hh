#ifndef __LPU_O3_LPU_O3_BRIDGE_HH__
#define __LPU_O3_LPU_O3_BRIDGE_HH__

#include "lpu/Xtm.hh"

namespace gem5::lpu
{

class LPUTile;

class LpuO3Bridge
{
  public:
    explicit LpuO3Bridge(LPUTile &owner);

    XtmO3Response tryExecuteAtRobHead(const XtmO3Command &cmd);

  private:
    LPUTile &owner;
};

} // namespace gem5::lpu

#endif // __LPU_O3_LPU_O3_BRIDGE_HH__
