#ifndef __LPU_O3_RVV_LPU_ISSUE_GUARD_HH__
#define __LPU_O3_RVV_LPU_ISSUE_GUARD_HH__

#include "cpu/o3/dyn_inst_ptr.hh"
#include "lpu/state/reg_group_scoreboard.hh"

namespace gem5::lpu
{

struct RvvRegGroupConflictSummary
{
    bool conflict = false;
    RegGroupMask touched;
    RegGroupMask blockedByTensorDst;
    RegGroupMask blockedByTensorSrc;
    Token blockingToken;
};

class RvvLpuIssueGuard
{
  public:
    explicit RvvLpuIssueGuard(const RegGroupScoreboard &reg_groups);

    bool canIssue(
        const o3::DynInstPtr &inst,
        RvvRegGroupConflictSummary *why = nullptr) const;
    RvvRegAccessSpec buildAccessSpec(const o3::DynInstPtr &inst) const;

  private:
    const RegGroupScoreboard &regGroups;
};

} // namespace gem5::lpu

#endif // __LPU_O3_RVV_LPU_ISSUE_GUARD_HH__
