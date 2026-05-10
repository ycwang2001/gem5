#include "lpu/o3/RvvLpuIssueGuard.hh"

#include "arch/riscv/utility.hh"
#include "cpu/o3/dyn_inst.hh"
#include "cpu/static_inst.hh"

namespace gem5::lpu
{

namespace
{

bool
architecturalVectorReg(const RegId &reg, uint8_t *vreg)
{
    if (!reg.is(VecRegClass) || reg.index() >= RiscvISA::NumVecStandardRegs) {
        return false;
    }
    *vreg = static_cast<uint8_t>(reg.index());
    return true;
}

} // namespace

RvvLpuIssueGuard::RvvLpuIssueGuard(const RegGroupScoreboard &reg_groups)
    : regGroups(reg_groups)
{
}

RvvRegAccessSpec
RvvLpuIssueGuard::buildAccessSpec(const o3::DynInstPtr &inst) const
{
    RvvRegAccessSpec spec;
    const auto *static_inst = inst->staticInst.get();
    const auto emi = static_cast<RiscvISA::ExtMachInst>(
        static_inst->getEMI());
    spec.vlmul = static_cast<int8_t>(
        RiscvISA::vtype_vlmul(emi.vtype8));
    spec.vm = emi.vm;
    spec.writesMask = false;
    spec.vlenBytes = RiscvISA::MaxVecLenInBytes;

    for (int i = 0; i < inst->numSrcRegs(); ++i) {
        uint8_t vreg = 0;
        if (architecturalVectorReg(inst->srcRegIdx(i), &vreg)) {
            spec.operands.push_back(
                {vreg, RvvAccessKind::Read, vreg == 0});
        }
    }
    for (int i = 0; i < inst->numDestRegs(); ++i) {
        uint8_t vreg = 0;
        if (architecturalVectorReg(inst->destRegIdx(i), &vreg)) {
            spec.operands.push_back(
                {vreg, RvvAccessKind::Write, vreg == 0});
            spec.writesMask = spec.writesMask || vreg == 0;
        }
    }
    return spec;
}

bool
RvvLpuIssueGuard::canIssue(
    const o3::DynInstPtr &inst, RvvRegGroupConflictSummary *why) const
{
    if (why != nullptr) {
        *why = RvvRegGroupConflictSummary{};
    }

    if (!inst || !inst->isVector()) {
        return true;
    }

    RvvIssueCheckReq req;
    req.header.sourceModule = "RvvLpuIssueGuard";
    req.header.destModule = "RegGroupScoreboard";
    req.header.tid = inst->threadNumber;
    req.header.seqNum = inst->seqNum;
    req.header.debugId.tid = inst->threadNumber;
    req.header.debugId.seqNum = inst->seqNum;
    req.regSpec = buildAccessSpec(inst);
    req.rvvSeqNum = inst->seqNum;

    const auto resp = regGroups.checkRvvIssue(req);
    if (why != nullptr) {
        why->touched = resp.coverage;
        for (const auto &conflict : resp.conflicts) {
            why->conflict = true;
            why->blockingToken = conflict.blockingToken;
            if (conflict.blockingState ==
                RegGroupState::PendingTensorDst) {
                why->blockedByTensorDst.bits |= conflict.overlap.bits;
            } else {
                why->blockedByTensorSrc.bits |= conflict.overlap.bits;
            }
        }
    }
    return resp.status != LpuStatus::Stall;
}

} // namespace gem5::lpu
