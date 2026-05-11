/*
 * Copyright (c) 2026
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are
 * met: redistributions of source code must retain the above copyright
 * notice, this list of conditions and the following disclaimer;
 * redistributions in binary form must reproduce the above copyright
 * notice, this list of conditions and the following disclaimer in the
 * documentation and/or other materials provided with the distribution;
 * neither the name of the copyright holders nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
 * OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
 * SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
 * LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
 * DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
 * THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "arch/riscv/insts/xtm.hh"

#include <cstring>
#include <sstream>
#include <type_traits>

#include "arch/riscv/faults.hh"
#include "arch/riscv/regs/int.hh"
#include "arch/riscv/regs/misc.hh"
#include "arch/riscv/regs/vector.hh"
#include "arch/riscv/utility.hh"
#include "cpu/exec_context.hh"

namespace gem5::RiscvISA
{

namespace
{

bool
reservedEncodingFieldsValid(ExtMachInst machInst, lpu::XtmOpcode opcode)
{
    switch (opcode) {
      case lpu::XtmOpcode::Tdma:
      case lpu::XtmOpcode::Tcp:
      case lpu::XtmOpcode::TmmaLaunch:
      case lpu::XtmOpcode::Talloc:
      case lpu::XtmOpcode::Tquery:
        return machInst.rs2 == 0;
      case lpu::XtmOpcode::Tfree:
        return machInst.rd == 0 && machInst.rs2 == 0;
      case lpu::XtmOpcode::TfenceDesc:
        return machInst.rd == 0 && machInst.rs1 == 0 && machInst.rs2 == 0;
      case lpu::XtmOpcode::Twait:
        return machInst.rd == 0 && machInst.rs2 == 0;
      case lpu::XtmOpcode::Tld:
      case lpu::XtmOpcode::Tst:
        return true;
    }

    return false;
}

} // namespace

XtmInst::XtmInst(ExtMachInst machInst, lpu::XtmOpcode opcode,
                 const char *mnem, uint8_t srcRegs, bool writesRd,
                 bool vectorLike)
    : RiscvStaticInst(mnem, machInst, IntAluOp),
      xtmOpcode(opcode),
      xtmSrcRegs(srcRegs),
      xtmWritesRd(writesRd),
      xtmVectorLike(vectorLike),
      // Preserve explicit reservedFieldsValid logic at decode construction.
      xtmReservedFieldsValid(reservedEncodingFieldsValid(machInst, opcode))
{
    setRegIdxArrays(
        reinterpret_cast<RegIdArrayPtr>(
            &std::remove_pointer_t<decltype(this)>::srcRegIdxArr),
        reinterpret_cast<RegIdArrayPtr>(
            &std::remove_pointer_t<decltype(this)>::destRegIdxArr));

    _numSrcRegs = 0;
    _numDestRegs = 0;

    if (xtmSrcRegs > 0) {
        setSrcRegIdx(_numSrcRegs++, intRegClass[machInst.rs1]);
    }
    if (xtmSrcRegs > 1) {
        setSrcRegIdx(_numSrcRegs++, intRegClass[machInst.rs2]);
    }
    if (xtmSrcRegs > 2) {
        setSrcRegIdx(_numSrcRegs++, intRegClass[0]);
    }

    if (xtmWritesRd) {
        setDestRegIdx(_numDestRegs++, intRegClass[machInst.rd]);
    }

    flags[IsInteger] = true;
    flags[IsNonSpeculative] = true;
    flags[IsUnverifiable] = true;
    flags[IsVector] = xtmVectorLike;
}

Fault
XtmInst::execute(ExecContext *xc, trace::InstRecord *traceData) const
{
    return std::make_shared<IllegalInstFault>(
        "XTM instructions execute only through the O3 ROB-head LPU bridge",
        machInst);
}

std::string
XtmInst::generateDisassembly(Addr pc, const loader::SymbolTable *symtab) const
{
    std::stringstream ss;
    ss << mnemonic;

    switch (xtmOpcode) {
      case lpu::XtmOpcode::Tdma:
      case lpu::XtmOpcode::Tcp:
      case lpu::XtmOpcode::TmmaLaunch:
        ss << ' ' << registerName(destRegIdx(0)) << ", ("
           << registerName(srcRegIdx(0)) << ')';
        break;
      case lpu::XtmOpcode::Tld:
      case lpu::XtmOpcode::Tst:
        ss << ' ' << registerName(destRegIdx(0)) << ", ("
           << registerName(srcRegIdx(0)) << "), "
           << registerName(srcRegIdx(1));
        break;
      case lpu::XtmOpcode::Talloc:
      case lpu::XtmOpcode::Tquery:
        ss << ' ' << registerName(destRegIdx(0)) << ", "
           << registerName(srcRegIdx(0));
        break;
      case lpu::XtmOpcode::Tfree:
        ss << ' ' << registerName(srcRegIdx(0)) << ", "
           << registerName(intRegClass[machInst.rs2]);
        break;
      case lpu::XtmOpcode::Twait:
        ss << ' ' << registerName(srcRegIdx(0));
        break;
      case lpu::XtmOpcode::TfenceDesc:
        break;
    }

    return ss.str();
}

XtmVectorSfuInst::XtmVectorSfuInst(
    ExtMachInst machInst, const char *mnem, OpClass opClass, UnaryFunc func)
    : VectorNonSplitInst(mnem, machInst, opClass,
                         64, RiscvISA::MaxVecLenInBits),
      unaryFunc(std::move(func)),
      groupRegs(vtype_regs_per_group(machInst.vtype8)),
      elemsPerReg(vtype_VLMAX(machInst.vtype8, RiscvISA::MaxVecLenInBits,
                              true))
{
    setRegIdxArrays(
        reinterpret_cast<RegIdArrayPtr>(
            &std::remove_pointer_t<decltype(this)>::srcRegIdxArr),
        reinterpret_cast<RegIdArrayPtr>(
            &std::remove_pointer_t<decltype(this)>::destRegIdxArr));

    _numSrcRegs = 0;
    _numDestRegs = 0;

    for (uint32_t reg = 0; reg < groupRegs; ++reg) {
        setDestRegIdx(_numDestRegs++, vecRegClass[machInst.vd + reg]);
        ++_numTypedDestRegs[VecRegClass];
        setSrcRegIdx(_numSrcRegs++, vecRegClass[machInst.vs1 + reg]);
    }
    if (!machInst.vtype8.vta || (!machInst.vm && !machInst.vtype8.vma)) {
        oldDstBaseIdx = _numSrcRegs;
        for (uint32_t reg = 0; reg < groupRegs; ++reg) {
            setSrcRegIdx(_numSrcRegs++, vecRegClass[machInst.vd + reg]);
        }
    }
    if (!machInst.vm) {
        maskSrcIdx = _numSrcRegs;
        setSrcRegIdx(_numSrcRegs++, vecRegClass[0]);
    }
}

Fault
XtmVectorSfuInst::execute(
    ExecContext *xc, trace::InstRecord *traceData) const
{
    bool set_dirty = true;
    bool check_vill = true;
    Fault update_fault =
        updateVPUStatus(xc, machInst, set_dirty, check_vill);
    if (update_fault != NoFault) {
        return update_fault;
    }

    RiscvISA::vreg_t mask;
    const uint8_t *mask_bytes = nullptr;
    if (!machInst.vm) {
        xc->getRegOperand(this, maskSrcIdx, &mask);
        mask_bytes = mask.as<uint8_t>();
    }

    const bool preserve_inactive =
        !machInst.vtype8.vta || (!machInst.vm && !machInst.vtype8.vma);

    for (uint32_t reg = 0; reg < groupRegs; ++reg) {
        RiscvISA::vreg_t src;
        RiscvISA::vreg_t dst;
        xc->getRegOperand(this, reg, &src);
        if (preserve_inactive) {
            xc->getRegOperand(this, oldDstBaseIdx + reg, &dst);
        } else {
            dst.set(0xff);
        }

        const uint32_t base_elem = reg * elemsPerReg;
        for (uint32_t i = 0; i < elemsPerReg; ++i) {
            const uint32_t elem = base_elem + i;
            if (elem >= machInst.vl) {
                break;
            }
            if (!machInst.vm && !elem_mask(mask_bytes, elem)) {
                continue;
            }
            float in;
            std::memcpy(&in, &src.as<uint32_t>()[i], sizeof(in));
            const float out = unaryFunc(in);
            std::memcpy(&dst.as<uint32_t>()[i], &out, sizeof(out));
        }
        xc->setRegOperand(this, reg, &dst);
    }

    xc->setMiscReg(MISCREG_FFLAGS_EXE, 0);
    return NoFault;
}

std::string
XtmVectorSfuInst::generateDisassembly(
    Addr pc, const loader::SymbolTable *symtab) const
{
    std::stringstream ss;
    ss << mnemonic << ' ' << registerName(destRegIdx(0)) << ", "
       << registerName(srcRegIdx(0));
    return ss.str();
}

} // namespace gem5::RiscvISA
