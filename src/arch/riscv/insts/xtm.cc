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

#include <sstream>
#include <type_traits>

#include "arch/riscv/faults.hh"
#include "arch/riscv/regs/int.hh"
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

} // namespace gem5::RiscvISA
