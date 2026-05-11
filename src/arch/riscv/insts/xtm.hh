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

#ifndef __ARCH_RISCV_INSTS_XTM_HH__
#define __ARCH_RISCV_INSTS_XTM_HH__

#include <functional>
#include <string>

#include "arch/riscv/insts/static_inst.hh"
#include "arch/riscv/insts/vector.hh"
#include "cpu/static_inst.hh"
#include "lpu/Xtm.hh"

namespace gem5::RiscvISA
{

class XtmInst : public RiscvStaticInst
{
  private:
    RegId srcRegIdxArr[3];
    RegId destRegIdxArr[1];
    lpu::XtmOpcode xtmOpcode;
    uint8_t xtmSrcRegs;
    bool xtmWritesRd;
    bool xtmVectorLike;
    bool xtmReservedFieldsValid;

  public:
    XtmInst(ExtMachInst machInst, lpu::XtmOpcode opcode,
            const char *mnemonic, uint8_t srcRegs, bool writesRd,
            bool vectorLike);

    Fault execute(ExecContext *, trace::InstRecord *) const override;

    std::string generateDisassembly(
        Addr pc, const loader::SymbolTable *symtab) const override;

    lpu::XtmOpcode opcode() const { return xtmOpcode; }
    uint8_t xtmNumSrcRegs() const { return xtmSrcRegs; }
    bool writesIntDest() const { return xtmWritesRd; }
    bool reservedFieldsValid() const { return xtmReservedFieldsValid; }
    RegVal rdArch() const { return machInst.rd; }
    ExtMachInst rawMachInst() const { return machInst; }
};

class XtmVectorSfuInst : public VectorNonSplitInst
{
  public:
    using UnaryFunc = std::function<float(float)>;

  private:
    static constexpr unsigned MaxGroupRegs = 8;

    RegId srcRegIdxArr[MaxGroupRegs * 2 + 1];
    RegId destRegIdxArr[MaxGroupRegs];
    UnaryFunc unaryFunc;
    uint32_t groupRegs;
    uint32_t elemsPerReg;
    uint32_t oldDstBaseIdx = 0;
    uint32_t maskSrcIdx = 0;

  public:
    XtmVectorSfuInst(
        ExtMachInst machInst, const char *mnemonic, OpClass opClass,
        UnaryFunc func);

    Fault execute(ExecContext *, trace::InstRecord *) const override;

    std::string generateDisassembly(
        Addr pc, const loader::SymbolTable *symtab) const override;
};

} // namespace gem5::RiscvISA

#endif // __ARCH_RISCV_INSTS_XTM_HH__
