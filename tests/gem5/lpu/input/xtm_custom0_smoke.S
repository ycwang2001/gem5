.section .text
.globl _start
_start:
    # talloc rd, rs1
    .insn r 0x0b, 0x0, 0x00, x10, x11, x0
    # tfree rs1, rs2(reserved x0)
    .insn r 0x0b, 0x0, 0x01, x0, x11, x0
    # tfence.desc
    .insn r 0x0b, 0x0, 0x02, x0, x0, x0
    # tquery rd, rs1
    .insn r 0x0b, 0x0, 0x18, x10, x11, x0
    # twait rs1
    .insn r 0x0b, 0x0, 0x19, x0, x11, x0
    # tdma rd, (rs1)
    .insn r 0x0b, 0x1, 0x08, x10, x11, x0
    # tcp rd, (rs1)
    .insn r 0x0b, 0x1, 0x09, x10, x11, x0
    # tmma.launch rd, (rs1)
    .insn r 0x0b, 0x1, 0x0a, x10, x11, x0
    # tld rd, (rs1), rs2
    .insn r 0x0b, 0x2, 0x10, x10, x11, x12
    # tst rd, (rs1), rs2
    .insn r 0x0b, 0x2, 0x11, x10, x11, x12
