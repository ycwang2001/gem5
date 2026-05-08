CC := riscv64-linux-gnu-gcc
CFLAGS ?= -O0 -g -static -march=rv64gc -mabi=lp64d
CPPFLAGS ?= -I../../../include

PROGRAM := lpu-xtm-pr1
SRC := src/$(PROGRAM).c
M5OP_SRC := ../../../util/m5/src/abi/riscv/m5op.S
BIN := bin/riscv/linux/$(PROGRAM)

all: $(BIN)

$(BIN): $(SRC) $(M5OP_SRC)
	mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $^ -o $@

clean:
	rm -rf bin
