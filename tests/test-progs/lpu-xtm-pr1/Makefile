CC := riscv64-linux-gnu-gcc
CFLAGS ?= -O0 -g -static -march=rv64gc -mabi=lp64d

PROGRAM := lpu-xtm-pr1
SRC := src/$(PROGRAM).c
BIN := bin/riscv/linux/$(PROGRAM)

all: $(BIN)

$(BIN): $(SRC)
	mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $< -o $@

clean:
	rm -rf bin
