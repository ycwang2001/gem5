#include <stdint.h>
#include <string.h>
#include <unistd.h>

static void
emitMsg(const char *msg)
{
    (void)write(1, msg, strlen(msg));
}

static inline uint64_t
xtmTalloc(uint64_t request)
{
    uint64_t rd = 0;
    asm volatile(
        ".insn r 0x0b, 0x0, 0x00, %0, %1, x0"
        : "=r"(rd)
        : "r"(request)
        : "memory");
    return rd;
}

static inline uint64_t
xtmTallocBadReserved(uint64_t request, uint64_t reserved)
{
    uint64_t rd = 0;
    asm volatile(
        ".insn r 0x0b, 0x0, 0x00, %0, %1, %2"
        : "=r"(rd)
        : "r"(request), "r"(reserved)
        : "memory");
    return rd;
}

static inline void
xtmTwait(uint64_t token)
{
    asm volatile(
        ".insn r 0x0b, 0x0, 0x19, x0, %0, x0"
        :
        : "r"(token)
        : "memory");
}

static int
runDependentTalloc(void)
{
    uint64_t token = xtmTalloc(1);
    uint64_t folded = token + 7;

    if (token != 0 || folded != 7) {
        return 3;
    }

    emitMsg("talloc-dependent-ok\n");
    return 0;
}

static int
runWrongPathTalloc(void)
{
    volatile int gate = 1;
    if (gate) {
        goto skipped_xtm;
    }

    (void)xtmTalloc(1);
    return 4;

  skipped_xtm:
    emitMsg("wrongpath-ok\n");
    return 0;
}

static int
runReservedSyncFault(void)
{
    (void)xtmTallocBadReserved(1, 1);
    emitMsg("syncfault-unreachable\n");
    return 5;
}

static int
runRetryTwait(void)
{
    emitMsg("before-twait\n");
    xtmTwait(0);
    emitMsg("after-twait\n");
    return 6;
}

int
main(int argc, char **argv)
{
    const char *mode = argc > 1 ? argv[1] : "dependent";

    if (strcmp(mode, "dependent") == 0) {
        return runDependentTalloc();
    }
    if (strcmp(mode, "wrongpath") == 0) {
        return runWrongPathTalloc();
    }
    if (strcmp(mode, "syncfault") == 0) {
        return runReservedSyncFault();
    }
    if (strcmp(mode, "retry") == 0) {
        return runRetryTwait();
    }

    emitMsg("unknown-mode\n");
    return 2;
}
