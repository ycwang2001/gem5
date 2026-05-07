#include <stdint.h>
#include <string.h>
#include <unistd.h>

static volatile uint64_t wrongPathGateNumerator = 97;
static volatile uint64_t wrongPathGateDenominator = 97;
static volatile uint64_t youngerSquashGateNumerator = 0;
static volatile uint64_t youngerSquashGateDenominator = 97;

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
xtmTdma(uint64_t descriptor)
{
    uint64_t rd = 0;
    asm volatile(
        ".insn r 0x0b, 0x1, 0x08, %0, %1, x0"
        : "=r"(rd)
        : "r"(descriptor)
        : "memory");
}

static inline void
xtmTmmaLaunch(uint64_t descriptor)
{
    uint64_t rd = 0;
    asm volatile(
        ".insn r 0x0b, 0x1, 0x0a, %0, %1, x0"
        : "=r"(rd)
        : "r"(descriptor)
        : "memory");
}

static inline uint64_t
xtmTcp(uint64_t descriptor)
{
    uint64_t rd = 0;
    asm volatile(
        ".insn r 0x0b, 0x1, 0x09, %0, %1, x0"
        : "=r"(rd)
        : "r"(descriptor)
        : "memory");
    return rd;
}

static inline void
xtmTfree(uint64_t taddr)
{
    asm volatile(
        ".insn r 0x0b, 0x0, 0x01, x0, %0, x0"
        :
        : "r"(taddr)
        : "memory");
}

static inline void
xtmTfenceDesc(void)
{
    asm volatile(
        ".insn r 0x0b, 0x0, 0x02, x0, x0, x0"
        :
        :
        : "memory");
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

static inline uint64_t
xtmTquery(uint64_t token)
{
    uint64_t rd = 0;
    asm volatile(
        ".insn r 0x0b, 0x0, 0x18, %0, %1, x0"
        : "=r"(rd)
        : "r"(token)
        : "memory");
    return rd;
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
runWrongPathTmmaLaunch(void)
{
    volatile uint64_t gate =
        wrongPathGateNumerator / wrongPathGateDenominator;
    if (gate) {
        goto skipped_xtm;
    }

    xtmTmmaLaunch(0);
    return 10;

  skipped_xtm:
    emitMsg("wrongpath-tmma-launch-ok\n");
    return 0;
}

static int
runWrongPathTdma(void)
{
    volatile uint64_t gate =
        wrongPathGateNumerator / wrongPathGateDenominator;
    if (gate) {
        goto skipped_xtm;
    }

    xtmTdma(0);
    return 4;

  skipped_xtm:
    emitMsg("wrongpath-tdma-ok\n");
    return 0;
}

static int
runWrongPathTfree(void)
{
    volatile uint64_t gate =
        wrongPathGateNumerator / wrongPathGateDenominator;
    if (gate) {
        goto skipped_xtm;
    }

    xtmTfree(0);
    return 7;

  skipped_xtm:
    emitMsg("wrongpath-tfree-ok\n");
    return 0;
}

static int
runWrongPathTfenceDesc(void)
{
    volatile uint64_t gate =
        wrongPathGateNumerator / wrongPathGateDenominator;
    if (gate) {
        goto skipped_xtm;
    }

    xtmTfenceDesc();
    return 8;

  skipped_xtm:
    emitMsg("wrongpath-tfence-desc-ok\n");
    return 0;
}

static int
runAcceptedLaunchYoungerSquash(void)
{
    volatile uint64_t gate =
        youngerSquashGateNumerator / youngerSquashGateDenominator;
    uint64_t token = xtmTcp(0);

    if (token == 0) {
        return 13;
    }
    if (!gate) {
        goto skip_younger;
    }

    (void)xtmTalloc(1);
    return 14;

  skip_younger:
    emitMsg("accepted-launch-younger-squash-ok\n");
    return 0;
}

static int
runAcceptedTfenceDescYoungerSquash(void)
{
    volatile uint64_t gate =
        youngerSquashGateNumerator / youngerSquashGateDenominator;

    xtmTfenceDesc();
    if (!gate) {
        goto skip_younger;
    }

    (void)xtmTalloc(1);
    return 9;

  skip_younger:
    emitMsg("accepted-tfence-younger-squash-ok\n");
    return 0;
}

static int
runAcceptedTallocYoungerSquash(void)
{
    volatile uint64_t gate =
        youngerSquashGateNumerator / youngerSquashGateDenominator;
    uint64_t token = xtmTalloc(1);

    if (token != 0) {
        return 11;
    }
    if (!gate) {
        goto skip_younger;
    }

    xtmTfenceDesc();
    return 12;

  skip_younger:
    emitMsg("accepted-talloc-younger-squash-ok\n");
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
    uint64_t token = xtmTcp(0);
    if (token == 0) {
        return 15;
    }
    emitMsg("before-twait\n");
    xtmTwait(token);
    emitMsg("after-twait\n");
    return 6;
}

static int
runQueryBusy(void)
{
    uint64_t token = xtmTcp(0);
    uint64_t state = xtmTquery(token);

    if (token == 0 || state != 0) {
        return 16;
    }

    emitMsg("tquery-busy-ok\n");
    return 0;
}

static int
runQueryInvalid(void)
{
    (void)xtmTquery(1);
    emitMsg("query-invalid-unreachable\n");
    return 17;
}

int
main(int argc, char **argv)
{
    const char *mode = argc > 1 ? argv[1] : "dependent";

    if (strcmp(mode, "dependent") == 0) {
        return runDependentTalloc();
    }
    if (strcmp(mode, "wrongpath-tmma-launch") == 0) {
        return runWrongPathTmmaLaunch();
    }
    if (strcmp(mode, "wrongpath-tdma") == 0) {
        return runWrongPathTdma();
    }
    if (strcmp(mode, "wrongpath-tfree") == 0) {
        return runWrongPathTfree();
    }
    if (strcmp(mode, "wrongpath-tfence-desc") == 0) {
        return runWrongPathTfenceDesc();
    }
    if (strcmp(mode, "accepted-younger-squash") == 0) {
        return runAcceptedTfenceDescYoungerSquash();
    }
    if (strcmp(mode, "accepted-talloc-younger-squash") == 0) {
        return runAcceptedTallocYoungerSquash();
    }
    if (strcmp(mode, "accepted-launch-younger-squash") == 0) {
        return runAcceptedLaunchYoungerSquash();
    }
    if (strcmp(mode, "syncfault") == 0) {
        return runReservedSyncFault();
    }
    if (strcmp(mode, "retry") == 0) {
        return runRetryTwait();
    }
    if (strcmp(mode, "query-busy") == 0) {
        return runQueryBusy();
    }
    if (strcmp(mode, "query-invalid") == 0) {
        return runQueryInvalid();
    }

    emitMsg("unknown-mode\n");
    return 2;
}
