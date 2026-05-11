#include <stdint.h>
#include <string.h>
#include <unistd.h>

#include <gem5/m5ops.h>

static volatile uint64_t wrongPathGateNumerator = 97;
static volatile uint64_t wrongPathGateDenominator = 97;
static volatile uint64_t youngerSquashGateNumerator = 0;
static volatile uint64_t youngerSquashGateDenominator = 97;

#define PR2_HARNESS_RESERVE_ABORT 0x5052320000000001ULL
#define PR2_HARNESS_DONE_OK 0x5052320000000002ULL
#define PR2_HARNESS_EXEC_DONE_ONLY 0x5052320000000003ULL
#define PR2_HARNESS_DONE_ERR 0x5052320000000004ULL
#define PR2_HARNESS_RELEASE_GATED 0x5052320000000005ULL
#define PR2_HARNESS_DIRECT_VIS_DONE_OK 0x5052320000000006ULL
#define PR2_HARNESS_DOUBLE_OBSERVER 0x5052320000000007ULL
#define PR2_HARNESS_TERR_STICKY_SUPPRESSED 0x5052320000000008ULL
#define PR2_HARNESS_TWAIT_DONE_OK 0x5052320000000009ULL
#define PR2_HARNESS_STALE_AFTER_REUSE 0x505232000000000aULL
#define PR2_HARNESS_MISSING_DOWNSTREAM_ACK 0x505232000000000bULL
#define PR2_HARNESS_COMMIT_THEN_ABORT 0x505232000000000cULL
#define PR2_HARNESS_ABORT_THEN_COMMIT 0x505232000000000dULL
#define PR2_HARNESS_DONE_ERR_DOUBLE_OBSERVER 0x505232000000000eULL
#define PR2_HARNESS_OBSERVE_THEN_RELEASE_REUSE 0x505232000000000fULL
#define PR2_HARNESS_DONE_ERR_OBSERVE_THEN_RELEASE_REUSE 0x5052320000000010ULL
#define PR2_HARNESS_VISIBILITY_RELEASE_BLOCKS_TERMINAL 0x5052320000000011ULL
#define PR2_HARNESS_FOREIGN_CONTEXT_REJECTED 0x5052320000000012ULL
#define PR2_HARNESS_TERR_OWNER_FROM_ACCEPTED_SLOT 0x5052320000000013ULL
#define PR2_HARNESS_SPLIT_RELEASE_LEDGER 0x5052320000000014ULL
#define PR2_HARNESS_GUEST_OBSERVE_RELEASE_DONE_OK 0x5052320000000015ULL
#define PR2_HARNESS_GUEST_OBSERVE_RELEASE_DONE_ERR 0x5052320000000016ULL
#define PR2_HARNESS_GUEST_RELEASE_REUSE 0x5052320000000017ULL
#define PR2_HARNESS_FOREIGN_TID_REJECTED_TOKEN 0x5052320000000018ULL
#define PR2_HARNESS_GUEST_VISIBILITY_BLOCKED_TOKEN 0x5052320000000019ULL
#define PR2_HARNESS_GUEST_VISIBILITY_RELEASE_DONE_OK 0x505232000000001aULL
#define PR2_HARNESS_FOREIGN_RELEASE_OWNER_REJECTED 0x505232000000001bULL
#define PR2_HARNESS_RETURN_LAST_DESCRIPTOR_DIGEST 0x505232000000001cULL

#define LPU_SMEM_BASE 0x40000000ULL
#define LPU_TCP_DESC_ADDR LPU_SMEM_BASE
#define LPU_TCP_DATA_ADDR (LPU_SMEM_BASE + 0x1000ULL)
#define LPU_MMA_DESC_ADDR (LPU_SMEM_BASE + 0x2000ULL)
#define LPU_MMA_A_ADDR (LPU_SMEM_BASE + 0x3000ULL)
#define LPU_MMA_B_ADDR (LPU_SMEM_BASE + 0x3200ULL)
#define LPU_MMA_RESULT_ADDR (LPU_SMEM_BASE + 0x4000ULL)
#define TCP_DESC_HEADER ((32ULL << 16) | (1ULL << 8) | 0x02ULL)
#define TCP_DESC_HEADER_TMEM_TO_SMEM \
    (TCP_DESC_HEADER | (1ULL << 24))
#define MMA_DESC_HEADER ((64ULL << 16) | (1ULL << 8) | 0x10ULL)

#define XTM_TQUERY_STATE_MASK 0x3ULL
#define XTM_TQUERY_ERRCODE_SHIFT 8
#define XTM_TQUERY_ERRCODE_MASK 0xffULL
#define XTM_TQUERY_DONE_ERR 2ULL
#define PR2_ERRCODE_ASYNC_RUNTIME_FAULT 8ULL
#define TADDR_KIND_MASK 0xc0000000ULL
#define TADDR_KIND_V12 0x40000000ULL
#define TADDR_SLOT_MASK 0x00000fffULL
#define TADDR_EPOCH_MASK 0x00fff000ULL
#define TADDR_DATA_REQUEST_LOG2_32B 0ULL
#define TADDR_ACC_REQUEST_LOG2_64B ((1ULL << 4) | 1ULL)
#define TADDR_ACC_REQUEST_LOG2_16KB ((1ULL << 4) | 9ULL)
#define BF16_ONE 0x3f80U
#define BF16_TWO 0x4000U
#define FP32_128_BITS 0x43000000U

static uint64_t
tqueryState(uint64_t status)
{
    return status & XTM_TQUERY_STATE_MASK;
}

static uint64_t
tqueryErrcode(uint64_t status)
{
    return (status >> XTM_TQUERY_ERRCODE_SHIFT) &
        XTM_TQUERY_ERRCODE_MASK;
}

static void
emitMsg(const char *msg)
{
    (void)write(1, msg, strlen(msg));
}

static inline uint64_t xtmTcp(uint64_t descriptor);
static inline void xtmTfenceDesc(void);

static uint64_t
descriptorDigest(const volatile uint8_t *bytes, uint64_t size)
{
    uint64_t hash = 1469598103934665603ULL;
    for (uint64_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

static void
writeTcpDesc(uint32_t elem_count, uint32_t marker)
{
    volatile uint32_t *desc = (volatile uint32_t *)LPU_TCP_DESC_ADDR;

    desc[0] = (uint32_t)TCP_DESC_HEADER;
    desc[1] = 0;
    desc[2] = (uint32_t)(LPU_TCP_DATA_ADDR - LPU_SMEM_BASE);
    desc[3] = 0;
    desc[4] = 0;
    desc[5] = elem_count | (1U << 16);
    desc[6] = 0;
    desc[7] = 1;

    volatile uint32_t *data = (volatile uint32_t *)LPU_TCP_DATA_ADDR;
    data[0] = marker;
}

static void
writeTcpTmemToSmemDesc(uint32_t smem_offset, uint32_t taddr,
                       uint32_t tmem_offset, uint32_t elem_count)
{
    volatile uint32_t *desc = (volatile uint32_t *)LPU_TCP_DESC_ADDR;

    desc[0] = (uint32_t)TCP_DESC_HEADER_TMEM_TO_SMEM;
    desc[1] = 0;
    desc[2] = smem_offset;
    desc[3] = taddr;
    desc[4] = tmem_offset;
    desc[5] = elem_count | (2U << 16);
    desc[6] = 0;
    desc[7] = 1;
}

static void
writeMmaDesc(uint32_t a_saddr, uint32_t b_saddr, uint32_t d_taddr)
{
    volatile uint32_t *desc = (volatile uint32_t *)LPU_MMA_DESC_ADDR;

    for (uint32_t i = 0; i < 16; ++i) {
        desc[i] = 0;
    }

    desc[0] = (uint32_t)MMA_DESC_HEADER;
    desc[1] = 0x0100U;
    desc[3] = a_saddr;
    desc[5] = b_saddr;
    desc[6] = d_taddr;
    desc[8] = 256;
    desc[9] = 256;
    desc[10] = 256;
}

static void
fillMmaInputs(void)
{
    volatile uint16_t *a = (volatile uint16_t *)LPU_MMA_A_ADDR;
    volatile uint16_t *b = (volatile uint16_t *)LPU_MMA_B_ADDR;

    for (uint32_t i = 0; i < 256; ++i) {
        a[i] = BF16_ONE;
        b[i] = BF16_TWO;
    }
}

static uint64_t
validTcpDesc(void)
{
    writeTcpDesc(16, 0x10203040U);
    xtmTfenceDesc();
    return LPU_TCP_DESC_ADDR;
}

static uint64_t
xtmTcpValid(void)
{
    return xtmTcp(validTcpDesc());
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

static inline uint64_t
xtmTmmaLaunch(uint64_t descriptor)
{
    uint64_t rd = 0;
    asm volatile(
        ".insn r 0x0b, 0x1, 0x0a, %0, %1, x0"
        : "=r"(rd)
        : "r"(descriptor)
        : "memory");
    return rd;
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

    if (token == 0 || folded != token + 7) {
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
    uint64_t token = xtmTcpValid();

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

    if (token == 0) {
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
    uint64_t token = xtmTcpValid();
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
    uint64_t token = xtmTcpValid();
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

static int
runReserveAbortSameTick(void)
{
    uint64_t provisional = xtmTcp(PR2_HARNESS_RESERVE_ABORT);
    uint64_t token = xtmTcpValid();
    uint64_t state = xtmTquery(token);

    if (provisional == 0 || token == 0 || token == provisional ||
        state != 0) {
        return 18;
    }

    emitMsg("reserve-abort-reuse-ok\n");
    return 0;
}

static int
runReserveAbortQueryInvalid(void)
{
    uint64_t provisional = xtmTcp(PR2_HARNESS_RESERVE_ABORT);
    (void)xtmTquery(provisional);
    emitMsg("reserve-abort-query-invalid-unreachable\n");
    return 23;
}

static int
runDoneOkObserveRecycle(void)
{
    uint64_t token = xtmTcp(PR2_HARNESS_DONE_OK);
    uint64_t state = xtmTquery(token);
    uint64_t next = xtmTcpValid();

    if (token == 0 || state != 1 || next == 0 || next == token) {
        return 19;
    }

    emitMsg("done-ok-recycle-ok\n");
    return 0;
}

static int
runExecDoneBusy(void)
{
    uint64_t token = xtmTcp(PR2_HARNESS_EXEC_DONE_ONLY);
    uint64_t state = xtmTquery(token);

    if (token == 0 || state != 0) {
        return 20;
    }

    emitMsg("exec-done-busy-ok\n");
    return 0;
}

static int
runDoneErrStable(void)
{
    uint64_t token = xtmTcp(PR2_HARNESS_DONE_ERR);
    uint64_t status = xtmTquery(token);

    if (token == 0 ||
        tqueryState(status) != XTM_TQUERY_DONE_ERR ||
        tqueryErrcode(status) != PR2_ERRCODE_ASYNC_RUNTIME_FAULT) {
        return 21;
    }

    emitMsg("done-err-stable-ok\n");
    return 0;
}

static int
runDoneErrRepeatedTerminalQuery(void)
{
    uint64_t status = xtmTcp(PR2_HARNESS_DONE_ERR_DOUBLE_OBSERVER);

    if (tqueryState(status) != XTM_TQUERY_DONE_ERR ||
        tqueryErrcode(status) != PR2_ERRCODE_ASYNC_RUNTIME_FAULT) {
        return 31;
    }

    emitMsg("done-err-repeated-terminal-query-ok\n");
    return 0;
}

static int
runReleaseGatedReuse(void)
{
    uint64_t token = xtmTcp(PR2_HARNESS_RELEASE_GATED);
    uint64_t state = xtmTquery(token);
    uint64_t next = xtmTcpValid();

    if (token == 0 || state != 1 || next == 0 || next == token) {
        return 22;
    }

    emitMsg("release-gated-reuse-ok\n");
    return 0;
}

static int
runDirectVisDoneOkRejected(void)
{
    uint64_t token = xtmTcp(PR2_HARNESS_DIRECT_VIS_DONE_OK);
    uint64_t state = xtmTquery(token);

    if (token == 0 || state != 0) {
        return 24;
    }

    emitMsg("direct-vis-done-ok-reject-ok\n");
    return 0;
}

static int
runRepeatedTerminalQuery(void)
{
    uint64_t state = xtmTcp(PR2_HARNESS_DOUBLE_OBSERVER);

    if (state != 1) {
        return 25;
    }

    emitMsg("repeated-terminal-query-ok\n");
    return 0;
}

static int
runTerrStickySuppressed(void)
{
    uint64_t token = xtmTcp(PR2_HARNESS_TERR_STICKY_SUPPRESSED);

    if (token == 0) {
        return 26;
    }

    emitMsg("terr-sticky-suppressed-ok\n");
    return 0;
}

static int
runTwaitDoneOk(void)
{
    uint64_t state = xtmTcp(PR2_HARNESS_TWAIT_DONE_OK);

    if (state != 1) {
        return 27;
    }

    emitMsg("twait-done-ok\n");
    return 0;
}

static int
runTwaitDoneOkGuest(void)
{
    uint64_t token = xtmTcp(PR2_HARNESS_DONE_OK);
    xtmTwait(token);
    uint64_t next = xtmTcpValid();

    if (token == 0 || next == 0 || next == token) {
        return 34;
    }

    emitMsg("twait-done-ok-guest\n");
    return 0;
}

static int
runStaleAfterReuse(void)
{
    uint64_t state = xtmTcp(PR2_HARNESS_STALE_AFTER_REUSE);

    if (state != 1) {
        return 28;
    }

    emitMsg("stale-after-reuse-ok\n");
    return 0;
}

static int
runObserveThenReleaseReuse(void)
{
    uint64_t token = xtmTcp(PR2_HARNESS_GUEST_OBSERVE_RELEASE_DONE_OK);
    uint64_t state = xtmTquery(token);
    uint64_t next = xtmTcp(PR2_HARNESS_GUEST_RELEASE_REUSE);

    if (token == 0 || state != 1 || next == 0 || next == token) {
        return 32;
    }

    emitMsg("observe-then-release-reuse-ok\n");
    return 0;
}

static int
runDoneErrObserveThenReleaseReuse(void)
{
    uint64_t token = xtmTcp(PR2_HARNESS_GUEST_OBSERVE_RELEASE_DONE_ERR);
    uint64_t status = xtmTquery(token);
    uint64_t next = xtmTcp(PR2_HARNESS_GUEST_RELEASE_REUSE);

    if (token == 0 || next == 0 || next == token ||
        tqueryState(status) != XTM_TQUERY_DONE_ERR ||
        tqueryErrcode(status) != PR2_ERRCODE_ASYNC_RUNTIME_FAULT) {
        return 33;
    }

    emitMsg("done-err-observe-then-release-reuse-ok\n");
    return 0;
}

static int
runObserveReleaseReuseStaleFault(void)
{
    uint64_t token = xtmTcp(PR2_HARNESS_GUEST_OBSERVE_RELEASE_DONE_OK);
    uint64_t state = xtmTquery(token);
    uint64_t next = xtmTcp(PR2_HARNESS_GUEST_RELEASE_REUSE);

    if (token == 0 || state != 1 || next == 0 || next == token) {
        return 41;
    }

    (void)xtmTquery(token);
    emitMsg("observe-release-reuse-stale-unreachable\n");
    return 42;
}

static int
runVisibilityReleaseBlocksTerminal(void)
{
    uint64_t token = xtmTcp(PR2_HARNESS_GUEST_VISIBILITY_BLOCKED_TOKEN);
    uint64_t busy = xtmTquery(token);
    uint64_t released = xtmTcp(PR2_HARNESS_GUEST_VISIBILITY_RELEASE_DONE_OK);
    uint64_t done = xtmTquery(token);

    if (token == 0 || busy != 0 || released != 1 || done != 1) {
        return 35;
    }

    emitMsg("visibility-release-blocks-terminal-ok\n");
    return 0;
}

static int
runForeignContextRejected(void)
{
    uint64_t state = xtmTcp(PR2_HARNESS_FOREIGN_CONTEXT_REJECTED);

    if (state != 1) {
        return 36;
    }

    emitMsg("foreign-context-rejected-ok\n");
    return 0;
}

static int
runForeignTidRejected(void)
{
    uint64_t token = xtmTcp(PR2_HARNESS_FOREIGN_TID_REJECTED_TOKEN);
    uint64_t state = xtmTquery(token);
    uint64_t next = xtmTcpValid();

    if (token == 0 || state != 1 || next == 0 || next == token) {
        return 43;
    }

    emitMsg("foreign-tid-rejected-ok\n");
    return 0;
}

static int
runTerrOwnerFromAcceptedSlot(void)
{
    uint64_t token = xtmTcp(PR2_HARNESS_TERR_OWNER_FROM_ACCEPTED_SLOT);

    if (token == 0) {
        return 37;
    }

    emitMsg("terr-owner-from-accepted-slot-ok\n");
    return 0;
}

static int
runSplitReleaseLedger(void)
{
    uint64_t state = xtmTcp(PR2_HARNESS_SPLIT_RELEASE_LEDGER);

    if (state != 1) {
        return 40;
    }

    emitMsg("split-release-ledger-ok\n");
    return 0;
}

static int
runForeignReleaseOwnerRejected(void)
{
    uint64_t state = xtmTcp(PR2_HARNESS_FOREIGN_RELEASE_OWNER_REJECTED);

    if (state != 1) {
        return 41;
    }

    emitMsg("foreign-release-owner-rejected-ok\n");
    return 0;
}

static int
runPr3DescriptorStoreTfenceLaunch(void)
{
    writeTcpDesc(16, 0x33445566U);
    volatile uint64_t *word = (volatile uint64_t *)LPU_TCP_DESC_ADDR;
    uint64_t expected = descriptorDigest(
        (const volatile uint8_t *)LPU_TCP_DESC_ADDR, 32);

    xtmTfenceDesc();
    uint64_t token = xtmTcp(LPU_TCP_DESC_ADDR);
    uint64_t digest = xtmTcp(PR2_HARNESS_RETURN_LAST_DESCRIPTOR_DIGEST);
    uint64_t readback = word[0];

    if (token == 0 || digest != expected ||
        (readback & 0x00ffffffULL) != TCP_DESC_HEADER) {
        return 44;
    }

    emitMsg("descriptor-store-tfence-launch-ok\n");
    return 0;
}

static int
runPr3DescriptorSnapshotFreeze(void)
{
    writeTcpDesc(16, 0x11112222U);
    uint64_t expected = descriptorDigest(
        (const volatile uint8_t *)LPU_TCP_DESC_ADDR, 32);

    xtmTfenceDesc();
    uint64_t token = xtmTcp(LPU_TCP_DESC_ADDR);
    writeTcpDesc(24, 0x33334444U);
    uint64_t digest = xtmTcp(PR2_HARNESS_RETURN_LAST_DESCRIPTOR_DIGEST);

    if (token == 0 || digest != expected) {
        return 45;
    }

    emitMsg("descriptor-snapshot-freeze-ok\n");
    return 0;
}

static int
runPr3InvalidDescriptorFault(void)
{
    writeTcpDesc(0, 0x55667788U);
    xtmTfenceDesc();
    (void)xtmTcp(LPU_TCP_DESC_ADDR);
    emitMsg("invalid-descriptor-unreachable\n");
    return 46;
}

static int
runPr4TallocTfreeReuse(void)
{
    uint64_t first = xtmTalloc(TADDR_DATA_REQUEST_LOG2_32B);
    xtmTfree(first);
    uint64_t second = xtmTalloc(TADDR_DATA_REQUEST_LOG2_32B);
    xtmTfree(second);

    if (first == 0 || second == 0 ||
        (first & TADDR_KIND_MASK) != TADDR_KIND_V12 ||
        (second & TADDR_KIND_MASK) != TADDR_KIND_V12 ||
        (first & TADDR_SLOT_MASK) == 0 ||
        (second & TADDR_SLOT_MASK) == 0 ||
        (first & TADDR_EPOCH_MASK) == 0 ||
        (second & TADDR_EPOCH_MASK) == 0) {
        return 47;
    }

    emitMsg("taddr-alloc-free-reuse-ok\n");
    return 0;
}

static int
runPr4TallocClassPlacement(void)
{
    uint64_t data = xtmTalloc(TADDR_DATA_REQUEST_LOG2_32B);
    uint64_t acc = xtmTalloc(TADDR_ACC_REQUEST_LOG2_64B);

    if (data == 0 || acc == 0 ||
        (data & TADDR_KIND_MASK) != TADDR_KIND_V12 ||
        (acc & TADDR_KIND_MASK) != TADDR_KIND_V12 ||
        ((data >> 24) & 0x3ULL) != 0 ||
        ((acc >> 24) & 0x3ULL) != 1) {
        return 48;
    }

    xtmTfree(data);
    xtmTfree(acc);
    emitMsg("taddr-class-placement-ok\n");
    return 0;
}

static int
runPr17M64Gemm(void)
{
    uint64_t d_taddr = xtmTalloc(TADDR_ACC_REQUEST_LOG2_16KB);
    if (d_taddr == 0 ||
        (d_taddr & TADDR_KIND_MASK) != TADDR_KIND_V12 ||
        ((d_taddr >> 24) & 0x3ULL) != 1) {
        return 52;
    }

    fillMmaInputs();
    writeMmaDesc(
        (uint32_t)(LPU_MMA_A_ADDR - LPU_SMEM_BASE),
        (uint32_t)(LPU_MMA_B_ADDR - LPU_SMEM_BASE),
        (uint32_t)d_taddr);
    xtmTfenceDesc();

    uint64_t mma_token = xtmTmmaLaunch(LPU_MMA_DESC_ADDR);
    if (mma_token == 0) {
        return 53;
    }
    uint64_t mma_state = xtmTquery(mma_token);
    if (tqueryState(mma_state) != 0) {
        return 53;
    }
    xtmTwait(mma_token);

    for (uint32_t row = 0; row < 64; ++row) {
        uint32_t byte_offset = row * 256U;
        writeTcpTmemToSmemDesc(
            (uint32_t)(LPU_MMA_RESULT_ADDR - LPU_SMEM_BASE + byte_offset),
            (uint32_t)d_taddr, byte_offset, 64);
        xtmTfenceDesc();
        uint64_t copy_token = xtmTcp(LPU_TCP_DESC_ADDR);
        if (copy_token == 0) {
            return 54;
        }
        xtmTwait(copy_token);
    }

    volatile uint32_t *out = (volatile uint32_t *)LPU_MMA_RESULT_ADDR;
    for (uint32_t i = 0; i < 4096; ++i) {
        if (out[i] != FP32_128_BITS) {
            return 55;
        }
    }

    xtmTfree(d_taddr);
    emitMsg("pr17-m64-gemm-ok\n");
    return 0;
}

static int
runPr4StaleTfreeFault(void)
{
    uint64_t taddr = xtmTalloc(TADDR_DATA_REQUEST_LOG2_32B);
    if (taddr == 0) {
        return 49;
    }
    xtmTfree(taddr);
    xtmTfree(taddr);
    emitMsg("stale-tfree-unreachable\n");
    return 50;
}

static int
runPr4MalformedTallocFault(void)
{
    (void)xtmTalloc(1ULL << 16);
    emitMsg("malformed-talloc-unreachable\n");
    return 51;
}

static int
runCheckpointLiveTokenResume(void)
{
    uint64_t token = xtmTcp(PR2_HARNESS_DONE_OK);
    if (token == 0) {
        return 38;
    }

    emitMsg("checkpoint-live-token-before\n");
    m5_checkpoint(0, 0);
    xtmTwait(token);
    uint64_t next = xtmTcpValid();

    if (next == 0 || next == token) {
        return 39;
    }

    emitMsg("checkpoint-live-token-resume-ok\n");
    return 0;
}

static int
runMissingDownstreamAck(void)
{
    uint64_t state = xtmTcp(PR2_HARNESS_MISSING_DOWNSTREAM_ACK);

    if (state != 1) {
        return 29;
    }

    emitMsg("missing-downstream-ack-reject-ok\n");
    return 0;
}

static int
runCommitThenAbort(void)
{
    uint64_t state = xtmTcp(PR2_HARNESS_COMMIT_THEN_ABORT);

    if (state != 1) {
        return 30;
    }

    emitMsg("commit-then-abort-reject-ok\n");
    return 0;
}

static int
runAbortThenCommit(void)
{
    uint64_t state = xtmTcp(PR2_HARNESS_ABORT_THEN_COMMIT);

    if (state != 1) {
        return 31;
    }

    emitMsg("abort-then-commit-reject-ok\n");
    return 0;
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
    if (strcmp(mode, "reserve-abort") == 0) {
        return runReserveAbortSameTick();
    }
    if (strcmp(mode, "reserve-abort-query-invalid") == 0) {
        return runReserveAbortQueryInvalid();
    }
    if (strcmp(mode, "done-ok") == 0) {
        return runDoneOkObserveRecycle();
    }
    if (strcmp(mode, "exec-done-busy") == 0) {
        return runExecDoneBusy();
    }
    if (strcmp(mode, "done-err") == 0) {
        return runDoneErrStable();
    }
    if (strcmp(mode, "done-err-repeated-terminal-query") == 0) {
        return runDoneErrRepeatedTerminalQuery();
    }
    if (strcmp(mode, "release-gated") == 0) {
        return runReleaseGatedReuse();
    }
    if (strcmp(mode, "direct-vis-done-ok") == 0) {
        return runDirectVisDoneOkRejected();
    }
    if (strcmp(mode, "repeated-terminal-query") == 0) {
        return runRepeatedTerminalQuery();
    }
    if (strcmp(mode, "terr-sticky-suppressed") == 0) {
        return runTerrStickySuppressed();
    }
    if (strcmp(mode, "twait-done-ok") == 0) {
        return runTwaitDoneOk();
    }
    if (strcmp(mode, "twait-done-ok-guest") == 0) {
        return runTwaitDoneOkGuest();
    }
    if (strcmp(mode, "stale-after-reuse") == 0) {
        return runStaleAfterReuse();
    }
    if (strcmp(mode, "observe-then-release-reuse") == 0) {
        return runObserveThenReleaseReuse();
    }
    if (strcmp(mode, "done-err-observe-then-release-reuse") == 0) {
        return runDoneErrObserveThenReleaseReuse();
    }
    if (strcmp(mode, "observe-release-reuse-stale-fault") == 0) {
        return runObserveReleaseReuseStaleFault();
    }
    if (strcmp(mode, "visibility-release-blocks-terminal") == 0) {
        return runVisibilityReleaseBlocksTerminal();
    }
    if (strcmp(mode, "foreign-context-rejected") == 0) {
        return runForeignContextRejected();
    }
    if (strcmp(mode, "foreign-tid-rejected") == 0) {
        return runForeignTidRejected();
    }
    if (strcmp(mode, "terr-owner-from-accepted-slot") == 0) {
        return runTerrOwnerFromAcceptedSlot();
    }
    if (strcmp(mode, "split-release-ledger") == 0) {
        return runSplitReleaseLedger();
    }
    if (strcmp(mode, "foreign-release-owner-rejected") == 0) {
        return runForeignReleaseOwnerRejected();
    }
    if (strcmp(mode, "pr3-descriptor-store-tfence-launch") == 0) {
        return runPr3DescriptorStoreTfenceLaunch();
    }
    if (strcmp(mode, "pr3-descriptor-snapshot-freeze") == 0) {
        return runPr3DescriptorSnapshotFreeze();
    }
    if (strcmp(mode, "pr3-invalid-descriptor") == 0) {
        return runPr3InvalidDescriptorFault();
    }
    if (strcmp(mode, "pr4-taddr-alloc-free-reuse") == 0) {
        return runPr4TallocTfreeReuse();
    }
    if (strcmp(mode, "pr4-taddr-class-placement") == 0) {
        return runPr4TallocClassPlacement();
    }
    if (strcmp(mode, "pr17-m64-gemm") == 0) {
        return runPr17M64Gemm();
    }
    if (strcmp(mode, "pr4-stale-tfree") == 0) {
        return runPr4StaleTfreeFault();
    }
    if (strcmp(mode, "pr4-malformed-talloc") == 0) {
        return runPr4MalformedTallocFault();
    }
    if (strcmp(mode, "checkpoint-live-token-resume") == 0) {
        return runCheckpointLiveTokenResume();
    }
    if (strcmp(mode, "missing-downstream-ack") == 0) {
        return runMissingDownstreamAck();
    }
    if (strcmp(mode, "commit-then-abort") == 0) {
        return runCommitThenAbort();
    }
    if (strcmp(mode, "abort-then-commit") == 0) {
        return runAbortThenCommit();
    }

    emitMsg("unknown-mode\n");
    return 2;
}
