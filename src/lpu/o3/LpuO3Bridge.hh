#ifndef __LPU_O3_LPU_O3_BRIDGE_HH__
#define __LPU_O3_LPU_O3_BRIDGE_HH__

#include <string>
#include <unordered_map>

#include "lpu/common/LpuTypes.hh"
#include "lpu/Xtm.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

class LPUTile;
enum class CompletionEngine : uint8_t;
enum class CompletionUpdateKind : uint8_t;
enum class LpuErrorCode : uint8_t;
struct CompletionCommitAcceptResp;
struct CompletionReserveReq;
struct CompletionUpdateReq;
struct Token;

enum class Pr2HarnessMode : uint64_t
{
    None = 0,
    ReserveAbort = 0x5052320000000001ULL,
    DoneOk = 0x5052320000000002ULL,
    ExecDoneOnly = 0x5052320000000003ULL,
    DoneErr = 0x5052320000000004ULL,
    ReleaseGated = 0x5052320000000005ULL,
    DirectVisDoneOk = 0x5052320000000006ULL,
    DoubleObserver = 0x5052320000000007ULL,
    TerrStickySuppressed = 0x5052320000000008ULL,
    TwaitDoneOk = 0x5052320000000009ULL,
    StaleAfterReuse = 0x505232000000000aULL,
    MissingDownstreamAck = 0x505232000000000bULL,
    CommitThenAbort = 0x505232000000000cULL,
    AbortThenCommit = 0x505232000000000dULL,
    DoneErrDoubleObserver = 0x505232000000000eULL,
    ObserveThenReleaseReuse = 0x505232000000000fULL,
    DoneErrObserveThenReleaseReuse = 0x5052320000000010ULL,
    VisibilityReleaseBlocksTerminal = 0x5052320000000011ULL,
    ForeignContextRejected = 0x5052320000000012ULL,
    TerrOwnerFromAcceptedSlot = 0x5052320000000013ULL,
    SplitReleaseLedger = 0x5052320000000014ULL,
    GuestObserveReleaseDoneOk = 0x5052320000000015ULL,
    GuestObserveReleaseDoneErr = 0x5052320000000016ULL,
    GuestReleaseReuse = 0x5052320000000017ULL,
    ForeignTidRejectedToken = 0x5052320000000018ULL,
    GuestVisibilityBlockedToken = 0x5052320000000019ULL,
    GuestVisibilityReleaseDoneOk = 0x505232000000001aULL,
    ForeignReleaseOwnerRejected = 0x505232000000001bULL,
    ReturnLastDescriptorDigest = 0x505232000000001cULL,
};

class LpuO3Bridge
{
  public:
    explicit LpuO3Bridge(LPUTile &owner);

    XtmO3Response tryExecuteAtRobHead(const XtmO3Command &cmd);
    void squashYoungerThan(
        ThreadID tid, InstSeqNum seq_num, uint64_t squashed_xtm);
    void notifyDynInstExecuted(ThreadID tid, InstSeqNum seq_num);
    bool hasSerializableState() const;
    void serialize(CheckpointOut &cp) const;
    void unserialize(CheckpointIn &cp);

  private:
    struct XtmAttemptRecord
    {
        XtmO3Command command;
        XtmOpcode opcode = XtmOpcode::Tdma;
        uint64_t attempts = 0;
        XtmCommitStallReason firstReason = XtmCommitStallReason::None;
        XtmCommitStallReason lastReason = XtmCommitStallReason::None;
        Tick firstTick = 0;
        Tick lastTick = 0;
        bool accepted = false;
        bool hasCommand = false;
    };

    using AttemptTable = std::unordered_map<
        RobKey, XtmAttemptRecord, RobKeyHash>;
    using ResponseCache = std::unordered_map<
        RobKey, XtmO3Response, RobKeyHash>;

    XtmAttemptRecord &recordAttempt(const XtmO3Command &cmd);
    void recordRetry(
        const XtmO3Command &cmd, XtmCommitStallReason stall_reason);
    void recordAccepted(const XtmO3Command &cmd, const XtmO3Response &resp);
    void recordAccepted(
        const XtmO3Command &cmd, const XtmO3Response &resp, Token token);
    XtmO3Response syncFault(
        const XtmO3Command &cmd, const std::string &reason);
    void eraseRobKey(ThreadID tid, InstSeqNum seq_num);
    void scheduleOwnerTick();
    CompletionReserveReq makeReserveReq(
        const XtmO3Command &cmd, CompletionEngine engine,
        uint64_t resource_mask) const;
    CompletionUpdateReq makeUpdateReq(
        const XtmO3Command &cmd, Token token,
        CompletionUpdateKind kind, LpuErrorCode errcode,
        uint64_t release_mask) const;
    CompletionUpdateReq makeReleaseUpdateReq(
        const XtmO3Command &cmd, Token token, uint64_t visibility_mask,
        uint64_t reuse_mask) const;
    XtmO3Response acceptTcpReservationForPr2Harness(
        const XtmO3Command &cmd, CompletionEngine engine,
        uint64_t resource_mask, CompletionCommitAcceptResp *commit_out);
    XtmO3Response runPr2Harness(
        const XtmO3Command &cmd, Pr2HarnessMode mode);

    LPUTile &owner;
    AttemptTable attempts;
    ResponseCache acceptedResponses;
    std::unordered_map<ThreadID, uint64_t> pr2GuestReleaseTokenBits;
};

} // namespace gem5::lpu

#endif // __LPU_O3_LPU_O3_BRIDGE_HH__
