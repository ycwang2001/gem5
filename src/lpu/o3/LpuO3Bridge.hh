#ifndef __LPU_O3_LPU_O3_BRIDGE_HH__
#define __LPU_O3_LPU_O3_BRIDGE_HH__

#include <unordered_map>

#include "lpu/Xtm.hh"

namespace gem5::lpu
{

class LPUTile;

class LpuO3Bridge
{
  public:
    explicit LpuO3Bridge(LPUTile &owner);

    XtmO3Response tryExecuteAtRobHead(const XtmO3Command &cmd);
    void squashYoungerThan(
        ThreadID tid, InstSeqNum seq_num, uint64_t squashed_xtm);
    void notifyDynInstExecuted(ThreadID tid, InstSeqNum seq_num);

  private:
    struct RobKey
    {
        ThreadID tid = InvalidThreadID;
        InstSeqNum seqNum = 0;

        bool operator==(const RobKey &that) const
        {
            return tid == that.tid && seqNum == that.seqNum;
        }
    };

    struct RobKeyHash
    {
        std::size_t operator()(const RobKey &key) const;
    };

    struct XtmAttemptRecord
    {
        XtmOpcode opcode = XtmOpcode::Tdma;
        uint64_t attempts = 0;
        XtmCommitStallReason firstReason = XtmCommitStallReason::None;
        XtmCommitStallReason lastReason = XtmCommitStallReason::None;
        Tick firstTick = 0;
        Tick lastTick = 0;
        bool accepted = false;
    };

    using AttemptTable = std::unordered_map<
        RobKey, XtmAttemptRecord, RobKeyHash>;
    using ResponseCache = std::unordered_map<
        RobKey, XtmO3Response, RobKeyHash>;

    XtmAttemptRecord &recordAttempt(const XtmO3Command &cmd);
    void recordRetry(
        const XtmO3Command &cmd, XtmCommitStallReason stall_reason);
    void recordAccepted(const XtmO3Command &cmd, const XtmO3Response &resp);
    void eraseRobKey(ThreadID tid, InstSeqNum seq_num);

    LPUTile &owner;
    AttemptTable attempts;
    ResponseCache acceptedResponses;
};

} // namespace gem5::lpu

#endif // __LPU_O3_LPU_O3_BRIDGE_HH__
