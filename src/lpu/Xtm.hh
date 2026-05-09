#ifndef __LPU_XTM_HH__
#define __LPU_XTM_HH__

#include "base/types.hh"
#include "cpu/inst_seq.hh"
#include "sim/faults.hh"

namespace gem5::lpu
{

enum class XtmOpcode
{
    Tdma,
    Tcp,
    TmmaLaunch,
    Tld,
    Tst,
    Talloc,
    Tfree,
    Tquery,
    Twait,
    TfenceDesc
};

enum class XtmO3Result
{
    Completed,
    RetryLater,
    SyncFault
};

enum class XtmCommitStallReason
{
    None,
    DescriptorParserBusy,
    CompletionSlotUnavailable,
    TargetQueueFull,
    TAddrRefcountUnavailable,
    TAddrAllocatorBusy,
    TokenBusy,
    FrontendPipelineBusy,
    LpuDrainInProgress,
    Unsupported
};

struct XtmO3Command
{
    ThreadID tid = InvalidThreadID;
    InstSeqNum seqNum = 0;
    XtmOpcode opcode = XtmOpcode::Tdma;
    RegVal rdArch = 0;
    RegVal rs1 = 0;
    RegVal rs2 = 0;
    RegVal rs3 = 0;
    RegVal rawInst = 0;
    Addr pc = 0;
    ContextID contextId = InvalidContextID;
    bool reservedFieldsValid = true;
};

struct XtmO3Response
{
    XtmO3Result result = XtmO3Result::RetryLater;
    RegVal rdValue = 0;
    bool writesRd = false;
    Fault fault = NoFault;
    XtmCommitStallReason stallReason = XtmCommitStallReason::None;
    Tick retryAfter = 0;
};

} // namespace gem5::lpu

#endif // __LPU_XTM_HH__
