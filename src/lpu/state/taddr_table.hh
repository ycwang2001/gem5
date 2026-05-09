#ifndef __LPU_STATE_TADDR_TABLE_HH__
#define __LPU_STATE_TADDR_TABLE_HH__

#include <array>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include "base/statistics.hh"
#include "lpu/common/LpuClockedModule.hh"
#include "lpu/common/LpuTypes.hh"
#include "lpu/state/completion_table.hh"
#include "lpu/state/token.hh"

namespace gem5::lpu
{

enum class TAddrClass : uint8_t
{
    Data = 0,
    Acc = 1,
    Profile2 = 2,
    Profile3 = 3
};

enum class TAddrRoleHint : uint8_t
{
    Generic = 0,
    SP = 1,
    OAcc = 2,
    Workspace = 3
};

struct TAddr
{
    uint32_t bits = 0;

    bool validBits() const { return bits != 0; }
};

struct TAddrBits
{
    uint16_t slot = 0;
    uint16_t epoch = 0;
    TAddrClass classTag = TAddrClass::Data;
    uint8_t profileTag = 0;
    uint8_t kind = 0;
};

struct TAddrEntry
{
    bool valid = false;
    uint16_t epoch = 1;
    ContextID ownerCtx = InvalidContextID;
    TAddrClass allocClass = TAddrClass::Data;
    TAddrRoleHint roleHint = TAddrRoleHint::Generic;
    uint8_t setId = 0;
    uint8_t preferredGroup = 0;
    uint8_t groupMask = 0;
    uint8_t baseWindow = 0;
    uint32_t baseOffset = 0;
    uint32_t sizeBytes = 0;
    uint16_t refcnt = 0;
    bool freeLock = false;
    uint32_t protectionGeneration = 0;
    uint8_t parity = 0;
};

struct TAddrAllocReq
{
    LpuReqHeader header;
    uint64_t requestWord = 0;
    uint32_t nunitLog2 = 0;
    TAddrClass allocClass = TAddrClass::Data;
    uint8_t allocFlags = 0;
    TAddrRoleHint roleHint = TAddrRoleHint::Generic;
    uint8_t setId = 0;
    uint8_t groupMask = 0;
    PayloadOwnership ownership = PayloadOwnership::CopiedBytes;
};

struct TAddrAllocResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Reject;
    TAddr taddr;
    bool zeroResultNoSpace = false;
    LpuErrorCode error = LpuErrorCode::None;
    Tick retryAfter = 0;
    DebugId debugId;
};

struct TAddrFreeReq
{
    LpuReqHeader header;
    TAddr taddr;
    uint64_t rs2 = 0;
};

struct TAddrFreeResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Reject;
    LpuErrorCode error = LpuErrorCode::None;
    bool freed = false;
    Tick retryAfter = 0;
    DebugId debugId;
};

enum class TAddrAccessKind
{
    Read,
    Write,
    ReadWrite,
    Accumulate
};

struct TAddrAccess
{
    TAddr taddr;
    uint32_t offset = 0;
    uint32_t sizeBytes = 0;
    TAddrClass requiredClass = TAddrClass::Data;
    TAddrAccessKind accessKind = TAddrAccessKind::Read;
    const char *role = nullptr;
};

struct TAddrRefAcquireReq
{
    LpuReqHeader header;
    TfeAcceptId acceptId = 0;
    Token provisionalToken;
    std::vector<TAddrAccess> accesses;
    bool atomicWithQueueEnqueue = true;
};

struct TAddrRefReservation
{
    TfeAcceptId acceptId = 0;
    Token provisionalToken;
    std::vector<TAddrAccess> accesses;
    uint64_t leaseDigest = 0;
    TfeReservationState state = TfeReservationState::None;
    DebugId debugId;
};

struct TAddrRefAcquireResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Reject;
    std::vector<TAddrRefReservation> reservations;
    LpuErrorCode error = LpuErrorCode::None;
    Tick retryAfter = 0;
    DebugId debugId;
};

struct TAddrCommitAcceptReq
{
    LpuReqHeader header;
    TfeAcceptId acceptId = 0;
    Token provisionalToken;
    std::vector<TAddrRefReservation> reservations;
};

struct TAddrCommitAcceptResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Accept;
    LpuErrorCode error = LpuErrorCode::None;
    DebugId debugId;
};

struct TAddrAbortAcceptReq
{
    LpuReqHeader header;
    TfeAcceptId acceptId = 0;
    Token provisionalToken;
    std::vector<TAddrRefReservation> reservations;
    TfeReservationAbortReason reason = TfeReservationAbortReason::None;
};

struct TAddrAbortAcceptResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Accept;
    LpuErrorCode error = LpuErrorCode::None;
    DebugId debugId;
};

struct TAddrRefReleaseReq
{
    LpuReqHeader header;
    Token token;
    std::vector<TAddrAccess> accesses;
};

struct TAddrLookupReq
{
    LpuReqHeader header;
    TAddrAccess access;
};

struct TAddrLookupResp
{
    LpuRespHeader header;
    LpuStatus status = LpuStatus::Reject;
    LpuErrorCode error = LpuErrorCode::None;
    uint8_t baseWindow = 0;
    uint32_t baseOffset = 0;
    uint32_t normalizedByteAddr = 0;
    uint32_t sizeBytes = 0;
    TAddrClass allocClass = TAddrClass::Data;
    TAddrRoleHint roleHint = TAddrRoleHint::Generic;
    uint8_t setId = 0;
    uint8_t preferredGroup = 0;
    uint8_t groupMask = 0;
    DebugId debugId;
};

using TAddrRefResp = TAddrFreeResp;

TAddr encodeTAddr(const TAddrBits &parts);
TAddrBits decodeTAddr(TAddr taddr);

class TAddrTable : public LpuClockedModule
{
  public:
    TAddrTable(
        const std::string &name, uint64_t tmem_size,
        statistics::Group *stats_parent);

    TAddrAllocResp tryAllocAtRobHead(const TAddrAllocReq &req);
    TAddrFreeResp tryFreeAtRobHead(const TAddrFreeReq &req);
    TAddrLookupResp lookup(const TAddrLookupReq &req) const;
    TAddrRefAcquireResp tryAcquireRefs(const TAddrRefAcquireReq &req);
    TAddrCommitAcceptResp commitAccept(const TAddrCommitAcceptReq &req);
    TAddrAbortAcceptResp abortAccept(const TAddrAbortAcceptReq &req);
    TAddrRefResp tryReleaseRefs(const TAddrRefReleaseReq &req);
    TAddrEntry peekEntry(TAddr taddr) const;
    bool hasPendingCommit() const;
    bool hasSerializableLiveState() const;

    void evaluate() override;
    void commitTick() override;
    DrainState drain() override;
    void serialize(CheckpointOut &cp) const override;
    void unserialize(CheckpointIn &cp) override;

  private:
    static constexpr uint32_t allocationQuantumBytes = 32;
    static constexpr uint32_t windowBytes = 64 * 1024;
    static constexpr uint16_t maxSlots = 4096;
    static constexpr uint16_t maxEncodedEpoch = 0x0fff;
    static constexpr uint8_t taddrKind = 1;
    static constexpr uint8_t maxGroups = 4;
    static constexpr uint16_t maxRefcnt = 0xffff;

    struct AllocIntent
    {
        TAddrAllocReq req;
        uint16_t slot = 0;
        TAddr taddr;
        TAddrEntry entry;
        bool zeroResultNoSpace = false;
    };

    struct FreeIntent
    {
        TAddrFreeReq req;
        uint16_t slot = 0;
    };

    struct RefAcquireIntent
    {
        TAddrCommitAcceptReq req;
    };

    struct RefReleaseIntent
    {
        TAddrRefReleaseReq req;
    };

    struct CommitStatsDelta
    {
        uint64_t allocAccepted = 0;
        uint64_t allocZeroNoSpace = 0;
        uint64_t allocRejectMalformed = 0;
        uint64_t freeAccepted = 0;
        uint64_t freeRejectBusy = 0;
        uint64_t staleRejects = 0;
        uint64_t boundsFaults = 0;
        uint64_t protectionFaults = 0;
        uint64_t refAcquireAccepted = 0;
        uint64_t refReleaseAccepted = 0;
        std::array<uint64_t, 4> bytesByClass = {};
        std::array<uint64_t, 4> bytesByPlacementGroup = {};
    };

    struct CommitBundle
    {
        bool active = false;
        bool evaluated = false;
        std::vector<RefReleaseIntent> releaseIntents;
        std::vector<FreeIntent> freeIntents;
        std::vector<AllocIntent> allocIntents;
        std::vector<RefAcquireIntent> acquireIntents;
        CommitStatsDelta stats;
    };

    struct DecodedAlloc
    {
        uint32_t nunitLog2 = 0;
        TAddrClass allocClass = TAddrClass::Data;
        uint8_t flags = 0;
        TAddrRoleHint roleHint = TAddrRoleHint::Generic;
        uint8_t setId = 0;
        uint8_t groupMask = 0;
        uint32_t sizeBytes = 0;
    };

    struct LookupResult
    {
        LpuStatus status = LpuStatus::Reject;
        LpuErrorCode error = LpuErrorCode::None;
        uint16_t slot = 0;
        TAddrBits bits;
        TAddrEntry entry;
        uint32_t normalizedByteAddr = 0;
    };

    struct TAddrStats : public statistics::Group
    {
        explicit TAddrStats(statistics::Group *parent);

        statistics::Scalar allocAccepted;
        statistics::Scalar allocZeroNoSpace;
        statistics::Scalar allocRejectMalformed;
        statistics::Scalar freeAccepted;
        statistics::Scalar freeRejectBusy;
        statistics::Scalar staleRejects;
        statistics::Scalar boundsFaults;
        statistics::Scalar protectionFaults;
        statistics::Scalar refAcquireAccepted;
        statistics::Scalar refReleaseAccepted;
        statistics::Vector bytesByClass;
        statistics::Vector bytesByPlacementGroup;
    };

    void ensureCommitBundle();
    std::vector<TAddrEntry> buildWorkingEntries(
        std::deque<uint16_t> *working_free_slots = nullptr,
        bool *working_epoch_wrap_blocked = nullptr) const;
    void applyReleaseIntent(std::vector<TAddrEntry> &entry_state,
                            const RefReleaseIntent &intent) const;
    void applyFreeIntent(
        std::vector<TAddrEntry> &entry_state,
        std::deque<uint16_t> &free_slots,
        bool &epoch_wrap_blocked,
        const FreeIntent &intent) const;
    void applyAllocIntent(
        std::vector<TAddrEntry> &entry_state,
        std::deque<uint16_t> &free_slots,
        const AllocIntent &intent) const;
    void applyAcquireIntent(std::vector<TAddrEntry> &entry_state,
                            const RefAcquireIntent &intent) const;
    bool decodeAllocReq(
        const TAddrAllocReq &req, DecodedAlloc &decoded,
        LpuErrorCode &error) const;
    bool findFreeRange(
        const std::vector<TAddrEntry> &entry_state,
        const DecodedAlloc &decoded, uint32_t &normalized_base,
        uint8_t &preferred_group) const;
    uint8_t chooseInitialGroup(const DecodedAlloc &decoded) const;
    uint8_t effectiveGroupMask(const DecodedAlloc &decoded) const;
    bool validClass(TAddrClass alloc_class) const;
    bool validRole(TAddrRoleHint role_hint) const;
    bool validGroup(uint8_t group) const;
    bool bumpEntryEpoch(TAddrEntry &entry, bool &epoch_wrap_blocked) const;
    void returnSlotToFree(std::deque<uint16_t> &free_slots,
                          uint16_t slot) const;
    LookupResult lookupInEntries(
        const std::vector<TAddrEntry> &entry_state,
        const TAddrLookupReq &req) const;
    bool ownerMatches(
        const TAddrEntry &entry, const LpuReqHeader &header) const;
    uint64_t leaseDigest(const std::vector<TAddrAccess> &accesses) const;
    std::vector<std::pair<uint16_t, uint16_t>> accessDeltas(
        const std::vector<TAddrEntry> &entry_state,
        const LpuReqHeader &header,
        const std::vector<TAddrAccess> &accesses) const;
    uint8_t computeParity(const TAddrEntry &entry) const;
    bool parityValid(const TAddrEntry &entry) const;
    void refreshParity(TAddrEntry &entry) const;
    void applyStatsDelta(const CommitStatsDelta &delta);
    TAddrAllocResp rejectAlloc(
        const TAddrAllocReq &req, LpuErrorCode error) const;
    TAddrFreeResp rejectFree(
        const TAddrFreeReq &req, LpuErrorCode error) const;
    TAddrLookupResp rejectLookup(
        const TAddrLookupReq &req, LpuErrorCode error) const;
    TAddrRefAcquireResp rejectAcquire(
        const TAddrRefAcquireReq &req, LpuErrorCode error) const;
    TAddrCommitAcceptResp rejectCommit(
        const TAddrCommitAcceptReq &req, LpuErrorCode error) const;
    TAddrRefResp rejectRelease(
        const TAddrRefReleaseReq &req, LpuErrorCode error) const;

    std::string tableName;
    uint64_t tmemSize = 0;
    std::vector<TAddrEntry> entries;
    std::deque<uint16_t> freeSlots;
    bool epochWrapBlocked = false;
    CommitBundle pendingCommit;
    TAddrStats stats;
};

} // namespace gem5::lpu

#endif // __LPU_STATE_TADDR_TABLE_HH__
