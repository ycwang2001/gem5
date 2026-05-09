#include "lpu/state/taddr_table.hh"

#include <algorithm>
#include <limits>
#include <vector>

#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/LpuTAddr.hh"
#include "sim/core.hh"
#include "sim/serialize.hh"

namespace gem5::lpu
{

namespace
{

uint32_t
alignUp(uint32_t value, uint32_t align)
{
    return (value + align - 1) & ~(align - 1);
}

uint64_t
fnvUpdate(uint64_t hash, uint64_t value)
{
    for (unsigned i = 0; i < sizeof(value); ++i) {
        hash ^= (value >> (i * 8)) & 0xff;
        hash *= 1099511628211ULL;
    }
    return hash;
}

} // namespace

TAddr
encodeTAddr(const TAddrBits &parts)
{
    return TAddr{
        static_cast<uint32_t>(parts.slot & 0x0fff) |
        (static_cast<uint32_t>(parts.epoch & 0x0fff) << 12) |
        (static_cast<uint32_t>(parts.classTag) << 24) |
        (static_cast<uint32_t>(parts.profileTag & 0x0f) << 26) |
        (static_cast<uint32_t>(parts.kind & 0x03) << 30)};
}

TAddrBits
decodeTAddr(TAddr taddr)
{
    TAddrBits parts;
    parts.slot = taddr.bits & 0x0fff;
    parts.epoch = (taddr.bits >> 12) & 0x0fff;
    parts.classTag = static_cast<TAddrClass>((taddr.bits >> 24) & 0x03);
    parts.profileTag = (taddr.bits >> 26) & 0x0f;
    parts.kind = (taddr.bits >> 30) & 0x03;
    return parts;
}

TAddrTable::TAddrStats::TAddrStats(statistics::Group *parent)
    : statistics::Group(parent, "taddr"),
      ADD_STAT(allocAccepted, statistics::units::Count::get(),
               "TAddr allocations committed with nonzero handle"),
      ADD_STAT(allocZeroNoSpace, statistics::units::Count::get(),
               "TAddr allocations that returned zero due to exhaustion"),
      ADD_STAT(allocRejectMalformed, statistics::units::Count::get(),
               "Malformed or unsupported TAddr allocation requests"),
      ADD_STAT(freeAccepted, statistics::units::Count::get(),
               "TAddr frees committed"),
      ADD_STAT(freeRejectBusy, statistics::units::Count::get(),
               "TAddr frees rejected because refcnt or lock was live"),
      ADD_STAT(staleRejects, statistics::units::Count::get(),
               "Stale, invalid, or foreign TAddr handles rejected"),
      ADD_STAT(boundsFaults, statistics::units::Count::get(),
               "TAddr bounds and offset overflow rejects"),
      ADD_STAT(protectionFaults, statistics::units::Count::get(),
               "TAddr owner/protection/class rejects"),
      ADD_STAT(refAcquireAccepted, statistics::units::Count::get(),
               "TAddr refcount acquire bundles committed"),
      ADD_STAT(refReleaseAccepted, statistics::units::Count::get(),
               "TAddr refcount release bundles committed"),
      bytesByClass(this, "bytesByClass", statistics::units::Byte::get(),
                   "Allocated bytes by TAddr class"),
      bytesByPlacementGroup(this, "bytesByPlacementGroup",
                            statistics::units::Byte::get(),
                            "Allocated bytes by preferred placement group")
{
    bytesByClass.init(4);
    bytesByClass.subname(0, "DATA");
    bytesByClass.subname(1, "ACC");
    bytesByClass.subname(2, "PROFILE2");
    bytesByClass.subname(3, "PROFILE3");

    bytesByPlacementGroup.init(4);
    bytesByPlacementGroup.subname(0, "BG_SP0");
    bytesByPlacementGroup.subname(1, "BG_O0");
    bytesByPlacementGroup.subname(2, "BG_SP1");
    bytesByPlacementGroup.subname(3, "BG_O1");
}

TAddrTable::TAddrTable(
    const std::string &name, uint64_t tmem_size,
    statistics::Group *stats_parent)
    : tableName(name),
      tmemSize(tmem_size),
      entries(maxSlots),
      stats(stats_parent)
{
    fatal_if(tmemSize != windowBytes * maxGroups,
             "%s requires 256KiB TMEM, got %llu bytes\n",
             tableName.c_str(), static_cast<unsigned long long>(tmemSize));

    entries[0].epoch = 0;
    for (uint16_t i = 1; i < entries.size(); ++i) {
        entries[i].epoch = 1;
        refreshParity(entries[i]);
        freeSlots.push_back(i);
    }
}

void
TAddrTable::ensureCommitBundle()
{
    if (!pendingCommit.active) {
        pendingCommit = CommitBundle{};
        pendingCommit.active = true;
    }
}

bool
TAddrTable::validClass(TAddrClass alloc_class) const
{
    return alloc_class == TAddrClass::Data || alloc_class == TAddrClass::Acc;
}

bool
TAddrTable::validRole(TAddrRoleHint role_hint) const
{
    return role_hint == TAddrRoleHint::Generic ||
        role_hint == TAddrRoleHint::SP ||
        role_hint == TAddrRoleHint::OAcc ||
        role_hint == TAddrRoleHint::Workspace;
}

bool
TAddrTable::validGroup(uint8_t group) const
{
    return group < maxGroups;
}

bool
TAddrTable::ownerMatches(
    const TAddrEntry &entry, const LpuReqHeader &header) const
{
    return header.contextId == InvalidContextID ||
        entry.ownerCtx == InvalidContextID || entry.ownerCtx == header.contextId;
}

uint8_t
TAddrTable::computeParity(const TAddrEntry &entry) const
{
    uint64_t folded = entry.valid;
    folded ^= static_cast<uint64_t>(entry.epoch) << 1;
    folded ^= static_cast<uint64_t>(entry.ownerCtx) << 13;
    folded ^= static_cast<uint64_t>(entry.allocClass) << 21;
    folded ^= static_cast<uint64_t>(entry.roleHint) << 23;
    folded ^= static_cast<uint64_t>(entry.setId) << 25;
    folded ^= static_cast<uint64_t>(entry.preferredGroup) << 29;
    folded ^= static_cast<uint64_t>(entry.groupMask) << 33;
    folded ^= static_cast<uint64_t>(entry.baseWindow) << 37;
    folded ^= static_cast<uint64_t>(entry.baseOffset) << 41;
    folded ^= static_cast<uint64_t>(entry.sizeBytes) << 7;
    folded ^= static_cast<uint64_t>(entry.refcnt) << 17;
    folded ^= static_cast<uint64_t>(entry.freeLock) << 31;
    folded ^= static_cast<uint64_t>(entry.protectionGeneration) << 3;
    folded ^= folded >> 32;
    folded ^= folded >> 16;
    folded ^= folded >> 8;
    return folded & 0xff;
}

bool
TAddrTable::parityValid(const TAddrEntry &entry) const
{
    return entry.parity == computeParity(entry);
}

void
TAddrTable::refreshParity(TAddrEntry &entry) const
{
    entry.parity = computeParity(entry);
}

bool
TAddrTable::decodeAllocReq(
    const TAddrAllocReq &req, DecodedAlloc &decoded,
    LpuErrorCode &error) const
{
    const uint64_t request_word = req.requestWord;
    if ((request_word >> 16) != 0) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }

    decoded.nunitLog2 = request_word & 0x0f;
    decoded.allocClass = static_cast<TAddrClass>((request_word >> 4) & 0x0f);
    decoded.flags = (request_word >> 8) & 0xff;
    decoded.roleHint =
        static_cast<TAddrRoleHint>((decoded.flags >> 1) & 0x03);
    decoded.setId = decoded.flags & 0x01;
    decoded.groupMask = (decoded.flags >> 4) & 0x0f;
    if (decoded.groupMask == 0) {
        decoded.groupMask = 0x0f;
    }

    if (!validClass(decoded.allocClass) ||
        !validRole(decoded.roleHint) ||
        (decoded.groupMask & ~0x0f) != 0) {
        error = LpuErrorCode::InvalidDescriptor;
        return false;
    }

    if (decoded.nunitLog2 >= 32) {
        error = LpuErrorCode::BoundsFault;
        return false;
    }
    const uint64_t units = 1ULL << decoded.nunitLog2;
    const uint64_t size = units * allocationQuantumBytes;
    if (size == 0 || size > tmemSize ||
        size > std::numeric_limits<uint32_t>::max()) {
        error = LpuErrorCode::BoundsFault;
        return false;
    }
    decoded.sizeBytes = static_cast<uint32_t>(size);
    return true;
}

uint8_t
TAddrTable::effectiveGroupMask(const DecodedAlloc &decoded) const
{
    uint8_t mask = decoded.groupMask & 0x0f;
    return mask == 0 ? 0x0f : mask;
}

uint8_t
TAddrTable::chooseInitialGroup(const DecodedAlloc &decoded) const
{
    const bool acc_like = decoded.allocClass == TAddrClass::Acc ||
        decoded.roleHint == TAddrRoleHint::OAcc;
    const bool high_set = (decoded.setId & 0x1) != 0;
    uint8_t preferred = 0;
    if (acc_like) {
        preferred = high_set ? 3 : 1;
    } else {
        preferred = high_set ? 2 : 0;
    }

    const uint8_t mask = effectiveGroupMask(decoded);
    if ((mask & (1U << preferred)) != 0) {
        return preferred;
    }
    for (uint8_t group = 0; group < maxGroups; ++group) {
        if ((mask & (1U << group)) != 0) {
            return group;
        }
    }
    return 0;
}

bool
TAddrTable::findFreeRange(
    const std::vector<TAddrEntry> &entry_state,
    const DecodedAlloc &decoded, uint32_t &normalized_base,
    uint8_t &preferred_group) const
{
    const uint8_t first_group = chooseInitialGroup(decoded);
    const uint8_t mask = effectiveGroupMask(decoded);

    for (uint8_t step = 0; step < maxGroups; ++step) {
        const uint8_t group = (first_group + step) % maxGroups;
        if ((mask & (1U << group)) == 0) {
            continue;
        }

        uint32_t candidate = 0;
        while (candidate <= windowBytes &&
               decoded.sizeBytes <= windowBytes - candidate) {
            bool advanced = false;
            for (const auto &entry : entry_state) {
                if (!entry.valid || entry.baseWindow != group) {
                    continue;
                }
                const uint32_t entry_end =
                    entry.baseOffset + entry.sizeBytes;
                const uint32_t candidate_end =
                    candidate + decoded.sizeBytes;
                if (entry.baseOffset < candidate_end &&
                    entry_end > candidate) {
                    candidate = alignUp(entry_end, allocationQuantumBytes);
                    advanced = true;
                    break;
                }
            }
            if (!advanced) {
                preferred_group = group;
                normalized_base = group * windowBytes + candidate;
                return true;
            }
        }
    }

    return false;
}

TAddrTable::LookupResult
TAddrTable::lookupInEntries(
    const std::vector<TAddrEntry> &entry_state,
    const TAddrLookupReq &req) const
{
    LookupResult result;
    result.bits = decodeTAddr(req.access.taddr);

    if (!req.access.taddr.validBits() || result.bits.slot == 0 ||
        result.bits.slot >= entry_state.size() ||
        result.bits.epoch == 0 || result.bits.kind != taddrKind ||
        result.bits.profileTag != 0 || !validClass(result.bits.classTag)) {
        result.error = LpuErrorCode::StaleTAddr;
        return result;
    }

    const auto &entry = entry_state[result.bits.slot];
    if (!entry.valid || entry.epoch != result.bits.epoch ||
        entry.allocClass != result.bits.classTag || !parityValid(entry)) {
        result.error = LpuErrorCode::StaleTAddr;
        return result;
    }
    if (!ownerMatches(entry, req.header) ||
        entry.allocClass != req.access.requiredClass) {
        result.error = LpuErrorCode::ProtectionFault;
        return result;
    }

    const uint64_t end =
        static_cast<uint64_t>(req.access.offset) + req.access.sizeBytes;
    if (end < req.access.offset || end > entry.sizeBytes) {
        result.error = LpuErrorCode::BoundsFault;
        return result;
    }

    const uint64_t normalized =
        static_cast<uint64_t>(entry.baseWindow) * windowBytes +
        entry.baseOffset + req.access.offset;
    if (normalized + req.access.sizeBytes > tmemSize) {
        result.error = LpuErrorCode::BoundsFault;
        return result;
    }

    result.status = LpuStatus::Accept;
    result.error = LpuErrorCode::None;
    result.slot = result.bits.slot;
    result.entry = entry;
    result.normalizedByteAddr = normalized;
    return result;
}

TAddrLookupResp
TAddrTable::lookup(const TAddrLookupReq &req) const
{
    const auto result = lookupInEntries(entries, req);
    if (result.status != LpuStatus::Accept) {
        return rejectLookup(req, result.error);
    }

    TAddrLookupResp resp;
    resp.header.sourceModule = "TAddrTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Accept;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Accept;
    resp.baseWindow = result.entry.baseWindow;
    resp.baseOffset = result.entry.baseOffset;
    resp.normalizedByteAddr = result.normalizedByteAddr;
    resp.sizeBytes = result.entry.sizeBytes;
    resp.allocClass = result.entry.allocClass;
    resp.roleHint = result.entry.roleHint;
    resp.setId = result.entry.setId;
    resp.preferredGroup = result.entry.preferredGroup;
    resp.groupMask = result.entry.groupMask;
    resp.debugId = req.header.debugId;
    return resp;
}

TAddrAllocResp
TAddrTable::tryAllocAtRobHead(const TAddrAllocReq &req)
{
    ensureCommitBundle();

    DecodedAlloc decoded;
    LpuErrorCode error = LpuErrorCode::None;
    if (!decodeAllocReq(req, decoded, error)) {
        ++pendingCommit.stats.allocRejectMalformed;
        return rejectAlloc(req, error);
    }

    std::deque<uint16_t> working_free_slots;
    bool working_epoch_wrap_blocked = false;
    auto working_entries = buildWorkingEntries(
        &working_free_slots, &working_epoch_wrap_blocked);

    if (working_free_slots.empty() || working_epoch_wrap_blocked) {
        AllocIntent intent;
        intent.req = req;
        intent.zeroResultNoSpace = true;
        pendingCommit.allocIntents.push_back(intent);
        ++pendingCommit.stats.allocZeroNoSpace;

        TAddrAllocResp resp;
        resp.header.sourceModule = "TAddrTable";
        resp.header.destModule = req.header.sourceModule;
        resp.header.status = LpuStatus::Accept;
        resp.header.tid = req.header.tid;
        resp.header.contextId = req.header.contextId;
        resp.header.seqNum = req.header.seqNum;
        resp.header.debugId = req.header.debugId;
        resp.status = LpuStatus::Accept;
        resp.zeroResultNoSpace = true;
        resp.debugId = req.header.debugId;
        return resp;
    }

    uint32_t normalized_base = 0;
    uint8_t preferred_group = 0;
    if (!findFreeRange(
            working_entries, decoded, normalized_base, preferred_group)) {
        AllocIntent intent;
        intent.req = req;
        intent.zeroResultNoSpace = true;
        pendingCommit.allocIntents.push_back(intent);
        ++pendingCommit.stats.allocZeroNoSpace;

        TAddrAllocResp resp;
        resp.header.sourceModule = "TAddrTable";
        resp.header.destModule = req.header.sourceModule;
        resp.header.status = LpuStatus::Accept;
        resp.header.tid = req.header.tid;
        resp.header.contextId = req.header.contextId;
        resp.header.seqNum = req.header.seqNum;
        resp.header.debugId = req.header.debugId;
        resp.status = LpuStatus::Accept;
        resp.zeroResultNoSpace = true;
        resp.debugId = req.header.debugId;
        return resp;
    }

    const uint16_t slot = working_free_slots.front();
    TAddrEntry entry;
    entry.valid = true;
    entry.epoch = working_entries[slot].epoch;
    entry.ownerCtx = req.header.contextId;
    entry.allocClass = decoded.allocClass;
    entry.roleHint = decoded.roleHint;
    entry.setId = decoded.setId;
    entry.preferredGroup = preferred_group;
    entry.groupMask = effectiveGroupMask(decoded);
    entry.baseWindow = preferred_group;
    entry.baseOffset = normalized_base - preferred_group * windowBytes;
    entry.sizeBytes = decoded.sizeBytes;
    entry.refcnt = 0;
    entry.freeLock = false;
    entry.protectionGeneration = 0;
    refreshParity(entry);

    TAddrBits parts;
    parts.slot = slot;
    parts.epoch = entry.epoch;
    parts.classTag = entry.allocClass;
    parts.profileTag = 0;
    parts.kind = taddrKind;

    AllocIntent intent;
    intent.req = req;
    intent.slot = slot;
    intent.entry = entry;
    intent.taddr = encodeTAddr(parts);
    pendingCommit.allocIntents.push_back(intent);

    ++pendingCommit.stats.allocAccepted;
    pendingCommit.stats.bytesByClass[static_cast<uint8_t>(entry.allocClass)] +=
        entry.sizeBytes;
    pendingCommit.stats.bytesByPlacementGroup[entry.preferredGroup] +=
        entry.sizeBytes;

    DPRINTF(LpuTAddr,
            "TAddr alloc slot=%u epoch=%u taddr=%#x size=%u group=%u "
            "[tid:%u] [sn:%llu]\n",
            slot, entry.epoch, intent.taddr.bits, entry.sizeBytes,
            entry.preferredGroup, req.header.tid, req.header.seqNum);

    TAddrAllocResp resp;
    resp.header.sourceModule = "TAddrTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Accept;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Accept;
    resp.taddr = intent.taddr;
    resp.debugId = req.header.debugId;
    return resp;
}

TAddrFreeResp
TAddrTable::tryFreeAtRobHead(const TAddrFreeReq &req)
{
    ensureCommitBundle();

    if (req.rs2 != 0) {
        ++pendingCommit.stats.staleRejects;
        return rejectFree(req, LpuErrorCode::InvalidDescriptor);
    }

    auto working_entries = buildWorkingEntries();
    TAddrLookupReq lookup_req;
    lookup_req.header = req.header;
    lookup_req.access.taddr = req.taddr;
    lookup_req.access.requiredClass = decodeTAddr(req.taddr).classTag;
    lookup_req.access.offset = 0;
    lookup_req.access.sizeBytes = 0;

    const auto result = lookupInEntries(working_entries, lookup_req);
    if (result.status != LpuStatus::Accept) {
        if (result.error == LpuErrorCode::BoundsFault) {
            ++pendingCommit.stats.boundsFaults;
        } else if (result.error == LpuErrorCode::ProtectionFault) {
            ++pendingCommit.stats.protectionFaults;
        } else {
            ++pendingCommit.stats.staleRejects;
        }
        return rejectFree(req, result.error);
    }

    const auto &entry = working_entries[result.slot];
    if (entry.refcnt != 0 || entry.freeLock) {
        ++pendingCommit.stats.freeRejectBusy;
        return rejectFree(req, LpuErrorCode::ProtectionFault);
    }

    FreeIntent intent;
    intent.req = req;
    intent.slot = result.slot;
    pendingCommit.freeIntents.push_back(intent);
    ++pendingCommit.stats.freeAccepted;

    DPRINTF(LpuTAddr,
            "TAddr free slot=%u epoch=%u taddr=%#x [tid:%u] [sn:%llu]\n",
            intent.slot, entry.epoch, req.taddr.bits,
            req.header.tid, req.header.seqNum);

    TAddrFreeResp resp;
    resp.header.sourceModule = "TAddrTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Accept;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Accept;
    resp.freed = true;
    resp.debugId = req.header.debugId;
    return resp;
}

uint64_t
TAddrTable::leaseDigest(const std::vector<TAddrAccess> &accesses) const
{
    uint64_t hash = 1469598103934665603ULL;
    for (const auto &access : accesses) {
        hash = fnvUpdate(hash, access.taddr.bits);
        hash = fnvUpdate(hash, access.offset);
        hash = fnvUpdate(hash, access.sizeBytes);
        hash = fnvUpdate(hash, static_cast<uint64_t>(access.requiredClass));
        hash = fnvUpdate(hash, static_cast<uint64_t>(access.accessKind));
    }
    return hash;
}

std::vector<std::pair<uint16_t, uint16_t>>
TAddrTable::accessDeltas(
    const std::vector<TAddrEntry> &entry_state,
    const LpuReqHeader &header,
    const std::vector<TAddrAccess> &accesses) const
{
    std::vector<std::pair<uint16_t, uint16_t>> deltas;
    for (const auto &access : accesses) {
        TAddrLookupReq req;
        req.header = header;
        req.access = access;
        const auto result = lookupInEntries(entry_state, req);
        if (result.status != LpuStatus::Accept) {
            continue;
        }

        auto it = std::find_if(
            deltas.begin(), deltas.end(),
            [&result](const std::pair<uint16_t, uint16_t> &delta) {
                return delta.first == result.slot;
            });
        if (it == deltas.end()) {
            deltas.emplace_back(result.slot, 1);
        } else {
            ++it->second;
        }
    }
    return deltas;
}

TAddrRefAcquireResp
TAddrTable::tryAcquireRefs(const TAddrRefAcquireReq &req)
{
    ensureCommitBundle();
    if (req.acceptId == 0 || !req.provisionalToken.validBits()) {
        return rejectAcquire(req, LpuErrorCode::InternalInvariant);
    }

    auto working_entries = buildWorkingEntries();
    std::vector<std::pair<uint16_t, uint16_t>> deltas;
    for (const auto &access : req.accesses) {
        TAddrLookupReq lookup_req;
        lookup_req.header = req.header;
        lookup_req.access = access;
        const auto result = lookupInEntries(working_entries, lookup_req);
        if (result.status != LpuStatus::Accept) {
            return rejectAcquire(req, result.error);
        }

        auto it = std::find_if(
            deltas.begin(), deltas.end(),
            [&result](const std::pair<uint16_t, uint16_t> &delta) {
                return delta.first == result.slot;
            });
        if (it == deltas.end()) {
            deltas.emplace_back(result.slot, 1);
        } else {
            ++it->second;
        }
    }

    for (const auto &[slot, delta] : deltas) {
        if (working_entries[slot].refcnt >
            maxRefcnt - static_cast<uint32_t>(delta)) {
            TAddrRefAcquireResp resp;
            resp.header.sourceModule = "TAddrTable";
            resp.header.destModule = req.header.sourceModule;
            resp.header.status = LpuStatus::Stall;
            resp.header.backpressure = LpuBackpressureClass::CreditUnavailable;
            resp.header.tid = req.header.tid;
            resp.header.contextId = req.header.contextId;
            resp.header.seqNum = req.header.seqNum;
            resp.status = LpuStatus::Stall;
            resp.retryAfter = curTick() + 1;
            return resp;
        }
    }

    TAddrRefReservation reservation;
    reservation.acceptId = req.acceptId;
    reservation.provisionalToken = req.provisionalToken;
    reservation.accesses = req.accesses;
    reservation.leaseDigest = leaseDigest(req.accesses);
    reservation.state = TfeReservationState::Reserved;
    reservation.debugId = req.header.debugId;
    reservation.debugId.tokenBits = req.provisionalToken.bits;

    TAddrRefAcquireResp resp;
    resp.header.sourceModule = "TAddrTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Accept;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Accept;
    resp.reservations.push_back(reservation);
    resp.debugId = reservation.debugId;
    return resp;
}

TAddrCommitAcceptResp
TAddrTable::commitAccept(const TAddrCommitAcceptReq &req)
{
    ensureCommitBundle();
    if (req.acceptId == 0 || !req.provisionalToken.validBits()) {
        return rejectCommit(req, LpuErrorCode::InternalInvariant);
    }

    for (const auto &reservation : req.reservations) {
        if (reservation.acceptId != req.acceptId ||
            reservation.provisionalToken.bits != req.provisionalToken.bits ||
            reservation.state != TfeReservationState::Reserved ||
            reservation.leaseDigest != leaseDigest(reservation.accesses)) {
            return rejectCommit(req, LpuErrorCode::InternalInvariant);
        }
        for (const auto &access : reservation.accesses) {
            TAddrLookupReq lookup_req;
            lookup_req.header = req.header;
            lookup_req.access = access;
            const auto result = lookupInEntries(entries, lookup_req);
            if (result.status != LpuStatus::Accept) {
                return rejectCommit(req, result.error);
            }
        }
    }

    RefAcquireIntent intent;
    intent.req = req;
    pendingCommit.acquireIntents.push_back(intent);
    ++pendingCommit.stats.refAcquireAccepted;

    TAddrCommitAcceptResp resp;
    resp.header.sourceModule = "TAddrTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Accept;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Accept;
    resp.debugId = req.header.debugId;
    return resp;
}

TAddrAbortAcceptResp
TAddrTable::abortAccept(const TAddrAbortAcceptReq &req)
{
    TAddrAbortAcceptResp resp;
    resp.header.sourceModule = "TAddrTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Accept;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Accept;
    resp.debugId = req.header.debugId;
    return resp;
}

TAddrRefResp
TAddrTable::tryReleaseRefs(const TAddrRefReleaseReq &req)
{
    ensureCommitBundle();
    auto working_entries = buildWorkingEntries();
    std::vector<std::pair<uint16_t, uint16_t>> deltas;

    for (const auto &access : req.accesses) {
        TAddrLookupReq lookup_req;
        lookup_req.header = req.header;
        lookup_req.access = access;
        const auto result = lookupInEntries(working_entries, lookup_req);
        if (result.status != LpuStatus::Accept) {
            return rejectRelease(req, result.error);
        }

        auto it = std::find_if(
            deltas.begin(), deltas.end(),
            [&result](const std::pair<uint16_t, uint16_t> &delta) {
                return delta.first == result.slot;
            });
        if (it == deltas.end()) {
            deltas.emplace_back(result.slot, 1);
        } else {
            ++it->second;
        }
    }

    for (const auto &[slot, delta] : deltas) {
        if (working_entries[slot].refcnt < delta) {
            return rejectRelease(req, LpuErrorCode::InternalInvariant);
        }
    }

    RefReleaseIntent intent;
    intent.req = req;
    pendingCommit.releaseIntents.push_back(intent);
    ++pendingCommit.stats.refReleaseAccepted;

    TAddrRefResp resp;
    resp.header.sourceModule = "TAddrTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Accept;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Accept;
    resp.debugId = req.header.debugId;
    return resp;
}

TAddrEntry
TAddrTable::peekEntry(TAddr taddr) const
{
    TAddrLookupReq req;
    req.access.taddr = taddr;
    req.access.requiredClass = decodeTAddr(taddr).classTag;
    const auto result = lookupInEntries(entries, req);
    return result.status == LpuStatus::Accept ? result.entry : TAddrEntry{};
}

std::vector<TAddrEntry>
TAddrTable::buildWorkingEntries(
    std::deque<uint16_t> *working_free_slots,
    bool *working_epoch_wrap_blocked) const
{
    auto state = entries;
    std::deque<uint16_t> free_slots = freeSlots;
    bool wrap_blocked = epochWrapBlocked;

    if (pendingCommit.active) {
        for (const auto &intent : pendingCommit.releaseIntents) {
            applyReleaseIntent(state, intent);
        }
        for (const auto &intent : pendingCommit.freeIntents) {
            applyFreeIntent(state, free_slots, wrap_blocked, intent);
        }
        for (const auto &intent : pendingCommit.allocIntents) {
            applyAllocIntent(state, free_slots, intent);
        }
        for (const auto &intent : pendingCommit.acquireIntents) {
            applyAcquireIntent(state, intent);
        }
    }

    if (working_free_slots != nullptr) {
        *working_free_slots = free_slots;
    }
    if (working_epoch_wrap_blocked != nullptr) {
        *working_epoch_wrap_blocked = wrap_blocked;
    }
    return state;
}

void
TAddrTable::applyReleaseIntent(
    std::vector<TAddrEntry> &entry_state,
    const RefReleaseIntent &intent) const
{
    for (const auto &[slot, delta] : accessDeltas(
             entry_state, intent.req.header, intent.req.accesses)) {
        auto &entry = entry_state[slot];
        fatal_if(entry.refcnt < delta,
                 "%s TAddr refcount underflow slot %u\n",
                 tableName.c_str(), slot);
        entry.refcnt -= delta;
        refreshParity(entry);
    }
}

bool
TAddrTable::bumpEntryEpoch(
    TAddrEntry &entry, bool &epoch_wrap_blocked) const
{
    if (entry.epoch >= maxEncodedEpoch) {
        entry.epoch = 1;
        epoch_wrap_blocked = true;
        return false;
    }
    ++entry.epoch;
    return true;
}

void
TAddrTable::returnSlotToFree(
    std::deque<uint16_t> &free_slots, uint16_t slot) const
{
    fatal_if(std::find(free_slots.begin(), free_slots.end(), slot) !=
                 free_slots.end(),
             "%s attempted duplicate TAddr free slot %u\n",
             tableName.c_str(), slot);
    free_slots.push_back(slot);
}

void
TAddrTable::applyFreeIntent(
    std::vector<TAddrEntry> &entry_state,
    std::deque<uint16_t> &free_slots,
    bool &epoch_wrap_blocked,
    const FreeIntent &intent) const
{
    auto &entry = entry_state[intent.slot];
    fatal_if(!entry.valid || entry.refcnt != 0 || entry.freeLock,
             "%s invalid TAddr free commit slot %u\n",
             tableName.c_str(), intent.slot);

    const bool reusable = bumpEntryEpoch(entry, epoch_wrap_blocked);
    const uint16_t next_epoch = entry.epoch;
    entry = TAddrEntry{};
    entry.epoch = next_epoch;
    refreshParity(entry);
    if (reusable && !epoch_wrap_blocked) {
        returnSlotToFree(free_slots, intent.slot);
    }
}

void
TAddrTable::applyAllocIntent(
    std::vector<TAddrEntry> &entry_state,
    std::deque<uint16_t> &free_slots,
    const AllocIntent &intent) const
{
    if (intent.zeroResultNoSpace) {
        return;
    }

    auto it = std::find(free_slots.begin(), free_slots.end(), intent.slot);
    fatal_if(it == free_slots.end(),
             "%s TAddr allocation slot %u missing from free FIFO\n",
             tableName.c_str(), intent.slot);
    free_slots.erase(it);
    entry_state[intent.slot] = intent.entry;
}

void
TAddrTable::applyAcquireIntent(
    std::vector<TAddrEntry> &entry_state,
    const RefAcquireIntent &intent) const
{
    for (const auto &reservation : intent.req.reservations) {
        for (const auto &access : reservation.accesses) {
            TAddrLookupReq lookup_req;
            lookup_req.header = intent.req.header;
            lookup_req.access = access;
            const auto result = lookupInEntries(entry_state, lookup_req);
            fatal_if(result.status != LpuStatus::Accept,
                     "%s TAddr acquire commit lost validated handle\n",
                     tableName.c_str());
            auto &entry = entry_state[result.slot];
            fatal_if(entry.refcnt == maxRefcnt,
                     "%s TAddr refcount overflow slot %u\n",
                     tableName.c_str(), result.slot);
            ++entry.refcnt;
            refreshParity(entry);
        }
    }
}

void
TAddrTable::evaluate()
{
    if (pendingCommit.active) {
        pendingCommit.evaluated = true;
    }
}

void
TAddrTable::commitTick()
{
    if (!pendingCommit.active) {
        return;
    }

    std::deque<uint16_t> working_free_slots;
    bool working_epoch_wrap_blocked = false;
    entries = buildWorkingEntries(
        &working_free_slots, &working_epoch_wrap_blocked);
    freeSlots = working_free_slots;
    epochWrapBlocked = working_epoch_wrap_blocked;
    applyStatsDelta(pendingCommit.stats);
    pendingCommit = CommitBundle{};
}

DrainState
TAddrTable::drain()
{
    if (pendingCommit.active) {
        return DrainState::Draining;
    }
    return DrainState::Drained;
}

bool
TAddrTable::hasPendingCommit() const
{
    return pendingCommit.active;
}

bool
TAddrTable::hasSerializableLiveState() const
{
    return std::any_of(
        entries.begin(), entries.end(),
        [](const TAddrEntry &entry) {
            return entry.valid || entry.refcnt != 0 || entry.freeLock;
        });
}

void
TAddrTable::applyStatsDelta(const CommitStatsDelta &delta)
{
    stats.allocAccepted += delta.allocAccepted;
    stats.allocZeroNoSpace += delta.allocZeroNoSpace;
    stats.allocRejectMalformed += delta.allocRejectMalformed;
    stats.freeAccepted += delta.freeAccepted;
    stats.freeRejectBusy += delta.freeRejectBusy;
    stats.staleRejects += delta.staleRejects;
    stats.boundsFaults += delta.boundsFaults;
    stats.protectionFaults += delta.protectionFaults;
    stats.refAcquireAccepted += delta.refAcquireAccepted;
    stats.refReleaseAccepted += delta.refReleaseAccepted;
    for (uint8_t i = 0; i < 4; ++i) {
        stats.bytesByClass[i] += delta.bytesByClass[i];
        stats.bytesByPlacementGroup[i] += delta.bytesByPlacementGroup[i];
    }
}

TAddrAllocResp
TAddrTable::rejectAlloc(
    const TAddrAllocReq &req, LpuErrorCode error) const
{
    TAddrAllocResp resp;
    resp.header.sourceModule = "TAddrTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Reject;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Reject;
    resp.error = error;
    resp.debugId = req.header.debugId;
    return resp;
}

TAddrFreeResp
TAddrTable::rejectFree(
    const TAddrFreeReq &req, LpuErrorCode error) const
{
    TAddrFreeResp resp;
    resp.header.sourceModule = "TAddrTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Reject;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Reject;
    resp.error = error;
    resp.debugId = req.header.debugId;
    return resp;
}

TAddrLookupResp
TAddrTable::rejectLookup(
    const TAddrLookupReq &req, LpuErrorCode error) const
{
    TAddrLookupResp resp;
    resp.header.sourceModule = "TAddrTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Reject;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Reject;
    resp.error = error;
    resp.debugId = req.header.debugId;
    return resp;
}

TAddrRefAcquireResp
TAddrTable::rejectAcquire(
    const TAddrRefAcquireReq &req, LpuErrorCode error) const
{
    TAddrRefAcquireResp resp;
    resp.header.sourceModule = "TAddrTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Reject;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Reject;
    resp.error = error;
    resp.debugId = req.header.debugId;
    return resp;
}

TAddrCommitAcceptResp
TAddrTable::rejectCommit(
    const TAddrCommitAcceptReq &req, LpuErrorCode error) const
{
    TAddrCommitAcceptResp resp;
    resp.header.sourceModule = "TAddrTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Reject;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Reject;
    resp.error = error;
    resp.debugId = req.header.debugId;
    return resp;
}

TAddrRefResp
TAddrTable::rejectRelease(
    const TAddrRefReleaseReq &req, LpuErrorCode error) const
{
    TAddrRefResp resp;
    resp.header.sourceModule = "TAddrTable";
    resp.header.destModule = req.header.sourceModule;
    resp.header.status = LpuStatus::Reject;
    resp.header.error = error;
    resp.header.tid = req.header.tid;
    resp.header.contextId = req.header.contextId;
    resp.header.seqNum = req.header.seqNum;
    resp.header.debugId = req.header.debugId;
    resp.status = LpuStatus::Reject;
    resp.error = error;
    resp.debugId = req.header.debugId;
    return resp;
}

void
TAddrTable::serialize(CheckpointOut &cp) const
{
    fatal_if(pendingCommit.active,
             "%s cannot serialize pending TAddr commit bundle\n",
             tableName.c_str());

    std::vector<uint64_t> valid;
    std::vector<uint64_t> epoch;
    std::vector<uint64_t> ownerCtx;
    std::vector<uint64_t> allocClass;
    std::vector<uint64_t> roleHint;
    std::vector<uint64_t> setId;
    std::vector<uint64_t> preferredGroup;
    std::vector<uint64_t> groupMask;
    std::vector<uint64_t> baseWindow;
    std::vector<uint64_t> baseOffset;
    std::vector<uint64_t> sizeBytes;
    std::vector<uint64_t> refcnt;
    std::vector<uint64_t> freeLock;
    std::vector<uint64_t> protectionGeneration;
    std::vector<uint64_t> parity;
    std::vector<uint64_t> free_slots;

    for (const auto &entry : entries) {
        valid.push_back(entry.valid);
        epoch.push_back(entry.epoch);
        ownerCtx.push_back(entry.ownerCtx);
        allocClass.push_back(static_cast<uint8_t>(entry.allocClass));
        roleHint.push_back(static_cast<uint8_t>(entry.roleHint));
        setId.push_back(entry.setId);
        preferredGroup.push_back(entry.preferredGroup);
        groupMask.push_back(entry.groupMask);
        baseWindow.push_back(entry.baseWindow);
        baseOffset.push_back(entry.baseOffset);
        sizeBytes.push_back(entry.sizeBytes);
        refcnt.push_back(entry.refcnt);
        freeLock.push_back(entry.freeLock);
        protectionGeneration.push_back(entry.protectionGeneration);
        parity.push_back(entry.parity);
    }
    for (const auto slot : freeSlots) {
        free_slots.push_back(slot);
    }

    const uint64_t taddrSlotCount = entries.size();
    paramOut(cp, "taddrSlotCount", taddrSlotCount);
    arrayParamOut(cp, "taddrEntryValid", valid);
    arrayParamOut(cp, "taddrEntryEpoch", epoch);
    arrayParamOut(cp, "taddrEntryOwnerCtx", ownerCtx);
    arrayParamOut(cp, "taddrEntryClass", allocClass);
    arrayParamOut(cp, "taddrEntryRoleHint", roleHint);
    arrayParamOut(cp, "taddrEntrySetId", setId);
    arrayParamOut(cp, "taddrEntryPreferredGroup", preferredGroup);
    arrayParamOut(cp, "taddrEntryGroupMask", groupMask);
    arrayParamOut(cp, "taddrEntryBaseWindow", baseWindow);
    arrayParamOut(cp, "taddrEntryBaseOffset", baseOffset);
    arrayParamOut(cp, "taddrEntrySizeBytes", sizeBytes);
    arrayParamOut(cp, "taddrEntryRefcnt", refcnt);
    arrayParamOut(cp, "taddrEntryFreeLock", freeLock);
    arrayParamOut(cp, "taddrEntryProtectionGeneration",
                  protectionGeneration);
    arrayParamOut(cp, "taddrEntryParity", parity);
    arrayParamOut(cp, "taddrFreeFifo", free_slots);
    paramOut(cp, "taddrEpochWrapBlocked", epochWrapBlocked);
}

void
TAddrTable::unserialize(CheckpointIn &cp)
{
    uint64_t taddrSlotCount = 0;
    std::vector<uint64_t> valid;
    std::vector<uint64_t> epoch;
    std::vector<uint64_t> ownerCtx;
    std::vector<uint64_t> allocClass;
    std::vector<uint64_t> roleHint;
    std::vector<uint64_t> setId;
    std::vector<uint64_t> preferredGroup;
    std::vector<uint64_t> groupMask;
    std::vector<uint64_t> baseWindow;
    std::vector<uint64_t> baseOffset;
    std::vector<uint64_t> sizeBytes;
    std::vector<uint64_t> refcnt;
    std::vector<uint64_t> freeLock;
    std::vector<uint64_t> protectionGeneration;
    std::vector<uint64_t> parity;
    std::vector<uint64_t> free_slots;

    paramIn(cp, "taddrSlotCount", taddrSlotCount);
    arrayParamIn(cp, "taddrEntryValid", valid);
    arrayParamIn(cp, "taddrEntryEpoch", epoch);
    arrayParamIn(cp, "taddrEntryOwnerCtx", ownerCtx);
    arrayParamIn(cp, "taddrEntryClass", allocClass);
    arrayParamIn(cp, "taddrEntryRoleHint", roleHint);
    arrayParamIn(cp, "taddrEntrySetId", setId);
    arrayParamIn(cp, "taddrEntryPreferredGroup", preferredGroup);
    arrayParamIn(cp, "taddrEntryGroupMask", groupMask);
    arrayParamIn(cp, "taddrEntryBaseWindow", baseWindow);
    arrayParamIn(cp, "taddrEntryBaseOffset", baseOffset);
    arrayParamIn(cp, "taddrEntrySizeBytes", sizeBytes);
    arrayParamIn(cp, "taddrEntryRefcnt", refcnt);
    arrayParamIn(cp, "taddrEntryFreeLock", freeLock);
    arrayParamIn(cp, "taddrEntryProtectionGeneration",
                 protectionGeneration);
    arrayParamIn(cp, "taddrEntryParity", parity);
    arrayParamIn(cp, "taddrFreeFifo", free_slots);
    paramIn(cp, "taddrEpochWrapBlocked", epochWrapBlocked);

    fatal_if(taddrSlotCount != entries.size(),
             "%s checkpoint TAddr slot count mismatch: got %llu expected %zu\n",
             tableName.c_str(),
             static_cast<unsigned long long>(taddrSlotCount),
             entries.size());
    const auto count = static_cast<std::size_t>(taddrSlotCount);
    fatal_if(valid.size() != count || epoch.size() != count ||
             ownerCtx.size() != count || allocClass.size() != count ||
             roleHint.size() != count || setId.size() != count ||
             preferredGroup.size() != count || groupMask.size() != count ||
             baseWindow.size() != count || baseOffset.size() != count ||
             sizeBytes.size() != count || refcnt.size() != count ||
             freeLock.size() != count ||
             protectionGeneration.size() != count || parity.size() != count,
             "%s checkpoint TAddr entry arrays have inconsistent sizes\n",
             tableName.c_str());

    entries.assign(entries.size(), TAddrEntry{});
    for (std::size_t i = 0; i < count; ++i) {
        auto &entry = entries[i];
        entry.valid = valid[i] != 0;
        entry.epoch = epoch[i];
        entry.ownerCtx = static_cast<ContextID>(ownerCtx[i]);
        entry.allocClass = static_cast<TAddrClass>(allocClass[i]);
        entry.roleHint = static_cast<TAddrRoleHint>(roleHint[i]);
        entry.setId = setId[i];
        entry.preferredGroup = preferredGroup[i];
        entry.groupMask = groupMask[i];
        entry.baseWindow = baseWindow[i];
        entry.baseOffset = baseOffset[i];
        entry.sizeBytes = sizeBytes[i];
        entry.refcnt = refcnt[i];
        entry.freeLock = freeLock[i] != 0;
        entry.protectionGeneration = protectionGeneration[i];
        entry.parity = parity[i];

        fatal_if(i == 0 && entry.valid,
                 "%s checkpoint slot zero must stay invalid\n",
                 tableName.c_str());
        fatal_if(i != 0 && entry.epoch == 0,
                 "%s checkpoint TAddr slot %zu has invalid epoch zero\n",
                 tableName.c_str(), i);
        fatal_if(entry.valid && (!validClass(entry.allocClass) ||
                 !validRole(entry.roleHint) ||
                 !validGroup(entry.baseWindow) ||
                 !validGroup(entry.preferredGroup) ||
                 entry.baseOffset + entry.sizeBytes > windowBytes ||
                 !parityValid(entry)),
                 "%s checkpoint TAddr entry %zu failed validation\n",
                 tableName.c_str(), i);
    }

    freeSlots.clear();
    std::vector<bool> seenFree(entries.size(), false);
    for (const auto raw_slot : free_slots) {
        fatal_if(raw_slot == 0 || raw_slot >= entries.size(),
                 "%s checkpoint invalid free TAddr slot %llu\n",
                 tableName.c_str(),
                 static_cast<unsigned long long>(raw_slot));
        fatal_if(seenFree[raw_slot] || entries[raw_slot].valid,
                 "%s checkpoint duplicate or live free TAddr slot %llu\n",
                 tableName.c_str(),
                 static_cast<unsigned long long>(raw_slot));
        seenFree[raw_slot] = true;
        freeSlots.push_back(raw_slot);
    }

    for (uint16_t i = 1; i < entries.size(); ++i) {
        fatal_if(!entries[i].valid && !seenFree[i],
                 "%s checkpoint free TAddr slot %u missing from free FIFO\n",
                 tableName.c_str(), i);
        if (!entries[i].valid) {
            continue;
        }
        for (uint16_t j = i + 1; j < entries.size(); ++j) {
            if (!entries[j].valid ||
                entries[i].baseWindow != entries[j].baseWindow) {
                continue;
            }
            const uint32_t i_end =
                entries[i].baseOffset + entries[i].sizeBytes;
            const uint32_t j_end =
                entries[j].baseOffset + entries[j].sizeBytes;
            fatal_if(entries[i].baseOffset < j_end &&
                     entries[j].baseOffset < i_end,
                     "%s checkpoint overlapping TAddr allocations %u/%u\n",
                     tableName.c_str(), i, j);
        }
    }

    pendingCommit = CommitBundle{};
}

} // namespace gem5::lpu
