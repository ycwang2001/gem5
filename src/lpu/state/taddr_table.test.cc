#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>

#include "base/gtest/serialization_fixture.hh"
#include "base/statistics.hh"
#include "lpu/state/taddr_table.hh"
#include "lpu/state/token.hh"
#include "sim/root.hh"

namespace gem5
{

Root *Root::_root = nullptr;

} // namespace gem5

namespace gem5::lpu
{

class TAddrTableSerializationTest : public SerializationFixture
{
};

namespace
{

constexpr uint64_t TmemSize = 256 * 1024;

LpuReqHeader
header(InstSeqNum seq)
{
    LpuReqHeader hdr;
    hdr.sourceModule = "TAddrTableTest";
    hdr.destModule = "TAddrTable";
    hdr.contextId = 3;
    hdr.tid = 1;
    hdr.seqNum = seq;
    hdr.debugId.tid = 1;
    hdr.debugId.seqNum = seq;
    return hdr;
}

Token
token(CompletionEngine engine, uint16_t slot)
{
    return Token{encodeToken(TokenBits{engine, slot, 1, 0, 0})};
}

void
commitCycle(TAddrTable &table)
{
    table.evaluate();
    table.commitTick();
}

uint64_t
allocWord(uint32_t nunit_log2, TAddrClass alloc_class = TAddrClass::Data)
{
    return (nunit_log2 & 0xf) |
        (static_cast<uint64_t>(alloc_class) << 4);
}

TAddrAllocReq
allocReq(InstSeqNum seq, uint32_t nunit_log2)
{
    TAddrAllocReq req;
    req.header = header(seq);
    req.requestWord = allocWord(nunit_log2);
    req.allocClass = TAddrClass::Data;
    return req;
}

TAddrAccess
access(TAddr taddr, uint32_t size_bytes)
{
    TAddrAccess acc;
    acc.taddr = taddr;
    acc.offset = 0;
    acc.sizeBytes = size_bytes;
    acc.requiredClass = decodeTAddr(taddr).classTag;
    acc.accessKind = TAddrAccessKind::ReadWrite;
    acc.role = "checkpoint_test";
    return acc;
}

TAddrLookupResp
lookup(TAddrTable &table, TAddr taddr, uint32_t size_bytes, InstSeqNum seq)
{
    TAddrLookupReq req;
    req.header = header(seq);
    req.access = access(taddr, size_bytes);
    return table.lookup(req);
}

TAddrRefAcquireResp
acquireRef(
    TAddrTable &table, TAddr taddr, uint32_t size_bytes, Token tok,
    TfeAcceptId accept_id, InstSeqNum seq)
{
    TAddrRefAcquireReq req;
    req.header = header(seq);
    req.acceptId = accept_id;
    req.provisionalToken = tok;
    req.accesses.push_back(access(taddr, size_bytes));
    return table.tryAcquireRefs(req);
}

TAddrCommitAcceptResp
commitAcquire(
    TAddrTable &table, const TAddrRefAcquireResp &resp, InstSeqNum seq)
{
    TAddrCommitAcceptReq req;
    req.header = header(seq);
    req.acceptId = resp.reservations.front().acceptId;
    req.provisionalToken = resp.reservations.front().provisionalToken;
    req.reservations = resp.reservations;
    return table.commitAccept(req);
}

TAddrRefResp
releaseRef(
    TAddrTable &table, TAddr taddr, uint32_t size_bytes, Token tok,
    InstSeqNum seq)
{
    TAddrRefReleaseReq req;
    req.header = header(seq);
    req.token = tok;
    req.accesses.push_back(access(taddr, size_bytes));
    return table.tryReleaseRefs(req);
}

TAddrFreeResp
freeTAddr(TAddrTable &table, TAddr taddr, InstSeqNum seq)
{
    TAddrFreeReq req;
    req.header = header(seq);
    req.taddr = taddr;
    return table.tryFreeAtRobHead(req);
}

} // namespace

TEST_F(TAddrTableSerializationTest, CheckpointRestoresLiveAllocationRefcount)
{
    statistics::Group source_stats{nullptr};
    TAddrTable table{"taddr_checkpoint_source", TmemSize, &source_stats};

    auto alloc = table.tryAllocAtRobHead(allocReq(100, 2));
    ASSERT_EQ(alloc.status, LpuStatus::Accept);
    ASSERT_TRUE(alloc.taddr.validBits());
    EXPECT_EQ(table.drain(), DrainState::Draining);
    commitCycle(table);

    const TAddr taddr = alloc.taddr;
    constexpr uint32_t SizeBytes = 128;
    auto before_lookup = lookup(table, taddr, SizeBytes, 101);
    ASSERT_EQ(before_lookup.status, LpuStatus::Accept);
    EXPECT_EQ(before_lookup.sizeBytes, SizeBytes);

    const auto tok = token(CompletionEngine::Ldst, 7);
    auto acquire = acquireRef(table, taddr, SizeBytes, tok, 7, 102);
    ASSERT_EQ(acquire.status, LpuStatus::Accept);
    ASSERT_EQ(acquire.reservations.size(), 1);
    ASSERT_EQ(commitAcquire(table, acquire, 102).status, LpuStatus::Accept);
    commitCycle(table);

    auto entry = table.peekEntry(taddr);
    ASSERT_TRUE(entry.valid);
    EXPECT_EQ(entry.refcnt, 1);
    EXPECT_TRUE(table.hasSerializableLiveState());
    EXPECT_EQ(table.drain(), DrainState::Drained);

    {
        std::ofstream cp(getCptPath());
        Serializable::ScopedCheckpointSection scs(cp, "TAddrTable");
        table.serialize(cp);
    }

    statistics::Group restored_stats{nullptr};
    TAddrTable restored{
        "taddr_checkpoint_restored", TmemSize, &restored_stats};
    {
        CheckpointIn cp(getDirName());
        Serializable::ScopedCheckpointSection scs(cp, "TAddrTable");
        restored.unserialize(cp);
    }

    auto after_lookup = lookup(restored, taddr, SizeBytes, 103);
    ASSERT_EQ(after_lookup.status, LpuStatus::Accept);
    EXPECT_EQ(after_lookup.baseWindow, before_lookup.baseWindow);
    EXPECT_EQ(after_lookup.baseOffset, before_lookup.baseOffset);
    EXPECT_EQ(after_lookup.normalizedByteAddr,
              before_lookup.normalizedByteAddr);
    EXPECT_EQ(after_lookup.sizeBytes, before_lookup.sizeBytes);
    EXPECT_EQ(after_lookup.preferredGroup, before_lookup.preferredGroup);

    entry = restored.peekEntry(taddr);
    ASSERT_TRUE(entry.valid);
    EXPECT_EQ(entry.refcnt, 1);
    EXPECT_TRUE(restored.hasSerializableLiveState());
    EXPECT_EQ(restored.drain(), DrainState::Drained);

    auto busy_free = freeTAddr(restored, taddr, 104);
    EXPECT_EQ(busy_free.status, LpuStatus::Reject);
    EXPECT_EQ(busy_free.error, LpuErrorCode::ProtectionFault);
    commitCycle(restored);

    auto release = releaseRef(restored, taddr, SizeBytes, tok, 105);
    ASSERT_EQ(release.status, LpuStatus::Accept);
    commitCycle(restored);
    entry = restored.peekEntry(taddr);
    ASSERT_TRUE(entry.valid);
    EXPECT_EQ(entry.refcnt, 0);

    auto freed = freeTAddr(restored, taddr, 106);
    ASSERT_EQ(freed.status, LpuStatus::Accept);
    EXPECT_TRUE(freed.freed);
    commitCycle(restored);

    EXPECT_FALSE(restored.peekEntry(taddr).valid);
    EXPECT_FALSE(restored.hasSerializableLiveState());
    EXPECT_EQ(restored.drain(), DrainState::Drained);
}

} // namespace gem5::lpu
