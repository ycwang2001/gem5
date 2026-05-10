#include "lpu/dma/dma_request_port.hh"

#include "lpu/dma/dma_engine.hh"

namespace gem5::lpu
{

DmaRequestPort::DmaRequestPort(const std::string &name, DmaEngine &engine_ref)
    : RequestPort(name), engine(engine_ref)
{
}

bool
DmaRequestPort::sendBeat(DmaGmemTxn &txn)
{
    return sendTimingReq(txn.pkt);
}

bool
DmaRequestPort::recvTimingResp(PacketPtr pkt)
{
    engine.recvTimingResp(pkt);
    return true;
}

void
DmaRequestPort::recvReqRetry()
{
    engine.recvReqRetry();
}

void
DmaRequestPort::recvRangeChange()
{
}

} // namespace gem5::lpu
