#ifndef __LPU_DMA_DMA_REQUEST_PORT_HH__
#define __LPU_DMA_DMA_REQUEST_PORT_HH__

#include "mem/port.hh"

namespace gem5::lpu
{

class DmaEngine;
struct DmaGmemTxn;

class DmaRequestPort : public RequestPort
{
  public:
    DmaRequestPort(const std::string &name, DmaEngine &engine);

    bool sendBeat(DmaGmemTxn &txn);

  protected:
    bool recvTimingResp(PacketPtr pkt) override;
    void recvReqRetry() override;
    void recvRangeChange() override;

  private:
    DmaEngine &engine;
};

} // namespace gem5::lpu

#endif // __LPU_DMA_DMA_REQUEST_PORT_HH__
