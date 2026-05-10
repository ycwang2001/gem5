#ifndef __LPU_BACKEND_REFERENCE_FUNCTIONAL_BACKEND_HH__
#define __LPU_BACKEND_REFERENCE_FUNCTIONAL_BACKEND_HH__

#include "lpu/backend/tensor_functional_backend.hh"

namespace gem5::lpu
{

class ReferenceFunctionalBackend final : public TensorFunctionalBackend
{
  public:
    explicit ReferenceFunctionalBackend(
        FunctionalBackendMode mode = FunctionalBackendMode::DeterministicReference,
        GoldenCompareConfig compare_config = {});

    BackendCaps caps() const override;
    FunctionalStatus runMma(
        const MmaFunctionalRequest &req,
        MmaFunctionalResponse &resp) override;
    FunctionalStatus runTcp(
        const TcpFunctionalRequest &req,
        TcpFunctionalResponse &resp) override;
    FunctionalStatus runLdst(
        const LdstFunctionalRequest &req,
        LdstFunctionalResponse &resp) override;
    GoldenCompareRecord compareGolden(
        const FunctionalCompareRequest &req,
        const FunctionalCompareResponse &resp) override;
    void serialize(CheckpointOut &cp) const override;
    void unserialize(CheckpointIn &cp) override;

    uint64_t mmaCalls() const { return stats.mmaCalls; }
    uint64_t tcpCalls() const { return stats.tcpCalls; }
    uint64_t ldstCalls() const { return stats.ldstCalls; }
    uint64_t goldenCompares() const { return stats.goldenCompares; }
    uint64_t goldenMismatches() const { return stats.goldenMismatches; }

  private:
    struct BackendStatsState
    {
        uint64_t mmaCalls = 0;
        uint64_t tcpCalls = 0;
        uint64_t ldstCalls = 0;
        uint64_t bytesIn = 0;
        uint64_t bytesOut = 0;
        uint64_t failures = 0;
        uint64_t goldenCompares = 0;
        uint64_t goldenMismatches = 0;
        uint64_t deterministicModeCalls = 0;
    };

    FunctionalBackendMode mode;
    GoldenCompareConfig compareConfig;
    BackendCaps backendCaps;
    BackendStatsState stats;
};

} // namespace gem5::lpu

#endif // __LPU_BACKEND_REFERENCE_FUNCTIONAL_BACKEND_HH__
