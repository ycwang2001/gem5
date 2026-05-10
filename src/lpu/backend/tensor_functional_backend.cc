#include "lpu/backend/tensor_functional_backend.hh"

namespace gem5::lpu
{

FunctionalStatus
functionalOk()
{
    return {};
}

FunctionalStatus
functionalError(
    FunctionalStatusCode code, LpuErrorCode error, const std::string &detail)
{
    FunctionalStatus status;
    status.code = code;
    status.error = error;
    status.detail = detail;
    return status;
}

} // namespace gem5::lpu
