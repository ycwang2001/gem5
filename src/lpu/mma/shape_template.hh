#ifndef __LPU_MMA_SHAPE_TEMPLATE_HH__
#define __LPU_MMA_SHAPE_TEMPLATE_HH__

#include <array>
#include <cstdint>
#include <optional>

#include "lpu/sched/TensorScheduler.hh"

namespace gem5::lpu
{

struct ShapeTemplate
{
    uint16_t shapeId = 0;
    uint16_t m = 0;
    uint16_t n = 0;
    uint16_t k = 0;
    uint8_t mt = 0;
    uint8_t nt = 0;
    uint8_t kt = 0;
    MmaTemplateClass templateClass = MmaTemplateClass::ResidentBPeak;
};

constexpr std::array<ShapeTemplate, 7> v12ShapeTemplates = {{
    {0x0100, 64, 64, 64, 4, 4, 4, MmaTemplateClass::ResidentBPeak},
    {0x0101, 128, 64, 64, 8, 4, 4, MmaTemplateClass::ResidentBExtended},
    {0x0102, 32, 64, 64, 2, 4, 4, MmaTemplateClass::ResidentBCompact},
    {0x0200, 32, 48, 576, 2, 3, 36, MmaTemplateClass::LongKStreaming},
    {0x0201, 32, 32, 576, 2, 2, 36, MmaTemplateClass::LongKStreaming},
    {0x0202, 32, 64, 48, 2, 4, 3, MmaTemplateClass::AttentionPvResident},
    {0x0203, 32, 64, 32, 2, 4, 2, MmaTemplateClass::AttentionPvResident},
}};

std::optional<ShapeTemplate> findShapeTemplate(uint16_t shape_id);

} // namespace gem5::lpu

#endif // __LPU_MMA_SHAPE_TEMPLATE_HH__
