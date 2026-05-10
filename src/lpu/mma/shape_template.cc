#include "lpu/mma/shape_template.hh"

namespace gem5::lpu
{

std::optional<ShapeTemplate>
findShapeTemplate(uint16_t shape_id)
{
    for (const auto &shape : v12ShapeTemplates) {
        if (shape.shapeId == shape_id) {
            return shape;
        }
    }
    return std::nullopt;
}

} // namespace gem5::lpu
