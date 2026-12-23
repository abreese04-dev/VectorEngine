#pragma once

#include <vector>
#include <span>

namespace distance {
    float l2(std::span<const float> a,
        std::span<const float> b);

    float inner_product(std::span<const float> a,
        std::span<const float> b);
}