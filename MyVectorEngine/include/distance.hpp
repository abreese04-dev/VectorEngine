#pragma once

#include <vector>

namespace distance {
    float l2(const std::vector<float>& a,
        const std::vector<float>& b);

    float inner_product(const std::vector<float>& a,
        const std::vector<float>& b);
}