#include "distance.hpp"
#include <cmath>
#include <iostream>

float distance::l2(std::span<const float> a, std::span<const float> b) {
    float sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

float distance::inner_product(std::span<const float> a, std::span<const float> b) {
    float sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}
