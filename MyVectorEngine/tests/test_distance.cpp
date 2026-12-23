#include "distance.hpp"

#include <gtest/gtest.h>

#include <vector>

namespace {
constexpr float kEps = 1e-5f;
}

// ---------------------------------------------------------------------------
// distance::l2  (SQUARED Euclidean distance, like faiss METRIC_L2 / fvec_L2sqr.
// No sqrt is taken, so it is not a true metric: the triangle inequality does
// not hold and is deliberately not tested.)
// ---------------------------------------------------------------------------

TEST(DistanceL2, IdenticalVectorsAreZero) {
    std::vector<float> a{1.0f, -2.0f, 3.5f, 0.0f};
    EXPECT_FLOAT_EQ(distance::l2(a, a), 0.0f);
}

TEST(DistanceL2, EmptyVectorsAreZero) {
    std::vector<float> a, b;
    EXPECT_FLOAT_EQ(distance::l2(a, b), 0.0f);
}

TEST(DistanceL2, ThreeFourFiveTriangleIsSquared) {
    std::vector<float> a{0.0f, 0.0f};
    std::vector<float> b{3.0f, 4.0f};
    // 3^2 + 4^2 = 25, not the Euclidean 5
    EXPECT_NEAR(distance::l2(a, b), 25.0f, kEps);
}

TEST(DistanceL2, SingleDimensionIsSquaredDifference) {
    // (2 - (-5))^2 = 49
    EXPECT_NEAR(distance::l2(std::vector<float>{2.0f}, std::vector<float>{-5.0f}), 49.0f, kEps);
}

TEST(DistanceL2, IsSymmetric) {
    std::vector<float> a{1.0f, 2.0f, 3.0f};
    std::vector<float> b{-4.0f, 0.5f, 9.0f};
    EXPECT_FLOAT_EQ(distance::l2(a, b), distance::l2(b, a));
}

TEST(DistanceL2, IsNonNegative) {
    std::vector<float> a{-1.0f, -2.0f, -3.0f};
    std::vector<float> b{1.0f, 2.0f, 3.0f};
    EXPECT_GE(distance::l2(a, b), 0.0f);
}

TEST(DistanceL2, KnownHigherDimensionalValue) {
    std::vector<float> a{1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> b{2.0f, 4.0f, 6.0f, 8.0f};
    // diffs: 1,2,3,4 -> 1+4+9+16 = 30
    EXPECT_NEAR(distance::l2(a, b), 30.0f, kEps);
}

TEST(DistanceL2, ScalesQuadraticallyNotLinearly) {
    // Doubling the offset quadruples a squared distance (a sqrt'd one would only double).
    std::vector<float> o{0.0f, 0.0f, 0.0f};
    std::vector<float> p{1.0f, 2.0f, -2.0f};   // 1+4+4    = 9
    std::vector<float> p2{2.0f, 4.0f, -4.0f};  // 4+16+16  = 36
    EXPECT_NEAR(distance::l2(o, p), 9.0f, kEps);
    EXPECT_NEAR(distance::l2(o, p2), 36.0f, kEps);
}

// ---------------------------------------------------------------------------
// distance::inner_product  (inner / dot product)
// ---------------------------------------------------------------------------

TEST(DistanceProduct, EmptyVectorsAreZero) {
    std::vector<float> a, b;
    EXPECT_FLOAT_EQ(distance::inner_product(a, b), 0.0f);
}

TEST(DistanceProduct, KnownValue) {
    std::vector<float> a{1.0f, 2.0f, 3.0f};
    std::vector<float> b{4.0f, 5.0f, 6.0f};
    // 4 + 10 + 18 = 32
    EXPECT_NEAR(distance::inner_product(a, b), 32.0f, kEps);
}

TEST(DistanceProduct, OrthogonalVectorsAreZero) {
    std::vector<float> a{1.0f, 0.0f};
    std::vector<float> b{0.0f, 1.0f};
    EXPECT_NEAR(distance::inner_product(a, b), 0.0f, kEps);
}

TEST(DistanceProduct, SelfProductIsSquaredNorm) {
    std::vector<float> a{3.0f, 4.0f};
    EXPECT_NEAR(distance::inner_product(a, a), 25.0f, kEps);
}

TEST(DistanceProduct, IsSymmetric) {
    std::vector<float> a{1.5f, -2.0f, 0.25f};
    std::vector<float> b{-3.0f, 4.0f, 8.0f};
    EXPECT_FLOAT_EQ(distance::inner_product(a, b), distance::inner_product(b, a));
}

TEST(DistanceProduct, HandlesNegativeValues) {
    std::vector<float> a{-1.0f, 2.0f};
    std::vector<float> b{3.0f, -4.0f};
    // -3 + -8 = -11
    EXPECT_NEAR(distance::inner_product(a, b), -11.0f, kEps);
}

TEST(DistanceProduct, ZeroVectorGivesZero) {
    std::vector<float> a{0.0f, 0.0f, 0.0f};
    std::vector<float> b{7.0f, -2.0f, 9.0f};
    EXPECT_NEAR(distance::inner_product(a, b), 0.0f, kEps);
}
