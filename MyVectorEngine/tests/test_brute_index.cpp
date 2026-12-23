#include "brute_index.hpp"
#include "distance.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

// Contract of BruteIndex::search(x, k) that these tests pin down:
//   - add() and search() take flat buffers: vectors back to back, d floats each;
//   - returns (distances, labels), both shaped exactly [x.size() / d][k];
//   - distances are squared L2, i.e. exactly distance::l2;
//   - each row is sorted nearest-first;
//   - labels are insertion-order ids (0-based, continuing across add() calls);
//   - when fewer than k vectors are stored, the unused slots have label -1;
//   - k == 0, and buffers whose length is not a multiple of d, are rejected with
//     std::invalid_argument.
//
// Deliberately left unspecified (the implementation may choose):
//   - the order of neighbours at equal distance, including which of several
//     tied candidates is kept at the k-th slot;
//   - the distance value stored in a padded (label -1) slot;
//   - what searching an empty index, or passing zero queries, does.

namespace {

using vecengine::Ids;
using vecengine::Matrix;
using Floats = std::vector<float>;

constexpr float kEps = 1e-5f;
constexpr std::int64_t kNoLabel = -1;

// Points on a line: id i sits at (i, 0). Distinct distances from most queries.
Floats linePoints(std::size_t n) {
    Floats pts;
    for (std::size_t i = 0; i < n; ++i) {
        pts.insert(pts.end(), {static_cast<float>(i), 0.0f});
    }
    return pts;
}

// Lays the rows of m end to end, the layout search() expects for queries.
Floats flatten(const Matrix& m) {
    Floats out;
    for (const auto& row : m) out.insert(out.end(), row.begin(), row.end());
    return out;
}

Ids sorted(Ids v) {
    std::sort(v.begin(), v.end());
    return v;
}

}  // namespace

// ---------------------------------------------------------------------------
// Result shape and padding
// ---------------------------------------------------------------------------

TEST(BruteIndex, KZeroThrows) {
    BruteIndex index(2);
    index.add(linePoints(5));
    EXPECT_THROW(index.search(Floats{1.0f, 0.0f}, 0), std::invalid_argument);
}

TEST(BruteIndex, KLargerThanIndexPadsWithMinusOne) {
    BruteIndex index(2);
    index.add(linePoints(3));
    auto [dists, labels] = index.search(Floats{0.0f, 0.0f}, 5);

    ASSERT_EQ(labels.size(), 1u);
    ASSERT_EQ(dists.size(), 1u);
    EXPECT_EQ(labels[0], (Ids{0, 1, 2, kNoLabel, kNoLabel}));

    ASSERT_EQ(dists[0].size(), 5u);
    EXPECT_FLOAT_EQ(dists[0][0], 0.0f);
    EXPECT_FLOAT_EQ(dists[0][1], 1.0f);
    EXPECT_FLOAT_EQ(dists[0][2], 4.0f);
}

TEST(BruteIndex, EveryRowHasExactlyKColumns) {
    BruteIndex index(2);
    index.add(linePoints(10));
    auto [dists, labels] = index.search(Floats{0.0f, 0.0f,  5.0f, 0.0f,  9.0f, 9.0f}, 4);

    ASSERT_EQ(labels.size(), 3u);
    ASSERT_EQ(dists.size(), 3u);
    for (std::size_t q = 0; q < 3; ++q) {
        EXPECT_EQ(labels[q].size(), 4u) << "query " << q;
        EXPECT_EQ(dists[q].size(), 4u) << "query " << q;
    }
}

// ---------------------------------------------------------------------------
// Distances and ordering
// ---------------------------------------------------------------------------

TEST(BruteIndex, ExactMatchIsNearestWithZeroDistance) {
    BruteIndex index(2);
    index.add(linePoints(10));
    auto [dists, labels] = index.search(Floats{4.0f, 0.0f}, 1);

    ASSERT_EQ(labels.size(), 1u);
    ASSERT_EQ(dists.size(), 1u);
    ASSERT_EQ(labels[0].size(), 1u);
    ASSERT_EQ(dists[0].size(), 1u);
    EXPECT_EQ(labels[0][0], 4);
    EXPECT_FLOAT_EQ(dists[0][0], 0.0f);
}

TEST(BruteIndex, ReturnsKNearestSortedNearestFirstWithSquaredDistances) {
    BruteIndex index(2);
    index.add(linePoints(10));
    // Query at x=2.1 -> nearest are 2 (0.1), 3 (0.9), 1 (1.1), 4 (1.9);
    // squared distances 0.01, 0.81, 1.21, 3.61.
    auto [dists, labels] = index.search(Floats{2.1f, 0.0f}, 4);

    ASSERT_EQ(labels.size(), 1u);
    ASSERT_EQ(dists.size(), 1u);
    EXPECT_EQ(labels[0], (Ids{2, 3, 1, 4}));

    ASSERT_EQ(dists[0].size(), 4u);
    EXPECT_NEAR(dists[0][0], 0.01f, kEps);
    EXPECT_NEAR(dists[0][1], 0.81f, kEps);
    EXPECT_NEAR(dists[0][2], 1.21f, kEps);
    EXPECT_NEAR(dists[0][3], 3.61f, kEps);
}

TEST(BruteIndex, DistancesAreSquaredL2ToReturnedVectors) {
    BruteIndex index(3);
    Matrix data{{1.0f, 2.0f, 3.0f}, {-1.0f, 0.0f, 4.0f}, {5.0f, 5.0f, 5.0f}, {0.0f, 0.0f, 0.0f}};
    index.add(flatten(data));
    std::vector<float> q{0.5f, 1.0f, 2.0f};
    auto [dists, labels] = index.search(q, data.size());

    ASSERT_EQ(labels.size(), 1u);
    ASSERT_EQ(dists.size(), 1u);
    ASSERT_EQ(labels[0].size(), data.size());
    ASSERT_EQ(dists[0].size(), data.size());
    for (std::size_t j = 0; j < labels[0].size(); ++j) {
        auto id = static_cast<std::size_t>(labels[0][j]);
        ASSERT_LT(id, data.size());
        EXPECT_NEAR(dists[0][j], distance::l2(q, data[id]), kEps);
    }
}

TEST(BruteIndex, TiedNeighboursAreAllReturnedBeforeFartherOnes) {
    BruteIndex index(2);
    // Ids 0..3 are all at squared distance 1 from the origin; id 4 is farther.
    index.add(Floats{0.0f, 1.0f,  1.0f, 0.0f,  0.0f, -1.0f,  -1.0f, 0.0f,  2.0f, 0.0f});
    auto [dists, labels] = index.search(Floats{0.0f, 0.0f}, 5);

    ASSERT_EQ(labels.size(), 1u);
    ASSERT_EQ(labels[0].size(), 5u);
    // Any order among the tied ids is fine.
    EXPECT_EQ(sorted(Ids(labels[0].begin(), labels[0].begin() + 4)), (Ids{0, 1, 2, 3}));
    EXPECT_EQ(labels[0][4], 4);
    EXPECT_EQ(dists[0], (std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f, 4.0f}));
}

TEST(BruteIndex, TieAtCutoffKeepsDistinctTiedCandidates) {
    BruteIndex index(2);
    index.add(Floats{0.0f, 1.0f,  1.0f, 0.0f,  0.0f, -1.0f,  -1.0f, 0.0f});
    auto [dists, labels] = index.search(Floats{0.0f, 0.0f}, 2);

    ASSERT_EQ(labels.size(), 1u);
    ASSERT_EQ(labels[0].size(), 2u);
    // Which two of the four tied ids are kept is up to the implementation.
    EXPECT_NE(labels[0][0], labels[0][1]);
    for (auto id : labels[0]) {
        EXPECT_GE(id, 0);
        EXPECT_LT(id, 4);
    }
    EXPECT_EQ(dists[0], (std::vector<float>{1.0f, 1.0f}));
}

TEST(BruteIndex, DuplicateVectorsAreAllReturned) {
    BruteIndex index(2);
    index.add(Floats{3.0f, 3.0f,  1.0f, 1.0f,  1.0f, 1.0f});
    auto [dists, labels] = index.search(Floats{1.0f, 1.0f}, 3);

    ASSERT_EQ(labels.size(), 1u);
    ASSERT_EQ(labels[0].size(), 3u);
    EXPECT_EQ(sorted(Ids(labels[0].begin(), labels[0].begin() + 2)), (Ids{1, 2}));
    EXPECT_EQ(labels[0][2], 0);
    EXPECT_EQ(dists[0], (std::vector<float>{0.0f, 0.0f, 8.0f}));
}

// ---------------------------------------------------------------------------
// Multiple queries and ids
// ---------------------------------------------------------------------------

TEST(BruteIndex, MultipleQueriesAreAnsweredIndependently) {
    BruteIndex index(2);
    index.add(linePoints(10));
    auto [dists, labels] = index.search(Floats{0.2f, 0.0f,  8.7f, 0.0f,  5.0f, 0.4f}, 2);

    ASSERT_EQ(labels.size(), 3u);
    ASSERT_EQ(dists.size(), 3u);
    EXPECT_EQ(labels[0], (Ids{0, 1}));
    EXPECT_EQ(labels[1], (Ids{9, 8}));
    ASSERT_EQ(labels[2].size(), 2u);
    EXPECT_EQ(labels[2][0], 5);

    ASSERT_EQ(dists[0].size(), 2u);
    EXPECT_NEAR(dists[0][0], 0.04f, kEps);
    EXPECT_NEAR(dists[0][1], 0.64f, kEps);
    ASSERT_EQ(dists[2].size(), 2u);
    EXPECT_NEAR(dists[2][0], 0.16f, kEps);
}

TEST(BruteIndex, IdsContinueAcrossMultipleAdds) {
    BruteIndex index(2);
    index.add(Floats{0.0f, 0.0f,  1.0f, 0.0f});
    index.add(Floats{10.0f, 0.0f,  11.0f, 0.0f});
    auto [dists, labels] = index.search(Floats{10.9f, 0.0f}, 2);

    ASSERT_EQ(labels.size(), 1u);
    EXPECT_EQ(labels[0], (Ids{3, 2}));
}

TEST(BruteIndex, AddingNoVectorsDoesNotShiftIds) {
    BruteIndex index(2);
    index.add({});
    index.add(linePoints(3));
    index.add({});
    auto [dists, labels] = index.search(Floats{0.0f, 0.0f}, 4);

    ASSERT_EQ(labels.size(), 1u);
    EXPECT_EQ(labels[0], (Ids{0, 1, 2, kNoLabel}));
}

// ---------------------------------------------------------------------------
// Dimension checks
// ---------------------------------------------------------------------------

TEST(BruteIndex, AddWithWrongDimensionThrowsEvenWhenEmpty) {
    BruteIndex index(3);
    EXPECT_THROW(index.add(Floats{1.0f, 2.0f}), std::invalid_argument);
}

TEST(BruteIndex, AddWithWrongDimensionThrowsAfterExistingData) {
    BruteIndex index(2);
    index.add(linePoints(3));
    EXPECT_THROW(index.add(Floats{1.0f, 2.0f, 3.0f}), std::invalid_argument);
}

TEST(BruteIndex, AddWithTrailingPartialVectorThrows) {
    BruteIndex index(2);
    EXPECT_THROW(index.add(Floats{1.0f, 2.0f,  1.0f, 2.0f, 3.0f}), std::invalid_argument);
}

TEST(BruteIndex, SearchWithWrongDimensionThrows) {
    BruteIndex index(2);
    index.add(linePoints(3));
    EXPECT_THROW(index.search(Floats{1.0f, 2.0f, 3.0f}, 1), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Reference comparison
// ---------------------------------------------------------------------------

TEST(BruteIndex, MatchesReferenceOnRandomData) {
    constexpr std::size_t d = 8;
    constexpr std::size_t n = 200;
    constexpr std::size_t nq = 10;
    constexpr std::size_t k = 5;

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    auto randomMatrix = [&](std::size_t rows) {
        Matrix m(rows, std::vector<float>(d));
        for (auto& row : m)
            for (auto& v : row) v = uni(rng);
        return m;
    };

    Matrix data = randomMatrix(n);
    Matrix queries = randomMatrix(nq);

    BruteIndex index(d);
    index.add(flatten(data));
    auto [dists, labels] = index.search(flatten(queries), k);

    ASSERT_EQ(labels.size(), nq);
    ASSERT_EQ(dists.size(), nq);
    for (std::size_t q = 0; q < nq; ++q) {
        // Reference: the k smallest distances, by brute force. Compared by
        // distance rather than by id so the check does not depend on tie order.
        std::vector<float> all(n);
        for (std::size_t i = 0; i < n; ++i) all[i] = distance::l2(queries[q], data[i]);
        std::sort(all.begin(), all.end());

        ASSERT_EQ(labels[q].size(), k) << "query " << q;
        ASSERT_EQ(dists[q].size(), k) << "query " << q;
        Ids ids = sorted(labels[q]);
        EXPECT_EQ(std::adjacent_find(ids.begin(), ids.end()), ids.end())
            << "duplicate ids for query " << q;
        for (std::size_t j = 0; j < k; ++j) {
            auto id = labels[q][j];
            ASSERT_GE(id, 0) << "query " << q << " rank " << j;
            ASSERT_LT(id, static_cast<std::int64_t>(n)) << "query " << q << " rank " << j;
            EXPECT_NEAR(dists[q][j], all[j], kEps) << "query " << q << " rank " << j;
            EXPECT_NEAR(dists[q][j], distance::l2(queries[q], data[static_cast<std::size_t>(id)]), kEps)
                << "query " << q << " rank " << j;
        }
    }
}
