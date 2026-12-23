#include "brute_index.hpp"
#include "distance.hpp"
#include "types.hpp"

#include <queue>
#include <functional>
#include <stdexcept>
#include <algorithm>
#include <ranges>

void BruteIndex::add(std::span<const float> x) {
	if (x.empty()) {
		return;
	}
	if (x.size() % d != 0) {
		throw std::invalid_argument("Dimension mismatch.");
	}
	storage.insert(storage.end(), x.begin(), x.end());
}

std::tuple < vecengine::Matrix, std::vector<vecengine::Ids> > BruteIndex::search(std::span<const float> x, std::size_t k) const {
	if (storage.empty()) {
		throw std::runtime_error("Storage is empty. Add vectors before searching.");
	}
	if (x.empty()) {
		throw std::invalid_argument("Input vectors for search are empty.");
	}
	if (x.size() % d != 0) {
		throw std::invalid_argument("Dimension mismatch.");
	}
	if (k == 0) {
		throw std::invalid_argument("k must be greater than 0.");
	}

	vecengine::Matrix results;
	std::vector<vecengine::Ids> indices;

	for (std::size_t j = 0; j < x.size() / d; ++j) {
		std::priority_queue<std::pair<float, std::int64_t>> maxHeap;
		for (std::size_t i = 0; i < storage.size() / d; ++i) {
			float dist = distance::l2(x.subspan(j * d, d), std::span(storage).subspan(i * d, d));
			maxHeap.push(std::make_pair(dist, i));
			if (maxHeap.size() > k) {
				maxHeap.pop();
			}
		}

		std::vector<float> res;
		vecengine::Ids index;
		while (!maxHeap.empty()) {
			auto [dist, i] = maxHeap.top();
			maxHeap.pop();
			res.push_back(dist);
			index.push_back(i);
		}
		std::reverse(res.begin(), res.end());
		std::reverse(index.begin(), index.end());

		if (res.size() < k && index.size() < k) {
			res.resize(k, -1);
			index.resize(k, -1);
		}

		results.emplace_back(res);
		indices.emplace_back(index);
	}

	return std::make_tuple(results, indices);
}