#include "brute_index.hpp"
#include "distance.hpp"

#include <queue>
#include <functional>
#include <stdexcept>
#include <algorithm>
#include <ranges>

namespace {
	using Matrix = std::vector<std::vector<float>>;
}

void BruteIndex::add(const std::vector<std::vector<float>>& x) { 
	if (x.empty()) {
		return;
	} 
	if (!std::ranges::all_of(x, [this](const auto& v) {
		return v.size() == d;
		})) {
		throw std::invalid_argument("Dimension mismatch.");
	}
	storage.insert(storage.end(), x.begin(), x.end()); 
}

std::tuple < std::vector<std::vector<float>>, std::vector < std::vector < std::int64_t >> > BruteIndex::search(const std::vector<std::vector<float>>& x, std::size_t k) const {
	if (storage.empty()) {
		throw std::runtime_error("Storage is empty. Add vectors before searching.");
	} 
	if (x.empty()) {
		throw std::invalid_argument("Input vectors for search are empty.");
	}
	if (!std::ranges::all_of(x, [this](const auto& v) {
		return v.size() == d;
		})) {
		throw std::invalid_argument("Dimension mismatch.");
	}
	if (k == 0) {
		throw std::invalid_argument("k must be greater than 0.");
	}

	std::vector<std::vector<float>> results;
	std::vector<std::vector<std::int64_t>> indices;

	for (auto const& query_vector : x) {
		std::priority_queue<std::pair<float, std::int64_t>> maxHeap;
		for (std::size_t i = 0; i < storage.size(); ++i) {
			float dist = distance::l2(query_vector, storage[i]);
			maxHeap.push(std::make_pair(dist, i));
			if (maxHeap.size() > k) {
				maxHeap.pop();
			}
		}

		std::vector<float> res;
		std::vector<std::int64_t> index;
		while (!maxHeap.empty()) {
			auto [dist, i] = maxHeap.top();
			maxHeap.pop();
			res.push_back(dist);
			index.push_back(i);
		}
		std::reverse(res.begin(), res.end());
		std::reverse(index.begin(), index.end());

		if(res.size() < k && index.size() < k){
			res.resize(k, -1);
			index.resize(k, -1);
		}

		results.push_back(res);
		indices.push_back(index);
	}

	return std::make_tuple(results, indices);
}