#pragma once

#include <vector>
#include <tuple>
#include <cstddef>
#include <cstdint>


class BruteIndex {
public:
	BruteIndex(std::size_t d) : d(d) {}
	void add(const std::vector<std::vector<float>>& v);
	std::tuple<std::vector<std::vector<float>>, std::vector<std::vector<std::int64_t>>> search(const std::vector<std::vector<float>>& x, std::size_t k) const;
private:
	std::size_t d;
	std::vector<std::vector<float>> storage;
};