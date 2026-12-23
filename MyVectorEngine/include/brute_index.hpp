#pragma once

#include "types.hpp"

#include <vector>
#include <tuple>
#include <cstddef>
#include <cstdint>


class BruteIndex {
public:
	BruteIndex(std::size_t d) : d(d) {}
	void add(std::span<const float> x);
	std::tuple < vecengine::Matrix, std::vector<vecengine::Ids> > search(std::span<const float> x, std::size_t k) const;
private:
	std::size_t d;
	std::vector<float> storage;
};