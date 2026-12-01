// Copyright 2026 AutonomousDrivingH2politO
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <unordered_map>
#include <vector>

#include "pybind11/numpy.h"
#include "pybind11/pybind11.h"

namespace py = pybind11;

namespace
{

using Voxel = std::array<double, 3>;
using Index = py::ssize_t;

struct VoxelHash
{
  std::size_t operator()(const Voxel & voxel) const
  {
    std::size_t seed = 0;
    for (double coordinate : voxel) {
      seed ^= std::hash<double>{}(coordinate) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
    }
    return seed;
  }
};

py::array_t<Index> as_array(const std::vector<Index> & values)
{
  py::array_t<Index> result(values.size());
  std::copy(values.begin(), values.end(), result.mutable_data());
  return result;
}

py::tuple crop_and_voxelize(
  const py::array_t<double> & points, double ground_limit, double max_range,
  double footprint_min_x, double footprint_max_x, double footprint_half_width, double voxel_size)
{
  if (points.ndim() != 2 || points.shape(1) != 3) {
    throw py::value_error("expected an N by 3 XYZ array");
  }
  const auto xyz = points.unchecked<2>();
  std::unordered_map<Voxel, Index, VoxelHash> cells;
  std::vector<Index> rows;
  std::vector<Index> representatives;
  std::vector<Index> inverse;
  rows.reserve(xyz.shape(0));
  inverse.reserve(xyz.shape(0));

  for (Index i = 0; i < xyz.shape(0); ++i) {
    const double x = xyz(i, 0), y = xyz(i, 1), z = xyz(i, 2);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
      z <= ground_limit || std::hypot(x, y) > max_range)
    {
      continue;
    }
    if (footprint_min_x <= x && x <= footprint_max_x && std::abs(y) <= footprint_half_width) {
      continue;
    }
    const Voxel voxel = {
      std::floor(x / voxel_size), std::floor(y / voxel_size), std::floor(z / voxel_size)};
    const auto cell = cells.emplace(voxel, representatives.size());
    if (cell.second) {
      representatives.push_back(rows.size());
    }
    rows.push_back(i);
    inverse.push_back(cell.first->second);
  }

  // Keep the mapping to the original rows for cluster bounds and debug point records.
  return py::make_tuple(as_array(rows), as_array(representatives), as_array(inverse));
}

}  // namespace

PYBIND11_MODULE(_crop_voxel, module)
{
  module.def("crop_and_voxelize", &crop_and_voxelize);
}
