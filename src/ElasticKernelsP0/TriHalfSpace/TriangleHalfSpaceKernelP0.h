#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

#include "Mesh/Mesh.h"

namespace EQSim {

class TriangleHalfSpaceKernelP0 {
 public:
  TriangleHalfSpaceKernelP0(const Mesh &mesh, double E, double nu);
  ~TriangleHalfSpaceKernelP0();

  std::array<double, 3> traceBlockAtPoint(
      const std::array<double, 3> &observation_point,
      arma::uword source_element) const;
  std::array<double, 18> stressBlock(arma::uword receiver_element,
                                     arma::uword source_element) const;
  std::array<double, 9> tractionBlock(arma::uword receiver_element,
                                      arma::uword source_element) const;

  // Batched construction helpers. Results preserve receiver order and contain
  // only the requested (s1, s2, or normal) source mode.
  std::vector<std::array<double, 3>> tractionBlocksForSourceMode(
      const std::vector<arma::uword> &receiver_elements,
      arma::uword source_element, std::size_t source_mode) const;
  std::vector<double> traceBlocksAtPointsForSourceMode(
      const std::vector<std::array<double, 3>> &observation_points,
      arma::uword source_element, std::size_t source_mode) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace EQSim
