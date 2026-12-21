#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

#include "Mesh/Mesh.h"

namespace EQSim {

// Geometry and basis adapter shared by the full-space and half-space
// triangular dislocation solutions.  Returned tractions use the physical
// stress sign; operator adapters apply HydroMech3D's DD sign convention.
class TriangleElasticKernelP0 {
 public:
  TriangleElasticKernelP0(const Mesh& mesh, double young_modulus,
                          double poisson_ratio);
  ~TriangleElasticKernelP0();

  std::vector<std::array<double, 3>> tractionBlocksForSourceMode(
      const std::vector<arma::uword>& receiver_elements,
      arma::uword source_element, std::size_t source_mode) const;

  // Global stress components: xx, yy, zz, xy, xz, yz.
  std::vector<std::array<double, 6>> stressBlocksAtPointsForSourceMode(
      const std::vector<std::array<double, 3>>& receiver_points,
      arma::uword source_element, std::size_t source_mode) const;

  std::vector<double> traceBlocksAtPointsForSourceMode(
      const std::vector<std::array<double, 3>>& receiver_points,
      arma::uword source_element, std::size_t source_mode) const;

  // All three mesh source modes in their existing (s1, s2, n) order.
  // Traction blocks are row-major [receiver component * 3 + source mode].
  std::vector<std::array<double, 9>> tractionBlocksForAllSourceModes(
      const std::vector<arma::uword>& receiver_elements,
      arma::uword source_element) const;

  std::vector<std::array<std::array<double, 6>, 3>>
  stressBlocksAtPointsForAllSourceModes(
      const std::vector<std::array<double, 3>>& receiver_points,
      arma::uword source_element) const;

  std::vector<std::array<double, 3>> traceBlocksAtPointsForAllSourceModes(
      const std::vector<std::array<double, 3>>& receiver_points,
      arma::uword source_element) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace EQSim
