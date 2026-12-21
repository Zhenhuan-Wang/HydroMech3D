#pragma once

#include <armadillo>

#include <cstddef>
#include <memory>
#include <vector>

namespace EQSim {

class Mesh;
struct OffFaultBulkFace;

class OffFaultPressureTractionHMatrix {
 public:
  OffFaultPressureTractionHMatrix(const Mesh& fault_mesh,
                                  const arma::mat& cell_centers,
                                  const std::vector<OffFaultBulkFace>& faces,
                                  double biot_coefficient,
                                  double poisson_ratio,
                                  double regularization_length,
                                  std::size_t leaf_size = 64,
                                  double eta = 2.0,
                                  double eps_aca = 1.0e-4,
                                  int n_threads = -1);
  ~OffFaultPressureTractionHMatrix();

  arma::vec multiply(const arma::vec& bulk_pressure) const;
  double compressionRatio() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace EQSim
