#pragma once

#include <armadillo>

#include <cstddef>
#include <memory>

namespace EQSim {

class Mesh;

class OffFaultBulkPressureHMatrix {
 public:
  OffFaultBulkPressureHMatrix(const Mesh& fault_mesh,
                              const arma::mat& cell_centers,
                              double young_modulus, double poisson_ratio,
                              double skempton_coefficient,
                              double regularization_length,
                              std::size_t leaf_size = 64,
                              double eta = 2.0,
                              double eps_aca = 1.0e-4,
                              int n_threads = -1,
                              bool shear_only_sources = false);
  ~OffFaultBulkPressureHMatrix();

  arma::vec multiply(const arma::vec& dds_change) const;
  double compressionRatio() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace EQSim
