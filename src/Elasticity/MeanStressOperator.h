#pragma once

#include <armadillo>
#include <cstddef>
#include <memory>

namespace EQSim {

class Mesh;

class MeanStressOperator {
public:
  MeanStressOperator(const Mesh& fault_mesh,
                     double youngs_modulus,
                     double poisson_ratio,
                     double receiver_offset = 0.0,
                     double receiver_size_scale = 0.0,
                     std::size_t leaf_size = 64,
                     double eta = 2.0,
                     double eps_aca = 1.0e-4,
                     int n_threads = -1);
  ~MeanStressOperator();

  arma::vec multiplyMeanStress(const arma::vec& dds) const;
  double compressionRatio() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class DirectMeanStressOperator {
public:
  DirectMeanStressOperator(const Mesh& fault_mesh,
                           double youngs_modulus,
                           double poisson_ratio,
                           double receiver_offset = 0.0,
                           double receiver_size_scale = 0.0);
  ~DirectMeanStressOperator();

  arma::vec multiplyMeanStress(const arma::vec& dds) const;
  double compressionRatio() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace EQSim
