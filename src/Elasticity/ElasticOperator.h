#pragma once

#include <armadillo>
#include <memory>
#include <string>
#include <stdexcept>

namespace EQSim {

class Mesh;
class SolidMatrixProperties;

// Zeroes the opening (normal) source component of an interleaved
// (s1, s2, n) displacement-discontinuity vector.
template <class Vector>
inline void MaskOpeningSourceDofsInPlace(Vector &dds) {
  if (dds.size() % 3 != 0)
    throw std::runtime_error(
        "Fault displacement vector must use three interleaved components.");
  for (std::size_t i = 2; i < dds.size(); i += 3) dds[i] = 0.0;
}

arma::vec MaskOpeningSourceDofs(const arma::vec &dds);

struct ElasticOperatorConfig {
  // "hmatrix" selects the H-matrix operator. "direct" is the dense oracle.
  std::string backend{"hmatrix"};
  bool shear_only_sources{false};
  double periodic_loading_width_m{0.0};
  // Build the mean-stress coupling used for undrained poroelastic pressure.
  bool need_mean_stress{false};
  std::size_t hmatrix_leaf_size{64};
  double hmatrix_eta{2.0};
  double hmatrix_eps_aca{1.0e-4};
  int n_threads{-1};
  bool hmatrix_export_structure{false};
  bool hmatrix_plot_structure{false};
  std::string hmatrix_output_directory;
  std::string hmatrix_matrix_directory;
  std::string hmatrix_file_prefix;
};

struct ElasticMultiplyProfile {
  // Source/result permutation, work-buffer initialization, and deterministic
  // thread reduction inside the H-matrix product.  Direct operators
  // leave this at zero.
  double non_leaf_seconds{0.0};
};

// Elastic traction operator on the fault mesh. Hides the kernel geometry
// (rectangle full-space vs triangle half-space) and the backend (dense
// matrix vs H-matrix) behind a single interface, so the time-stepping code
// never dispatches on either.
class ElasticOperator {
 public:
  virtual ~ElasticOperator() = default;

  // Traction response y = K * dds, with dds holding three interleaved
  // displacement-discontinuity components per element. Shear-only source
  // masking (when configured) is applied internally.
  arma::vec multiply(const arma::vec &dds) const;
  virtual void multiplyInto(
      const arma::vec &dds, arma::vec &result,
      ElasticMultiplyProfile *profile = nullptr) const = 0;

  // Mean stress change on the fault centroids due to a DD change.
  // Only meaningful when built with need_mean_stress.
  virtual bool hasMeanStress() const = 0;
  virtual arma::vec multiplyMeanStress(const arma::vec &dds) const = 0;
};

std::unique_ptr<ElasticOperator> MakeElasticOperator(
    const Mesh &mesh, const SolidMatrixProperties &solid_properties,
    const ElasticOperatorConfig &config);

}  // namespace EQSim
