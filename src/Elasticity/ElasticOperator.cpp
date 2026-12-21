#include "Elasticity/ElasticOperator.h"

#include <iostream>
#include <stdexcept>

#include "Elasticity/AssembleElasticityMatrix.h"
#include "HMatrix/HMatrixElasticOperator.h"
#include "Input/InputKeywords.h"
#include "Elasticity/MeanStressOperator.h"
#include "PeriodicFFT/PeriodicShearOperator.h"
#include "Mesh/Mesh.h"
#include "Elasticity/SolidMatrixProperties.h"

namespace EQSim {

arma::vec ElasticOperator::multiply(const arma::vec &dds) const {
  arma::vec result;
  multiplyInto(dds, result);
  return result;
}

arma::vec MaskOpeningSourceDofs(const arma::vec &dds) {
  arma::vec shear_only_dds = dds;
  MaskOpeningSourceDofsInPlace(shear_only_dds);
  return shear_only_dds;
}

namespace {

arma::vec PackShearSourceDofs(const arma::vec &dds) {
  if (dds.n_elem % 3 != 0) {
    throw std::runtime_error(
        "Fault displacement vector must use three interleaved components.");
  }
  const arma::uword n_elts = dds.n_elem / 3;
  arma::vec shear_dds(2 * n_elts, arma::fill::zeros);
  for (arma::uword i = 0; i < n_elts; ++i) {
    shear_dds[2 * i] = dds[3 * i];
    shear_dds[2 * i + 1] = dds[3 * i + 1];
  }
  return shear_dds;
}

// Dense rectangular full-space operator kept for kernel comparisons.
class RectFullSpaceDenseOperator final : public ElasticOperator {
 public:
  RectFullSpaceDenseOperator(const Mesh &mesh,
                             const SolidMatrixProperties &solid_properties,
                             const ElasticOperatorConfig &config)
      : shear_only_sources_(config.shear_only_sources),
        has_mean_stress_(config.need_mean_stress) {
    arma::wall_clock timer;
    timer.tic();
    matrix_ = AssembleElastMat(mesh, solid_properties, shear_only_sources_);
    std::cout << "Elastic matrix assembled" << std::endl;
    std::cout << "Time used to assemble elastic matrices in seconds: "
              << timer.toc() << std::endl;
    if (has_mean_stress_) {
      try {
        mean_stress_ = std::make_unique<DirectMeanStressOperator>(
            mesh, solid_properties.getYoungModulus(),
            solid_properties.getPoissonRatio());
        std::cout << "Direct mean-stress operator initialized, "
                  << "evaluating undrained poroelastic pressure on fault centroids"
                  << std::endl;
      } catch (const std::exception &e) {
        std::cout << "Direct mean-stress operator unavailable. Reason: "
                  << e.what() << std::endl;
        throw;
      }
    }
  }

  void multiplyInto(const arma::vec &dds, arma::vec &result,
                    ElasticMultiplyProfile *profile) const override {
    (void)profile;
    result = matrix_ * (shear_only_sources_ ? PackShearSourceDofs(dds) : dds);
  }

  bool hasMeanStress() const override { return has_mean_stress_; }

  arma::vec multiplyMeanStress(const arma::vec &dds) const override {
    const arma::vec sources =
        shear_only_sources_ ? MaskOpeningSourceDofs(dds) : dds;
    return mean_stress_->multiplyMeanStress(sources);
  }

 private:
  bool shear_only_sources_;
  bool has_mean_stress_;
  arma::mat matrix_;
  std::unique_ptr<DirectMeanStressOperator> mean_stress_;
};

}  // namespace

std::unique_ptr<ElasticOperator> MakeElasticOperator(
    const Mesh &mesh, const SolidMatrixProperties &solid_properties,
    const ElasticOperatorConfig &config) {
  if (config.backend == "periodic_fft_s1")
    return MakePeriodicShearOperator(mesh, solid_properties, config);
  if (config.periodic_loading_width_m != 0.0)
    throw std::runtime_error("Periodic loading width requires a periodic elastic operator.");
  if (config.backend == "direct") {
    if (mesh.usesHalfSpaceKernel() ||
        mesh.getElementType() != MeshElementType::Rectangle) {
      throw std::runtime_error(
          "Elastic operator backend 'direct' currently requires a rectangular full-space mesh.");
    }
    return std::make_unique<RectFullSpaceDenseOperator>(mesh, solid_properties,
                                                        config);
  }
  if (NormalizeBackendToken(config.backend) == "hmatrix") {
    return MakeHMatrixElasticOperator(mesh, solid_properties, config);
  }
  throw std::runtime_error("Unsupported elastic operator backend: " +
                           config.backend);
}

}  // namespace EQSim
