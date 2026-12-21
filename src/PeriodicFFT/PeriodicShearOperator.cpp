#include "PeriodicShearOperator.h"
#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDxP0.h"
#include "Mesh/Mesh.h"
#include "Elasticity/SolidMatrixProperties.h"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace EQSim {
namespace {
// Figure 3 of Dublanchet et al. (2013): both directions repeat. Only slip and
// traction projected onto the common s1 direction enter the scalar fault law.
class PeriodicShearOperator final : public ElasticOperator {
 public:
  PeriodicShearOperator(const Mesh& mesh, const SolidMatrixProperties& solid,
                        const ElasticOperatorConfig& config) {
    if (!config.shear_only_sources || config.need_mean_stress ||
        mesh.usesHalfSpaceKernel() || mesh.getElementType() != MeshElementType::Rectangle)
      throw std::invalid_argument("Periodic s1 FFT requires a full-space, fixed-rake shear-only rectangular mesh without mean-stress coupling.");
    const auto n = mesh.getNumberOfElts();
    if (!n || n > static_cast<arma::uword>(std::numeric_limits<int>::max()))
      throw std::invalid_argument("Invalid periodic FFT grid size.");
    const auto first = mesh.getElementData(0);
    const double dx = 2 * first.getA(), dy = 2 * first.getB();
    const auto& centers = mesh.getCentroids();
    arma::mat relative = centers.each_row() - centers.row(0);
    const arma::vec x = relative * first.getS1(), y = relative * first.getS2();
    const double xmin = x.min(), ymin = y.min();
    if (!(dx > 0 && dy > 0) || !x.is_finite() || !y.is_finite())
      throw std::invalid_argument("Invalid periodic FFT cell dimensions.");
    const long nx = 1 + std::lround((x.max()-xmin)/dx);
    const long ny = 1 + std::lround((y.max()-ymin)/dy);
    if (nx < 2 || ny < 2 || nx > static_cast<long>(n) / ny ||
        static_cast<arma::uword>(nx * ny) != n)
      throw std::invalid_argument("Periodic FFT requires a filled rectangular lattice.");
    std::vector<bool> occupied(n);
    grid_index_.resize(n);
    for (arma::uword i = 0; i < n; ++i) {
      const auto& conn = mesh.getNodesConnettivity();
      const auto& nodes = mesh.getCoordinates();
      const arma::vec center = centers.row(i).t();
      for (int j = 0; j < 4; ++j) {
        const double u = (j == 1 || j == 2) ? dx/2 : -dx/2;
        const double v = j >= 2 ? dy/2 : -dy/2;
        const arma::vec error = nodes.row(conn(i,j)).t() - center -
                                u * first.getS1() - v * first.getS2();
        if (arma::norm(error, 2) > 1e-7 * std::min(dx,dy))
          throw std::invalid_argument("FFT cells must be congruent, rectangular and consistently oriented.");
      }
      const double gx = (x[i]-xmin)/dx, gy = (y[i]-ymin)/dy;
      const long ix = std::lround(gx), iy = std::lround(gy);
      if (std::abs(gx-ix) > 1e-7 || std::abs(gy-iy) > 1e-7 ||
          std::abs(arma::dot(relative.row(i), first.getN())) > 1e-7 * std::min(dx,dy))
        throw std::invalid_argument("FFT cell centers must form a planar uniform lattice.");
      const auto index = ix + nx * iy;
      if (occupied[index]) throw std::invalid_argument("Duplicate FFT lattice cell.");
      occupied[index] = true;
      grid_index_[i] = index;
    }
    const double mu = solid.getShearModulus(), nu = solid.getPoissonRatio();
    // Periodize the same P0 rectangular source / centroid receiver kernel as
    // the direct operator. K is resistance (Pa/m); RK subtracts K*slip.
    arma::mat stencil(nx, ny);
    constexpr int image_radius = 8;
    for (long j = 0; j <= ny/2; ++j) {
      for (long i = 0; i <= nx/2; ++i) {
        double value = 0.;
        for (int by = -image_radius; by <= image_radius; ++by)
          for (int bx = -image_radius; bx <= image_radius; ++bx)
            value += StressTensorDueToDDxOnSingleEltP0Components(
                dx/2, dy/2, (i + bx*nx)*dx, (j + by*ny)*dy, 0., nu, mu)[4];
        stencil(i,j) = stencil((nx-i)%nx,j) = stencil(i,(ny-j)%ny) =
            stencil((nx-i)%nx,(ny-j)%ny) = value;
      }
    }
    stiffness_ = arma::real(arma::fft2(stencil));
    stiffness_(0,0) = 0.;  // rigid uniform slip creates no internal stress
    if (!stiffness_.is_finite() || stiffness_.min() < 0.)
      throw std::runtime_error("Invalid periodic elastic stiffness spectrum.");
    if (config.periodic_loading_width_m > 0.)
      stiffness_ += mu / config.periodic_loading_width_m;  // local spring on every cell, Eq. 8
    work_.set_size(nx, ny);
    std::cout << "Periodic fixed-s1 P0 operator: " << nx << " x " << ny
              << ", dx=" << dx << " m, dy=" << dy << " m, uniform-mode stiffness="
              << stiffness_(0,0) << " Pa/m" << std::endl;
  }

  void multiplyInto(const arma::vec& input, arma::vec& result,
                    ElasticMultiplyProfile*) const override {
    if (input.n_elem != 3 * grid_index_.size())
      throw std::invalid_argument("Periodic shear input size mismatch.");
    for (arma::uword i = 0; i < grid_index_.size(); ++i) {
      if (input[3*i+1] != 0.)
        throw std::invalid_argument("Periodic fixed-s1 operator received transverse slip.");
      work_[grid_index_[i]] = input[3*i];
    }
    work_ = arma::real(arma::ifft2(arma::fft2(work_) % stiffness_));
    result.zeros(input.n_elem);
    for (arma::uword i = 0; i < grid_index_.size(); ++i)
      result[3*i] = work_[grid_index_[i]];
  }
  bool hasMeanStress() const override { return false; }
  arma::vec multiplyMeanStress(const arma::vec&) const override {
    throw std::logic_error("The fixed-s1 periodic operator has no mean-stress kernel.");
  }
 private:
  std::vector<arma::uword> grid_index_;
  arma::mat stiffness_;
  mutable arma::mat work_;
};
}
std::unique_ptr<ElasticOperator> MakePeriodicShearOperator(
    const Mesh& mesh, const SolidMatrixProperties& solid, const ElasticOperatorConfig& config) {
  return std::make_unique<PeriodicShearOperator>(mesh, solid, config);
}
}
