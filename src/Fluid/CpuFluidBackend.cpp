#include "Fluid/FluidBackend.h"

#include "Fluid/HydraulicDiffusion.h"
#include "Fluid/ImplicitDiffusion.hpp"

#include <stdexcept>

namespace EQSim {
namespace {

class CpuFluidBackend final : public FluidBackend {
 public:
  explicit CpuFluidBackend(const FluidMeshView &mesh)
      : mesh_(mesh), solver_(mesh.neighbours) {}

  void updateDiffusivity(const arma::vec &diffusivity) override {
    if (diffusivity.n_elem != mesh_.neighbours.n_rows) {
      throw std::invalid_argument("Fluid diffusivity size differs from mesh");
    }
    conductivity_ = diffusivity;
    cell_capacity_ = mesh_.element_area;
  }

  void updateHydraulicCoefficients(
      const arma::vec &transmissivity,
      const arma::vec &storage_per_area) override {
    const arma::uword count = mesh_.neighbours.n_rows;
    if (transmissivity.n_elem != count || storage_per_area.n_elem != count ||
        mesh_.element_area.n_elem != count || !transmissivity.is_finite() ||
        !storage_per_area.is_finite() || !mesh_.element_area.is_finite() ||
        arma::any(transmissivity < 0.0) ||
        arma::any(storage_per_area <= 0.0) ||
        arma::any(mesh_.element_area <= 0.0)) {
      throw std::invalid_argument("Invalid hydraulic transport/capacity fields");
    }
    // The shared geometry routine accepts an extensive cell capacity and
    // a face-transport coefficient. Do not harmonically average k/(mu*S).
    conductivity_ = transmissivity;
    cell_capacity_ = mesh_.element_area % storage_per_area;
    if (!cell_capacity_.is_finite() || arma::any(cell_capacity_ <= 0.0)) {
      throw std::invalid_argument("Hydraulic cell capacity overflow/underflow");
    }
  }

  void applyDiffusion(const arma::vec &pressure,
                      arma::vec &pressure_rate) const override {
    pressure_rate = CalculatePressureDiffusionConservative(
        mesh_.neighbours, mesh_.coordinates, mesh_.connectivity,
        mesh_.centroids, cell_capacity_, pressure, conductivity_);
  }

  void solveImplicit(const FluidImplicitSystem &system,
                     const FluidLinearSolveOptions &options,
                     arma::vec &pressure) override {
    if (conductivity_.n_elem != mesh_.neighbours.n_rows) {
      throw std::logic_error("Fluid coefficients must be supplied before solve");
    }
    const auto transmissivity = [&](arma::uword i, arma::uword j) {
      return CalculateSharedEdgeHydraulicTransmissivity(
          mesh_.coordinates, mesh_.connectivity, mesh_.centroids,
          cell_capacity_, conductivity_, i, j);
    };
    solver_.assembleSystem(system.mass, system.source, system.pressure_old,
                           system.dt, transmissivity,
                           {system.dirichlet.elements, system.dirichlet.values},
                           system.theta);
    pressure = solver_.solve(options.relative_tolerance, options.max_iterations,
                             options.prefer_direct,
                             options.pressure_correction_tolerance);
  }

 private:
  FluidMeshView mesh_;
  arma::vec conductivity_;
  arma::vec cell_capacity_;
  ImplicitDiffusionSolver solver_;
};

}  // namespace

std::unique_ptr<FluidBackend> MakeCpuFluidBackend(const FluidMeshView &mesh) {
  return std::make_unique<CpuFluidBackend>(mesh);
}

}  // namespace EQSim
