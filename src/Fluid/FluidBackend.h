#pragma once

#include <armadillo>
#include <functional>
#include <memory>
#include <stdexcept>

namespace EQSim {

// Read-only geometry in global element order. Coordinates/centroids are [m]
// and areas are [m^2]. The referenced mesh arrays must outlive the backend;
// the descriptor itself need not. No JSON or device types cross this boundary.
struct FluidMeshView {
  const arma::imat &neighbours;
  const arma::mat &coordinates;
  const arma::imat &connectivity;
  const arma::mat &centroids;
  const arma::vec &element_area;
};

struct FluidDirichletBoundary {
  arma::uvec elements;  // Global element indices.
  arma::vec values;     // Absolute pressure [Pa].
};

struct FluidLinearSolveOptions {
  double relative_tolerance{1.0e-10};
  arma::uword max_iterations{2000};
  // Preserve the CPU solver's optional SuperLU path when available.
  bool prefer_direct{false};
  // Jacobi pressure-correction estimate [Pa]; zero disables this criterion.
  double pressure_correction_tolerance{0.0};
};

// Pressure-rate form of the existing theta-method system:
//   (M/dt + theta L) p_new = (M/dt) p_old + source
//                          - (1-theta) L p_old,
// with Dirichlet elimination. L p = sum_j T_ij (p_i - p_j), T_ij [1/s].
// M is dimensionless (normally 1), source is [Pa/s], p is [Pa], dt is [s].
// The references are borrowed only for the duration of solveImplicit().
struct FluidImplicitSystem {
  const arma::vec &mass;
  const arma::vec &source;
  const arma::vec &pressure_old;
  double dt;
  const FluidDirichletBoundary &dirichlet;
  double theta{1.0};
};

// Whole-field numerical operations. Implementations own their workspaces and
// must support directional, potentially nonsymmetric diffusion coefficients.
// Calls are synchronous at this host-facing boundary. A successful solve
// returns a finite, converged trial pressure; a failed solve throws. Neither
// operation commits physical state: RK45 owns acceptance and rejected trials
// must not change the next trial's inputs. Numerical workspaces are rebuildable
// and are not part of the restart schema.
class FluidBackend {
 public:
  virtual ~FluidBackend() = default;
  // Unit-storage scalar diffusion, retained for component tests/clients.
  // This interface alone cannot represent variable-storage fluid transport.
  virtual void updateDiffusivity(const arma::vec &diffusivity) = 0;
  // Physical transport: transmissivity = k*w/mu [m^3/(Pa s)],
  // storage_per_area = w*S [m/Pa]. Rows must use one symmetric edge
  // conductance divided by A_i*w_i*S_i, for both explicit and implicit paths.
  // Require explicit support for variable storage. A diffusivity-only
  // operator would give the wrong volume balance.
  virtual void updateHydraulicCoefficients(
      const arma::vec &transmissivity, const arma::vec &storage_per_area) {
    throw std::logic_error(
        "Fluid backend does not implement conservative hydraulic coefficients");
  }
  // Return -L p [Pa/s], without injection, coupling sources or constraints.
  virtual void applyDiffusion(const arma::vec &pressure,
                              arma::vec &pressure_rate) const = 0;
  virtual void solveImplicit(const FluidImplicitSystem &system,
                             const FluidLinearSolveOptions &options,
                             arma::vec &pressure) = 0;

  arma::vec diffusionRate(const arma::vec &pressure) const {
    arma::vec result;
    applyDiffusion(pressure, result);
    return result;
  }
};

// Select the backend once at startup, outside the RK stage and retry loops.
using FluidBackendFactory =
    std::function<std::unique_ptr<FluidBackend>(const FluidMeshView &)>;
std::unique_ptr<FluidBackend> MakeCpuFluidBackend(const FluidMeshView &mesh);

}  // namespace EQSim
