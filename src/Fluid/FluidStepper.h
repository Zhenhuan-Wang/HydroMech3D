#pragma once

#include "Fluid/FaultFluidModel.h"
#include "Fluid/FluidBackend.h"

#include <optional>

namespace EQSim {

// Prepared by the shared coupling layer at the chosen evaluation time. Sources
// are added in this order to retain the existing floating-point calculation.
// Null means that coupling is disabled. Rates are [Pa/s], lambda is [1/s],
// and bulk pressure is absolute [Pa]. All arrays are borrowed for one call.
struct FluidCouplingSources {
  const arma::vec *poroelastic{nullptr};
  const arma::vec *dilatancy{nullptr};
  const arma::vec *leakoff_rate{nullptr};
  const arma::vec *bulk_pressure{nullptr};
};

// Shared pressure-control algorithm. The caller owns the stage schedule and
// accepted state. One call advances a full pressure interval from pressure_old;
// it must not be called for every mechanical RK stage in implicit mode.
// Failure throws to the caller's existing timestep retry logic. All returned
// fields are provisional, including the injection flux.
class FluidStepper {
 public:
  explicit FluidStepper(FluidBackend &backend) : backend_(backend) {}

  void implicitTrial(const FaultFluidModel &model,
                     const arma::vec &pressure_old, const arma::vec &base_q,
                     double dt, const FluidDirichletBoundary &dirichlet,
                     const FluidLinearSolveOptions &options,
                     const FluidCouplingSources &sources,
                     arma::uword source_element,
                     std::optional<double> target_pressure, arma::vec &pressure,
                     arma::vec &q);

 private:
  FluidBackend &backend_;
};

}  // namespace EQSim
