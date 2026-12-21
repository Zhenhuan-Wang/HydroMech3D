#include "Fluid/FluidStepper.h"

#include <cmath>
#include <stdexcept>

namespace EQSim {

void FluidStepper::implicitTrial(
    const FaultFluidModel &model, const arma::vec &pressure_old,
    const arma::vec &base_q, double dt, const FluidDirichletBoundary &dirichlet,
    const FluidLinearSolveOptions &options, const FluidCouplingSources &sources,
    arma::uword source_element, std::optional<double> target_pressure,
    arma::vec &pressure, arma::vec &q) {
  const arma::uword count = pressure_old.n_elem;
  if (base_q.n_elem != count || !std::isfinite(dt) || dt <= 0.0 ||
      (target_pressure &&
       (source_element >= count || !std::isfinite(*target_pressure)))) {
    throw std::invalid_argument("Invalid implicit fluid trial inputs");
  }
  for (const arma::vec *field :
       {sources.poroelastic, sources.dilatancy,
        sources.leakoff_rate, sources.bulk_pressure}) {
    if (field && field->n_elem != count) {
      throw std::invalid_argument(
          "Fluid coupling source size differs from mesh");
    }
  }
  arma::vec mass(pressure_old.n_elem, arma::fill::ones);
  arma::vec base_source = model.sourceTerm(base_q);
  if (sources.poroelastic)
    base_source += *sources.poroelastic;
  if (sources.dilatancy)
    base_source += *sources.dilatancy;
  if (sources.leakoff_rate) {
    if (!sources.bulk_pressure) {
      throw std::invalid_argument("Leakoff requires a bulk pressure field");
    }
    // M=1+lambda*dt and source+=lambda*(p_bulk-p_old) preserve
    // (p_new-p_old)/dt + L p_new + lambda*p_new = source + lambda*p_bulk.
    for (arma::uword i = 0; i < mass.n_elem; ++i) {
      mass[i] = 1.0 + (*sources.leakoff_rate)[i] * dt;
    }
    base_source +=
        *sources.leakoff_rate % (*sources.bulk_pressure - pressure_old);
  }
  const auto solve = [&](const arma::vec &source, arma::vec &result) {
    backend_.solveImplicit({mass, source, pressure_old, dt, dirichlet, 1.0},
                           options, result);
  };
  arma::vec base_pressure;
  solve(base_source, base_pressure);
  if (!target_pressure) {
    pressure = base_pressure;
    q = base_q;
    return;
  }

  arma::vec bumped_source = base_source;
  bumped_source[source_element] += 1.0;  // Unit pressure source [Pa/s].
  arma::vec bumped_pressure;
  solve(bumped_source, bumped_pressure);
  arma::vec response = bumped_pressure - base_pressure;
  const double response_at_source = response[source_element];
  q = base_q;
  if (std::abs(response_at_source) < 1.0e-20) {
    const arma::vec diffusion = backend_.diffusionRate(base_pressure);
    q[source_element] = model.controlledSourceFlux(
        *target_pressure, base_pressure[source_element],
        diffusion[source_element], dt, source_element);
    // Preserve the existing fallback exactly: its RHS contains the adjusted
    // injection source only. Changing its coupling treatment is a separate
    // numerical change, not part of the backend extraction.
    const arma::vec fallback_source = model.sourceTerm(q);
    solve(fallback_source, pressure);
  } else {
    const double delta_source =
        (*target_pressure - base_pressure[source_element]) / response_at_source;
    pressure = base_pressure + (delta_source * response);
    // Only the added control source is injection. base_source also contains
    // exchange and dilatancy rates, which must not be counted a second
    // time as injected fluid.
    q[source_element] = base_q[source_element] +
        model.equivalentFlux(delta_source, source_element);
  }
}

}  // namespace EQSim
