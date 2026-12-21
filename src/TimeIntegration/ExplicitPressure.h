#pragma once

#include "TimeIntegration/RKF45.h"

namespace EQSim::rkf45 {

// Explicit fault flow only. Each pressure stage [Pa] is constrained before
// evaluating its source flux [m/s] and dt-scaled increment [Pa]. Friction
// consumes the same six pressure and flux fields. Only the fifth-order
// endpoint enters the accepted solution. The final stage is at half time.
template <class Constrain, class Flux, class Increment>
inline void advanceExplicitPressure(
    const arma::vec &previous, double time, double dt, arma::uword source,
    std::array<arma::vec, 6> &pressures, std::array<arma::vec, 6> &fluxes,
    Slopes &slopes, arma::vec &endpoint, const Constrain &constrain,
    const Flux &flux, const Increment &increment) {
  forEachStage([&](auto stage_number) {
    constexpr auto stage = decltype(stage_number)::value;
    auto &pressure = pressures[stage];
    const double eval_time = time + stage_times[stage] * dt;
    for (arma::uword i = 0; i < previous.n_elem; ++i) {
      pressure[i] = combine(previous[i], slopes, stage_weights[stage], i);
    }
    constrain(pressure, eval_time);
    fluxes[stage] = flux(eval_time, pressure[source]);
    increment(pressure, fluxes[stage], eval_time, slopes[stage]);
  });
  endpoint.set_size(previous.n_elem);
  for (arma::uword i = 0; i < previous.n_elem; ++i) {
    endpoint[i] = combine(previous[i], slopes, order5, i);
  }
  constrain(endpoint, time + dt);
}

}  // namespace EQSim::rkf45
