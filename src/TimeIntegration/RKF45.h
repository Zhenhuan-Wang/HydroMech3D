#pragma once

#include <armadillo>
#include <array>
#include <cstddef>
#include <type_traits>

namespace EQSim::rkf45 {

// Fehlberg's six explicit stages. The fifth stage is at the endpoint and
// the sixth at half time. Slopes include dt and have the units of the field.
using Weights = std::array<double, 6>;
using Slopes = std::array<arma::vec, 6>;
inline constexpr Weights stage_times{
    0., 1. / 4., 3. / 8., 12. / 13., 1., 1. / 2.};
inline constexpr std::array<Weights, 6> stage_weights{{
    {{0., 0., 0., 0., 0., 0.}},
    {{1. / 4., 0., 0., 0., 0., 0.}},
    {{3. / 32., 9. / 32., 0., 0., 0., 0.}},
    {{1932. / 2197., -7200. / 2197., 7296. / 2197., 0., 0., 0.}},
    {{439. / 216., -8., 3680. / 513., -845. / 4104., 0., 0.}},
    {{-8. / 27., 2., -3544. / 2565., 1859. / 4104., -11. / 40., 0.}}
}};
inline constexpr Weights order4{
    25. / 216., 0., 1408. / 2565., 2197. / 4104., -1. / 5., 0.};
inline constexpr Weights order5{
    16. / 135., 0., 6656. / 12825., 28561. / 56430., -9. / 50., 2. / 55.};

// Supply a compile-time stage index so the element loops retain their
// fixed coefficients and omit unused slopes without runtime dispatch.
template <std::size_t Stage = 0, class Evaluate>
inline void forEachStage(const Evaluate &evaluate) {
  evaluate(std::integral_constant<std::size_t, Stage>{});
  if constexpr (Stage + 1 < stage_weights.size()) {
    forEachStage<Stage + 1>(evaluate);
  }
}

// Accumulate in tableau order from the supplied value. Use zero for an
// increment and the accepted field for a state. A zero coefficient must
// never read a stale or nonfinite slope from an earlier rejected trial.
inline double combine(double value, const Slopes &slopes,
                      const Weights &weights, arma::uword index) {
  for (std::size_t j = 0; j < weights.size(); ++j) {
    if (weights[j] != 0.) {
      value += weights[j] * slopes[j][index];
    }
  }
  return value;
}

}  // namespace EQSim::rkf45
