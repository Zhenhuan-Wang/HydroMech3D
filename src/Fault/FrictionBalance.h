#pragma once

namespace EQSim {

// Differentiate the compression-positive quasi-dynamic force balance
//
//   tau - eta V = (sigma_n - p) f(V, theta)
//
// and solve it for Vdot. All traction and pressure rates use Pa/s; Vdot uses
// m/s^2. The derivatives of f are with respect to V and theta, respectively.
inline long double ComputeSlipRateFromDifferentiatedForceBalance(
    long double friction_coefficient,
    long double friction_slip_rate_derivative,
    long double friction_state_derivative,
    long double effective_normal_stress, double state_rate,
    double shear_traction_rate, double normal_traction_rate,
    double pore_pressure_rate, double radiation_damping) {
  const long double effective_normal_stress_rate =
      static_cast<long double>(normal_traction_rate) -
      static_cast<long double>(pore_pressure_rate);
  const long double numerator =
      static_cast<long double>(shear_traction_rate) -
      friction_coefficient * effective_normal_stress_rate -
      effective_normal_stress * friction_state_derivative * state_rate;
  const long double denominator =
      static_cast<long double>(radiation_damping) +
      effective_normal_stress * friction_slip_rate_derivative;
  return numerator / denominator;
}

}  // namespace EQSim
