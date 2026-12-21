#pragma once

#include <armadillo>
#include "TimeIntegration/RKF45.h"
#include <cmath>

namespace EQSim {

// RKF45 displacement increments in the mesh-local (s1, s2, n) frame, in m.
// Store each stage's vector slope: a sum of scalar slips times the latest
// direction is not a Runge-Kutta approximation when rake rotates. Mechanical
// opening is fixed by this integrator, independently of hydraulic aperture.
class RKStageKinematics {
 public:
  using Weights = rkf45::Weights;

  explicit RKStageKinematics(arma::uword element_count) {
    for (auto &slope : slopes_) {
      slope.zeros(3 * element_count);
    }
  }

  void record(std::size_t stage, const arma::vec &scalar_increment,
              const arma::vec &rake_cos, const arma::vec &rake_sin) {
    for (arma::uword i = 0; i < scalar_increment.n_elem; ++i) {
      slopes_[stage][3 * i] = scalar_increment[i] * rake_cos[i];
      slopes_[stage][3 * i + 1] = scalar_increment[i] * rake_sin[i];
    }
  }

  double increment(arma::uword dof, const Weights &weights) const {
    return rkf45::combine(0., slopes_, weights, dof);
  }

  void buildState(const arma::vec &previous, const Weights &weights,
                  arma::vec &state) const {
    state = previous;
    for (arma::uword i = 0; i < previous.n_elem / 3; ++i) {
      state[3 * i] += increment(3 * i, weights);
      state[3 * i + 1] += increment(3 * i + 1, weights);
    }
  }

 private:
  rkf45::Slopes slopes_;
};

// The driving shear traction is measured before radiation damping (Pa).
// Isotropic friction and scalar damping give T = (tau_f + eta V) e, so its
// direction determines slip without a lagged damping vector or an angle wrap.
inline void SetRakeFromDrivingTraction(double tau1, double tau2,
                                      double fallback_cos, double fallback_sin,
                                      double &rake_cos, double &rake_sin) {
  const double norm = std::hypot(tau1, tau2);
  if (norm > 1.0e-18) {
    rake_cos = tau1 / norm;
    rake_sin = tau2 / norm;
  } else {
    // Retain the existing near-zero-traction convention (threshold in Pa).
    rake_cos = fallback_cos;
    rake_sin = fallback_sin;
  }
}

}  // namespace EQSim
