#pragma once

#include <algorithm>
#include <armadillo>
#include <utility>

namespace EQSim {

class DilatancyProperties {
 private:
  bool enabled_ = false;
  arma::vec coefficients_;
  arma::vec reference_porosities_;
  arma::vec reference_velocities_;
  double minimum_porosity_ = 1.0e-12;
  double maximum_porosity_ = 0.99;

 public:
  DilatancyProperties() = default;

  DilatancyProperties(bool enabled, arma::vec coefficients,
                      arma::vec reference_porosities,
                      arma::vec reference_velocities,
                      double minimum_porosity, double maximum_porosity)
      : enabled_(enabled),
        coefficients_(std::move(coefficients)),
        reference_porosities_(std::move(reference_porosities)),
        reference_velocities_(std::move(reference_velocities)),
        minimum_porosity_(minimum_porosity),
        maximum_porosity_(maximum_porosity) {}

  bool isEnabled() const { return enabled_; }

  double getCoefficient(arma::uword i) const {
    return enabled_ ? coefficients_[i] : 0.0;
  }

  double getReferencePorosity(arma::uword i) const {
    return reference_porosities_[i];
  }

  double getReferenceVelocity(arma::uword i) const {
    return reference_velocities_[i];
  }

  double getMinimumPorosity() const { return minimum_porosity_; }
  double getMaximumPorosity() const { return maximum_porosity_; }

  double clampPorosity(double porosity) const {
    if (!enabled_) {
      return porosity;
    }
    return std::min(std::max(porosity, minimum_porosity_), maximum_porosity_);
  }
};

}  // namespace EQSim
