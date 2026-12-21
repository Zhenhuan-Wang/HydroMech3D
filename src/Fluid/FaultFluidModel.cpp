#include "Fluid/FaultFluidModel.h"

#include <algorithm>
#include <stdexcept>

namespace EQSim {

FaultFluidModel::FaultFluidModel(const arma::vec &storativity,
                                 const arma::vec &hydraulic_aperture,
                                 bool per_area_form)
    : storativity_(storativity), aperture_(hydraulic_aperture),
      per_area_form_(per_area_form) {
  if (aperture_.n_elem != storativity_.n_elem) {
    throw std::invalid_argument("Fluid aperture/storage sizes differ");
  }
}

void FaultFluidModel::updateDiffusivity(const arma::vec &permeability,
                                        const arma::vec &viscosity,
                                        arma::vec &diffusivity) const {
  if (permeability.n_elem != storativity_.n_elem ||
      viscosity.n_elem != storativity_.n_elem) {
    throw std::invalid_argument("Fluid coefficient sizes differ from storage");
  }
  diffusivity.set_size(storativity_.n_elem);
  for (arma::uword i = 0; i < storativity_.n_elem; ++i) {
    double alpha = permeability[i] / (std::max(viscosity[i], 1e-30) *
                                      std::max(storativity_[i], 1e-30));
    if (per_area_form_) {
      alpha *= std::max(aperture_[i], 1.0e-16);
    }
    diffusivity[i] = std::max(alpha, 0.0);
  }
}

void FaultFluidModel::hydraulicCoefficients(
    const arma::vec &permeability, const arma::vec &viscosity,
    arma::vec &transmissivity, arma::vec &storage_per_area) const {
  if (per_area_form_ || permeability.n_elem != storativity_.n_elem ||
      viscosity.n_elem != storativity_.n_elem || !permeability.is_finite() ||
      !viscosity.is_finite() || !storativity_.is_finite() ||
      !aperture_.is_finite() || arma::any(permeability < 0.0) ||
      arma::any(viscosity <= 0.0) || arma::any(storativity_ <= 0.0) ||
      arma::any(aperture_ <= 0.0)) {
    throw std::invalid_argument("Invalid conservative hydraulic properties");
  }
  // Match the source conversion's storage/aperture floors.
  const arma::vec width = arma::clamp(aperture_, 1.0e-16, arma::datum::inf);
  storage_per_area = width %
      arma::clamp(storativity_, 1.0e-30, arma::datum::inf);
  transmissivity = permeability % width /
      arma::clamp(viscosity, 1.0e-30, arma::datum::inf);
}

arma::vec FaultFluidModel::sourceTerm(const arma::vec &q) const {
  if (q.n_elem != storativity_.n_elem) {
    throw std::invalid_argument("Fluid source size differs from storage");
  }
  arma::vec source(storativity_.n_elem, arma::fill::zeros);
  for (arma::uword i = 0; i < source.n_elem; ++i) {
    if (per_area_form_) {
      source[i] = q[i];
    } else {
      source[i] = (q[i] / std::max(aperture_[i], 1.0e-16)) /
                  std::max(storativity_[i], 1.0e-30);
    }
  }
  return source;
}

double FaultFluidModel::equivalentFlux(double pressure_rate,
                                       arma::uword element) const {
  if (per_area_form_) {
    return pressure_rate;
  }
  return pressure_rate * std::max(aperture_[element], 1.0e-16) *
         std::max(storativity_[element], 1.0e-30);
}

double FaultFluidModel::controlledSourceFlux(double target_pressure,
                                             double pressure,
                                             double diffusion_rate, double dt,
                                             arma::uword element) const {
  const double desired_rate =
      (target_pressure - pressure) / std::max(dt, 1.0e-30);
  return std::max(aperture_[element], 1.0e-16) *
         std::max(storativity_[element], 1.0e-30) *
         (desired_rate - diffusion_rate);
}

double FaultFluidModel::constrainedDiffusionRate(double q,
                                                 arma::uword element) const {
  return -q / (std::max(aperture_[element], 1.0e-16) *
               std::max(storativity_[element], 1.0e-30));
}

}  // namespace EQSim
