#pragma once

#include <armadillo>

namespace EQSim {

// Shared source/capacity algebra for the pressure-rate equation.
// Aperture is a hydraulic property, independent of mechanical opening.
// The referenced storage and aperture fields must outlive this model.
class FaultFluidModel {
 public:
  FaultFluidModel(const arma::vec &storativity,
                  const arma::vec &hydraulic_aperture,
                  bool per_area_form = false);

  // k [m^2], mu [Pa s], S [1/Pa]; legacy pressure-rate diffusivity [m^2/s].
  void updateDiffusivity(const arma::vec &permeability,
                         const arma::vec &viscosity,
                         arma::vec &diffusivity) const;
  // Coefficients for conservative fluxes; local diffusivity above is used
  // only for timestep diagnostics, not for averaging across cell interfaces.
  void hydraulicCoefficients(const arma::vec &permeability,
                             const arma::vec &viscosity,
                             arma::vec &transmissivity,
                             arma::vec &storage_per_area) const;
  // Q is injected volumetric flux per fault area [m/s]. In the active
  // pressure-rate form, source = (Q/h)/S [Pa/s]. The dormant per-area branch
  // is retained for source compatibility, not exposed as a new model option.
  arma::vec sourceTerm(const arma::vec &q) const;
  double equivalentFlux(double pressure_rate, arma::uword element) const;
  double controlledSourceFlux(double target_pressure, double pressure,
                              double diffusion_rate, double dt,
                              arma::uword element) const;
  // Adjust the diffusion term passed to the existing friction RHS so that
  // diffusion + Q/(h*S) is zero at a fixed-pressure element.
  double constrainedDiffusionRate(double q, arma::uword element) const;

 private:
  const arma::vec &storativity_;
  const arma::vec &aperture_;
  bool per_area_form_;
};

}  // namespace EQSim
