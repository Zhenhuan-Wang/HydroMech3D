#include "Fluid/AnalyticalVolumePorePressure.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTinyTime = 1.0e-30;

}  // namespace

namespace EQSim {

AnalyticalVolumePorePressure::AnalyticalVolumePorePressure(
    const FluidFlowProperties &fluid_flow_properties,
    const FluidProperties &fluid_properties, const Injection &injection,
    const Mesh &mesh)
    : viscosity_(fluid_properties.getFluidViscosity()),
      start_time_(fluid_flow_properties.getStartTime()) {
  // Accepted both when the bulk field overwrites the fault pressure
  // (analytical volume diffusion) and when it only drives the leakoff term
  // (fault diffusion + volume source).
  if (!fluid_flow_properties.usesBulkPressureField()) {
    throw std::invalid_argument(
        "AnalyticalVolumePorePressure requires a bulk volume source");
  }
  if (!injection.isRateControl()) {
    throw std::invalid_argument(
        "Analytical volume diffusion currently requires rate-control "
        "injection.");
  }
  if (!fluid_flow_properties.hasInjectionPoint()) {
    throw std::invalid_argument(
        "Analytical volume diffusion requires 'Injection point'.");
  }
  if (viscosity_ <= 0.0 || !std::isfinite(viscosity_)) {
    throw std::invalid_argument(
        "Analytical volume diffusion requires positive finite fluid "
        "viscosity.");
  }
  if (fluid_properties.getFluidDensity() <= 0.0 ||
      !std::isfinite(fluid_properties.getFluidDensity())) {
    throw std::invalid_argument(
        "Analytical volume diffusion requires positive finite fluid "
        "density.");
  }

  if (fluid_flow_properties.hasPermeability()) {
    permeability_ = fluid_flow_properties.getPermeability();
  }
  if (fluid_flow_properties.hasHydraulicDiffusivity()) {
    hydraulic_diffusivity_ =
        fluid_flow_properties.getHydraulicDiffusivity();
  } else if (fluid_flow_properties.hasPermeability() &&
             fluid_flow_properties.hasStorageCoefficient()) {
    hydraulic_diffusivity_ =
        fluid_flow_properties.getPermeability() /
        (viscosity_ * fluid_flow_properties.getStorageCoefficient());
  }
  if (permeability_ <= 0.0 &&
      fluid_flow_properties.hasStorageCoefficient() &&
      hydraulic_diffusivity_ > 0.0) {
    permeability_ = hydraulic_diffusivity_ * viscosity_ *
                    fluid_flow_properties.getStorageCoefficient();
  }
  if (permeability_ <= 0.0 || !std::isfinite(permeability_)) {
    throw std::invalid_argument(
        "Analytical volume diffusion requires 'Permeability', or both "
        "'Hydraulic diffusivity' and 'Storage coefficient'.");
  }
  if (hydraulic_diffusivity_ <= 0.0 ||
      !std::isfinite(hydraulic_diffusivity_)) {
    throw std::invalid_argument(
        "Analytical volume diffusion requires positive finite hydraulic "
        "diffusivity.");
  }

  const arma::vec injection_point = fluid_flow_properties.getInjectionPoint();
  if (injection_point.n_elem != 3) {
    throw std::invalid_argument(
        "Analytical volume diffusion 'Injection point' must have three "
        "coordinates.");
  }

  const arma::mat centroids = mesh.getCentroids();
  receiver_distances_.set_size(mesh.getNumberOfElts());
  const double minimum_radius =
      std::max(fluid_flow_properties.getMinimumRadius(), 0.0);
  for (arma::uword i = 0; i < receiver_distances_.n_elem; ++i) {
    const double dx = centroids(i, 0) - injection_point[0];
    const double dy = centroids(i, 1) - injection_point[1];
    const double dz = centroids(i, 2) - injection_point[2];
    const double radius =
        std::sqrt((dx * dx) + (dy * dy) + (dz * dz));
    receiver_distances_[i] = std::max(radius, minimum_radius);
    if (receiver_distances_[i] <= 0.0) {
      throw std::invalid_argument(
          "Analytical volume diffusion encountered a receiver at the "
          "injection point; set 'Minimum radius' or move the injector.");
    }
  }

  const arma::vec times = injection.getTimeAtWhichInjectionChangeSourceElem();
  const arma::vec mass_rates = injection.getMassRatesSourceElem();
  const arma::uword n_steps = std::min(times.n_elem, mass_rates.n_elem);
  if (n_steps == 0) {
    const double mass_rate = injection.massRateAt(start_time_);
    if (mass_rate != 0.0) {
      rate_steps_.push_back(
          {start_time_, mass_rate / fluid_properties.getFluidDensity()});
    }
    return;
  }

  double previous_mass_rate = 0.0;
  for (arma::uword i = 0; i < n_steps; ++i) {
    const double step_time = std::max(times[i], start_time_);
    const double mass_rate_delta = mass_rates[i] - previous_mass_rate;
    if (mass_rate_delta != 0.0) {
      rate_steps_.push_back(
          {step_time, mass_rate_delta / fluid_properties.getFluidDensity()});
    }
    previous_mass_rate = mass_rates[i];
  }
}

double AnalyticalVolumePorePressure::pressureResponse(
    double distance, double elapsed_time, double volumetric_rate_delta) const {
  if (elapsed_time <= 0.0 || volumetric_rate_delta == 0.0) {
    return 0.0;
  }
  const double diffusion_length =
      2.0 * std::sqrt(hydraulic_diffusivity_ * elapsed_time);
  const double similarity = distance / diffusion_length;
  return (volumetric_rate_delta * viscosity_) /
         (4.0 * kPi * permeability_ * distance) *
         std::erfc(similarity);
}

double AnalyticalVolumePorePressure::pressureRateResponse(
    double distance, double elapsed_time, double volumetric_rate_delta) const {
  if (elapsed_time <= 0.0 || volumetric_rate_delta == 0.0) {
    return 0.0;
  }
  const double safe_elapsed_time = std::max(elapsed_time, kTinyTime);
  const double diffusion_length =
      2.0 * std::sqrt(hydraulic_diffusivity_ * safe_elapsed_time);
  const double similarity = distance / diffusion_length;
  const double pressure_scale =
      (volumetric_rate_delta * viscosity_) /
      (4.0 * kPi * permeability_ * distance);
  return pressure_scale * similarity *
         std::exp(-(similarity * similarity)) /
         (std::sqrt(kPi) * safe_elapsed_time);
}

arma::vec AnalyticalVolumePorePressure::pressureChange(double time) const {
  arma::vec pressure(receiver_distances_.n_elem, arma::fill::zeros);
  if (time <= start_time_) {
    return pressure;
  }
  for (const RateStep &step : rate_steps_) {
    const double elapsed_time = time - step.start_time;
    if (elapsed_time <= 0.0) {
      continue;
    }
    for (arma::uword i = 0; i < receiver_distances_.n_elem; ++i) {
      pressure[i] += pressureResponse(receiver_distances_[i], elapsed_time,
                                      step.volumetric_rate_delta);
    }
  }
  return pressure;
}

arma::vec AnalyticalVolumePorePressure::pressureRate(double time) const {
  arma::vec pressure_rate(receiver_distances_.n_elem, arma::fill::zeros);
  if (time <= start_time_) {
    return pressure_rate;
  }
  for (const RateStep &step : rate_steps_) {
    const double elapsed_time = time - step.start_time;
    if (elapsed_time <= 0.0) {
      continue;
    }
    for (arma::uword i = 0; i < receiver_distances_.n_elem; ++i) {
      pressure_rate[i] += pressureRateResponse(
          receiver_distances_[i], elapsed_time, step.volumetric_rate_delta);
    }
  }
  return pressure_rate;
}

}  // namespace EQSim
