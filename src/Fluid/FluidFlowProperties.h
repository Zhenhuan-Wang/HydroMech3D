#ifndef INC_3DEQSIM_SRC_FLUIDFLOWPROPERTIES_H
#define INC_3DEQSIM_SRC_FLUIDFLOWPROPERTIES_H

#include <armadillo>

#include <string>

namespace EQSim {

enum class FluidFlowMode {
  None,
  FaultDiffusion,
  AnalyticalVolumeDiffusion,
  // Off-fault (bulk) analytical source coupled to on-fault diffusion through a
  // Robin leakoff term lambda * (p_bulk - p_fault). The bulk field is the same
  // point-source Green's function used by AnalyticalVolumeDiffusion, but here
  // it drives the fault through its walls instead of overwriting p_fault.
  FaultDiffusionWithVolumeSource
};

class FluidFlowProperties {
 private:
  FluidFlowMode mode_{FluidFlowMode::None};
  arma::vec injection_point_;
  double hydraulic_diffusivity_{0.0};
  double permeability_{0.0};
  double storage_coefficient_{0.0};
  double minimum_radius_{0.0};
  double start_time_{0.0};
  double exchange_length_{0.0};
  double leakoff_rate_{0.0};
  bool has_exchange_length_{false};
  bool has_leakoff_rate_{false};
  bool has_injection_point_{false};
  bool has_hydraulic_diffusivity_{false};
  bool has_permeability_{false};
  bool has_storage_coefficient_{false};

 public:
  FluidFlowProperties() : injection_point_(3, arma::fill::zeros) {}

  FluidFlowMode getMode() const { return mode_; }
  bool usesNoFlow() const { return mode_ == FluidFlowMode::None; }
  bool usesFaultDiffusion() const {
    return mode_ == FluidFlowMode::FaultDiffusion;
  }
  bool usesAnalyticalVolumeDiffusion() const {
    return mode_ == FluidFlowMode::AnalyticalVolumeDiffusion;
  }
  bool usesBulkLeakoff() const {
    return mode_ == FluidFlowMode::FaultDiffusionWithVolumeSource;
  }
  // True whenever the bulk point-source Green's function has to be evaluated,
  // whether it overwrites the fault pressure or only feeds the leakoff term.
  bool usesBulkPressureField() const {
    return usesAnalyticalVolumeDiffusion() || usesBulkLeakoff();
  }

  const arma::vec &getInjectionPoint() const { return injection_point_; }
  double getHydraulicDiffusivity() const { return hydraulic_diffusivity_; }
  double getPermeability() const { return permeability_; }
  double getStorageCoefficient() const { return storage_coefficient_; }
  double getMinimumRadius() const { return minimum_radius_; }
  double getStartTime() const { return start_time_; }
  // Matrix-fracture exchange length [m] used to build lambda when no explicit
  // leakoff rate is given: lambda_i = k_bulk / (mu * S_i * h_i * L).
  double getExchangeLength() const { return exchange_length_; }
  // Explicit leakoff rate [1/s], overriding the exchange-length form.
  double getLeakoffRate() const { return leakoff_rate_; }
  bool hasExchangeLength() const { return has_exchange_length_; }
  bool hasLeakoffRate() const { return has_leakoff_rate_; }
  bool hasInjectionPoint() const { return has_injection_point_; }
  bool hasHydraulicDiffusivity() const { return has_hydraulic_diffusivity_; }
  bool hasPermeability() const { return has_permeability_; }
  bool hasStorageCoefficient() const { return has_storage_coefficient_; }

  void setMode(FluidFlowMode mode) { mode_ = mode; }
  void setInjectionPoint(const arma::vec &injection_point) {
    injection_point_ = injection_point;
    has_injection_point_ = true;
  }
  void setHydraulicDiffusivity(double hydraulic_diffusivity) {
    hydraulic_diffusivity_ = hydraulic_diffusivity;
    has_hydraulic_diffusivity_ = true;
  }
  void setPermeability(double permeability) {
    permeability_ = permeability;
    has_permeability_ = true;
  }
  void setStorageCoefficient(double storage_coefficient) {
    storage_coefficient_ = storage_coefficient;
    has_storage_coefficient_ = true;
  }
  void setMinimumRadius(double minimum_radius) {
    minimum_radius_ = minimum_radius;
  }
  void setStartTime(double start_time) { start_time_ = start_time; }
  void setExchangeLength(double exchange_length) {
    exchange_length_ = exchange_length;
    has_exchange_length_ = true;
  }
  void setLeakoffRate(double leakoff_rate) {
    leakoff_rate_ = leakoff_rate;
    has_leakoff_rate_ = true;
  }

  std::string modeName() const {
    switch (mode_) {
      case FluidFlowMode::None:
        return "none";
      case FluidFlowMode::FaultDiffusion:
        return "fault diffusion";
      case FluidFlowMode::AnalyticalVolumeDiffusion:
        return "analytical volume diffusion";
      case FluidFlowMode::FaultDiffusionWithVolumeSource:
        return "fault diffusion + bulk volume source (leakoff)";
    }
    return "unknown";
  }
};

}  // namespace EQSim

#endif  // INC_3DEQSIM_SRC_FLUIDFLOWPROPERTIES_H
