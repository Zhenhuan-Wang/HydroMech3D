#ifndef INC_3DEQSIM_SRC_ANALYTICALVOLUMEPOREPRESSURE_H
#define INC_3DEQSIM_SRC_ANALYTICALVOLUMEPOREPRESSURE_H

#include <armadillo>

#include <vector>

#include "Fluid/FluidFlowProperties.h"
#include "Fluid/FluidProperties.h"
#include "Fluid/Injection.h"
#include "Mesh/Mesh.h"

namespace EQSim {

class AnalyticalVolumePorePressure {
 private:
  struct RateStep {
    double start_time;
    double volumetric_rate_delta;
  };

  arma::vec receiver_distances_;
  std::vector<RateStep> rate_steps_;
  double permeability_{0.0};
  double hydraulic_diffusivity_{0.0};
  double viscosity_{0.0};
  double start_time_{0.0};

  double pressureResponse(double distance, double elapsed_time,
                          double volumetric_rate_delta) const;
  double pressureRateResponse(double distance, double elapsed_time,
                              double volumetric_rate_delta) const;

 public:
  AnalyticalVolumePorePressure(
      const FluidFlowProperties &fluid_flow_properties,
      const FluidProperties &fluid_properties, const Injection &injection,
      const Mesh &mesh);

  arma::vec pressureChange(double time) const;
  arma::vec pressureRate(double time) const;
};

}  // namespace EQSim

#endif  // INC_3DEQSIM_SRC_ANALYTICALVOLUMEPOREPRESSURE_H
