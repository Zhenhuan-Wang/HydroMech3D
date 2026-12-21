//
// Created by Federico Ciardo on 30.09.21. All rights reserved.
//
#include <armadillo>

#include "Fault/DilatancyProperties.h"

#ifndef INC_3DEQSIM_SRC_FAULTPROPERTIES_H
#define INC_3DEQSIM_SRC_FAULTPROPERTIES_H

namespace EQSim {

class FrictionProperties;
class PermeabilityProperties;

// This class encapsulates all the fault properties
// Class members:
// - fault gauge porosity [-], element-wise
// - void volume compressibility [1/Pa], element-wise
// - fault hydraulic aperture [m]
// Porosity and void compressibility are stored element-wise so that the fault
// storativity S = phi * (c_f + c_void) can be heterogeneous; a single input
// value is expanded to all elements at load time.

class FaultProperties {
 private:
  arma::vec porosity_;
  arma::vec void_compressibility_;
  arma::vec initial_hydraulic_aperture_;
  EQSim::PermeabilityProperties *permeabilityProperties_;
  EQSim::DilatancyProperties dilatancy_properties_;
  EQSim::FrictionProperties *friction_properties_;
  arma::vec initial_DDs_;
  arma::vec initial_DDs_rates_;
  arma::vec initial_state_variables_;
  arma::vec initial_plastic_porosity_;
  arma::vec internal_loads_;

  // Constructors
 public:
  FaultProperties() = default;
  FaultProperties(arma::vec &porosity, arma::vec &void_compressibility,
                  arma::vec &initial_hydraulic_aperture,
                  EQSim::FrictionProperties *friction_properties,
                  EQSim::PermeabilityProperties *permeabilityProperties,
                  EQSim::DilatancyProperties &dilatancy_properties,
                  arma::vec &initial_DDs,
                  arma::vec &initial_DDs_rates,
                  arma::vec &initial_state_variables,
                  arma::vec &initial_plastic_porosity,
                  arma::vec &internal_loads) {
    porosity_ = porosity;
    void_compressibility_ = void_compressibility;
    initial_hydraulic_aperture_ = initial_hydraulic_aperture;
    friction_properties_ = friction_properties;
    permeabilityProperties_ = permeabilityProperties;
    dilatancy_properties_ = dilatancy_properties;
    initial_DDs_ = initial_DDs;
    initial_DDs_rates_ = initial_DDs_rates;
    initial_state_variables_ = initial_state_variables;
    initial_plastic_porosity_ = initial_plastic_porosity;
    internal_loads_ = internal_loads;
  }

  // Getter methods
  const arma::vec &getFaultPorosity() const { return porosity_; };
  double getFaultPorosity(arma::uword i) const { return porosity_[i]; };
  double getInitialPlasticFaultPorosity(int index) const {
    return initial_plastic_porosity_[index];
  };
  const arma::vec &getInitialPlasticFaultPorosity() const {
    return initial_plastic_porosity_;
  };
  const arma::vec &getFaultVoidCompressibility() const {
    return void_compressibility_;
  };
  double getFaultVoidCompressibility(arma::uword i) const {
    return void_compressibility_[i];
  };
  double getInitialFaultHydraulicAperture(int i) const {
    return initial_hydraulic_aperture_[i];
  };
  PermeabilityProperties *getPermeabilityProperties() const {
    return permeabilityProperties_;
  };
  const DilatancyProperties &getDilatancyProperties() const {
    return dilatancy_properties_;
  };
  FrictionProperties *getFrictionProperties() const {
    return friction_properties_;
  };
  const arma::vec &getInitialDDs() const { return initial_DDs_; };
  const arma::vec &getInitialDDsRates() const { return initial_DDs_rates_; };
  const arma::vec &getInitialStateVariables() const {
    return initial_state_variables_;
  };
  const arma::vec &getInternalLoads() const { return internal_loads_; };
  arma::vec getShearTractionCorrections() const {
    arma::vec shear_corrections(internal_loads_.n_elem, arma::fill::zeros);
    for (arma::uword I = 0; I < internal_loads_.n_elem / 3; ++I) {
      shear_corrections[3 * I] = internal_loads_[3 * I];
      shear_corrections[3 * I + 1] = internal_loads_[3 * I + 1];
    }
    return shear_corrections;
  };
  arma::vec getAmbientPressureDistribution() const {
    arma::vec ambient_pressure(internal_loads_.n_elem / 3, arma::fill::zeros);
    for (arma::uword I = 0; I < internal_loads_.n_elem / 3; ++I) {
      ambient_pressure[I] = internal_loads_[3 * I + 2];
    }
    return ambient_pressure;
  };

  // Setter methods
  void setFaultPorosity(arma::vec &porosity) { porosity_ = porosity; };
  void setFaultVoidCompressibility(arma::vec &void_compressibility) {
    void_compressibility_ = void_compressibility;
  };
};
}  // namespace EQSim
#endif  // INC_3DEQSIM_SRC_FAULTPROPERTIES_H
