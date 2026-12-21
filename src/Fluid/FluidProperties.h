//
// Created by Federico Ciardo on 28.07.21. All rights reserved.
//

#ifndef INC_3DEQSIM_SRC_FLUIDPROPERTIES_H
#define INC_3DEQSIM_SRC_FLUIDPROPERTIES_H

#include <armadillo>

namespace EQSim {

// This class encapsulates all the fluid properties
// Class members:
// - fluid density [kg/m^3]
// - fluid kinematic viscosity [Pa s]
// - fluid compressibility [1/Pa], stored element-wise so that a heterogeneous
//   storativity can be prescribed (a single input value is expanded to all
//   elements at load time)

class FluidProperties {
 private:
  double density_;
  double viscosity_;
  arma::vec compressibility_;

  // Constructors
 public:
  FluidProperties() = default;
  FluidProperties(double &density, arma::vec &compressibility,
                  double &viscosity) {
    density_ = density;
    viscosity_ = viscosity;
    compressibility_ = compressibility;
  }

  // Getter methods
  double getFluidDensity() const { return density_; };
  double getFluidViscosity() const { return viscosity_; };
  const arma::vec &getFluidCompressibility() const { return compressibility_; };
  double getFluidCompressibility(arma::uword i) const {
    return compressibility_[i];
  };

  // Setter methods
  void setFluidDensity(double &density) { density_ = density; };
  void setFluidViscosity(double &viscosity) { viscosity_ = viscosity; };
  void setFluidCompressibility(arma::vec &compressibility) {
    compressibility_ = compressibility;
  };
};
}  // namespace EQSim

#endif  // INC_3DEQSIM_SRC_FLUIDPROPERTIES_H
