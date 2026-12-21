//
// Created by Federico Ciardo on 30.08.21. All rights reserved.
//

// Inclusion from Standard library
#include <iostream>
#include <stdexcept>
// Import from the project
#include <nlohmann/json.hpp>

#include "Mesh/Mesh.h"

#ifndef INC_3DEQSIM_SRC_PERMEABILITY_CUH
#define INC_3DEQSIM_SRC_PERMEABILITY_CUH

// Using declaration for json library to lighten the code
using json = nlohmann::json;

namespace EQSim {

// This class encapsulates all the fault permeability properties
// It includes the virtual function (interface) that sets the permeability
// parameters of a given perm law to each element of the mesh (based on the
// local MatID)

class PermeabilityProperties {
 protected:
  arma::vec permeabilities_;

 public:
  // Constructor
  PermeabilityProperties() = default;

  // Interfaces
  virtual void setPermeabilityParameters(json &j_perm_param,
                                         EQSim::Mesh &Mesh) = 0;

  // Getter functions
  arma::vec getPermeabilities() const { return permeabilities_; };
  double getPermeabilities(arma::uword i) const { return permeabilities_[i]; };
};

// This sub-class inherits from PermeabilityProperties class and encapsulates
// all the parameters of the constant permeability law. Since it does not have
// input parameters, we can get immediately the value of the permeability based
// on local matID

class ConstantPermeability : public PermeabilityProperties {
 public:
  void setPermeabilityParameters(json &j_perm_param,
                                 EQSim::Mesh &Mesh) override {
    // Initial check of keywords
    if (j_perm_param.count("Permeability") != 1) {
      throw std::invalid_argument(
          "Missing Permeability field 'Permeability'.");
    }

    arma::uword Nelts = Mesh.getNumberOfElts();
    auto &perm_json = j_perm_param["Permeability"];
    arma::uword perm_size = 0;
    if (perm_json.is_number()) {
      perm_size = 1;
    } else if (perm_json.is_array()) {
      perm_size = perm_json.size();
    } else {
      throw std::invalid_argument("Permeability must be a number or an array.");
    }
    if (perm_size != 1 && perm_size != Nelts) {
      throw std::invalid_argument(
          "Permeability must be a single value or an element-wise array with "
          "size equal to number of elements.");
    }

    arma::vec perm(perm_size, arma::fill::zeros);
    if (perm_json.is_number()) {
      perm[0] = perm_json.get<double>();
    } else {
      for (arma::uword i = 0; i < perm_size; ++i) {
        perm[i] = perm_json[i];
      }
    }

    // Assign all the material parameters to each element in the mesh

    arma::vec permeabilities(Nelts, arma::fill::zeros);

    if (perm_size == 1) {
      for (arma::uword I = 0; I < Nelts; ++I) {
        permeabilities[I] = perm[0];
      }
    } else {
      for (arma::uword I = 0; I < Nelts; ++I) {
        permeabilities[I] = perm[I];
      }
    }

    permeabilities_ = permeabilities;
  };
};

}  // namespace EQSim
#endif  // INC_3DEQSIM_SRC_PERMEABILITY_CUH
