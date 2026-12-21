//
// Created by Federico Ciardo on 30.08.21. All rights reserved.
//

// Inclusion from Standard library
#include <algorithm>
#include <cctype>
#include <iostream>
#include <stdexcept>
#include <string>

// Import from the project
#include "Mesh/Mesh.h"
#include "Solution.h"

#ifndef INC_3DEQSIM_SRC_FRICTION_H
#define INC_3DEQSIM_SRC_FRICTION_H

namespace EQSim {

enum RateAndStateFormulation {
  kRegularizedRateAndState = 0,
  kClassicRateAndState = 1,
  kClassicRateAndStateNoFloor = 2
};

inline RateAndStateFormulation ParseRateAndStateFormulation(
    json &j_friction_param) {
  if (j_friction_param.count("Formulation") != 1) {
    return kRegularizedRateAndState;
  }

  const std::string formulation =
      j_friction_param["Formulation"].get<std::string>();
  std::string normalized_formulation;
  for (unsigned char c : formulation) {
    if (std::isspace(c) || c == '_' || c == '-') {
      continue;
    }
    normalized_formulation.push_back(
        static_cast<char>(std::tolower(c)));
  }

  if (normalized_formulation == "regularized") {
    return kRegularizedRateAndState;
  }

  if (normalized_formulation == "classic") {
    return kClassicRateAndState;
  }

  if (normalized_formulation == "classicnofloor" ||
      normalized_formulation == "classicwithoutfloor") {
    return kClassicRateAndStateNoFloor;
  }

  throw std::invalid_argument(
      "Rate and state friction formulation is not valid! Use \"Regularized\", "
      "\"Classic\", or \"ClassicNoFloor\".");
}

// This class encapsulates all the friction properties
// It includes the virtual function (interface) that sets the friction
// parameters of a given friction law to each element of the mesh (based on the
// local MatID)

class FrictionProperties {
 protected:
  arma::vec friction_coefficients_;
  arma::vec a_values_;
  arma::vec b_values_;
  arma::vec reference_velocities_;
  arma::vec state_evolution_distances_;
  arma::vec reference_friction_coefficients_;
  arma::vec peak_friction_coefficients_;
  arma::vec residual_friction_coefficients_;
  arma::vec residual_slips_;
  RateAndStateFormulation rate_and_state_formulation_ =
      kRegularizedRateAndState;

 public:
  // Constructor
  FrictionProperties() = default;

  // Interface
  virtual void setFrictionParameters(json &j_friction_param,
                                     EQSim::Mesh &Mesh) = 0;

  // Getter methods
  arma::vec getFrictionCoefficient() { return friction_coefficients_; }
  double getFrictionCoefficient(arma::uword i) {
    return friction_coefficients_[i];
  }
  arma::vec get_a_values() const { return a_values_; };
  double get_a_values(arma::uword &i) const { return a_values_[i]; };
  arma::vec get_b_values() const { return b_values_; };
  double get_b_values(arma::uword &i) const { return b_values_[i]; };
  arma::vec get_reference_velocities() {
    return reference_velocities_;
  };
  double get_reference_velocities(arma::uword &i) {
    return reference_velocities_[i];
  };
  arma::vec get_state_evolution_distances_() const {
    return state_evolution_distances_;
  };
  double get_state_evolution_distances_(arma::uword &i) const {
    return state_evolution_distances_[i];
  };
  arma::vec get_reference_friction_coefficients_() const {
    return reference_friction_coefficients_;
  };
  double get_reference_friction_coefficients_(arma::uword i) const {
    return reference_friction_coefficients_[i];
  };
  RateAndStateFormulation getRateAndStateFormulation() const {
    return rate_and_state_formulation_;
  };
  int getRateAndStateFormulationControl() const {
    return static_cast<int>(rate_and_state_formulation_);
  };
};

// This sub-class inherits from FrictionProperties class and encapsulates all
// the parameters of the Rate and State friction law
// The first five members are used to import the input parameters from json
// input file.
// The last five members, instead, include the input parameters for
// all the mesh.

class RateAndStateFriction : public FrictionProperties {
 private:
  arma::vec a_;
  arma::vec b_;
  arma::vec Vo_;
  arma::vec Dc_;
  arma::vec fo_;

 public:
  void setFrictionParameters(json &j_friction_param,
                             EQSim::Mesh &Mesh) override {
    // Initial check of keywords
    arma::uword Nelts = Mesh.getNumberOfElts();
    rate_and_state_formulation_ =
        ParseRateAndStateFormulation(j_friction_param);

    for (const char *key : {"Reference friction coefficient", "a-values",
                            "b-values", "State evolution distances",
                            "Reference velocities"}) {
      if (j_friction_param.count(key) != 1) {
        throw std::invalid_argument(std::string("Missing Friction field '") +
                                    key + "'.");
      }
    }

    arma::vec a(Nelts, arma::fill::zeros);
    arma::vec b(Nelts, arma::fill::zeros);
    arma::vec Dc(Nelts, arma::fill::zeros);
    arma::vec Vo(1, arma::fill::zeros);
    arma::vec fo(1, arma::fill::zeros);
    for (const char *key : {"Reference friction coefficient",
                            "Reference velocities"}) {
      const auto &field = j_friction_param.at(key);
      if (!field.is_array() || field.size() != 1) {
        throw std::invalid_argument(std::string("'") + key +
                                    "' must be a single-value array.");
      }
    }

    fo[0] = j_friction_param["Reference friction coefficient"][0];
    Vo[0] = j_friction_param["Reference velocities"][0];

    auto &a_json = j_friction_param["a-values"];
    auto &b_json = j_friction_param["b-values"];
    auto &dc_json = j_friction_param["State evolution distances"];
    arma::uword a_size = 0;
    arma::uword b_size = 0;
    arma::uword dc_size = 0;
    if (a_json.is_number()) {
      a_size = 1;
    } else if (a_json.is_array()) {
      a_size = a_json.size();
    } else {
      throw std::invalid_argument("a-values must be a number or an array.");
    }
    if (b_json.is_number()) {
      b_size = 1;
    } else if (b_json.is_array()) {
      b_size = b_json.size();
    } else {
      throw std::invalid_argument("b-values must be a number or an array.");
    }
    if (dc_json.is_number()) {
      dc_size = 1;
    } else if (dc_json.is_array()) {
      dc_size = dc_json.size();
    } else {
      throw std::invalid_argument(
          "State evolution distances must be a number or an array.");
    }
    if (a_size != 1 && a_size != Nelts) {
      throw std::invalid_argument(
          "a-values must be a single value or an element-wise array with size "
          "equal to number of elements.");
    }
    if (b_size != 1 && b_size != Nelts) {
      throw std::invalid_argument(
          "b-values must be a single value or an element-wise array with size "
          "equal to number of elements.");
    }
    if (dc_size != 1 && dc_size != Nelts) {
      throw std::invalid_argument(
          "State evolution distances must be a single value or an element-wise "
          "array with size equal to number of elements.");
    }

    if (a_size == 1) {
      double a_const = 0.0;
      if (a_json.is_number()) {
        a_const = a_json.get<double>();
      } else {
        a_const = a_json[0].get<double>();
      }
      for (arma::uword i = 0; i < Nelts; ++i) {
        a[i] = a_const;
      }
    } else {
      for (arma::uword i = 0; i < Nelts; ++i) {
        a[i] = a_json[i];
      }
    }

    if (b_size == 1) {
      double b_const = 0.0;
      if (b_json.is_number()) {
        b_const = b_json.get<double>();
      } else {
        b_const = b_json[0].get<double>();
      }
      for (arma::uword i = 0; i < Nelts; ++i) {
        b[i] = b_const;
      }
    } else {
      for (arma::uword i = 0; i < Nelts; ++i) {
        b[i] = b_json[i];
      }
    }

    if (dc_size == 1) {
      double dc_const = 0.0;
      if (dc_json.is_number()) {
        dc_const = dc_json.get<double>();
      } else {
        dc_const = dc_json[0].get<double>();
      }
      for (arma::uword i = 0; i < Nelts; ++i) {
        Dc[i] = dc_const;
      }
    } else {
      for (arma::uword i = 0; i < Nelts; ++i) {
        Dc[i] = dc_json[i];
      }
    }

    fo_ = fo;
    a_ = a;
    b_ = b;
    Dc_ = Dc;
    Vo_ = Vo;

    // Assign all the material parameters to each element in the mesh

    arma::vec foValues(Nelts, arma::fill::zeros);
    arma::vec aValues(Nelts, arma::fill::zeros);
    arma::vec bValues(Nelts, arma::fill::zeros);
    arma::vec reference_velocities(Nelts, arma::fill::zeros);
    arma::vec state_evolution_distances(Nelts, arma::fill::zeros);

    for (arma::uword I = 0; I < Nelts; ++I) {
      foValues[I] = fo_[0];
      aValues[I] = a_[I];
      bValues[I] = b_[I];
      reference_velocities[I] = Vo_[0];
      state_evolution_distances[I] = Dc_[I];
    }

    reference_friction_coefficients_ = foValues;
    a_values_ = aValues;
    b_values_ = bValues;
    reference_velocities_ = reference_velocities;
    state_evolution_distances_ = state_evolution_distances;
  };
};

}  // namespace EQSim
#endif  // INC_3DEQSIM_SRC_FRICTION_H
