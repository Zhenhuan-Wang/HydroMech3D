//
// Created by Federico Ciardo on 28.07.21. All rights reserved.
//

#include "Input/ImportJsonInputData.h"

#include "Fault/DilatancyProperties.h"
#include "Fault/FrictionProperties.h"
#include "Input/InputKeywords.h"
#include "Fault/PermeabilityProperties.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

using EQSim::NormalizeKeyword;

bool TryGetJsonStringByKeys(const json &obj, const std::vector<std::string> &keys,
                            std::string &value) {
  for (const std::string &key : keys) {
    if (obj.count(key) == 1) {
      if (!obj[key].is_string()) {
        return false;
      }
      value = obj[key].get<std::string>();
      return true;
    }
  }
  return false;
}

const char *FiniteValueRequirement(bool must_be_positive, bool allow_zero) {
  if (!must_be_positive) {
    return " must be finite.";
  }
  return allow_zero ? " must be finite and non-negative."
                    : " must be finite and positive.";
}

void RequireArraySize(const json &object, const char *key, std::size_t expected) {
  const json &field = object.at(key);
  if (!field.is_array() || field.size() != expected) {
    throw std::invalid_argument(std::string("'") + key +
                                "' must be an array of " +
                                std::to_string(expected) + " values.");
  }
}

double GetOptionalFiniteDouble(const json &obj, const char *key,
                               double default_value, bool must_be_positive,
                               bool allow_zero) {
  if (obj.count(key) != 1) {
    return default_value;
  }
  const double value = obj[key].get<double>();
  const bool sign_ok = must_be_positive
                           ? (allow_zero ? value >= 0.0 : value > 0.0)
                           : true;
  if (!std::isfinite(value) || !sign_ok) {
    throw std::invalid_argument(
        std::string(key) +
        FiniteValueRequirement(must_be_positive, allow_zero));
  }
  return value;
}

double GetOptionalFiniteDoubleByKeys(const json &obj,
                                     const std::vector<std::string> &keys,
                                     double default_value,
                                     bool must_be_positive,
                                     bool allow_zero) {
  const json *field = nullptr;
  for (const std::string &key : keys) {
    if (obj.count(key) == 1) {
      field = &obj[key];
      break;
    }
  }
  if (field == nullptr) {
    return default_value;
  }
  if (!field->is_number()) {
    throw std::invalid_argument(keys.front() + " must be numeric.");
  }
  const double value = field->get<double>();
  const bool sign_ok = must_be_positive
                           ? (allow_zero ? value >= 0.0 : value > 0.0)
                           : true;
  if (!std::isfinite(value) || !sign_ok) {
    throw std::invalid_argument(
        keys.front() + FiniteValueRequirement(must_be_positive, allow_zero));
  }
  return value;
}

std::string ParseOperatorBackendField(const json &field,
                                      const std::string &context) {
  if (!field.is_string()) {
    throw std::invalid_argument(context + " must be a string.");
  }
  const auto backend = EQSim::NormalizeBackendToken(field.get<std::string>());
  if (backend == "direct" || backend == "dense") {
    return "direct";
  }
  if (backend == "hmatrix") return "hmatrix";
  if (backend == "periodicffts1") return "periodic_fft_s1";
  if (backend == "bigwham" || backend == "bigwhamreference") {
    throw std::invalid_argument(
        "The legacy BigWham operator backend has been removed. Use "
        "'hmatrix' for H-matrix elasticity or 'direct' for dense "
        "reference calculations.");
  }
  throw std::invalid_argument(
      "Unsupported " + context + " value: " + field.get<std::string>() +
      ". Supported values are 'hmatrix', 'direct', 'periodic_fft_s1'.");
}

const json *FindJsonField(const json &obj,
                          const std::vector<std::string> &keys) {
  for (const std::string &key : keys) {
    if (obj.count(key) == 1) {
      return &obj[key];
    }
  }
  return nullptr;
}

void RequireDisabledModel(const json &block, const std::string &name) {
  if (!block.is_object()) {
    throw std::invalid_argument(name + " must be an object.");
  }
  for (const char *flag : {"Enabled", "Enable"}) {
    const json *enabled = FindJsonField(block, {flag});
    if (enabled && !(enabled->is_boolean() && *enabled == false) &&
        !(enabled->is_number_integer() && *enabled == 0)) {
      throw std::invalid_argument("This release does not support " + name + ".");
    }
  }
}

EQSim::ElementDirichletBoundary ParseElementDirichletBoundary(
    const json &field, const std::string &context) {
  if (!field.is_object()) {
    throw std::invalid_argument(context + " must be an object.");
  }
  const json *elements_json =
      FindJsonField(field, {"Elements", "Element indices", "Element ids"});
  const json *values_json = FindJsonField(field, {"Values", "Value"});
  if (elements_json == nullptr || !elements_json->is_array() ||
      values_json == nullptr) {
    throw std::invalid_argument(
        context + " requires an 'Elements' array and numeric 'Values'.");
  }

  EQSim::ElementDirichletBoundary boundary;
  boundary.elements.reserve(elements_json->size());
  for (const json &entry : *elements_json) {
    if (!entry.is_number_integer()) {
      throw std::invalid_argument(context +
                                  " element indices must be integers.");
    }
    const long long index = entry.get<long long>();
    if (index < 0) {
      throw std::invalid_argument(context +
                                  " element indices must be non-negative.");
    }
    const std::size_t element = static_cast<std::size_t>(index);
    if (std::find(boundary.elements.begin(), boundary.elements.end(),
                  element) != boundary.elements.end()) {
      std::ostringstream message;
      message << context << " contains duplicate element " << element << ".";
      throw std::invalid_argument(message.str());
    }
    boundary.elements.push_back(element);
  }
  if (boundary.elements.empty()) {
    throw std::invalid_argument(
        context + " must contain at least one constrained element.");
  }

  const auto append_value = [&](const json &entry) {
    if (!entry.is_number()) {
      throw std::invalid_argument(context + " values must be numeric.");
    }
    const double value = entry.get<double>();
    if (!std::isfinite(value)) {
      throw std::invalid_argument(context + " values must be finite.");
    }
    boundary.values.push_back(value);
  };
  if (values_json->is_number()) {
    append_value(*values_json);
    boundary.values.resize(boundary.elements.size(), boundary.values.front());
  } else if (values_json->is_array() &&
             (values_json->size() == 1 ||
              values_json->size() == boundary.elements.size())) {
    for (const json &entry : *values_json) {
      append_value(entry);
    }
    if (boundary.values.size() == 1 && boundary.elements.size() > 1) {
      boundary.values.resize(boundary.elements.size(), boundary.values.front());
    }
  } else {
    throw std::invalid_argument(
        context + " values must be one number or one value per element.");
  }
  return boundary;
}

bool TryGetJsonDoubleByKeys(const json &obj,
                            const std::vector<std::string> &keys,
                            double &value) {
  const json *field = FindJsonField(obj, keys);
  if (field == nullptr) {
    return false;
  }
  if (!field->is_number()) {
    throw std::invalid_argument("Fluid flow field '" + keys.front() +
                                "' must be numeric.");
  }
  value = field->get<double>();
  return true;
}

double GetFiniteNumberField(const json &obj,
                            const std::vector<std::string> &keys,
                            const std::string &context) {
  const json *field = FindJsonField(obj, keys);
  if (field == nullptr) {
    throw std::invalid_argument("Missing " + context + " field '" +
                                keys.front() + "'.");
  }
  if (!field->is_number()) {
    throw std::invalid_argument(context + " field '" + keys.front() +
                                "' must be numeric.");
  }
  const double value = field->get<double>();
  if (!std::isfinite(value)) {
    throw std::invalid_argument(context + " field '" + keys.front() +
                                "' must be finite.");
  }
  return value;
}

bool GetOptionalBoolByKeys(const json &obj,
                           const std::vector<std::string> &keys,
                           bool default_value,
                           const std::string &context) {
  const json *field = FindJsonField(obj, keys);
  if (field == nullptr) {
    return default_value;
  }
  if (!field->is_boolean()) {
    throw std::invalid_argument(context + " field '" + keys.front() +
                                "' must be boolean.");
  }
  return field->get<bool>();
}

arma::vec ExpandElementVector(const arma::vec &values, arma::uword nelts,
                              const std::string &context) {
  if (values.n_elem == 1) {
    return arma::vec(nelts, arma::fill::value(values[0]));
  }
  if (values.n_elem == nelts) {
    return values;
  }
  std::ostringstream message;
  message << context << " must contain either 1 value or " << nelts
          << " element-wise values.";
  throw std::invalid_argument(message.str());
}

arma::vec GetOptionalElementVectorByKeys(const json &obj,
                                         const std::vector<std::string> &keys,
                                         const arma::vec &default_values,
                                         arma::uword nelts,
                                         const std::string &context,
                                         bool must_be_positive,
                                         bool allow_zero) {
  const json *field = FindJsonField(obj, keys);
  if (field == nullptr) {
    return ExpandElementVector(default_values, nelts, context);
  }

  arma::vec values;
  if (field->is_number()) {
    values = arma::vec(1, arma::fill::value(field->get<double>()));
  } else if (field->is_array()) {
    values.resize(field->size());
    for (arma::uword i = 0; i < values.n_elem; ++i) {
      if (!(*field)[i].is_number()) {
        throw std::invalid_argument(context + " entries must be numeric.");
      }
      values[i] = (*field)[i].get<double>();
    }
  } else {
    throw std::invalid_argument(context + " must be a number or an array.");
  }

  for (arma::uword i = 0; i < values.n_elem; ++i) {
    const bool sign_ok = must_be_positive
                             ? (allow_zero ? values[i] >= 0.0
                                           : values[i] > 0.0)
                             : true;
    if (!std::isfinite(values[i]) || !sign_ok) {
      throw std::invalid_argument(
          context + " entries" +
          FiniteValueRequirement(must_be_positive, allow_zero));
    }
  }

  return ExpandElementVector(values, nelts, context);
}

std::array<double, 3> ParseLoadingVelocityVector(const json &value) {
  std::array<double, 3> vector{{0.0, 0.0, 0.0}};
  if (value.is_array()) {
    if (value.size() != 3) {
      throw std::invalid_argument("'Loading velocity vector' must contain "
                                  "exactly 3 values [Vx, Vy, Vz].");
    }
    for (std::size_t i = 0; i < vector.size(); ++i) {
      if (!value[i].is_number()) {
        throw std::invalid_argument(
            "'Loading velocity vector' entries must be numeric.");
      }
      vector[i] = value[i].get<double>();
      if (!std::isfinite(vector[i])) {
        throw std::invalid_argument(
            "'Loading velocity vector' entries must be finite.");
      }
    }
    return vector;
  }

  if (!value.is_object()) {
    throw std::invalid_argument("'Loading velocity vector' must be an object "
                                "with Vx, Vy, Vz or an array [Vx, Vy, Vz].");
  }

  vector[0] = GetFiniteNumberField(value, {"Vx", "vx", "X", "x"},
                                   "Loading velocity vector");
  vector[1] = GetFiniteNumberField(value, {"Vy", "vy", "Y", "y"},
                                   "Loading velocity vector");
  vector[2] = GetFiniteNumberField(value, {"Vz", "vz", "Z", "z"},
                                   "Loading velocity vector");
  return vector;
}

std::array<double, 6> ParseFiniteDoubleArray6(const json &value,
                                              const std::string &context,
                                              bool must_be_non_negative) {
  std::array<double, 6> values{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  if (!value.is_array() || value.size() != values.size()) {
    throw std::invalid_argument(context +
                                " must contain exactly 6 numeric values.");
  }
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (!value[i].is_number()) {
      throw std::invalid_argument(context + " entries must be numeric.");
    }
    values[i] = value[i].get<double>();
    if (!std::isfinite(values[i]) ||
        (must_be_non_negative && values[i] < 0.0)) {
      throw std::invalid_argument(
          context + " entries" +
          FiniteValueRequirement(must_be_non_negative, true));
    }
  }
  return values;
}

std::array<int, 3> ParsePositiveIntArray3(const json &value,
                                          const std::string &context) {
  std::array<int, 3> values{{0, 0, 0}};
  if (!value.is_array() || value.size() != values.size()) {
    throw std::invalid_argument(context +
                                " must contain exactly 3 integer values.");
  }
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (!value[i].is_number_integer()) {
      throw std::invalid_argument(context + " entries must be integers.");
    }
    values[i] = value[i].get<int>();
    if (values[i] <= 0) {
      throw std::invalid_argument(context + " entries must be positive.");
    }
  }
  return values;
}

std::array<double, 6> ParseRegionalStressRate(const json &value) {
  std::array<double, 6> stress_rate{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  if (value.is_array()) {
    if (value.size() != 6) {
      throw std::invalid_argument("'Regional stress rate' must contain exactly "
                                  "6 values [Sxx, Syy, Szz, Sxy, Sxz, Syz].");
    }
    for (std::size_t i = 0; i < stress_rate.size(); ++i) {
      if (!value[i].is_number()) {
        throw std::invalid_argument(
            "'Regional stress rate' entries must be numeric.");
      }
      stress_rate[i] = value[i].get<double>();
      if (!std::isfinite(stress_rate[i])) {
        throw std::invalid_argument(
            "'Regional stress rate' entries must be finite.");
      }
    }
    return stress_rate;
  }

  if (!value.is_object()) {
    throw std::invalid_argument(
        "'Regional stress rate' must be an object with Sxx, Syy, Szz, Sxy, "
        "Sxz, Syz or an array in that order.");
  }

  stress_rate[0] =
      GetFiniteNumberField(value, {"Sxx", "sxx"}, "Regional stress rate");
  stress_rate[1] =
      GetFiniteNumberField(value, {"Syy", "syy"}, "Regional stress rate");
  stress_rate[2] =
      GetFiniteNumberField(value, {"Szz", "szz"}, "Regional stress rate");
  stress_rate[3] =
      GetFiniteNumberField(value, {"Sxy", "sxy"}, "Regional stress rate");
  stress_rate[4] =
      GetFiniteNumberField(value, {"Sxz", "sxz"}, "Regional stress rate");
  stress_rate[5] =
      GetFiniteNumberField(value, {"Syz", "syz"}, "Regional stress rate");
  return stress_rate;
}

EQSim::TectonicLoadingMode ParseTectonicLoadingMode(
    const std::string &mode) {
  const std::string token = NormalizeKeyword(mode);
  if (token == "constantloadingrate" || token == "loadingrate" ||
      token == "sliprate" || token == "legacy") {
    return EQSim::TectonicLoadingMode::ConstantLoadingRate;
  }
  if (token == "loadingvelocityvector" || token == "velocityvector" ||
      token == "globalvelocityvector" || token == "velocity") {
    return EQSim::TectonicLoadingMode::LoadingVelocityVector;
  }
  if (token == "regionalstressrate" || token == "stressrate" ||
      token == "regionalstress") {
    return EQSim::TectonicLoadingMode::RegionalStressRate;
  }

  throw std::invalid_argument(
      "Unsupported 'Tectonic loading mode' value: " + mode +
      ". Supported values are 'constant loading rate', 'loading velocity "
      "vector', and 'regional stress rate'.");
}

EQSim::MeshElementType MeshTypeFromProblemString(const std::string &problem_str) {
  const std::string token = EQSim::NormalizeMeshProblemToken(problem_str);
  if (token == "rectangle" || token == "rectfs" || token == "recths" ||
      token == "rect" || token == "quad" ||
      token == "quadrilateral" || token == "rectanglefs" ||
      token == "rectanglehs" || token == "rectangularfs" ||
      token == "rectangularhs") {
    return EQSim::MeshElementType::Rectangle;
  }
  if (token == "triangle" || token == "trifs" || token == "trihs" ||
      token == "tri" || token == "triangular" ||
      token == "trianglefs" || token == "trianglehs" ||
      token == "triangularfs" || token == "triangularhs") {
    return EQSim::MeshElementType::Triangle;
  }
  return EQSim::MeshElementType::Unknown;
}

bool ProblemStringSpecifiesKernelDomain(const std::string &problem_str) {
  const std::string token = NormalizeKeyword(problem_str);
  return token == "trifs" || token == "trihs" || token == "rectfs" ||
         token == "recths" || token == "trianglefs" ||
         token == "trianglehs" || token == "triangularfs" ||
         token == "triangularhs" || token == "rectanglefs" ||
         token == "rectanglehs" || token == "rectangularfs" ||
         token == "rectangularhs";
}

EQSim::ElasticKernelDomain KernelDomainFromProblemString(
    const std::string &problem_str) {
  const std::string token = NormalizeKeyword(problem_str);
  if (token == "trihs" || token == "recths" || token == "trianglehs" ||
      token == "triangularhs" || token == "rectanglehs" ||
      token == "rectangularhs") {
    return EQSim::ElasticKernelDomain::HalfSpace;
  }
  return EQSim::ElasticKernelDomain::FullSpace;
}

EQSim::ElasticKernelDomain KernelDomainFromDomainString(
    const std::string &domain_str) {
  const std::string token = NormalizeKeyword(domain_str);
  if (token == "halfspace" || token == "half" || token == "hs") {
    return EQSim::ElasticKernelDomain::HalfSpace;
  }
  if (token == "fullspace" || token == "full" || token == "fs") {
    return EQSim::ElasticKernelDomain::FullSpace;
  }
  throw std::invalid_argument("Unsupported kernel domain token");
}

}  // namespace

namespace EQSim {

void ImportFirstLayerJsonInput(json &js, bool &checkRestart,
                               std::string &solver_description,
                               std::string &basefilename, std::string &date,
                               std::string &program_name, std::string &res_path,
                               json &j_mesh, json &j_model_params,
                               json &j_solver_params) {
  if (!checkRestart) {
    /// New analysis
    if (js.count("Date") == 1) {
      date = js["Date"].get<std::string>();
      std::cout << date << std::endl;
    } else {
      throw std::invalid_argument("Missing input field 'Date'.");
    }

    if (js.count("Program name") == 1) {
      program_name = js["Program name"].get<std::string>();
    } else {
      throw std::invalid_argument("Missing input field 'Program name'.");
    }

    if (js.count("Results path") == 1) {
      res_path = js["Results path"].get<std::string>();
      std::cout << "The results will be saved under the path:" << res_path <<  std::endl;
    } else {
      throw std::invalid_argument("Missing input field 'Results path'.");
    }

    if (js.count("Base name") == 1) {
      basefilename = js["Base name"].get<std::string>();
    } else {
      throw std::invalid_argument("Missing input field 'Base name'.");
    }

    if (js.count("Description") == 1) {
      solver_description = js["Description"].get<std::string>();
      std::cout << "HydroMech3D: " << solver_description << std::endl;
    } else {
      throw std::invalid_argument("Missing input field 'Description'.");
    }

    if (js.count("Mesh") == 1) {
      j_mesh = js["Mesh"];
      // Allow a top-level problem switch while keeping mesh parsing local.
      if (j_mesh.count("Problem") != 1 && j_mesh.count("problem") != 1) {
        if (js.count("Problem") == 1) {
          j_mesh["Problem"] = js["Problem"];
        } else if (js.count("problem") == 1) {
          j_mesh["Problem"] = js["problem"];
        }
      }
    } else {
      throw std::invalid_argument("Missing input field 'Mesh'.");
    }

    if (js.count("Model parameters") == 1) {
      j_model_params = js["Model parameters"];
    } else {
      throw std::invalid_argument("Missing input field 'Model parameters'.");
    }

    if (js.count("Solver parameters") == 1) {
      j_solver_params = js["Solver parameters"];
    } else {
      throw std::invalid_argument("Missing input field 'Solver parameters'.");
    }
  }
}

void ImportSecondLayerJsonInput(json &j_model_params, bool &checkRestart,
                                json &j_injection,
                                json &j_fluid_params, json &j_fault_properties,
                                json &j_fault_insitu_params,
                                json &j_initial_conditions,
                                json &j_rock_properties, json &j_fluid_flow) {
  if (!checkRestart) {
    /// New analysis

    if ((j_model_params.count("Fluid properties") == 1)) {
      j_fluid_params = j_model_params["Fluid properties"];
    } else {
      throw std::invalid_argument(
          "Missing Model parameters field 'Fluid properties'.");
    }

    if ((j_model_params.count("Fault in-situ conditions") == 1)) {
      j_fault_insitu_params = j_model_params["Fault in-situ conditions"];
    } else {
      throw std::invalid_argument(
          "Missing Model parameters field 'Fault in-situ conditions'.");
    }

    if ((j_model_params.count("Initial conditions") == 1)) {
      j_initial_conditions = j_model_params["Initial conditions"];
    } else {
      throw std::invalid_argument(
          "Missing Model parameters field 'Initial conditions'.");
    }

    if ((j_model_params.count("Rock properties") == 1)) {
      j_rock_properties = j_model_params["Rock properties"];
    } else {
      throw std::invalid_argument(
          "Missing Model parameters field 'Rock properties'.");
    }

    if ((j_model_params.count("Fault properties") == 1)) {
      j_fault_properties = j_model_params["Fault properties"];

    } else {
      throw std::invalid_argument(
          "Missing Model parameters field 'Fault properties'.");
    }

    if ((j_model_params.count("Injection condition") == 1)) {
      j_injection = j_model_params["Injection condition"];

    } else {
      throw std::invalid_argument(
          "Missing Model parameters field 'Injection condition'.");
    }

    if ((j_model_params.count("Fluid flow") == 1)) {
      j_fluid_flow = j_model_params["Fluid flow"];
    } else {
      throw std::invalid_argument(
          "Missing Model parameters field 'Fluid flow'.");
    }
  }
}

void ImportThirdLayerJsonInput(bool &checkRestart, json &j_fault_properties,
                               json &j_friction_properties,
                               json &j_permeability_properties) {
  if (!checkRestart) {
    /// New analysis

    if ((j_fault_properties.count("Friction") == 1)) {
      j_friction_properties = j_fault_properties["Friction"];
    } else {
      throw std::invalid_argument("Missing Fault properties field 'Friction'.");
    }

    if ((j_fault_properties.count("Permeability") == 1)) {
      j_permeability_properties = j_fault_properties["Permeability"];
    } else {
      throw std::invalid_argument(
          "Missing Fault properties field 'Permeability'.");
    }
  }
}

// Load FluidProperties Properties
EQSim::FluidProperties LoadFluidProperties(json &j_fluid_params,
                                           arma::uword nelts) {
  std::string fluid_rheology;
  double fluid_density, fluid_viscosity;
  arma::vec fluid_compressibility;

  if (j_fluid_params.count("Rheology") == 1) {
    fluid_rheology = j_fluid_params["Rheology"].get<std::string>();
  } else {
    throw std::invalid_argument("Missing Fluid properties field 'Rheology'.");
  }

  if (j_fluid_params.count("Density") == 1) {
    fluid_density = j_fluid_params["Density"].get<double>();
  } else {
    throw std::invalid_argument("Missing Fluid properties field 'Density'.");
  }

  if (j_fluid_params.count("Fluid Compressibility") == 1) {
    // Accepts either a single value or one value per element.
    fluid_compressibility = GetOptionalElementVectorByKeys(
        j_fluid_params, {"Fluid Compressibility"}, arma::vec(1, arma::fill::ones),
        nelts, "Fluid Compressibility", true, false);
  } else {
    throw std::invalid_argument(
        "Missing Fluid properties field 'Fluid Compressibility'.");
  }

  if (j_fluid_params.count("Viscosity") == 1) {
    fluid_viscosity = j_fluid_params["Viscosity"].get<double>();
  } else {
    throw std::invalid_argument("Missing Fluid properties field 'Viscosity'.");
  }

  // Call the constructor
  EQSim::FluidProperties Fluid(fluid_density, fluid_compressibility,
                               fluid_viscosity);
  return Fluid;
}

EQSim::FluidFlowProperties LoadFluidFlowProperties(json &j_fluid_flow) {
  EQSim::FluidFlowProperties fluid_flow;

  bool has_flow_flag = false;
  bool flow_enabled = false;
  if (j_fluid_flow.count("Flow") == 1) {
    if (!j_fluid_flow["Flow"].is_boolean()) {
      throw std::invalid_argument("Fluid flow field 'Flow' must be boolean.");
    }
    has_flow_flag = true;
    flow_enabled = j_fluid_flow["Flow"].get<bool>();
  }

  std::string mode_text;
  const json *mode_json = FindJsonField(
      j_fluid_flow, {"Type", "Mode", "Flow type", "Fluid flow type"});
  const bool has_mode = mode_json != nullptr;
  if (has_mode) {
    if (!mode_json->is_string()) {
      throw std::invalid_argument("Fluid flow Type must be a string.");
    }
    mode_text = mode_json->get<std::string>();
  }
  if (!has_flow_flag && has_mode) {
    flow_enabled = true;
  }

  if (!flow_enabled) {
    fluid_flow.setMode(EQSim::FluidFlowMode::None);
    return fluid_flow;
  }

  if (!has_mode) {
    fluid_flow.setMode(EQSim::FluidFlowMode::FaultDiffusion);
    return fluid_flow;
  }

  const std::string mode_token = NormalizeKeyword(mode_text);
  if (mode_token == "fault" || mode_token == "faultdiffusion" ||
      mode_token == "onfault" || mode_token == "onfaultdiffusion") {
    fluid_flow.setMode(EQSim::FluidFlowMode::FaultDiffusion);
    return fluid_flow;
  }
  if (mode_token == "none" || mode_token == "off" ||
      mode_token == "noflow") {
    fluid_flow.setMode(EQSim::FluidFlowMode::None);
    return fluid_flow;
  }
  if (mode_token == "volume" || mode_token == "volumediffusion" ||
      mode_token == "analyticalvolume" ||
      mode_token == "analyticalvolumediffusion" ||
      mode_token == "sphericaldiffusion" ||
      mode_token == "3dvolumediffusion") {
    fluid_flow.setMode(EQSim::FluidFlowMode::AnalyticalVolumeDiffusion);
  } else if (mode_token == "faultdiffusionvolumesource" ||
             mode_token == "faultdiffusionwithvolumesource" ||
             mode_token == "faultplusvolume" ||
             mode_token == "faultdiffusionleakoff" ||
             mode_token == "bulkleakoff" || mode_token == "leakoff") {
    fluid_flow.setMode(EQSim::FluidFlowMode::FaultDiffusionWithVolumeSource);
  } else {
    throw std::invalid_argument(
        "Unsupported 'Fluid flow' Type: " + mode_text +
        ". Supported values are 'fault diffusion', 'none', 'analytical volume "
        "diffusion', and 'fault diffusion + volume source'.");
  }

  const json *injection_point_json = FindJsonField(
      j_fluid_flow,
      {"Injection point", "InjectionPoint", "Source point", "SourcePoint",
       "Pressure origin", "PressureOrigin"});
  if (injection_point_json == nullptr || !injection_point_json->is_array() ||
      injection_point_json->size() != 3) {
    throw std::invalid_argument("Volume-source fluid flow requires 'Injection "
                                "point' with three coordinates.");
  }
  arma::vec injection_point(3, arma::fill::zeros);
  for (arma::uword i = 0; i < 3; ++i) {
    if (!(*injection_point_json)[i].is_number()) {
      throw std::invalid_argument("Volume-source fluid flow 'Injection point' "
                                  "entries must be numeric.");
    }
    injection_point[i] = (*injection_point_json)[i].get<double>();
  }
  fluid_flow.setInjectionPoint(injection_point);

  double value = 0.0;
  if (TryGetJsonDoubleByKeys(j_fluid_flow,
                             {"Hydraulic diffusivity",
                              "Hydraulic Diffusivity", "Diffusivity"},
                             value)) {
    if (!std::isfinite(value) || value <= 0.0) {
      throw std::invalid_argument(
          "Hydraulic diffusivity must be positive and finite.");
    }
    fluid_flow.setHydraulicDiffusivity(value);
  }
  if (TryGetJsonDoubleByKeys(j_fluid_flow,
                             {"Permeability", "Matrix permeability",
                              "Rock permeability"},
                             value)) {
    if (!std::isfinite(value) || value <= 0.0) {
      throw std::invalid_argument(
          "Volume diffusion permeability must be positive and finite.");
    }
    fluid_flow.setPermeability(value);
  }
  if (TryGetJsonDoubleByKeys(j_fluid_flow,
                             {"Storage coefficient", "Storage Coefficient",
                              "Storage", "Specific storage"},
                             value)) {
    if (!std::isfinite(value) || value <= 0.0) {
      throw std::invalid_argument(
          "Storage coefficient must be positive and finite.");
    }
    fluid_flow.setStorageCoefficient(value);
  }
  if (TryGetJsonDoubleByKeys(j_fluid_flow,
                             {"Minimum radius", "Minimum Radius",
                              "Radius cutoff", "Radius Cutoff"},
                             value)) {
    if (!std::isfinite(value) || value < 0.0) {
      throw std::invalid_argument(
          "Minimum radius must be non-negative and finite.");
    }
    fluid_flow.setMinimumRadius(value);
  }
  if (TryGetJsonDoubleByKeys(j_fluid_flow,
                             {"Start time", "Start Time", "Injection start",
                              "Injection Start"},
                             value)) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("Fluid flow start time must be finite.");
    }
    fluid_flow.setStartTime(value);
  }

  if (!fluid_flow.hasPermeability() &&
      !(fluid_flow.hasHydraulicDiffusivity() &&
        fluid_flow.hasStorageCoefficient())) {
    throw std::invalid_argument(
        "Volume-source fluid flow requires 'Permeability', or both 'Hydraulic "
        "diffusivity' and 'Storage coefficient'.");
  }

  if (fluid_flow.usesBulkLeakoff()) {
    // lambda may be given directly [1/s], or derived from the matrix-fracture
    // exchange length L via lambda_i = k_bulk / (mu * S_i * h_i * L).
    if (TryGetJsonDoubleByKeys(j_fluid_flow,
                               {"Leakoff coefficient", "Leakoff rate",
                                "Lambda", "lambda"},
                               value)) {
      if (!std::isfinite(value) || value < 0.0) {
        throw std::invalid_argument(
            "Leakoff coefficient must be non-negative and finite.");
      }
      fluid_flow.setLeakoffRate(value);
    }
    if (TryGetJsonDoubleByKeys(j_fluid_flow,
                               {"Exchange length", "Exchange Length",
                                "Matrix exchange length",
                                "Matrix-fracture exchange length"},
                               value)) {
      if (!std::isfinite(value) || value <= 0.0) {
        throw std::invalid_argument(
            "Exchange length must be positive and finite.");
      }
      fluid_flow.setExchangeLength(value);
    }
    if (!fluid_flow.hasLeakoffRate() && !fluid_flow.hasExchangeLength()) {
      throw std::invalid_argument(
          "'fault diffusion + volume source' requires either 'Leakoff "
          "coefficient' [1/s] or 'Exchange length' [m].");
    }
  }

  return fluid_flow;
}

// Load Fault Properties
EQSim::FaultProperties LoadFaultProperties(EQSim::Mesh &Mesh,
                                           json &j_fault_properties,
                                           json &j_friction_properties,
                                           json &j_permeability_properties,
                                           json &j_initial_conditions) {
  const arma::uword nelts_for_storativity = Mesh.getNumberOfElts();
  arma::vec porosity, void_compressibility;

  if (j_fault_properties.count("Porosity") == 1) {
    // Accepts either a single value or one value per element.
    porosity = GetOptionalElementVectorByKeys(
        j_fault_properties, {"Porosity"}, arma::vec(1, arma::fill::ones),
        nelts_for_storativity, "Fault porosity", true, false);
  } else {
    throw std::invalid_argument("Missing Fault properties field 'Porosity'.");
  }

  arma::vec initial_plastic_fault_porosity;
  if (j_fault_properties.count("Initial plastic porosity") == 1) {
    arma::uword NumberOFPlasticFaultPorosity =
        j_fault_properties["Initial plastic porosity"].size();
    initial_plastic_fault_porosity.resize(NumberOFPlasticFaultPorosity);
    for (arma::uword I = 0; I < initial_plastic_fault_porosity.n_elem; ++I) {
      initial_plastic_fault_porosity[I] =
          j_fault_properties["Initial plastic porosity"][I];
    }
  } else {
    throw std::invalid_argument(
        "Missing Fault properties field 'Initial plastic porosity'.");
  }

  arma::vec initial_hydraulic_aperture;
  if (j_fault_properties.count("Initial hydraulic aperture") == 1) {
    arma::uword NumberOFFaultHydraulicApertures =
        j_fault_properties["Initial hydraulic aperture"].size();
    initial_hydraulic_aperture.resize(NumberOFFaultHydraulicApertures);
    for (arma::uword I = 0; I < initial_hydraulic_aperture.n_elem; ++I) {
      initial_hydraulic_aperture[I] =
          j_fault_properties["Initial hydraulic aperture"][I];
    }
  } else {
    throw std::invalid_argument(
        "Missing Fault properties field 'Initial hydraulic aperture'.");
  }

  if (j_fault_properties.count("Void compressibility") == 1) {
    // Accepts either a single value or one value per element.
    void_compressibility = GetOptionalElementVectorByKeys(
        j_fault_properties, {"Void compressibility"},
        arma::vec(1, arma::fill::ones), nelts_for_storativity,
        "Void compressibility", true, false);
  } else {
    throw std::invalid_argument(
        "Missing Fault properties field 'Void compressibility'.");
  }

  EQSim::FrictionProperties *fric_coeff_properties =
      nullptr;  // Initialization with null pointer

  if (j_friction_properties.count("Type") == 1) {
    if (j_friction_properties["Type"].get<std::string>() ==
        "Rate and State Friction") {
      fric_coeff_properties = new RateAndStateFriction;
    } else {
      throw std::invalid_argument(
          "Friction Type must be 'Rate and State Friction'.");
    }
  } else {
    throw std::invalid_argument("Missing Friction field 'Type'.");
  }

  // Now we declare a pointer for permeability that point to the type of
  // permeability law the user want to use. Such a specification must be
  // inserted in the input file, else the simulation is aborted.
  EQSim::PermeabilityProperties *permeability_properties =
      nullptr;  // Initialization with null pointer

  if (j_permeability_properties.count("Type") == 1) {
    if (j_permeability_properties["Type"].get<std::string>() == "Constant") {
      permeability_properties = new ConstantPermeability;
    }
    else {
      throw std::invalid_argument("Permeability Type must be 'Constant'.");
    }
  } else {
    throw std::invalid_argument("Missing Permeability field 'Type'.");
  }

  // Now that the pointer points to the desired law, set the parameters
  fric_coeff_properties->setFrictionParameters(j_friction_properties, Mesh);
  permeability_properties->setPermeabilityParameters(j_permeability_properties,
                                                     Mesh);

  const arma::uword nelts_for_dilatancy = Mesh.getNumberOfElts();
  const json *dilatancy_json = FindJsonField(
      j_fault_properties,
      {"Dilatancy", "Dilatancy properties", "Dilatancy Properties"});
  if (dilatancy_json != nullptr && !dilatancy_json->is_object()) {
    throw std::invalid_argument(
        "'Dilatancy' must be an object in Fault properties.");
  }
  const json &dilatancy_source =
      (dilatancy_json != nullptr) ? *dilatancy_json : j_fault_properties;
  const bool dilatancy_enabled = GetOptionalBoolByKeys(
      dilatancy_source,
      {"Enabled", "enabled", "Dilatancy enabled", "Dilatancy Enabled"},
      false, "Dilatancy");
  const bool has_dilatancy_coefficient =
      FindJsonField(dilatancy_source,
                    {"Dilatancy coefficient", "Dilatancy Coefficient",
                     "epsilon", "Epsilon"}) != nullptr;
  if (dilatancy_enabled && !has_dilatancy_coefficient) {
    throw std::invalid_argument(
        "Dilatancy is enabled but 'Dilatancy coefficient' is missing.");
  }
  arma::vec zero_dilatancy(nelts_for_dilatancy, arma::fill::zeros);
  arma::vec dilatancy_coefficients = GetOptionalElementVectorByKeys(
      dilatancy_source,
      {"Dilatancy coefficient", "Dilatancy Coefficient", "epsilon",
       "Epsilon"},
      zero_dilatancy, nelts_for_dilatancy, "Dilatancy coefficient", true,
      true);
  arma::vec initial_plastic_fault_porosity_by_element =
      ExpandElementVector(initial_plastic_fault_porosity, Mesh.getNumberOfElts(),
                          "Initial plastic porosity");
  arma::vec reference_porosities = GetOptionalElementVectorByKeys(
      dilatancy_source,
      {"Reference porosity", "Reference Porosity", "phi0", "Phi0"},
      initial_plastic_fault_porosity_by_element, nelts_for_dilatancy,
      "Dilatancy reference porosity", true, false);
  arma::vec reference_velocities = GetOptionalElementVectorByKeys(
      dilatancy_source,
      {"Reference velocity", "Reference Velocity", "Reference slip velocity",
       "Reference Slip Velocity", "V0"},
      fric_coeff_properties->get_reference_velocities(), nelts_for_dilatancy,
      "Dilatancy reference velocity", true, false);
  const double minimum_dilatancy_porosity = GetOptionalFiniteDouble(
      dilatancy_source, "Minimum porosity", 1.0e-12, true, false);
  const double maximum_dilatancy_porosity = GetOptionalFiniteDouble(
      dilatancy_source, "Maximum porosity", 0.99, true, false);
  if (minimum_dilatancy_porosity >= maximum_dilatancy_porosity) {
    throw std::invalid_argument(
        "Dilatancy minimum porosity must be smaller than maximum porosity.");
  }
  EQSim::DilatancyProperties dilatancy_properties(
      dilatancy_enabled, dilatancy_coefficients, reference_porosities,
      reference_velocities, minimum_dilatancy_porosity,
      maximum_dilatancy_porosity);

  // Import fault initial conditions in terms of DDs, DDs rate and state
  // variable
  if (j_initial_conditions.count("Initial DDs") != 1) {
    throw std::invalid_argument(
        "Missing Initial conditions field 'Initial DDs'.");
  }

  if (j_initial_conditions.count("Initial DDs rates") != 1) {
    throw std::invalid_argument(
        "Missing Initial conditions field 'Initial DDs rates'.");
  }

  if (j_initial_conditions.count("Initial state variable") != 1) {
    throw std::invalid_argument(
        "Missing Initial conditions field 'Initial state variable'.");
  }

  if (j_initial_conditions.count("Internal loads") != 1) {
    throw std::invalid_argument(
        "Missing Initial conditions field 'Internal loads'.");
  }

  RequireArraySize(j_initial_conditions, "Initial DDs", Mesh.getNumberOfDofs());
  RequireArraySize(j_initial_conditions, "Initial DDs rates",
                   Mesh.getNumberOfDofs());
  RequireArraySize(j_initial_conditions, "Initial state variable",
                   Mesh.getNumberOfElts());
  arma::vec initial_DDs(Mesh.getNumberOfDofs(), arma::fill::zeros);
  arma::vec initial_DDs_rates(Mesh.getNumberOfDofs(), arma::fill::zeros);
  arma::vec initial_state_variables(Mesh.getNumberOfElts(), arma::fill::zeros);
  arma::vec internal_loads(Mesh.getNumberOfDofs(), arma::fill::zeros);
  for (arma::uword I = 0; I < Mesh.getNumberOfElts(); ++I) {
    initial_DDs[3 * I] = j_initial_conditions["Initial DDs"][3 * I];
    initial_DDs[3 * I + 1] = j_initial_conditions["Initial DDs"][3 * I + 1];
    initial_DDs[3 * I + 2] = j_initial_conditions["Initial DDs"][3 * I + 2];
    initial_DDs_rates[3 * I] = j_initial_conditions["Initial DDs rates"][3 * I];
    initial_DDs_rates[3 * I + 1] =
        j_initial_conditions["Initial DDs rates"][3 * I + 1];
    initial_DDs_rates[3 * I + 2] =
        j_initial_conditions["Initial DDs rates"][3 * I + 2];
    initial_state_variables[I] =
        j_initial_conditions["Initial state variable"][I];
  }

  const json &internal_loads_json = j_initial_conditions["Internal loads"];
  if (!internal_loads_json.is_array()) {
    throw std::invalid_argument(
        "'Internal loads' must be an array in input file!");
  }

  const arma::uword n_elts = Mesh.getNumberOfElts();
  const arma::uword n_dofs = Mesh.getNumberOfDofs();
  const arma::uword n_internal_loads =
      static_cast<arma::uword>(internal_loads_json.size());
  if (n_internal_loads == n_dofs) {
    for (arma::uword I = 0; I < n_elts; ++I) {
      internal_loads[3 * I] = internal_loads_json[3 * I];
      internal_loads[3 * I + 1] = internal_loads_json[3 * I + 1];
      internal_loads[3 * I + 2] = internal_loads_json[3 * I + 2];
    }
  } else if (n_internal_loads == n_elts) {
    // Backward-compatible convenience format: provide only pressure values.
    for (arma::uword I = 0; I < n_elts; ++I) {
      internal_loads[3 * I + 2] = internal_loads_json[I];
    }
  } else {
    std::ostringstream message;
    message << "'Internal loads' has invalid size in input file. Expected "
            << n_dofs << " (3*Nelts) or " << n_elts << " (pressure-only), "
            << "got " << n_internal_loads << ".";
    throw std::invalid_argument(message.str());
  }

  const std::vector<std::string> init_pressure_keys = {
      "Initial pressure", "Initial Pressure", "Initial_Pressure", "Pressure"};
  const json *initial_pressure_json = nullptr;
  for (const std::string &key : init_pressure_keys) {
    if (j_initial_conditions.count(key) == 1) {
      initial_pressure_json = &j_initial_conditions[key];
      break;
    }
  }
  if (initial_pressure_json != nullptr) {
    if (!initial_pressure_json->is_array() ||
        initial_pressure_json->size() != n_elts) {
      std::ostringstream message;
      message << "Initial pressure field must contain " << n_elts
              << " values (one per element).";
      throw std::invalid_argument(message.str());
    }
    for (arma::uword I = 0; I < n_elts; ++I) {
      internal_loads[3 * I + 2] = (*initial_pressure_json)[I];
    }
  }

  // Call the constructor
  EQSim::FaultProperties FaultProperties(
      porosity, void_compressibility, initial_hydraulic_aperture, fric_coeff_properties,
      permeability_properties, dilatancy_properties, initial_DDs,
      initial_DDs_rates, initial_state_variables,
      initial_plastic_fault_porosity, internal_loads);

  return FaultProperties;
}

// Load Matrix Properties
EQSim::SolidMatrixProperties LoadMatrixProperties(json &j_rock_properties) {
  double YoungModulus, PoissonRatio, RockDensity, ShearWaveSpeed;

  if (j_rock_properties.count("Young's modulus") == 1) {
    YoungModulus = j_rock_properties["Young's modulus"].get<double>();
  } else {
    throw std::invalid_argument(
        "Missing Rock properties field 'Young's modulus'.");
  }

  if (j_rock_properties.count("Poisson's ratio") == 1) {
    PoissonRatio = j_rock_properties["Poisson's ratio"].get<double>();
  } else {
    throw std::invalid_argument(
        "Missing Rock properties field 'Poisson's ratio'.");
  }

  if (j_rock_properties.count("Density") == 1) {
    RockDensity = j_rock_properties["Density"].get<double>();
  } else {
    throw std::invalid_argument("Missing Rock properties field 'Density'.");
  }

  if (j_rock_properties.count("Shear wave speed") == 1) {
    ShearWaveSpeed = j_rock_properties["Shear wave speed"].get<double>();
  } else {
    throw std::invalid_argument(
        "Missing Rock properties field 'Shear wave speed'.");
  }

  EQSim::SolidMatrixProperties MatrixProperties(YoungModulus, PoissonRatio,
                                                RockDensity, ShearWaveSpeed);
  return MatrixProperties;
}

// Load Solver parameters
EQSim::SolverParameters LoadSolverParameters(json &j_solver_params) {
  EQSim::SolverParameters solver_parameter_struct;

  // Import some solver parameters
  if (j_solver_params.count("Initial time") == 1) {
    solver_parameter_struct.initial_time =
        j_solver_params["Initial time"].get<double>();
  } else {
    throw std::invalid_argument(
        "Missing Solver parameters field 'Initial time'.");
  }

  if (j_solver_params.count("Time step") == 1) {
    solver_parameter_struct.time_Step =
        j_solver_params["Time step"].get<double>();
  } else {
    throw std::invalid_argument("Missing Solver parameters field 'Time step'.");
  }

  if (j_solver_params.count("Maximum time") == 1) {
    solver_parameter_struct.maximum_time =
        j_solver_params["Maximum time"].get<double>();
  } else {
    throw std::invalid_argument(
        "Missing Solver parameters field 'Maximum time'.");
  }

  if (j_solver_params.count("Maximum time step") == 1) {
    solver_parameter_struct.maximum_time_step =
        j_solver_params["Maximum time step"].get<double>();
    if (!std::isfinite(solver_parameter_struct.maximum_time_step) ||
        solver_parameter_struct.maximum_time_step <= 0.0) {
      throw std::invalid_argument(
          "Maximum time step must be a positive finite value");
    }
  }

  if (j_solver_params.count("Time step amplification factor") == 1) {
    solver_parameter_struct.time_step_amplification_factor =
        j_solver_params["Time step amplification factor"].get<double>();
  } else {
    throw std::invalid_argument(
        "Missing Solver parameters field 'Time step amplification factor'.");
  }

  if (j_solver_params.count("Time step reduction factor") == 1) {
    solver_parameter_struct.time_step_reduction_factor =
        j_solver_params["Time step reduction factor"].get<double>();
  } else {
    throw std::invalid_argument(
        "Missing Solver parameters field 'Time step reduction factor'.");
  }

  solver_parameter_struct.tolerance_RK = GetOptionalFiniteDouble(
      j_solver_params, "Tolerance RK", solver_parameter_struct.tolerance_RK,
      /*must_be_positive=*/true, /*allow_zero=*/false);

  if (j_solver_params.count("Profile report every accepted steps") == 1) {
    solver_parameter_struct.profile_report_every_accepted_steps =
        j_solver_params["Profile report every accepted steps"].get<int>();
    if (solver_parameter_struct.profile_report_every_accepted_steps < 0) {
      throw std::invalid_argument(
          "Profile report every accepted steps must be non-negative");
    }
  }

  const auto read_cadence = [&](const char *key, int minimum) {
    const auto value = j_solver_params.find(key);
    if (value == j_solver_params.end() || !value->is_number_integer() ||
        *value < minimum || *value > std::numeric_limits<int>::max()) {
      throw std::invalid_argument(std::string(key) +
          " must be an integer between " + std::to_string(minimum) + " and " +
          std::to_string(std::numeric_limits<int>::max()) + ".");
    }
    return value->get<int>();
  };
  solver_parameter_struct.export_current_solution_every_i_time_steps_ =
      read_cadence("Export current solution every i time steps", 1);
  solver_parameter_struct.export_stress_every_i_time_steps_ =
      read_cadence("Export stress every i time steps", 0);

  if (j_solver_params.count("Loading rate") == 1) {
    solver_parameter_struct.loading_rate =
        j_solver_params["Loading rate"].get<double>();
  } else {
    throw std::invalid_argument(
        "Missing Solver parameters field 'Loading rate'.");
  }
  if (!std::isfinite(solver_parameter_struct.loading_rate)) {
    throw std::invalid_argument("Loading rate must be finite.");
  }

  if (j_solver_params.count("Tectonic loading mode") == 1) {
    if (!j_solver_params["Tectonic loading mode"].is_string()) {
      throw std::invalid_argument("'Tectonic loading mode' must be a string.");
    }
    solver_parameter_struct.tectonic_loading_mode =
        ParseTectonicLoadingMode(
            j_solver_params["Tectonic loading mode"].get<std::string>());
  } else {
    solver_parameter_struct.tectonic_loading_mode =
        EQSim::TectonicLoadingMode::ConstantLoadingRate;
  }

  if (j_solver_params.count("Loading velocity vector") == 1) {
    solver_parameter_struct.loading_velocity_vector =
        ParseLoadingVelocityVector(j_solver_params["Loading velocity vector"]);
  }
  if (j_solver_params.count("Regional stress rate") == 1) {
    solver_parameter_struct.regional_stress_rate =
        ParseRegionalStressRate(j_solver_params["Regional stress rate"]);
  }
  if (solver_parameter_struct.tectonic_loading_mode ==
          EQSim::TectonicLoadingMode::LoadingVelocityVector &&
      j_solver_params.count("Loading velocity vector") != 1) {
    throw std::invalid_argument(
        "'Loading velocity vector' is required when 'Tectonic loading mode' is "
        "'loading velocity vector'.");
  }
  if (solver_parameter_struct.tectonic_loading_mode ==
          EQSim::TectonicLoadingMode::RegionalStressRate &&
      j_solver_params.count("Regional stress rate") != 1) {
    throw std::invalid_argument(
        "'Regional stress rate' is required when 'Tectonic loading mode' is "
        "'regional stress rate'.");
  }

  if (j_solver_params.count("Adaptive time step constant") == 1) {
    solver_parameter_struct.adaptive_dt_constant =
        j_solver_params["Adaptive time step constant"].get<double>();
  } else {
    solver_parameter_struct.adaptive_dt_constant = 1.0;
  }
  solver_parameter_struct.pressure_rel_tol = GetOptionalFiniteDouble(
      j_solver_params, "Pressure relative tolerance",
      solver_parameter_struct.pressure_rel_tol, true, true);
  solver_parameter_struct.pressure_abs_tol = GetOptionalFiniteDouble(
      j_solver_params, "Pressure absolute tolerance",
      solver_parameter_struct.pressure_abs_tol, true, true);
  solver_parameter_struct.pressure_min_tol = GetOptionalFiniteDouble(
      j_solver_params, "Pressure minimum tolerance",
      solver_parameter_struct.pressure_min_tol, true, true);
  solver_parameter_struct.pressure_reference_scale = GetOptionalFiniteDouble(
      j_solver_params, "Pressure reference scale",
      solver_parameter_struct.pressure_reference_scale, true, false);
  solver_parameter_struct.pressure_coulomb_safety = GetOptionalFiniteDouble(
      j_solver_params, "Pressure Coulomb safety factor",
      solver_parameter_struct.pressure_coulomb_safety, true, true);
  solver_parameter_struct.pressure_effective_stress_safety =
      GetOptionalFiniteDouble(
          j_solver_params, "Pressure effective stress safety factor",
          solver_parameter_struct.pressure_effective_stress_safety, true, true);
  solver_parameter_struct.pressure_cfl_max = GetOptionalFiniteDouble(
      j_solver_params, "Pressure CFL maximum",
      solver_parameter_struct.pressure_cfl_max, true, false);
  solver_parameter_struct.pressure_safety = GetOptionalFiniteDouble(
      j_solver_params, "Pressure safety factor",
      solver_parameter_struct.pressure_safety, true, false);
  solver_parameter_struct.pressure_cfl_quantile = GetOptionalFiniteDouble(
      j_solver_params, "Pressure CFL quantile",
      solver_parameter_struct.pressure_cfl_quantile, true, true);
  solver_parameter_struct.pressure_dpdt_quantile = GetOptionalFiniteDouble(
      j_solver_params, "Pressure dpdt quantile",
      solver_parameter_struct.pressure_dpdt_quantile, true, true);
  if (solver_parameter_struct.pressure_cfl_quantile > 1.0 ||
      solver_parameter_struct.pressure_dpdt_quantile > 1.0) {
    throw std::invalid_argument("Pressure quantiles must be between 0 and 1.");
  }
  if (j_solver_params.count("Pressure limit enable") == 1) {
    solver_parameter_struct.pressure_limit_enable =
        j_solver_params["Pressure limit enable"].get<int>();
  }
  if (j_solver_params.count("Pressure linear solver tolerance") == 1) {
    solver_parameter_struct.pressure_linear_solver_tolerance =
        j_solver_params["Pressure linear solver tolerance"].get<double>();
    if (!std::isfinite(
            solver_parameter_struct.pressure_linear_solver_tolerance) ||
        solver_parameter_struct.pressure_linear_solver_tolerance <= 0.0) {
      throw std::invalid_argument(
          "Pressure linear solver tolerance must be positive and finite.");
    }
  }
  if (j_solver_params.count("Pressure linear solver absolute tolerance") == 1) {
    solver_parameter_struct.pressure_linear_solver_absolute_tolerance =
        j_solver_params["Pressure linear solver absolute tolerance"].get<double>();
    if (!std::isfinite(
            solver_parameter_struct.pressure_linear_solver_absolute_tolerance) ||
        solver_parameter_struct.pressure_linear_solver_absolute_tolerance < 0.0) {
      throw std::invalid_argument("Pressure linear solver absolute tolerance "
                                  "must be finite and non-negative.");
    }
  }
  if (j_solver_params.count("Pressure linear solver max iterations") == 1) {
    solver_parameter_struct.pressure_linear_solver_max_iterations =
        j_solver_params["Pressure linear solver max iterations"].get<int>();
    if (solver_parameter_struct.pressure_linear_solver_max_iterations <= 0) {
      throw std::invalid_argument(
          "Pressure linear solver max iterations must be a positive integer.");
    }
  }
  if (j_solver_params.count("Pressure boundary condition") == 1) {
    solver_parameter_struct.pressure_boundary_condition =
        j_solver_params["Pressure boundary condition"].get<std::string>();
  } else {
    // Default to a zero-flux (Neumann) boundary when unspecified
    solver_parameter_struct.pressure_boundary_condition = "Neumann";
  }
  const json *pressure_dirichlet = FindJsonField(
      j_solver_params,
      {"Pressure Dirichlet boundary", "Fault pressure Dirichlet boundary"});
  if (pressure_dirichlet != nullptr) {
    solver_parameter_struct.pressure_dirichlet =
        ParseElementDirichletBoundary(
            *pressure_dirichlet, "Pressure Dirichlet boundary");
  }

  if (j_solver_params.count("Fluid pressure solver") == 1) {
    std::string pressure_solver =
        j_solver_params["Fluid pressure solver"].get<std::string>();
    std::transform(pressure_solver.begin(), pressure_solver.end(),
                   pressure_solver.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (pressure_solver == "implicit" || pressure_solver == "explicit") {
      solver_parameter_struct.fluid_pressure_solver = pressure_solver;
    } else {
      throw std::invalid_argument(
          "Unsupported 'Fluid pressure solver' value: " + pressure_solver +
          ". Supported values are 'implicit' and 'explicit'.");
    }
  } else {
    solver_parameter_struct.fluid_pressure_solver = "implicit";
  }

  if (j_solver_params.contains("Periodic loading width (m)")) {
    const double width = j_solver_params.at("Periodic loading width (m)").get<double>();
    if (!std::isfinite(width) || width <= 0.0)
      throw std::runtime_error("Periodic loading width (m) must be positive.");
    solver_parameter_struct.periodic_loading_width_m = width;
  }
  std::string operator_backend = "hmatrix";
  bool operator_backend_was_set = false;
  const auto apply_operator_backend = [&](const std::string &backend,
                                          const std::string &context) {
    if (operator_backend_was_set && operator_backend != backend) {
      throw std::invalid_argument(
          "Conflicting operator backend selections: previous value '" +
          operator_backend + "' conflicts with " + context + " value '" +
          backend +
          "'. Backend selection is now global; use one consistent value for "
          "all H-matrix-capable operators.");
    }
    operator_backend = backend;
    operator_backend_was_set = true;
  };

  if (j_solver_params.count("Operator backend") == 1) {
    apply_operator_backend(
        ParseOperatorBackendField(j_solver_params["Operator backend"],
                                  "'Operator backend'"),
        "'Operator backend'");
  }
  if (j_solver_params.count("Elastic operator backend") == 1) {
    apply_operator_backend(
        ParseOperatorBackendField(j_solver_params["Elastic operator backend"],
                                  "'Elastic operator backend'"),
        "'Elastic operator backend'");
  }
  solver_parameter_struct.operator_backend = operator_backend;
  solver_parameter_struct.elastic_operator_backend = operator_backend;

  const json *hmatrix_control = FindJsonField(
      j_solver_params,
      {"H matrix control", "H-matrix control", "H Matrix Control"});
  if (hmatrix_control != nullptr) {
    if (!hmatrix_control->is_object()) {
      throw std::invalid_argument("'H matrix control' must be an object.");
    }
    const json &control = *hmatrix_control;
    solver_parameter_struct.hmatrix_aca_tolerance =
        GetOptionalFiniteDoubleByKeys(
            control, {"ACA tolerance", "ACA Tolerance"},
            solver_parameter_struct.hmatrix_aca_tolerance, true, false);
    solver_parameter_struct.hmatrix_admissibility =
        GetOptionalFiniteDoubleByKeys(
            control, {"Admissibility", "Admissibility eta"},
            solver_parameter_struct.hmatrix_admissibility, true, false);

    const json *leaf_size =
        FindJsonField(control, {"Leaf size", "leaf size"});
    if (leaf_size != nullptr) {
      if (!leaf_size->is_number_integer()) {
        throw std::invalid_argument(
            "'H matrix control.Leaf size' must be an integer.");
      }
      const int value = leaf_size->get<int>();
      if (value <= 0) {
        throw std::invalid_argument(
            "'H matrix control.Leaf size' must be positive.");
      }
      solver_parameter_struct.hmatrix_leaf_size =
          static_cast<std::size_t>(value);
    }

    solver_parameter_struct.hmatrix_export_structure = GetOptionalBoolByKeys(
        control, {"Export structure", "export structure"},
        solver_parameter_struct.hmatrix_export_structure,
        "H matrix control");
    solver_parameter_struct.hmatrix_plot_structure = GetOptionalBoolByKeys(
        control, {"Plot structure", "plot structure"},
        solver_parameter_struct.hmatrix_plot_structure,
        "H matrix control");
    if (solver_parameter_struct.hmatrix_plot_structure) {
      // Plotting consumes the same lightweight structure document, so the
      // intermediate export is implied rather than requiring two switches.
      solver_parameter_struct.hmatrix_export_structure = true;
    }

    const json *matrix_directory =
        FindJsonField(control, {"Matrix directory", "matrix directory"});
    if (matrix_directory != nullptr) {
      if (!matrix_directory->is_string()) {
        throw std::invalid_argument(
            "'H matrix control.Matrix directory' must be a string.");
      }
      solver_parameter_struct.hmatrix_matrix_directory =
          matrix_directory->get<std::string>();
      if (solver_parameter_struct.hmatrix_matrix_directory.empty()) {
        throw std::invalid_argument(
            "'H matrix control.Matrix directory' must not be empty.");
      }
    }

    // The unified controls are the defaults for every H-matrix built by the
    // main solver. Existing off-fault-specific keys below remain accepted as
    // more local overrides for backward compatibility.
    solver_parameter_struct.off_fault_poroelastic_hmatrix_leaf_size =
        solver_parameter_struct.hmatrix_leaf_size;
    solver_parameter_struct.off_fault_poroelastic_hmatrix_eta =
        solver_parameter_struct.hmatrix_admissibility;
    solver_parameter_struct.off_fault_poroelastic_hmatrix_eps_aca =
        solver_parameter_struct.hmatrix_aca_tolerance;
  }

  if (j_solver_params.count("problem_type") == 1) {
    if (!j_solver_params["problem_type"].is_string()) {
      throw std::invalid_argument("'problem_type' must be a string.");
    }
    const std::string problem_type =
        NormalizeKeyword(j_solver_params["problem_type"].get<std::string>());
    if (problem_type == "shearonly") {
      solver_parameter_struct.problem_type = "shear_only";
    } else if (problem_type == "fullmode") {
      solver_parameter_struct.problem_type = "full_mode";
    } else {
      throw std::invalid_argument("Unsupported 'problem_type' value. Supported "
                                  "values are 'shear_only' and 'full_mode'.");
    }
  } else {
    solver_parameter_struct.problem_type = "shear_only";
  }

  // Disabled legacy blocks are harmless. Check every alias so one disabled
  // block cannot mask a request for physics absent from this release.
  for (const char *key : {"Geothermal flow", "Geothermal Flow",
                          "Fault thermal flow"}) {
    const json *block = FindJsonField(j_solver_params, {key});
    if (block == nullptr) continue;
    for (const char *coefficient : {"Pressurization coefficient",
                                    "Thermal pressurization coefficient",
                                    "Lambda"}) {
      if (GetOptionalFiniteDoubleByKeys(*block, {coefficient}, 0.0,
                                        true, true) != 0.0) {
        throw std::invalid_argument(
            "This release does not support thermal pressurization.");
      }
    }
    RequireDisabledModel(*block, "geothermal flow");
  }
  for (const char *key : {"Thermal pressurization", "Thermal Pressurization",
                          "Rice thermal pressurization"}) {
    const json *block = FindJsonField(j_solver_params, {key});
    if (block != nullptr) RequireDisabledModel(*block, "thermal pressurization");
  }

  const json *poroelasticity_enabled = FindJsonField(
      j_solver_params, {"Poroelasticity", "Undrained poroelasticity"});
  if (poroelasticity_enabled != nullptr) {
    if (poroelasticity_enabled->is_boolean()) {
      solver_parameter_struct.poroelasticity_enabled =
          poroelasticity_enabled->get<bool>() ? 1 : 0;
    } else if (poroelasticity_enabled->is_number_integer()) {
      solver_parameter_struct.poroelasticity_enabled =
          poroelasticity_enabled->get<int>() != 0 ? 1 : 0;
    } else {
      throw std::invalid_argument(
          "'Poroelasticity' must be a boolean or integer.");
    }
  } else {
    solver_parameter_struct.poroelasticity_enabled = 0;
  }

  if (j_solver_params.count("Skempton coefficient") == 1) {
    solver_parameter_struct.skempton_coefficient =
        j_solver_params["Skempton coefficient"].get<double>();
  } else {
    solver_parameter_struct.skempton_coefficient = 0.0;
  }

  const json *poroelastic_coupling = FindJsonField(
      j_solver_params, {"Poroelastic pressure coupling",
                        "Poroelastic coupling mode",
                        "Poroelastic pressure mode"});
  if (poroelastic_coupling != nullptr) {
    if (!poroelastic_coupling->is_string()) {
      throw std::invalid_argument(
          "'Poroelastic pressure coupling' must be a string.");
    }
    const std::string coupling =
        NormalizeKeyword(poroelastic_coupling->get<std::string>());
    if (coupling == "static" || coupling == "staticundrained" ||
        coupling == "undrained" || coupling == "legacy" ||
        coupling == "directfriction") {
      solver_parameter_struct.poroelastic_pressure_coupling =
          "static_undrained";
    } else if (coupling == "diffusivesource" || coupling == "coupled" ||
               coupling == "diffusion" || coupling == "source" ||
               coupling == "onfaultdiffusion" ||
               coupling == "incrementalsource") {
      solver_parameter_struct.poroelastic_pressure_coupling =
          "diffusive_source";
    } else {
      throw std::invalid_argument(
          "Unsupported 'Poroelastic pressure coupling' value: " +
          poroelastic_coupling->get<std::string>() +
          ". Supported values are 'static_undrained' and 'diffusive_source'.");
    }
  } else {
    solver_parameter_struct.poroelastic_pressure_coupling =
        "static_undrained";
  }

  if (j_solver_params.count("Poroelastic receiver offset") == 1) {
    solver_parameter_struct.poroelastic_receiver_offset =
        j_solver_params["Poroelastic receiver offset"].get<double>();
  } else {
    solver_parameter_struct.poroelastic_receiver_offset = 0.0;
  }
  if (j_solver_params.count("Poroelastic receiver element scale") == 1) {
    solver_parameter_struct.poroelastic_receiver_element_scale =
        j_solver_params["Poroelastic receiver element scale"].get<double>();
  } else {
    solver_parameter_struct.poroelastic_receiver_element_scale = 0.0;
  }
  if (solver_parameter_struct.poroelastic_receiver_offset < 0.0 ||
      solver_parameter_struct.poroelastic_receiver_element_scale < 0.0) {
    throw std::invalid_argument(
        "Poroelastic receiver offset and element scale must be non-negative.");
  }
  // Legacy keys are accepted for old input files, but undrained poroelastic
  // pressure used by fault friction is evaluated on the fault mesh.
  solver_parameter_struct.poroelastic_receiver_offset = 0.0;
  solver_parameter_struct.poroelastic_receiver_element_scale = 0.0;

  const json *off_fault_poroelastic = FindJsonField(
      j_solver_params, {"Off-fault poroelasticity",
                        "Off fault poroelasticity",
                        "OffFaultPoroelasticity"});
  if (off_fault_poroelastic != nullptr) {
    if (!off_fault_poroelastic->is_object()) {
      throw std::invalid_argument(
          "'Off-fault poroelasticity' must be an object.");
    }
    const json &j_off = *off_fault_poroelastic;
    if (j_off.count("Enabled") == 1) {
      if (j_off["Enabled"].is_boolean()) {
        solver_parameter_struct.off_fault_poroelasticity_enabled =
            j_off["Enabled"].get<bool>() ? 1 : 0;
      } else if (j_off["Enabled"].is_number_integer()) {
        solver_parameter_struct.off_fault_poroelasticity_enabled =
            j_off["Enabled"].get<int>() != 0 ? 1 : 0;
      } else {
        throw std::invalid_argument(
            "'Off-fault poroelasticity.Enabled' must be a boolean or integer.");
      }
    }

    if (j_off.count("Bulk mesh type") == 1) {
      if (!j_off["Bulk mesh type"].is_string()) {
        throw std::invalid_argument(
            "'Off-fault poroelasticity.Bulk mesh type' must be a string.");
      }
      const std::string bulk_mesh_type =
          NormalizeKeyword(j_off["Bulk mesh type"].get<std::string>());
      if (bulk_mesh_type != "layeredbox") {
        throw std::invalid_argument(
            "Unsupported 'Off-fault poroelasticity.Bulk mesh type'. Only "
            "'layered_box' is supported.");
      }
      solver_parameter_struct.off_fault_poroelastic_bulk_mesh_type =
          "layered_box";
    }

    if (j_off.count("Padding") == 1) {
      solver_parameter_struct.off_fault_poroelastic_padding =
          ParseFiniteDoubleArray6(j_off["Padding"],
                                  "Off-fault poroelasticity.Padding", true);
    }
    if (j_off.count("Cell counts") == 1) {
      solver_parameter_struct.off_fault_poroelastic_cell_counts =
          ParsePositiveIntArray3(j_off["Cell counts"],
                                 "Off-fault poroelasticity.Cell counts");
    }
    if (j_off.count("Biot coefficient") == 1) {
      solver_parameter_struct.off_fault_poroelastic_biot_coefficient =
          GetOptionalFiniteDouble(j_off, "Biot coefficient", 1.0, true, true);
    }
    if (j_off.count("Bulk Skempton coefficient") == 1) {
      solver_parameter_struct.off_fault_poroelastic_skempton_coefficient =
          GetOptionalFiniteDouble(j_off, "Bulk Skempton coefficient", 0.0,
                                  true, true);
    }
    if (j_off.count("Point force regularization length") == 1) {
      solver_parameter_struct.off_fault_poroelastic_regularization_length =
          GetOptionalFiniteDouble(j_off, "Point force regularization length",
                                  -1.0, true, true);
    }
    const json *pressure_backend = FindJsonField(
        j_off, {"Pressure backend", "Bulk pressure backend",
                "Pressure operator backend", "Bulk pressure operator backend"});
    if (pressure_backend != nullptr) {
      apply_operator_backend(
          ParseOperatorBackendField(
              *pressure_backend,
              "'Off-fault poroelasticity.Pressure backend'"),
          "'Off-fault poroelasticity.Pressure backend'");
    }

    const json *hmatrix_leaf_size = FindJsonField(
        j_off, {"H-matrix leaf size", "Hmatrix leaf size",
                "Bulk pressure H-matrix leaf size",
                "Bulk pressure hmatrix leaf size"});
    if (hmatrix_leaf_size != nullptr) {
      if (!hmatrix_leaf_size->is_number_integer()) {
        throw std::invalid_argument("'Off-fault poroelasticity.H-matrix leaf "
                                    "size' must be an integer.");
      }
      const int leaf_size = hmatrix_leaf_size->get<int>();
      if (leaf_size <= 0) {
        throw std::invalid_argument(
            "'Off-fault poroelasticity.H-matrix leaf size' must be positive.");
      }
      solver_parameter_struct.off_fault_poroelastic_hmatrix_leaf_size =
          static_cast<std::size_t>(leaf_size);
    }
    solver_parameter_struct.off_fault_poroelastic_hmatrix_eta =
        GetOptionalFiniteDoubleByKeys(
            j_off,
            {"H-matrix eta", "Hmatrix eta", "Bulk pressure H-matrix eta",
             "Bulk pressure hmatrix eta"},
            solver_parameter_struct.off_fault_poroelastic_hmatrix_eta, true,
            false);
    solver_parameter_struct.off_fault_poroelastic_hmatrix_eps_aca =
        GetOptionalFiniteDoubleByKeys(
            j_off,
            {"H-matrix ACA tolerance", "Hmatrix ACA tolerance",
             "H-matrix eps ACA", "Hmatrix eps ACA",
             "Bulk pressure H-matrix ACA tolerance",
             "Bulk pressure hmatrix ACA tolerance"},
            solver_parameter_struct.off_fault_poroelastic_hmatrix_eps_aca,
            true, false);
    const json *hmatrix_threads = FindJsonField(
        j_off, {"H-matrix threads", "Hmatrix threads",
                "Bulk pressure H-matrix threads",
                "Bulk pressure hmatrix threads"});
    if (hmatrix_threads != nullptr) {
      if (!hmatrix_threads->is_number_integer()) {
        throw std::invalid_argument(
            "'Off-fault poroelasticity.H-matrix threads' must be an integer.");
      }
      solver_parameter_struct.off_fault_poroelastic_hmatrix_threads =
          hmatrix_threads->get<int>();
    }
  }
  solver_parameter_struct.operator_backend = operator_backend;
  solver_parameter_struct.elastic_operator_backend = operator_backend;
  if (solver_parameter_struct.off_fault_poroelasticity_enabled != 0) {
    const auto &counts =
        solver_parameter_struct.off_fault_poroelastic_cell_counts;
    if (counts[0] <= 0 || counts[1] <= 0 || counts[2] <= 0) {
      throw std::invalid_argument(
          "Enabled off-fault poroelasticity requires positive 'Cell counts'.");
    }
  }
  if (solver_parameter_struct.off_fault_poroelastic_skempton_coefficient <
      0.0) {
    solver_parameter_struct.off_fault_poroelastic_skempton_coefficient =
        solver_parameter_struct.skempton_coefficient;
  }

  if (j_solver_params.count("Slip direction") == 1) {
    solver_parameter_struct.slip_direction =
        j_solver_params["Slip direction"].get<int>();
  } else {
    // Negative value triggers automatic detection from in-situ tractions
    solver_parameter_struct.slip_direction = -1;
  }

  // (No interseismic-specific parameters parsed.)

  return solver_parameter_struct;
}

// Load Mesh Data
EQSim::Mesh LoadMeshData(json &j_mesh) {
  if (j_mesh.count("Node coordinates") != 1) {
    throw std::invalid_argument("Missing Mesh field 'Node coordinates'.");
  }

  if (j_mesh.count("Connectivity Nodes") != 1) {
    throw std::invalid_argument("Missing Mesh field 'Connectivity Nodes'.");
  }

  if (!j_mesh["Node coordinates"].is_array() ||
      j_mesh["Node coordinates"].empty()) {
    throw std::invalid_argument("Node coordinates must be a non-empty array!");
  }
  if (!j_mesh["Connectivity Nodes"].is_array() ||
      j_mesh["Connectivity Nodes"].empty()) {
    throw std::invalid_argument(
        "Connectivity Nodes must be a non-empty array!");
  }

  arma::uword Nelts = j_mesh["Connectivity Nodes"].size();
  arma::uword Nnodes = j_mesh["Node coordinates"].size();

  if (j_mesh["Node coordinates"][0].size() != 3) {
    throw std::invalid_argument(
        "Node coordinates must have exactly 3 values per node!");
  }

  arma::uword nodes_per_element = j_mesh["Connectivity Nodes"][0].size();
  if (nodes_per_element != 3 && nodes_per_element != 4) {
    throw std::invalid_argument("Connectivity Nodes must have 3 (triangle) or "
                                "4 (rectangle) indices per element!");
  }

  arma::mat node_coordinates(Nnodes, 3, arma::fill::zeros);
  arma::imat connettivity(Nelts, nodes_per_element, arma::fill::zeros);
  arma::uword interpolation_order = 0;
  MeshElementType declared_mesh_type = MeshElementType::Unknown;
  ElasticKernelDomain kernel_domain = ElasticKernelDomain::FullSpace;

  for (arma::uword i = 0; i < Nnodes; ++i) {
    if (!j_mesh["Node coordinates"][i].is_array() ||
        j_mesh["Node coordinates"][i].size() != 3) {
      std::ostringstream message;
      message << "Invalid node coordinate row at index " << i
              << ". Each row must contain exactly 3 values.";
      throw std::invalid_argument(message.str());
    }
    node_coordinates(i, 0) = j_mesh["Node coordinates"][i][0];
    node_coordinates(i, 1) = j_mesh["Node coordinates"][i][1];
    node_coordinates(i, 2) = j_mesh["Node coordinates"][i][2];
  }

  for (arma::uword i = 0; i < Nelts; ++i) {
    if (!j_mesh["Connectivity Nodes"][i].is_array() ||
        j_mesh["Connectivity Nodes"][i].size() != nodes_per_element) {
      std::ostringstream message;
      message << "Invalid connectivity row at index " << i
              << ". All rows must have " << nodes_per_element << " entries.";
      throw std::invalid_argument(message.str());
    }
    for (arma::uword j = 0; j < nodes_per_element; ++j) {
      int node_index = j_mesh["Connectivity Nodes"][i][j].get<int>();
      if (node_index < 0 || static_cast<arma::uword>(node_index) >= Nnodes) {
        std::ostringstream message;
        message << "Connectivity index out of bounds at element " << i
                << ", local node " << j << ".";
        throw std::invalid_argument(message.str());
      }
      connettivity(i, j) = node_index;
    }
  }

  if (j_mesh.count("Interpolation order") == 1) {
    interpolation_order = j_mesh["Interpolation order"].get<int>();
  } else {
    throw std::invalid_argument("Missing Mesh field 'Interpolation order'.");
  }

  std::string declared_problem;
  const std::vector<std::string> problem_keys = {
      "Problem", "problem", "Problem type", "Problem tag", "Element type",
      "Mesh type"};
  if (TryGetJsonStringByKeys(j_mesh, problem_keys, declared_problem)) {
    declared_mesh_type = MeshTypeFromProblemString(declared_problem);
    if (ProblemStringSpecifiesKernelDomain(declared_problem)) {
      kernel_domain = KernelDomainFromProblemString(declared_problem);
    }
    if (declared_mesh_type == MeshElementType::Unknown) {
      throw std::invalid_argument(
          "Unsupported mesh Problem value '" + declared_problem +
          "'. Use 'rectangle' or 'triangle'.");
    }
  } else {
    // If key exists but is not a string, fail clearly.
    for (const auto &key : problem_keys) {
      if (j_mesh.count(key) == 1 && !j_mesh[key].is_string()) {
        throw std::invalid_argument("Mesh key '" + key + "' must be a string.");
      }
    }
  }

  std::string declared_domain;
  const std::vector<std::string> domain_keys = {
      "Kernel domain", "kernel domain", "Kernel Domain",
      "Elastic kernel domain", "elastic kernel domain", "Domain", "domain"};
  if (TryGetJsonStringByKeys(j_mesh, domain_keys, declared_domain)) {
    try {
      const ElasticKernelDomain explicit_domain =
          KernelDomainFromDomainString(declared_domain);
      if (ProblemStringSpecifiesKernelDomain(declared_problem) &&
          explicit_domain != kernel_domain) {
        throw std::invalid_argument(
            "Mesh kernel-domain mismatch: Problem '" + declared_problem +
            "' conflicts with kernel domain '" + declared_domain + "'.");
      }
      kernel_domain = explicit_domain;
    } catch (const std::invalid_argument &) {
      throw std::invalid_argument("Unsupported kernel domain value '" +
                                  declared_domain +
                                  "'. Use 'full_space' or 'half_space'.");
    }
  } else {
    for (const auto &key : domain_keys) {
      if (j_mesh.count(key) == 1 && !j_mesh[key].is_string()) {
        throw std::invalid_argument("Mesh key '" + key + "' must be a string.");
      }
    }
  }

  const MeshElementType inferred_mesh_type =
      (nodes_per_element == 3) ? MeshElementType::Triangle
                               : MeshElementType::Rectangle;
  if (declared_mesh_type == MeshElementType::Unknown) {
    declared_mesh_type = inferred_mesh_type;
  } else if (declared_mesh_type != inferred_mesh_type) {
    std::ostringstream message;
    message << "Mesh Problem/element type mismatch: declared '"
            << MeshTypeName(declared_mesh_type)
            << "' but connectivity has " << nodes_per_element
            << " nodes per element (" << MeshTypeName(inferred_mesh_type)
            << ").";
    throw std::invalid_argument(message.str());
  }

  // Call mesh constructor
  EQSim::Mesh Mesh(node_coordinates, connettivity, interpolation_order,
                   declared_mesh_type, kernel_domain);
  return Mesh;
}

EQSim::FaultInSituStress LoadFaultInSituStressComponents(json &j_fault_insitu,
                                                         EQSim::Mesh &Mesh) {
  std::string TypeInSitu;
  std::cout<<"Starting to load Fault Insitu Stress"<<std::endl;

  if (j_fault_insitu.count("Type") == 1) {
    TypeInSitu = j_fault_insitu["Type"].get<std::string>();
  } else {
    throw std::invalid_argument(
        "Missing Fault in-situ conditions field 'Type'.");
  }

  const arma::uword Nelts = Mesh.getNumberOfElts();
  for (const char *key : {"Sxx", "Syy", "Szz", "Sxy", "Sxz", "Syz"}) {
    if (j_fault_insitu.count(key) != 1) {
      throw std::invalid_argument(std::string("Missing fault stress field '") +
                                  key + "'.");
    }
    RequireArraySize(j_fault_insitu, key, Nelts);
  }

  arma::vec Sxx(Nelts, arma::fill::zeros), Syy(Nelts, arma::fill::zeros), Szz(Nelts, arma::fill::zeros),
      Sxy(Nelts, arma::fill::zeros), Sxz(Nelts, arma::fill::zeros), Syz(Nelts, arma::fill::zeros);

  for (arma::uword i = 0; i < Nelts; i++) {
    Sxx[i] = j_fault_insitu["Sxx"][i];
    Syy[i] = j_fault_insitu["Syy"][i];
    Szz[i] = j_fault_insitu["Szz"][i];
    Sxy[i] = j_fault_insitu["Sxy"][i];
    Sxz[i] = j_fault_insitu["Sxz"][i];
    Syz[i] = j_fault_insitu["Syz"][i];
  }

  FaultInSituStress FaultInSituStress(Sxx, Syy, Szz, Sxy, Sxz, Syz);

  return FaultInSituStress;
}

}  // namespace EQSim
