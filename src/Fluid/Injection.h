//
// Created by Federico Ciardo on 01.10.21. All rights reserved.
//

// Inclusion from Standard library
#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
// Import from the project
#include <nlohmann/json.hpp>

#include "Mesh/ElementData.h"
#include "Fluid/FluidProperties.h"
#include "Mesh/Mesh.h"
#include <armadillo>

#ifndef INC_3DEQSIM_SRC_INJECTION_H
#define INC_3DEQSIM_SRC_INJECTION_H

// Using declaration for json library to lighten the code
using json = nlohmann::json;

namespace EQSim {

// This class encapsulates all the injection parameters
// Class members:
// - mass rates [Kg/s]
// - constant source pressure [Pa]
// - time at which injection change [s]
// - source elements, i.e. elements in which fluid is injected into
// - type of injection

class Injection {
 private:
  arma::vec mass_rates_source_elm_;
  arma::vec constant_pressures_source_elm_;
  arma::vec time_at_which_injection_change_source_elm_;
  arma::uword source_element_{0};
  arma::uvec source_elements_;
  // Optional fractions of total volumetric rate, in source-elements order.
  arma::vec source_weights_;
  bool has_max_pressure_{false};
  double max_pressure_{0.0};

  std::string type_of_injection_;
  std::string rate_schedule_mode_{"legacy"};
  std::string interpolation_mode_{"linear"};
  std::string extrapolation_before_first_point_{"constant"};
  std::string extrapolation_after_last_point_{"zero"};
  std::string rate_schedule_path_;
  std::string pressure_schedule_mode_{"legacy"};
  std::string pressure_interpolation_mode_{"linear"};
  std::string pressure_extrapolation_before_first_point_{"constant"};
  std::string pressure_extrapolation_after_last_point_{"constant"};
  std::string pressure_schedule_path_;

  static std::string trimCopy(const std::string &value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
      return "";
    }
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
  }

  static std::string normalizeKeyword(std::string value) {
    value = trimCopy(value);
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
  }

  static const json *findField(const json &j_object,
                               std::initializer_list<const char *> names) {
    for (const char *name : names) {
      const auto field_it = j_object.find(name);
      if (field_it != j_object.end()) {
        return &(*field_it);
      }
    }
    return nullptr;
  }

  static arma::vec parseNumericArray(const json &j_values,
                                     const char *field_name) {
    if (!j_values.is_array()) {
      throw std::invalid_argument("Injection field '" +
                                  std::string(field_name) +
                                  "' must be an array.");
    }

    arma::vec values(j_values.size(), arma::fill::zeros);
    for (arma::uword i = 0; i < values.n_elem; ++i) {
      if (!j_values[i].is_number()) {
        throw std::invalid_argument("Injection field '" +
                                    std::string(field_name) +
                                    "' must contain only numbers.");
      }
      values[i] = j_values[i].get<double>();
    }
    return values;
  }

  static void validateStrictlyIncreasingTimes(const arma::vec &times,
                                              const char *context) {
    if (times.n_elem == 0) {
      throw std::invalid_argument("Injection schedule '" +
                                  std::string(context) +
                                  "' must contain at least one time entry.");
    }

    for (arma::uword i = 1; i < times.n_elem; ++i) {
      if (times[i] <= times[i - 1]) {
        throw std::invalid_argument("Injection schedule '" +
                                    std::string(context) +
                                    "' must have strictly increasing times.");
      }
    }
  }

  static std::filesystem::path resolveSchedulePath(
      const std::filesystem::path &base_input_path,
      const std::string &schedule_path) {
    std::filesystem::path path(schedule_path);
    if (path.is_absolute()) {
      return path;
    }

    if (!base_input_path.empty()) {
      const auto parent = base_input_path.parent_path();
      if (!parent.empty()) {
        return parent / path;
      }
    }

    return std::filesystem::current_path() / path;
  }

  static void loadScheduleFromFile(const std::filesystem::path &path,
                                   arma::vec &times_out,
                                   arma::vec &values_out,
                                   const char *schedule_context) {
    std::ifstream input(path);
    if (!input) {
      std::ostringstream message;
      message << "Could not open " << schedule_context << " file: " << path;
      throw std::runtime_error(message.str());
    }

    std::vector<double> times;
    std::vector<double> values;
    std::string line;
    arma::uword line_number = 0;
    bool parsed_any_numeric_row = false;

    while (std::getline(input, line)) {
      ++line_number;
      line = trimCopy(line);
      if (line.empty() || line[0] == '#') {
        continue;
      }

      std::replace(line.begin(), line.end(), ',', ' ');
      std::istringstream iss(line);
      double time_value = 0.0;
      double value = 0.0;
      if (!(iss >> time_value >> value)) {
        if (!parsed_any_numeric_row) {
          continue;
        }
        std::ostringstream message;
        message << "Invalid " << schedule_context << " row in " << path
                << " at line " << line_number << ". Expected: time,value";
        throw std::invalid_argument(message.str());
      }

      std::string trailing_token;
      if (iss >> trailing_token && trailing_token[0] != '#') {
        std::ostringstream message;
        message << "Too many columns in " << schedule_context << " file "
                << path << " at line " << line_number;
        throw std::invalid_argument(message.str());
      }

      times.push_back(time_value);
      values.push_back(value);
      parsed_any_numeric_row = true;
    }

    if (times.empty()) {
      std::ostringstream message;
      message << schedule_context
              << " file is empty or contains no numeric samples: " << path;
      throw std::invalid_argument(message.str());
    }

    times_out.set_size(times.size());
    values_out.set_size(values.size());
    for (arma::uword i = 0; i < times.size(); ++i) {
      times_out[i] = times[i];
      values_out[i] = values[i];
    }

    const std::string validation_context = path.string();
    validateStrictlyIncreasingTimes(times_out, validation_context.c_str());
  }

  static void loadScheduleFromTable(const json &j_schedule,
                                    arma::vec &times_out,
                                    arma::vec &values_out,
                                    const char *schedule_context) {
    if (j_schedule.count("Times") != 1) {
      throw std::invalid_argument(std::string(schedule_context) +
                                  " table mode requires 'Times'.");
    }
    if (j_schedule.count("Values") != 1) {
      throw std::invalid_argument(std::string(schedule_context) +
                                  " table mode requires 'Values'.");
    }

    const std::string times_context =
        std::string(schedule_context) + ".Times";
    const std::string values_context =
        std::string(schedule_context) + ".Values";
    times_out = parseNumericArray(j_schedule["Times"], times_context.c_str());
    values_out =
        parseNumericArray(j_schedule["Values"], values_context.c_str());

    if (times_out.n_elem != values_out.n_elem) {
      throw std::invalid_argument(
          std::string(schedule_context) +
          " table mode requires 'Times' and 'Values' to have the same length.");
    }

    const std::string validation_context =
        std::string(schedule_context) + " table";
    validateStrictlyIncreasingTimes(times_out, validation_context.c_str());
  }

  void loadRateScheduleFromFile(const std::filesystem::path &path) {
    loadScheduleFromFile(path, time_at_which_injection_change_source_elm_,
                         mass_rates_source_elm_, "Injection rate schedule");
  }

  void loadRateScheduleFromTable(const json &j_schedule) {
    loadScheduleFromTable(j_schedule,
                          time_at_which_injection_change_source_elm_,
                          mass_rates_source_elm_, "Rate schedule");
  }

  void loadPressureScheduleFromFile(const std::filesystem::path &path) {
    loadScheduleFromFile(path, time_at_which_injection_change_source_elm_,
                         constant_pressures_source_elm_, "Pressure schedule");
  }

  void loadPressureScheduleFromTable(const json &j_schedule) {
    loadScheduleFromTable(j_schedule,
                          time_at_which_injection_change_source_elm_,
                          constant_pressures_source_elm_, "Pressure schedule");
  }

  void parseLegacyRateControl(const json &j_injection) {
    if (j_injection.count("Time at which injection change - Source Elem") == 1) {
      time_at_which_injection_change_source_elm_ = parseNumericArray(
          j_injection["Time at which injection change - Source Elem"],
          "Time at which injection change - Source Elem");
    } else {
      throw std::invalid_argument(
          "No Time at which injection change - Source Elem in input data!");
    }

    if (j_injection.count("Mass rate - Source Element") == 1) {
      mass_rates_source_elm_ = parseNumericArray(
          j_injection["Mass rate - Source Element"],
          "Mass rate - Source Element");
    } else {
      throw std::invalid_argument(
          "No Mass rate - Source Element in input data!");
    }

    if (time_at_which_injection_change_source_elm_.n_elem !=
        mass_rates_source_elm_.n_elem) {
      throw std::invalid_argument(
          "Legacy injection times and mass rates must have the same length.");
    }
    validateStrictlyIncreasingTimes(
        time_at_which_injection_change_source_elm_,
        "Time at which injection change - Source Elem");
  }

  static void parseScheduleOptions(const json &schedule,
                                   std::string &interpolation,
                                   std::string &before, std::string &after) {
    // Defaults differ between rate and pressure control. Keep them when
    // an option is omitted, and validate before the first time step.
    const auto read = [&](const char *key, std::string &value) {
      if (schedule.count(key) == 1) {
        value = normalizeKeyword(schedule.at(key).get<std::string>());
      }
    };
    read("Interpolation", interpolation);
    if (interpolation != "previous" && interpolation != "step" &&
        interpolation != "linear") {
      throw std::invalid_argument("Unsupported schedule interpolation: " +
                                  interpolation);
    }
    read("Extrapolation before first point", before);
    read("Extrapolation after last point", after);
  }

  void parseRateSchedule(const json &j_schedule,
                         const std::filesystem::path &input_file_path) {
    if (j_schedule.count("Mode") != 1) {
      throw std::invalid_argument("Rate schedule requires a 'Mode'.");
    }

    rate_schedule_mode_ =
        normalizeKeyword(j_schedule["Mode"].get<std::string>());
    parseScheduleOptions(j_schedule, interpolation_mode_,
                         extrapolation_before_first_point_,
                         extrapolation_after_last_point_);

    if (rate_schedule_mode_ == "constant") {
      if (j_schedule.count("Value") != 1 || !j_schedule["Value"].is_number()) {
        throw std::invalid_argument(
            "Rate schedule constant mode requires numeric 'Value'.");
      }
      mass_rates_source_elm_.set_size(1);
      mass_rates_source_elm_[0] = j_schedule["Value"].get<double>();
      time_at_which_injection_change_source_elm_.reset();
      return;
    }

    if (rate_schedule_mode_ == "table") {
      loadRateScheduleFromTable(j_schedule);
      return;
    }

    if (rate_schedule_mode_ == "file") {
      if (j_schedule.count("Path") != 1) {
        throw std::invalid_argument("Rate schedule file mode requires 'Path'.");
      }

      rate_schedule_path_ = j_schedule["Path"].get<std::string>();
      const auto resolved_path =
          resolveSchedulePath(input_file_path, rate_schedule_path_);
      loadRateScheduleFromFile(resolved_path);
      rate_schedule_path_ = resolved_path.lexically_normal().string();
      return;
    }

    throw std::invalid_argument("Unsupported rate schedule mode: " +
                                rate_schedule_mode_);
  }

  void parsePressureSchedule(const json &j_schedule,
                             const std::filesystem::path &input_file_path) {
    if (j_schedule.count("Mode") != 1) {
      throw std::invalid_argument("Pressure schedule requires a 'Mode'.");
    }

    pressure_schedule_mode_ =
        normalizeKeyword(j_schedule["Mode"].get<std::string>());
    parseScheduleOptions(j_schedule, pressure_interpolation_mode_,
                         pressure_extrapolation_before_first_point_,
                         pressure_extrapolation_after_last_point_);

    if (pressure_schedule_mode_ == "constant") {
      if (j_schedule.count("Value") != 1 || !j_schedule["Value"].is_number()) {
        throw std::invalid_argument(
            "Pressure schedule constant mode requires numeric 'Value'.");
      }
      constant_pressures_source_elm_.set_size(1);
      constant_pressures_source_elm_[0] = j_schedule["Value"].get<double>();
      time_at_which_injection_change_source_elm_.reset();
      return;
    }

    if (pressure_schedule_mode_ == "table") {
      loadPressureScheduleFromTable(j_schedule);
      return;
    }

    if (pressure_schedule_mode_ == "file") {
      if (j_schedule.count("Path") != 1) {
        throw std::invalid_argument(
            "Pressure schedule file mode requires 'Path'.");
      }

      pressure_schedule_path_ = j_schedule["Path"].get<std::string>();
      const auto resolved_path =
          resolveSchedulePath(input_file_path, pressure_schedule_path_);
      loadPressureScheduleFromFile(resolved_path);
      pressure_schedule_path_ = resolved_path.lexically_normal().string();
      return;
    }

    throw std::invalid_argument("Unsupported pressure schedule mode: " +
                                pressure_schedule_mode_);
  }

  static double interpolateScheduledValue(
      const double curr_time, const arma::vec &values, const arma::vec &times,
      const std::string &interpolation_mode,
      const std::string &extrapolation_before_first_point,
      const std::string &extrapolation_after_last_point) {
    if (values.n_elem == 0) {
      return 0.0;
    }

    if (values.n_elem == 1 || times.n_elem == 0) {
      return values[0];
    }

    const arma::uword last = times.n_elem - 1;
    const double first_time = times[0];
    const double last_time = times[last];

    if (curr_time < first_time) {
      return extrapolation_before_first_point == "zero" ? 0.0 : values[0];
    }
    if (curr_time > last_time) {
      return extrapolation_after_last_point == "zero" ? 0.0 : values[last];
    }
    if (curr_time == first_time) {
      return values[0];
    }
    if (curr_time == last_time) {
      return values[last];
    }

    const double *time_begin = times.memptr();
    const double *time_end = time_begin + times.n_elem;
    const double *upper = std::upper_bound(time_begin, time_end, curr_time);
    const arma::uword upper_index =
        static_cast<arma::uword>(upper - time_begin);
    const arma::uword lower_index = upper_index - 1;

    if (interpolation_mode == "previous" || interpolation_mode == "step") {
      return values[lower_index];
    }

    if (interpolation_mode != "linear") {
      throw std::invalid_argument("Unsupported schedule interpolation: " +
                                  interpolation_mode);
    }

    const double lower_time = times[lower_index];
    const double upper_time = times[upper_index];
    const double alpha = (curr_time - lower_time) / (upper_time - lower_time);
    return (1.0 - alpha) * values[lower_index] +
           alpha * values[upper_index];
  }

  double interpolateScheduledMassRate(const double curr_time) const {
    return interpolateScheduledValue(
        curr_time, mass_rates_source_elm_,
        time_at_which_injection_change_source_elm_, interpolation_mode_,
        extrapolation_before_first_point_,
        extrapolation_after_last_point_);
  }

  double legacyMassRateAt(const double curr_time) const {
    if (mass_rates_source_elm_.n_elem == 0 ||
        time_at_which_injection_change_source_elm_.n_elem == 0) {
      return 0.0;
    }

    arma::uword rate_index = 0;
    while (rate_index < time_at_which_injection_change_source_elm_.n_elem &&
           curr_time >=
               time_at_which_injection_change_source_elm_[rate_index]) {
      ++rate_index;
    }

    if (rate_index >= mass_rates_source_elm_.n_elem) {
      return 0.0;
    }

    return mass_rates_source_elm_[rate_index];
  }

  double piecewiseConstantPressureAt(const double curr_time) const {
    if (constant_pressures_source_elm_.n_elem == 0) {
      return 0.0;
    }
    if (constant_pressures_source_elm_.n_elem == 1 ||
        time_at_which_injection_change_source_elm_.n_elem == 0) {
      return constant_pressures_source_elm_[0];
    }

    if (curr_time < time_at_which_injection_change_source_elm_[0]) {
      return constant_pressures_source_elm_[0];
    }

    const double *time_begin =
        time_at_which_injection_change_source_elm_.memptr();
    const double *time_end = time_begin +
                             time_at_which_injection_change_source_elm_.n_elem;
    const double *upper =
        std::upper_bound(time_begin, time_end, curr_time);
    if (upper == time_begin) {
      return constant_pressures_source_elm_[0];
    }

    const arma::uword index = static_cast<arma::uword>(upper - time_begin - 1);
    return constant_pressures_source_elm_[std::min(
        index, constant_pressures_source_elm_.n_elem - 1)];
  }

  double interpolatedPressureAt(const double curr_time) const {
    return interpolateScheduledValue(
        curr_time, constant_pressures_source_elm_,
        time_at_which_injection_change_source_elm_,
        pressure_interpolation_mode_,
        pressure_extrapolation_before_first_point_,
        pressure_extrapolation_after_last_point_);
  }

  void parseLegacyPressureControl(const json &j_injection) {
    if (j_injection.count("Time at which injection change - Source Elem") ==
        1) {
      time_at_which_injection_change_source_elm_ = parseNumericArray(
          j_injection["Time at which injection change - Source Elem"],
          "Time at which injection change - Source Elem");
    } else {
      throw std::invalid_argument(
          "No Time at which injection change - Source Elem in input data!");
    }

    const json *pressure_values = findField(
        j_injection, {"Constant pressure - Source Element",
                      "Constant pressure source element",
                      "Constant overpressure - Source Element",
                      "Constant overpressure source element"});
    if (pressure_values != nullptr) {
      constant_pressures_source_elm_ = parseNumericArray(
          *pressure_values, "Constant pressure - Source Element");
    } else {
      throw std::invalid_argument(
          "No constant pressure - Source Element in input data!");
    }

    if (time_at_which_injection_change_source_elm_.n_elem !=
        constant_pressures_source_elm_.n_elem) {
      throw std::invalid_argument(
          "Legacy injection times and pressures must have the same length.");
    }
    validateStrictlyIncreasingTimes(
        time_at_which_injection_change_source_elm_,
        "Time at which injection change - Source Elem");
  }

 public:
  // Constructor
  Injection() = default;

  Injection(json &j_injection,
            const std::filesystem::path &input_file_path = {}) {
    if (j_injection.count("Type") == 1) {
      type_of_injection_ = j_injection["Type"].get<std::string>();
    } else {
      throw std::invalid_argument("No injection type in input data!");
    }

    if (j_injection.count("Source elements") == 1) {
      const json &j_source_elements = j_injection["Source elements"];
      if (!j_source_elements.is_array() || j_source_elements.empty()) {
        throw std::invalid_argument("Injection field 'Source elements' must be "
                                    "a non-empty array of element indices.");
      }
      source_elements_.set_size(j_source_elements.size());
      for (arma::uword i = 0; i < source_elements_.n_elem; ++i) {
        if (!j_source_elements[i].is_number_unsigned() &&
            !j_source_elements[i].is_number_integer()) {
          throw std::invalid_argument(
              "Injection field 'Source elements' must contain only "
              "non-negative integer indices.");
        }
        const auto source_index = j_source_elements[i].get<long long>();
        if (source_index < 0) {
          throw std::invalid_argument(
              "Injection field 'Source elements' must contain only "
              "non-negative integer indices.");
        }
        source_elements_[i] = static_cast<arma::uword>(source_index);
      }
      arma::uvec unique_source_elements = arma::unique(source_elements_);
      if (unique_source_elements.n_elem != source_elements_.n_elem) {
        throw std::invalid_argument("Injection field 'Source elements' "
                                    "contains duplicate element indices.");
      }
      source_element_ = source_elements_[0];
      if (j_injection.count("Source element") == 1 &&
          j_injection["Source element"].get<arma::uword>() != source_element_) {
        throw std::invalid_argument(
            "When both 'Source element' and 'Source elements' are provided, "
            "'Source element' must equal the first entry.");
      }
    } else if (j_injection.count("Source element") == 1) {
      source_element_ = j_injection["Source element"].get<arma::uword>();
      source_elements_.set_size(1);
      source_elements_[0] = source_element_;
    } else {
      throw std::invalid_argument(
          "No Source element or Source elements in input data!");
    }

    if (j_injection.count("Source weights") == 1) {
      const json &weights = j_injection["Source weights"];
      if (type_of_injection_ != "Rate control" || !weights.is_array() ||
          weights.size() != source_elements_.n_elem) {
        throw std::invalid_argument(
            "Source weights require rate control and one weight per source element");
      }
      source_weights_.set_size(weights.size());
      for (arma::uword i = 0; i < source_weights_.n_elem; ++i) {
        if (!weights[i].is_number()) {
          throw std::invalid_argument("Source weights must be numeric");
        }
        source_weights_[i] = weights[i].get<double>();
      }
      const double sum = arma::accu(source_weights_);
      if (!source_weights_.is_finite() || arma::any(source_weights_ < 0.0) ||
          !std::isfinite(sum) || sum <= 0.0) {
        throw std::invalid_argument("Source weights must be finite, nonnegative and nonzero in sum");
      }
      source_weights_ /= sum;
    }

    const json *max_pressure_value = findField(
        j_injection, {"max_p", "Max pressure", "Max Pressure"});
    if (max_pressure_value != nullptr) {
      if (!max_pressure_value->is_number()) {
        throw std::invalid_argument("Injection field 'max_p' must be numeric.");
      }
      has_max_pressure_ = true;
      max_pressure_ = max_pressure_value->get<double>();
    }
    if (has_max_pressure_ && source_elements_.n_elem != 1) {
      throw std::invalid_argument("A maximum-pressure cap supports exactly one "
                                  "injection source element.");
    }

    if (type_of_injection_ == "Rate control") {
      if (j_injection.count("Rate schedule") == 1) {
        parseRateSchedule(j_injection["Rate schedule"], input_file_path);
      } else {
        parseLegacyRateControl(j_injection);
      }
    } else if (type_of_injection_ == "Pressure control") {
      if (source_elements_.n_elem != 1) {
        throw std::invalid_argument("Pressure-controlled injection supports "
                                    "exactly one source element.");
      }
      const json *pressure_schedule =
          findField(j_injection, {"Pressure schedule", "PressureSchedule"});
      if (pressure_schedule != nullptr) {
        parsePressureSchedule(*pressure_schedule, input_file_path);
      } else {
        parseLegacyPressureControl(j_injection);
      }
    }
  }

  // Getter methods
  arma::vec getTimeAtWhichInjectionChangeSourceElem() const {
    return time_at_which_injection_change_source_elm_;
  };
  double getTimeAtWhichInjectionChangeSourceElem(arma::uword &i) const {
    return time_at_which_injection_change_source_elm_[i];
  };
  arma::uword getSourceElement1() const { return source_element_; };
  const arma::uvec &getSourceElements() const { return source_elements_; };
  arma::vec getMassRatesSourceElem() const {
    return mass_rates_source_elm_;
  };
  arma::vec getConstantPressuresSourceElem() const {
    return constant_pressures_source_elm_;
  };
  arma::vec getConstantOverpressuresSourceElem() const {
    return constant_pressures_source_elm_;
  };
  std::string getTypeOfInjection() const { return type_of_injection_; };
  bool hasMaxPressure() const { return has_max_pressure_; }
  double getMaxPressure() const { return max_pressure_; }
  bool isRateControl() const { return type_of_injection_ == "Rate control"; }
  bool isPressureControl() const {
    return type_of_injection_ == "Pressure control";
  }

  // Setter methods
  void setTimeAtWhichInjectionChangeSourceElem(arma::uword &i, double &time) {
    time_at_which_injection_change_source_elm_[i] = time;
  };
  void setMassRateSourceElem(arma::uword &i, double &mass_rate) {
    mass_rates_source_elm_[i] = mass_rate;
  };
  void setConstantPressureSourceElem(arma::uword &i, double &const_pressure) {
    constant_pressures_source_elm_[i] = const_pressure;
  };
  void setConstantOverpressureSourceElem(arma::uword &i, double &const_dp) {
    constant_pressures_source_elm_[i] = const_dp;
  };

  // Methods
  double massRateAt(const double curr_time) const {
    if (type_of_injection_ != "Rate control") {
      return 0.0;
    }

    if (rate_schedule_mode_ == "legacy") {
      return legacyMassRateAt(curr_time);
    }

    return interpolateScheduledMassRate(curr_time);
  }

  double targetPressureAt(const double curr_time) const {
    if (!isPressureControl()) {
      return 0.0;
    }
    if (pressure_schedule_mode_ != "legacy") {
      return interpolatedPressureAt(curr_time);
    }
    return piecewiseConstantPressureAt(curr_time);
  }

  // Exact mean mass rate [kg/s] for a finite interval. Split at every schedule
  // knot: midpoint quadrature is exact on each constant or linear segment and
  // is unaffected by the value assigned to a discontinuity itself.
  double averageMassRate(double start_time, double end_time) const {
    if (!std::isfinite(start_time) || !std::isfinite(end_time) ||
        !(end_time > start_time)) {
      throw std::invalid_argument("Injection averaging requires a finite positive interval");
    }
    double left = start_time;
    double mass = 0.0;
    for (const double knot : time_at_which_injection_change_source_elm_) {
      if (knot <= left || knot >= end_time) continue;
      mass += (knot - left) * massRateAt(left + 0.5 * (knot - left));
      left = knot;
    }
    mass += (end_time - left) * massRateAt(left + 0.5 * (end_time - left));
    return mass / (end_time - start_time);
  }

  arma::vec calculate_Q_vector(const EQSim::Mesh &Mesh,
                               const EQSim::FluidProperties &FluidProperties,
                               const double curr_time) const {
    return calculate_Q_vector_for_mass_rate(Mesh, FluidProperties,
                                            massRateAt(curr_time));
  }

  arma::vec calculate_average_Q_vector(
      const EQSim::Mesh &Mesh,
      const EQSim::FluidProperties &FluidProperties,
      double start_time, double end_time) const {
    return calculate_Q_vector_for_mass_rate(
        Mesh, FluidProperties, averageMassRate(start_time, end_time));
  }

  arma::vec calculate_Q_vector_for_mass_rate(
      const EQSim::Mesh &Mesh,
      const EQSim::FluidProperties &FluidProperties,
      const double mass_rate) const {
    arma::uword Nelts = Mesh.getNumberOfElts();
    arma::vec Q_vector(Nelts, arma::fill::zeros);

    // If the type of injection is rate control, then calculate the Q vector
    // with the proper mass rates, otherwise keep the Q vector null.
    if (type_of_injection_ == "Rate control") {
      if (mass_rate == 0.0) {
        return Q_vector;
      }

      double total_source_area = 0.0;
      for (const arma::uword source_index : source_elements_) {
        if (source_index >= Nelts) {
          throw std::out_of_range(
              "Injection source element index exceeds the fault mesh size");
        }
        total_source_area +=
            Mesh.getElementData(source_index).getAreaElt();
      }
      if (!(total_source_area > 0.0)) {
        throw std::runtime_error(
            "Injection source footprint has non-positive total area");
      }

      if (!source_weights_.empty()) {
        // Weights represent volume fractions, not areal fluxes. Dividing by
        // the receiving cell area preserves sum_i A_i*q_i = mass_rate/rho.
        for (arma::uword k = 0; k < source_elements_.n_elem; ++k) {
          const arma::uword i = source_elements_[k];
          const double area = Mesh.getElementData(i).getAreaElt();
          if (!(area > 0.0)) {
            throw std::runtime_error("Weighted source cell has non-positive area");
          }
          Q_vector[i] = (mass_rate / FluidProperties.getFluidDensity()) *
                        source_weights_[k] / area;
        }
        return Q_vector;
      }

      // Apply a uniform areal flux over the configured physical footprint.
      // The discrete source conserves the total volumetric rate exactly:
      //   sum_i Q_i A_i = mass_rate / fluid_density.
      const double areal_flux = mass_rate /
          (FluidProperties.getFluidDensity() * total_source_area);
      for (const arma::uword source_index : source_elements_) {
        Q_vector[source_index] = areal_flux;
      }
    }

    return Q_vector;
  }
};

}  // namespace EQSim

#endif  // INC_3DEQSIM_SRC_INJECTION_H
