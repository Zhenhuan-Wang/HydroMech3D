//
// Created by Federico Ciardo on 28.07.21. All rights reserved.
//

// Import from the project
#include "EQsolver.h"

#include "Input/CaseInputLoader.h"
#include "Input/InputKeywords.h"
#include "Output/RunOutput.h"
#include "Fault/FrictionProperties.h"
#include "Fault/FrictionBalance.h"
#include "Input/ImportJsonInputData.h"
#include "Fluid/Injection.h"
#include "Fault/PermeabilityProperties.h"
#include "RK45.h"
#include "TimeIntegration/RightHandSidesODEs.h"
#include "Solution.h"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <stdexcept>

namespace {
double g_shear_modulus = 0.0;
double g_shear_wave_speed = 0.0;
constexpr double kClassicSlipRateFloor = 1.0e-20;
constexpr double kPositiveSlipRateLogGuard = 1.0e-300;

struct RestartInput {
  json stage_input;
  json checkpoint;
  std::string stage_input_file;
  std::string checkpoint_file;
  bool has_time_step_override{false};
  double time_step_override{0.0};
};

const json *FindJsonField(const json &object,
                          std::initializer_list<const char *> keys) {
  if (!object.is_object()) {
    return nullptr;
  }
  for (const char *key : keys) {
    auto it = object.find(key);
    if (it != object.end()) {
      return &(*it);
    }
  }
  return nullptr;
}

std::filesystem::path ResolveRelativeToFile(const std::string &path_string,
                                            const std::string &base_file) {
  std::filesystem::path path(path_string);
  if (path.is_absolute()) {
    return path;
  }
  const std::filesystem::path base_path(base_file);
  const std::filesystem::path parent = base_path.parent_path();
  if (!parent.empty()) {
    return parent / path;
  }
  return std::filesystem::current_path() / path;
}

json ReadJsonFile(const std::filesystem::path &path,
                  const char *description) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error(std::string("Could not open ") + description +
                             ": " + path.string());
  }
  json parsed;
  input >> parsed;
  return parsed;
}

std::string RequiredStringField(const json &object,
                                std::initializer_list<const char *> keys,
                                const char *description) {
  const json *field = FindJsonField(object, keys);
  if (field == nullptr || !field->is_string()) {
    throw std::runtime_error(std::string("Restart manifest requires string field '") +
                             description + "'.");
  }
  return field->get<std::string>();
}

double RequiredDoubleField(const json &object,
                           std::initializer_list<const char *> keys,
                           const char *description) {
  const json *field = FindJsonField(object, keys);
  if (field == nullptr || !field->is_number()) {
    throw std::runtime_error(std::string("Restart checkpoint requires numeric field '") +
                             description + "'.");
  }
  const double value = field->get<double>();
  if (!std::isfinite(value)) {
    throw std::runtime_error(std::string("Restart checkpoint field '") +
                             description + "' must be finite.");
  }
  return value;
}

arma::vec RequiredVectorField(const json &object,
                              std::initializer_list<const char *> keys,
                              const char *description,
                              arma::uword expected_size) {
  const json *field = FindJsonField(object, keys);
  if (field == nullptr || !field->is_array()) {
    throw std::runtime_error(std::string("Restart checkpoint requires array field '") +
                             description + "'.");
  }
  if (field->size() != expected_size) {
    throw std::runtime_error(std::string("Restart checkpoint field '") +
                             description + "' has " +
                             std::to_string(field->size()) +
                             " entries, expected " +
                             std::to_string(expected_size) + ".");
  }
  arma::vec values(expected_size, arma::fill::zeros);
  for (arma::uword i = 0; i < expected_size; ++i) {
    if (!(*field)[i].is_number()) {
      throw std::runtime_error(std::string("Restart checkpoint field '") +
                               description +
                               "' contains a non-numeric value.");
    }
    values[i] = (*field)[i].get<double>();
    if (!std::isfinite(values[i])) {
      throw std::runtime_error(std::string("Restart checkpoint field '") +
                               description +
                               "' contains a non-finite value.");
    }
  }
  return values;
}

RestartInput LoadRestartInput(const json &restart_manifest,
                              const std::string &restart_manifest_file) {
  const json *restart_block =
      FindJsonField(restart_manifest, {"Restart", "restart"});
  if (restart_block == nullptr) {
    restart_block = &restart_manifest;
  }
  if (!restart_block->is_object()) {
    throw std::runtime_error("Restart manifest must be a JSON object.");
  }

  RestartInput restart;
  const std::string stage_input =
      RequiredStringField(*restart_block,
                          {"Input file", "Input File", "InputFile",
                           "Stage input file", "Stage Input File"},
                          "Input file");
  const std::string checkpoint =
      RequiredStringField(*restart_block,
                          {"Checkpoint file", "Checkpoint File",
                           "CheckpointFile", "Restart file",
                           "Restart File"},
                          "Checkpoint file");

  restart.stage_input_file =
      ResolveRelativeToFile(stage_input, restart_manifest_file).string();
  restart.checkpoint_file =
      ResolveRelativeToFile(checkpoint, restart_manifest_file).string();
  restart.stage_input =
      ReadJsonFile(restart.stage_input_file, "restart stage input file");
  restart.checkpoint =
      ReadJsonFile(restart.checkpoint_file, "restart checkpoint file");

  const json *time_step_field =
      FindJsonField(*restart_block, {"Time step", "Time Step", "TimeStep"});
  if (time_step_field != nullptr) {
    if (!time_step_field->is_number()) {
      throw std::runtime_error(
          "Restart manifest field 'Time step' must be numeric.");
    }
    restart.time_step_override = time_step_field->get<double>();
    if (!std::isfinite(restart.time_step_override) ||
        restart.time_step_override <= 0.0) {
      throw std::runtime_error(
          "Restart manifest field 'Time step' must be positive and finite.");
    }
    restart.has_time_step_override = true;
  }

  return restart;
}

void ApplyRestartCheckpoint(const json &checkpoint, const EQSim::Mesh &mesh,
                            const EQSim::SolverParameters &solver_parameters,
                            const RestartInput &restart_input,
                            double &current_time, double &time_step,
                            arma::vec &DDs, arma::vec &DDs_rates,
                            arma::vec &state_variables,
                            arma::vec &plastic_fault_porosity,
                            arma::vec &fault_hydraulic_aperture,
                            arma::vec &pressure,
                            arma::vec &poroelastic_pressure,
                            arma::vec &total_tractions,
                            arma::vec &off_fault_poroelastic_tractions) {
  const arma::uword Nelts = mesh.getNumberOfElts();
  const json *number_of_elements =
      FindJsonField(checkpoint, {"Number of elements", "Number of Elements",
                                 "Nelts"});
  if (number_of_elements != nullptr) {
    if (!number_of_elements->is_number_unsigned() &&
        !number_of_elements->is_number_integer()) {
      throw std::runtime_error(
          "Restart checkpoint field 'Number of elements' must be an integer.");
    }
    const arma::uword checkpoint_nelts =
        number_of_elements->get<arma::uword>();
    if (checkpoint_nelts != Nelts) {
      throw std::runtime_error(
          "Restart checkpoint element count does not match the active mesh.");
    }
  }
  const json *checkpoint_mesh = FindJsonField(checkpoint, {"Mesh", "mesh"});
  if (checkpoint_mesh != nullptr && checkpoint_mesh->is_object()) {
    const json *problem =
        FindJsonField(*checkpoint_mesh, {"Problem", "problem"});
    if (problem != nullptr &&
        (!problem->is_string() ||
         EQSim::NormalizeMeshProblemToken(problem->get<std::string>()) !=
             mesh.getProblemTag())) {
      throw std::runtime_error(
          "Restart checkpoint mesh problem does not match the active mesh. "
          "Expected '" + mesh.getProblemTag() + "'.");
    }
    const json *kernel_domain =
        FindJsonField(*checkpoint_mesh,
                      {"Kernel domain", "Kernel Domain", "kernel_domain"});
    if (kernel_domain != nullptr && kernel_domain->is_string() &&
        kernel_domain->get<std::string>() != mesh.getKernelDomainTag()) {
      throw std::runtime_error(
          "Restart checkpoint kernel domain does not match the active mesh.");
    }
    const json *interpolation_order =
        FindJsonField(*checkpoint_mesh,
                      {"Interpolation order", "Interpolation Order"});
    if (interpolation_order != nullptr && interpolation_order->is_number() &&
        interpolation_order->get<arma::uword>() !=
            mesh.getInterpolationOrder()) {
      throw std::runtime_error(
          "Restart checkpoint interpolation order does not match the active mesh.");
    }
  }

  current_time =
      RequiredDoubleField(checkpoint, {"Current Time", "Current time"},
                          "Current Time");
  time_step =
      RequiredDoubleField(checkpoint, {"Time step", "Time Step"}, "Time step");
  if (restart_input.has_time_step_override) {
    time_step = restart_input.time_step_override;
  }
  if (time_step <= 0.0) {
    throw std::runtime_error("Restart time step must be positive.");
  }
  if (current_time >= solver_parameters.maximum_time) {
    throw std::runtime_error(
        "Restart checkpoint Current Time must be less than Maximum time.");
  }

  const arma::vec slip1 =
      RequiredVectorField(checkpoint, {"Slip1", "Slip 1"}, "Slip1", Nelts);
  const arma::vec slip2 =
      RequiredVectorField(checkpoint, {"Slip2", "Slip 2"}, "Slip2", Nelts);
  const arma::vec opening_displacement =
      RequiredVectorField(checkpoint,
                          {"Cumul. increment of opening",
                           "Cumulative increment of opening"},
                          "Cumul. increment of opening", Nelts);
  const arma::vec slip_rate1 =
      RequiredVectorField(checkpoint, {"Slip_Rate1", "Slip Rate1",
                                       "Slip rate 1"},
                          "Slip_Rate1", Nelts);
  const arma::vec slip_rate2 =
      RequiredVectorField(checkpoint, {"Slip_Rate2", "Slip Rate2",
                                       "Slip rate 2"},
                          "Slip_Rate2", Nelts);

  DDs.set_size(3 * Nelts);
  DDs_rates.set_size(3 * Nelts);
  for (arma::uword i = 0; i < Nelts; ++i) {
    DDs[3 * i] = slip1[i];
    DDs[3 * i + 1] = slip2[i];
    DDs[3 * i + 2] = opening_displacement[i];
    DDs_rates[3 * i] = slip_rate1[i];
    DDs_rates[3 * i + 1] = slip_rate2[i];
    DDs_rates[3 * i + 2] = 0.0;
  }

  state_variables =
      RequiredVectorField(checkpoint, {"State variable", "State Variable"},
                          "State variable", Nelts);
  plastic_fault_porosity =
      RequiredVectorField(checkpoint,
                          {"Plastic fault porosity",
                           "Plastic Fault Porosity"},
                          "Plastic fault porosity", Nelts);
  fault_hydraulic_aperture =
      RequiredVectorField(checkpoint, {"Opening", "Fault hydraulic aperture",
                                       "Fault Hydraulic Aperture"},
                          "Opening", Nelts);
  pressure =
      RequiredVectorField(checkpoint, {"Pressure"}, "Pressure", Nelts);
  poroelastic_pressure =
      RequiredVectorField(checkpoint,
                          {"Poroelastic pressure", "Poroelastic Pressure"},
                          "Poroelastic pressure", Nelts);

  if (FindJsonField(checkpoint, {"Fluid temperature", "Fluid Temperature"})) {
    throw std::invalid_argument(
        "This release cannot restart a geothermal flow checkpoint.");
  }

  if (FindJsonField(checkpoint, {"Thermal temperature modes",
                                 "Thermal pressure modes",
                                 "Thermal core temperature",
                                 "Thermal pressure"})) {
    throw std::invalid_argument(
        "This release cannot restart a thermal pressurization checkpoint.");
  }

  const arma::vec tau1 =
      RequiredVectorField(checkpoint, {"Tau1"}, "Tau1", Nelts);
  const arma::vec tau2 =
      RequiredVectorField(checkpoint, {"Tau2"}, "Tau2", Nelts);
  const arma::vec sigma_n =
      RequiredVectorField(checkpoint, {"SigmaN", "Sigma N"}, "SigmaN", Nelts);
  total_tractions.set_size(3 * Nelts);
  for (arma::uword i = 0; i < Nelts; ++i) {
    total_tractions[3 * i] = tau1[i];
    total_tractions[3 * i + 1] = tau2[i];
    total_tractions[3 * i + 2] = sigma_n[i];
  }

  // Older checkpoints may omit this decomposition. Reconstruct it only when
  // all three components are absent; a partial or malformed state is an error.
  off_fault_poroelastic_tractions.reset();
  if (FindJsonField(checkpoint, {"Off-fault poroelastic tau1",
                                 "Off-fault poroelastic tau2",
                                 "Off-fault poroelastic sigma_n"}) != nullptr) {
    const arma::vec off_fault_tau1 = RequiredVectorField(
        checkpoint, {"Off-fault poroelastic tau1"},
        "Off-fault poroelastic tau1", Nelts);
    const arma::vec off_fault_tau2 = RequiredVectorField(
        checkpoint, {"Off-fault poroelastic tau2"},
        "Off-fault poroelastic tau2", Nelts);
    const arma::vec off_fault_sigma_n = RequiredVectorField(
        checkpoint, {"Off-fault poroelastic sigma_n"},
        "Off-fault poroelastic sigma_n", Nelts);
    off_fault_poroelastic_tractions.set_size(3 * Nelts);
    for (arma::uword i = 0; i < Nelts; ++i) {
      off_fault_poroelastic_tractions[3 * i] = off_fault_tau1[i];
      off_fault_poroelastic_tractions[3 * i + 1] = off_fault_tau2[i];
      off_fault_poroelastic_tractions[3 * i + 2] = off_fault_sigma_n[i];
    }
  }
}

long double ComputeClassicRateAndStateFrictionCoefficient(
    const double ref_slip_velocity, const double a_value, const double b_value,
    const double theta, const double dc, const double ref_fric_coeff,
    const double slip_rate) {
  return ref_fric_coeff +
         (a_value * std::log(slip_rate / ref_slip_velocity)) +
         (b_value * std::log((theta * ref_slip_velocity) / dc));
}

long double ComputeRegularizedRateAndStateLogSinhArgument(
    const double ref_slip_velocity, const double a_value, const double b_value,
    const double theta, const double dc, const double ref_fric_coeff,
    const double slip_rate) {
  const long double state_term =
      ref_fric_coeff +
      (b_value * std::log((static_cast<long double>(theta) * ref_slip_velocity) /
                          dc));
  return std::log(slip_rate / (2.0L * ref_slip_velocity)) +
         (state_term / a_value);
}

long double ComputeRegularizedRateAndStateFrictionCoefficient(
    const double ref_slip_velocity, const double a_value, const double b_value,
    const double theta, const double dc, const double ref_fric_coeff,
    const double slip_rate) {
  const long double log_sinh_argument =
      ComputeRegularizedRateAndStateLogSinhArgument(
          ref_slip_velocity, a_value, b_value, theta, dc, ref_fric_coeff,
          slip_rate);
  if (log_sinh_argument > 20.0L) {
    return ComputeClassicRateAndStateFrictionCoefficient(
        ref_slip_velocity, a_value, b_value, theta, dc, ref_fric_coeff,
        slip_rate);
  }

  const long double sinh_argument = std::exp(log_sinh_argument);
  return a_value * std::asinh(sinh_argument);
}

long double ComputeRegularizedRateAndStateFactor(
    const double ref_slip_velocity, const double a_value, const double b_value,
    const double theta, const double dc, const double ref_fric_coeff,
    const double slip_rate) {
  const long double log_sinh_argument =
      ComputeRegularizedRateAndStateLogSinhArgument(
          ref_slip_velocity, a_value, b_value, theta, dc, ref_fric_coeff,
          slip_rate);
  if (log_sinh_argument > 20.0L) {
    return 1.0L;
  }

  const long double sinh_argument = std::exp(log_sinh_argument);
  return sinh_argument /
         std::sqrt(1.0L + (sinh_argument * sinh_argument));
}

}

namespace EQSim {

double pressure_rhs(double &diffusion_term, double &fluid_compress,
                    double &hydraulic_aperture, double &void_compress,
                    double &porosity, double &Q);

double state_rhs(double &theta, double &dc, double &slip_rate);

long double slip_rate_rhs(double &ref_slip_velocity, double &a_value,
                          double &b_value, double &theta, double &dc,
                          double &ref_fric_coeff, double &sigma_n,
                          double &sigma_n_rate, double &p,
                          double &slip_rate, double &GtimesSlipRate,
                          double &fluid_compress,
                          double &hydraulic_aperture, double &void_compress,
                          double &porosity, double &diffusion_term, double &Q,
                          double &loading_rate, int &friction_law_mode);

///////////////////////////////////////////////////////////////////////////////

//                     EARTHQUAKE SOLVER

///////////////////////////////////////////////////////////////////////////////
void EQsolver(json &js, bool &checkRestart, const std::string &inputFileName,
              const std::string &obsMeshFileName,
              const FluidBackendFactory &make_fluid_backend,
              bool check_input_only) {
  ///////////// IMPORT INPUT DATA FROM JSON CONFIG FILE /////////////

  RestartInput restart_input;
  json active_input = js;
  std::string active_input_file = inputFileName;
  if (checkRestart) {
    restart_input = LoadRestartInput(js, inputFileName);
    active_input = restart_input.stage_input;
    active_input_file = restart_input.stage_input_file;
    std::cout << "Restarting from checkpoint: "
              << restart_input.checkpoint_file << std::endl;
    std::cout << "Restart stage input: " << active_input_file << std::endl;
  }

  const EQSim::NormalizedCaseInput normalized_case =
      EQSim::NormalizeCaseInput(active_input, active_input_file);
  active_input = normalized_case.input;
  if (normalized_case.split_format) {
    std::cout << "Loaded split input with external Gmsh mesh";
    if (normalized_case.referenced_files.size() > 1) {
      std::cout << " and element-wise data";
    }
    std::cout << "." << std::endl;
  }

  std::string solver_description, basefilename, date, program_name, res_path;
  json j_injection, j_mesh, j_model_params, j_solver_params,
      j_fluid_params, j_fault_insitu_params,
      j_initial_conditions, j_rock_properties, j_fault_properties, j_fluid_flow,
      j_friction_properties, j_permeability_properties;
  bool parse_as_new_analysis = false;

  /// IMPORT: #1 layer keystrings
  EQSim::ImportFirstLayerJsonInput(active_input, parse_as_new_analysis,
                                   solver_description, basefilename, date,
                                   program_name, res_path, j_mesh,
                                   j_model_params, j_solver_params);

  /// IMPORT: #2 layer keystrings
  EQSim::ImportSecondLayerJsonInput(
      j_model_params, parse_as_new_analysis, j_injection, j_fluid_params,
      j_fault_properties, j_fault_insitu_params,
      j_initial_conditions, j_rock_properties, j_fluid_flow);

  /// IMPORT: #3 layer keystrings
  EQSim::ImportThirdLayerJsonInput(
      parse_as_new_analysis, j_fault_properties, j_friction_properties,
      j_permeability_properties);
  std::cout<<"All three layers are imported"<<std::endl;

  EQSim::FluidFlowProperties FluidFlowProperties =
      LoadFluidFlowProperties(j_fluid_flow);

  EQSim::SolidMatrixProperties SolidMatrixProperties = LoadMatrixProperties(j_rock_properties);
  g_shear_modulus = SolidMatrixProperties.getShearModulus();
  g_shear_wave_speed = SolidMatrixProperties.getShearWaveSpeed();

  EQSim::Mesh Mesh = LoadMeshData(j_mesh);
  // Loaded after the mesh: fluid compressibility may be prescribed
  // element-wise, so the element count is needed to validate/expand it.
  EQSim::FluidProperties FluidProperties =
      LoadFluidProperties(j_fluid_params, Mesh.getNumberOfElts());
  EQSim::Mesh observation_mesh;
  bool has_observation_mesh = false;
  if (!obsMeshFileName.empty()) {
    std::ifstream obs_stream(obsMeshFileName);
    if (!obs_stream) {
      throw std::runtime_error("Could not open observation mesh file: " +
                               obsMeshFileName);
    }
    json obs_json;
    obs_stream >> obs_json;
    json obs_mesh_json;
    if (obs_json.count("Mesh") == 1) {
      obs_mesh_json = obs_json["Mesh"];
      if (obs_mesh_json.count("Problem") != 1 &&
          obs_mesh_json.count("problem") != 1) {
        if (obs_json.count("Problem") == 1) {
          obs_mesh_json["Problem"] = obs_json["Problem"];
        } else if (obs_json.count("problem") == 1) {
          obs_mesh_json["Problem"] = obs_json["problem"];
        }
      }
    } else {
      obs_mesh_json = obs_json;
    }
    observation_mesh = LoadMeshData(obs_mesh_json);
    if (observation_mesh.getElementType() != Mesh.getElementType()) {
      throw std::invalid_argument(
          "Observation mesh element type mismatch. Fault mesh is " +
          Mesh.getProblemTag() + " while observation mesh is " +
          observation_mesh.getProblemTag() + ".");
    }
    has_observation_mesh = true;
  }

  EQSim::FaultProperties FaultProperties = LoadFaultProperties(
      Mesh, j_fault_properties, j_friction_properties,
      j_permeability_properties, j_initial_conditions);

  EQSim::FaultInSituStress FaultInSituStresses =
      LoadFaultInSituStressComponents(j_fault_insitu_params, Mesh);

  arma::vec insitu_tractions =
      FaultInSituStresses.AllInSituTractions(Mesh);
  // Bulk-source modes locate the well with Fluid flow.Injection point. Keep a
  // harmless internal index for the shared Injection representation instead of
  // requiring users to specify an unused fault element.
  if (j_injection.count("Source element") != 1 &&
      FluidFlowProperties.usesBulkPressureField()) {
    j_injection["Source element"] = 0;
  }
  EQSim::Injection Injection(j_injection, active_input_file);

  EQSim::FrictionProperties *fric_coeff_properties =
      FaultProperties.getFrictionProperties();

  EQSim::PermeabilityProperties *permeability_properties =
      FaultProperties.getPermeabilityProperties();

  EQSim::SolverParameters solver_parameters =
      LoadSolverParameters(j_solver_params);
  if (!solver_parameters.hmatrix_matrix_directory.empty()) {
    solver_parameters.hmatrix_matrix_directory =
        ResolveRelativeToFile(solver_parameters.hmatrix_matrix_directory,
                              active_input_file)
            .lexically_normal()
            .string();
  }

  std::cout<<"Initializing started"<<std::endl;

  // Initialization
  double current_time = solver_parameters.initial_time;
  double time_Step = solver_parameters.time_Step;
  double loading_rate = solver_parameters.loading_rate;
  arma::vec initial_DDs = FaultProperties.getInitialDDs();
  arma::vec initial_DDs_rates = FaultProperties.getInitialDDsRates();
  arma::vec initial_state_variables =
      FaultProperties.getInitialStateVariables();
  arma::vec initial_plastic_fault_porosity(Mesh.getNumberOfElts(), arma::fill::zeros);
  arma::vec raw_initial_plastic_fault_porosity =
      FaultProperties.getInitialPlasticFaultPorosity();
  if (raw_initial_plastic_fault_porosity.n_elem == 1) {
    for (arma::uword I = 0; I < initial_plastic_fault_porosity.n_elem; ++I) {
      initial_plastic_fault_porosity[I] = raw_initial_plastic_fault_porosity[0];
    }
  } else if (raw_initial_plastic_fault_porosity.n_elem ==
             initial_plastic_fault_porosity.n_elem) {
    initial_plastic_fault_porosity = raw_initial_plastic_fault_porosity;
  } else {
    throw std::runtime_error(
        "Initial plastic porosity must contain 1 value or one value per element.");
  }
  arma::vec initial_fault_hydraulic_aperture(Mesh.getNumberOfElts(),
                                                     arma::fill::zeros);

  for (arma::uword I = 0; I < initial_fault_hydraulic_aperture.n_elem; ++I) {
    initial_fault_hydraulic_aperture[I] =
        FaultProperties.getInitialFaultHydraulicAperture(0);
  }
  arma::vec ambient_pressure =
      FaultProperties.getAmbientPressureDistribution();
  arma::vec current_pressure = ambient_pressure;
  insitu_tractions += FaultProperties.getShearTractionCorrections();
  arma::vec total_tractions = insitu_tractions;
  arma::vec off_fault_poroelastic_tractions;
  arma::vec poroelastic_pressure(Mesh.getNumberOfElts(), arma::fill::zeros);

  if (checkRestart) {
    ApplyRestartCheckpoint(restart_input.checkpoint, Mesh, solver_parameters,
                           restart_input, current_time, time_Step,
                           initial_DDs, initial_DDs_rates,
                           initial_state_variables,
                           initial_plastic_fault_porosity,
                           initial_fault_hydraulic_aperture, current_pressure,
                           poroelastic_pressure, total_tractions,
                           off_fault_poroelastic_tractions);
    std::cout << "Restart state loaded at t=" << current_time
              << " s with dt=" << time_Step << " s" << std::endl;
  }

  // On restart the manifest or checkpoint supplies the actual step.
  if (!std::isfinite(time_Step) || time_Step <= 0.0) {
    throw std::invalid_argument("Time step must be positive and finite.");
  }
  // Read and validate the same inputs as a real run, including external
  // fields and checkpoint dimensions. No operator assembly or output here.
  if (check_input_only) {
    std::cout << "Input loaded: " << Mesh.getNumberOfElts()
              << " elements, operator " << solver_parameters.operator_backend
              << ", t=" << current_time << " s, dt=" << time_Step
              << " s. No simulation started." << std::endl;
    return;
  }

  arma::imat neigh_elts = Mesh.getNeighbourElements_NonUniformMesh();
  EQSim::SolutionRK45 SolutionObj(
      current_time, time_Step, solver_parameters, FluidProperties,
      SolidMatrixProperties, insitu_tractions, total_tractions, initial_DDs,
      initial_DDs_rates, initial_state_variables,
      initial_plastic_fault_porosity, initial_fault_hydraulic_aperture,
      ambient_pressure, current_pressure, Injection, FaultProperties, Mesh,
      fric_coeff_properties, permeability_properties,
      res_path, basefilename, neigh_elts,
      FluidFlowProperties);
  if (checkRestart) {
    SolutionObj.setPoroelasticPressure(poroelastic_pressure);
    SolutionObj.setOffFaultPoroelasticTractions(off_fault_poroelastic_tractions);
  }

  EQSim::RightHandSideODEs RightHandSides(pressure_rhs, state_rhs,
                                          slip_rate_rhs);
  std::cout<<"RightHandSideODEs prepared"<<std::endl;

  EQSim::RK45 rk45(&RightHandSides, SolutionObj,
                   has_observation_mesh ? &observation_mesh : nullptr,
                   make_fluid_backend);
  std::cout<<"Initialization complete start to solve"<<std::endl;

  PrepareRunOutput(res_path, basefilename, normalized_case, active_input_file,
                   obsMeshFileName, checkRestart ? inputFileName : "",
                   restart_input.checkpoint_file);

  const auto simulation_start = std::chrono::steady_clock::now();
  rk45.Solve(checkRestart);
  const auto simulation_end = std::chrono::steady_clock::now();
  const double simulation_seconds =
      std::chrono::duration<double>(simulation_end - simulation_start).count();
  std::cout << "Total simulation time: " << simulation_seconds << " s ("
            << simulation_seconds / 60.0 << " min)" << std::endl;
  std::cout<<"RK45 solved"<<std::endl;
}

double pressure_rhs(double &diffusion_term, double &fluid_compress,
                    double &hydraulic_aperture, double &void_compress,
                    double &porosity, double &Q) {
  double beta = porosity * (fluid_compress + void_compress);
  return diffusion_term + (Q / (hydraulic_aperture * beta));
}

double state_rhs(double &theta, double &dc, double &slip_rate) {
  double omega = (std::abs(slip_rate) * theta) / dc;
  //return -1. * omega * log(omega); // Slip law
  return 1 - omega; // Aging law
}

long double slip_rate_rhs(double &ref_slip_velocity, double &a_value,
                          double &b_value, double &theta, double &dc,
                          double &ref_fric_coeff, double &sigma_n,
                          double &sigma_n_rate, double &p,
                          double &slip_rate, double &GtimesSlipRate,
                          double &fluid_compress,
                          double &hydraulic_aperture, double &void_compress,
                          double &porosity, double &diffusion_term, double &Q,
                          double &loading_rate, int &friction_law_mode) {
  if (friction_law_mode == EQSim::kClassicRateAndState) {
    slip_rate = std::max(slip_rate, kClassicSlipRateFloor);
  } else if (friction_law_mode == EQSim::kClassicRateAndStateNoFloor) {
    slip_rate = std::max(slip_rate, kPositiveSlipRateLogGuard);
  }
  double eta = g_shear_modulus / (2.0 * g_shear_wave_speed);
  double beta = porosity * (fluid_compress + void_compress);
  double omega = (std::abs(slip_rate) * theta) / dc;
  // double thetadot = -1. * omega * log(omega);
  double thetadot = 1 - omega;
  double pdot = diffusion_term + (Q / (hydraulic_aperture * beta));

  long double fric_coeff = 0.0L;
  long double rate_and_state_factor = 1.0L;
  long double zero_velocity_factor = 0.0L;
  if (friction_law_mode == EQSim::kClassicRateAndState ||
      friction_law_mode == EQSim::kClassicRateAndStateNoFloor) {
    fric_coeff = ComputeClassicRateAndStateFrictionCoefficient(
        ref_slip_velocity, a_value, b_value, theta, dc, ref_fric_coeff,
        slip_rate);
  } else if (friction_law_mode == EQSim::kRegularizedRateAndState) {
    fric_coeff = ComputeRegularizedRateAndStateFrictionCoefficient(
        ref_slip_velocity, a_value, b_value, theta, dc, ref_fric_coeff,
        slip_rate);
    rate_and_state_factor = ComputeRegularizedRateAndStateFactor(
        ref_slip_velocity, a_value, b_value, theta, dc, ref_fric_coeff,
        slip_rate);
    if (slip_rate == 0.0) {
      const long double state_term =
          ref_fric_coeff +
          (b_value *
           std::log((static_cast<long double>(theta) * ref_slip_velocity) / dc));
      zero_velocity_factor =
          (static_cast<long double>(a_value) /
           (2.0L * static_cast<long double>(ref_slip_velocity))) *
          std::exp(state_term / a_value);
    }
  } else {
    std::cout << "Rate and state friction formulation control is not valid!"
              << std::endl;
    std::abort();
  }
  const long double sigma_eff = sigma_n - p;
  const long double friction_slip_rate_derivative =
      slip_rate == 0.0
          ? zero_velocity_factor
          : (a_value / std::abs(slip_rate)) * rate_and_state_factor;
  const long double friction_state_derivative =
      (b_value / theta) * rate_and_state_factor;
  const double shear_traction_rate = -GtimesSlipRate;
  const long double dSlipRate_dt =
      EQSim::ComputeSlipRateFromDifferentiatedForceBalance(
          fric_coeff, friction_slip_rate_derivative,
          friction_state_derivative, sigma_eff, thetadot,
          shear_traction_rate, sigma_n_rate, pdot, eta);
  // dSlipRate_dt += loading_rate;
  return dSlipRate_dt;
}

}  // namespace EQSim
