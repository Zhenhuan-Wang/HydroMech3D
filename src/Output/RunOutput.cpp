#include "Output/RunOutput.h"

#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>

#include "Input/CaseInputLoader.h"
#include "Elasticity/ElasticOperator.h"
#include "Input/InputKeywords.h"
#include "Output/JsonFile.h"
#include "Parallel/MpiContext.h"
#include "Solution.h"

namespace EQSim {
namespace fs = std::filesystem;
namespace {

// Preserve the usual six decimals. Consecutive sub-microsecond snapshots
// may round to the same label. Use round-trip precision only on collision.
// The stored time in seconds always retains the original double.
std::string TimeLabel(double time, std::string &previous_rounded) {
  const std::string rounded = std::to_string(time);
  if (rounded != previous_rounded) {
    previous_rounded = rounded;
    return rounded;
  }
  std::ostringstream label;
  label << std::scientific
        << std::setprecision(std::numeric_limits<double>::max_digits10 - 1)
        << time;
  return label.str();
}

void RequireFreePath(const fs::path &path) {
  if (fs::exists(fs::symlink_status(path)))
    throw std::runtime_error("Output already exists: " + path.string() +
                             ". Choose a fresh Results path.");
}

}  // namespace

void PrepareRunOutput(const fs::path &directory, const std::string &base_name,
                      const NormalizedCaseInput &input,
                      const std::string &stage_file,
                      const std::string &observation_file,
                      const std::string &restart_file,
                      const std::string &checkpoint_file) {
  if (directory.empty() || base_name.empty() || base_name == "." ||
      base_name == ".." || fs::path(base_name).filename() != base_name) {
    throw std::invalid_argument(
        "Provide a nonempty Results path and a Base name without directories.");
  }
  if (parallel::MpiContext::isRoot()) {
    // A shared results root may contain the input, logs or a reusable matrix
    // cache. Never clear it or any run subdirectory, including on restart.
    for (const auto *name : {"output_json", "output_nc", "off_fault_stress"}) {
      const auto path = directory / name;
      const auto status = fs::symlink_status(path);
      if (fs::exists(status) && (!fs::is_directory(status) || !fs::is_empty(path)))
        throw std::runtime_error("Occupied output directory: " + path.string() +
                                 ". Choose a fresh Results path.");
    }

    std::map<fs::path, fs::path> copies;
    auto plan = [&](const fs::path &source, const fs::path &name = {}) {
      if (source.empty()) return;
      const auto target = directory / (name.empty() ? source.filename() : name);
      if (fs::exists(target) && fs::equivalent(source, target)) return;
      RequireFreePath(target);
      const auto result = copies.emplace(target, source);
      if (!result.second && !fs::equivalent(source, result.first->second))
        throw std::runtime_error("Multiple inputs map to " + target.string());
    };
    const auto resolved = directory / (base_name + "-in.json");
    if (input.split_format) {
      plan(stage_file, base_name + "-parameters.json");
      plan(restart_file, base_name + "-restart.json");
      RequireFreePath(resolved);
    } else {
      plan(stage_file);
      plan(restart_file);
    }
    plan(checkpoint_file);
    plan(observation_file);
    for (const auto &source : input.referenced_files) plan(source);
    if (input.split_format && copies.count(resolved))
      throw std::runtime_error("Input conflicts with " + resolved.string());

    fs::create_directories(directory / "output_json");
#ifdef USE_NETCDF
    fs::create_directories(directory / "output_nc");
#endif
    for (const auto &item : copies) fs::copy_file(item.second, item.first);
    if (input.split_format) WriteJsonFile(resolved, input.input, 2);
  }
  // Complete the single-writer preflight before any operator assembles.
  parallel::MpiContext::barrier();
}

RunOutput::RunOutput(SolutionRK45 &solution, const Mesh *observations)
    : solution_(solution), directory_(solution.getResPath()) {
  const auto &parameters = solution.getSolverParametersStructure();
  if (parameters.export_stress_every_i_time_steps_ <= 0) return;
  const auto &fault = solution.getMesh();
  if (fault.usesHalfSpaceKernel()) {
    std::cout << "Off-fault stress export requires full-space kernels.\n";
    return;
  }
  if (!observations) {
    std::cout << "Observation mesh not provided. Skipping off-fault stress export.\n";
    return;
  }
  if (NormalizeBackendToken(parameters.operator_backend) != "hmatrix") {
    throw std::invalid_argument("Observation-mesh stress export requires an H-matrix operator.");
  }
  if (parallel::MpiContext::isRoot())
    fs::create_directories(directory_ / "off_fault_stress");
  const auto &solid = solution.getSolidMatrixProperties();
  stress_ = std::make_unique<ExportBackgroundStress>(
      fault, *observations, solid.getYoungModulus(), solid.getPoissonRatio());
}

void RunOutput::acceptedStep(std::size_t step) {
  const auto &parameters = solution_.getSolverParametersStructure();
  if (step == 1 || step % parameters.export_current_solution_every_i_time_steps_ == 0)
    writeSolution(false);
  if (stress_ && step % parameters.export_stress_every_i_time_steps_ == 0)
    writeStress();
}

void RunOutput::writeSolution(bool final) {
  if (!parallel::MpiContext::isRoot()) return;
  const double time = solution_.getCurrentTime();
  const auto &base = solution_.getBaseFileName();
  const bool new_time = !wrote_solution_ || time != solution_time_;
#ifdef USE_NETCDF
  if (!wrote_solution_)
    solution_.initializeNetCDF((directory_ / "output_nc" / base).string());
  if (new_time) solution_.exportBaseSolutionToNetCDF(time);
  // Restarts read JSON, even when the last step has already gone to NetCDF.
  const bool write_json = final;
#else
  (void)final;
  const bool write_json = new_time;
#endif
  if (write_json) {
    auto filename = (directory_ / "output_json" /
        (base + "-Solution_at_time_" + TimeLabel(time, solution_label_))).string();
    bool include_background = true;
    auto state = solution_.createJsonObjectToExport(include_background);
    solution_.exportToJson(state, filename);
  }
  wrote_solution_ = true;
  solution_time_ = time;
}

void RunOutput::writeStress() {
  // Every rank enters this matvec. ExportBackgroundStress serializes on root.
  const double time = solution_.getCurrentTime();
  const auto filename = directory_ / "off_fault_stress" /
      ("stress_at_time_" + TimeLabel(time, stress_label_) + ".json");
  const auto &dds = solution_.getDDs();
  std::vector<double> slip(dds.begin(), dds.end());
  if (solution_.getSolverParametersStructure().problem_type == "shear_only") {
    MaskOpeningSourceDofsInPlace(slip);
  }
  stress_->ComputeAndExport(slip, filename.string(), time);
  wrote_stress_ = true;
  stress_time_ = time;
}

void RunOutput::finish() {
  writeSolution(true);
  if (stress_ && (!wrote_stress_ || stress_time_ != solution_.getCurrentTime()))
    writeStress();
#ifdef USE_NETCDF
  if (parallel::MpiContext::isRoot()) solution_.closeNetCDF();
#endif
}

}  // namespace EQSim
