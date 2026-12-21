#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>

#include "Output/ExportBackgroundStress.h"

namespace EQSim {

class SolutionRK45;
struct NormalizedCaseInput;

// Called on all ranks, before any solver output. The root alone prepares
// the run directory and records the original inputs and resolved parameters.
void PrepareRunOutput(const std::filesystem::path &directory,
                      const std::string &base_name,
                      const NormalizedCaseInput &input,
                      const std::string &stage_file,
                      const std::string &observation_file,
                      const std::string &restart_file,
                      const std::string &checkpoint_file);

// The solution and mesh outlive this writer. Only accepted states enter it.
class RunOutput {
 public:
  RunOutput(SolutionRK45 &solution, const Mesh *observations);
  void acceptedStep(std::size_t step);
  void finish();

 private:
  void writeSolution(bool final);
  void writeStress();

  SolutionRK45 &solution_;
  std::filesystem::path directory_;
  std::unique_ptr<ExportBackgroundStress> stress_;
  std::string solution_label_, stress_label_;
  double solution_time_{}, stress_time_{};
  bool wrote_solution_{false}, wrote_stress_{false};
};

}  // namespace EQSim
