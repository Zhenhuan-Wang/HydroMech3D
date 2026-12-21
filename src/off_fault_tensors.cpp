#include "Output/OffFaultTensorPostprocessor.h"

#include <exception>
#include <iostream>
#include <string>

namespace {

void PrintUsage() {
  std::cout
      << "Usage:\n"
      << "  HydroMech3D_offfault --results RESULT_DIR --obs OBS_MESH.json "
         "[options]\n\n"
      << "Options:\n"
      << "  --input FILE       Source input JSON copied in the result folder.\n"
      << "  --time VALUE       final, all, index:N, or time:T. Default: final.\n"
      << "  --backend VALUE    direct, hmatrix, or auto. "
         "Default: direct.\n"
      << "  --hmat-leaf N      H-matrix leaf size. Default: 64.\n"
      << "  --hmat-eta VALUE   H-matrix admissibility eta. Default: 3.\n"
      << "  --hmat-eps VALUE   H-matrix ACA tolerance. Default: 1e-4.\n"
      << "  --hmat-threads N   H-matrix threads. Default: OMP max.\n"
      << "  --output FILE      Output .json or .nc file. Default is under "
         "RESULT_DIR/off_fault_tensors/.\n"
      << "  --help            Show this message.\n";
}

}  // namespace

int main(int argc, char **argv) {
  EQSim::OffFaultTensorPostprocessorOptions options;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      PrintUsage();
      return 0;
    }
    auto require_value = [&](const char *flag) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error(std::string("Missing value for ") + flag);
      }
      return argv[++i];
    };

    if (arg == "--results") {
      options.results_path = require_value("--results");
    } else if (arg == "--obs") {
      options.observation_mesh_file = require_value("--obs");
    } else if (arg == "--input") {
      options.input_file = require_value("--input");
    } else if (arg == "--time") {
      options.time_selection = require_value("--time");
    } else if (arg == "--backend") {
      options.backend = require_value("--backend");
    } else if (arg == "--hmat-leaf") {
      options.hmatrix_leaf_size =
          static_cast<std::size_t>(std::stoull(require_value("--hmat-leaf")));
    } else if (arg == "--hmat-eta") {
      options.hmatrix_eta = std::stod(require_value("--hmat-eta"));
    } else if (arg == "--hmat-eps") {
      options.hmatrix_eps_aca = std::stod(require_value("--hmat-eps"));
    } else if (arg == "--hmat-threads") {
      options.hmatrix_threads = std::stoi(require_value("--hmat-threads"));
    } else if (arg == "--output") {
      options.output_file = require_value("--output");
    } else {
      std::cerr << "Unknown argument: " << arg << "\n\n";
      PrintUsage();
      return 1;
    }
  }

  try {
    EQSim::RunOffFaultTensorPostprocessor(options);
  } catch (const std::exception &e) {
    std::cerr << "HydroMech3D_offfault error: " << e.what() << std::endl;
    return 1;
  }

  return 0;
}
