#ifndef HYDROMECH3D_OFF_FAULT_TENSOR_POSTPROCESSOR_H
#define HYDROMECH3D_OFF_FAULT_TENSOR_POSTPROCESSOR_H

#include <filesystem>
#include <string>

namespace EQSim {

struct OffFaultTensorPostprocessorOptions {
  std::filesystem::path results_path;
  std::filesystem::path observation_mesh_file;
  std::filesystem::path input_file;
  std::filesystem::path output_file;
  std::string time_selection{"final"};
  std::string backend{"direct"};
  std::size_t hmatrix_leaf_size{64};
  double hmatrix_eta{3.0};
  double hmatrix_eps_aca{1.0e-4};
  int hmatrix_threads{0};
};

void RunOffFaultTensorPostprocessor(
    const OffFaultTensorPostprocessorOptions &options);

}  // namespace EQSim

#endif  // HYDROMECH3D_OFF_FAULT_TENSOR_POSTPROCESSOR_H
