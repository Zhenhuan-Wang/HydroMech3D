#ifndef HYDROMECH3D_CASEINPUTLOADER_H
#define HYDROMECH3D_CASEINPUTLOADER_H

#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace EQSim {

struct NormalizedCaseInput {
  nlohmann::json input;
  bool split_format{false};
  std::vector<std::filesystem::path> referenced_files;
};

// Split inputs are identified by Mesh.File. Legacy files with an embedded
// mesh pass through unchanged.
NormalizedCaseInput NormalizeCaseInput(const nlohmann::json &input,
                                       const std::string &input_file);

}  // namespace EQSim

#endif  // HYDROMECH3D_CASEINPUTLOADER_H
