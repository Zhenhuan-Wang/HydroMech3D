#pragma once

#include <filesystem>

#include <nlohmann/json.hpp>

namespace EQSim {

// Stream to a sibling temporary file so partial data is never exposed as
// a checkpoint. The caller must own the output directory.
void WriteJsonFile(const std::filesystem::path &path,
                   const nlohmann::json &value, int indent = 4);

}  // namespace EQSim
