#include "Output/JsonFile.h"

#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace EQSim {

void WriteJsonFile(const std::filesystem::path &path,
                   const nlohmann::json &value, int indent) {
  namespace fs = std::filesystem;
  auto temporary = path;
  temporary += ".tmp";
  if (fs::exists(fs::symlink_status(path)) ||
      fs::exists(fs::symlink_status(temporary))) {
    throw std::runtime_error("Refusing to overwrite JSON output " + path.string());
  }
  std::ofstream stream;
  stream.exceptions(std::ios::badbit | std::ios::failbit);
  try {
    stream.open(temporary);
    stream << std::setw(indent) << value << '\n';
    stream.close();
    fs::rename(temporary, path);
  } catch (const std::exception &e) {
    std::error_code ignored;
    fs::remove(temporary, ignored);
    throw std::runtime_error("Failed to save " + path.string() + ": " + e.what());
  }
}

}  // namespace EQSim
