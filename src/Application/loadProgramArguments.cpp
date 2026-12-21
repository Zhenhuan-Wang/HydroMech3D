// Created by Federico Ciardo on 26.07.21. All rights reserved.

#include "Application/loadProgramArguments.h"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace EQSim {

bool LoadProgramArguments(int argc, const char *const *argv,
                          std::string &argFileName, std::string &obsMeshFileName,
                          bool &checkRestart, json &js, bool &checkInput) {
  checkInput = false;
  const std::string program = std::filesystem::path(argv[0]).filename().string();
  if (argc == 2 && std::string(argv[1]) == "--version") {
    std::cout << program << " " << HYDROMECH_VERSION << '\n';
    return false;
  }
  if (argc == 2 && (std::string(argv[1]) == "--help" ||
                    std::string(argv[1]) == "-h")) {
    std::cout << program << " " << HYDROMECH_VERSION << "\n"
              << "  " << program << " -i INPUT.json [-s OBS.json]\n"
              << "  " << program << " -r RESTART.json [-s OBS.json]\n"
              << "  -i  Start from a parameter or embedded-mesh JSON file.\n"
              << "  -r  Continue from a restart manifest and JSON checkpoint.\n"
              << "  -s  Supply an observation mesh for stress output.\n"
              << "  --check-input  Load inputs and restart state without solving or writing results.\n"
              << "  --version  Print the solver version.\n";
    return false;
  }

  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--check-input") {
      checkInput = true;
      continue;
    }
    if (flag != "-i" && flag != "-r" && flag != "-s")
      throw std::invalid_argument("Unknown argument " + flag + ". Use --help.");
    if (++i == argc || !argv[i][0] || argv[i][0] == '-')
      throw std::invalid_argument("Missing file for " + flag);
    if (flag == "-s") {
      if (!obsMeshFileName.empty())
        throw std::invalid_argument("Specify only one observation mesh.");
      obsMeshFileName = argv[i];
    } else {
      if (!argFileName.empty())
        throw std::invalid_argument("Specify exactly one of -i and -r.");
      argFileName = argv[i];
      checkRestart = flag == "-r";
    }
  }
  if (argFileName.empty())
    throw std::invalid_argument("Specify -i INPUT or -r RESTART. Use --help.");

  std::ifstream input(argFileName);
  if (!input)
    throw std::runtime_error("Cannot read " + argFileName);
  try {
    input >> js;
  } catch (const json::parse_error &e) {
    throw std::invalid_argument(argFileName + ": " + e.what());
  }
  return true;
}

}  // namespace EQSim
