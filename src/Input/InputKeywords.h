#pragma once

#include <cctype>
#include <string>
#include <string_view>

namespace EQSim {

inline std::string NormalizeKeyword(std::string_view text) {
  std::string token;
  token.reserve(text.size());
  for (unsigned char c : text) {
    if (std::isalnum(c)) {
      token.push_back(static_cast<char>(std::tolower(c)));
    }
  }
  return token;
}

// Historical Mesh.Problem tags occur in both inputs and saved checkpoints.
// Neither tag specifies a kernel domain.
inline std::string NormalizeMeshProblemToken(std::string_view text) {
  auto token = NormalizeKeyword(text);
  if (token == "3dn") return "triangle";
  if (token == "3dp") return "rectangle";
  return token;
}

// Accept historical H-matrix spellings on input only. Each caller validates
// the other backends it supports (e.g. periodic FFT or automatic selection).
inline std::string NormalizeBackendToken(std::string_view text) {
  if (text == "hmatrix") return "hmatrix";
  auto token = NormalizeKeyword(text);
  if (token == "hmat" || token == "hlib" || token == "native" ||
      token == "nativehmat" || token == "nativehmatrix") {
    return "hmatrix";
  }
  return token;
}

}  // namespace EQSim
