#pragma once

#include <array>

namespace EQSim {

using RectVector3 = std::array<double, 3>;

// Symmetric stress components in xx, yy, zz, xy, xz, yz order.
using RectStress6 = std::array<double, 6>;

// Row-major 3 x 3 traction block.
using RectTractionBlock = std::array<double, 9>;

inline double RectStressTrace(const RectStress6& stress) {
  return stress[0] + stress[1] + stress[2];
}

inline RectVector3 ApplyRectStress(const RectStress6& stress,
                                   const RectVector3& vector) {
  return {
      stress[0] * vector[0] + stress[3] * vector[1] +
          stress[4] * vector[2],
      stress[3] * vector[0] + stress[1] * vector[1] +
          stress[5] * vector[2],
      stress[4] * vector[0] + stress[5] * vector[1] +
          stress[2] * vector[2],
  };
}

}  // namespace EQSim
