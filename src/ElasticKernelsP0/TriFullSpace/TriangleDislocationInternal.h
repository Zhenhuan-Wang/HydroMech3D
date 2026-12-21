#pragma once

#include "../TriCommon/TriangleCpuCompatibility.h"

#if HYDROMECH_TRIANGLE_CPU_LEGACY_FMA
#include "TriangleDislocationInternalLegacy.h"
#else

#include <array>

// CPU implementation details shared by the full- and half-space triangular
// kernels. Fixed-size values keep both singleton and batched evaluation free
// of temporary heap allocation. Use the public TriangleDislocationStress*
// entry points instead.
namespace EQSim {
namespace td_internal {

using Vec3 = std::array<double, 3>;
using Tensor6 = std::array<double, 6>;

struct StressStrain {
  Tensor6 stress{};
  Tensor6 strain{};
};

struct FullSpaceGeometry {
  Vec3 origin{};
  Vec3 basis[3]{};  // normal, strike, dip, expressed in global coordinates
  Vec3 p1{}, p2{}, p3{};
  Vec3 e12{}, e13{}, e23{};
  double angles[3]{};
};

// The harmonic correction historically guards a zero normal length, whereas
// the full-space term does not. Preserve that distinction at degenerate inputs.
void TriangleBasis(const double* p1, const double* p2, const double* p3,
                   Vec3 basis[3], bool guard_zero_normal);
FullSpaceGeometry PrepareFullSpace(const double* p1, const double* p2,
                                   const double* p3);
StressStrain EvaluateFullSpace(const FullSpaceGeometry& geometry,
                              const Vec3& observation,
                              double strike_slip, double dip_slip,
                              double tensile_slip, double mu, double lambda);

// TensTrans uses the original term ordering, with rows of A equal to the old
// basis vectors expressed in the new frame. Tensor order is xx, yy, zz, xy,
// xz, yz. Do not replace with a reordered generic matrix product near edges.
Tensor6 TensTrans(const Tensor6& tensor, const Vec3 A[3]);
Tensor6 StressFromStrain(const Tensor6& strain, double mu, double lambda);

}  // namespace td_internal
}  // namespace EQSim

#endif  // HYDROMECH_TRIANGLE_CPU_LEGACY_FMA
