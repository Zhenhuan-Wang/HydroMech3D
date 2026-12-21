#pragma once

#include <cstddef>

// C++ implementation of the artefact-free triangular dislocation (TD)
// solution of
//   Nikkhoo, M. & Walter, T.R. (2015), "Triangular dislocation: an
//   analytical, artefact-free solution", Geophys. J. Int. 201, 1119-1141,
//   doi:10.1093/gji/ggv035.

namespace EQSim {

// Stress and strain at n receiver points due to uniform slip on a triangular
// dislocation in a homogeneous isotropic elastic half space with a free
// surface at z = 0 (receivers and vertices must satisfy z <= 0). Slip
// components follow the TD convention (strike, dip, tensile); stress and
// strain hold six components per receiver in the order xx, yy, zz, xy, xz,
// yz.
void TriangleDislocationStressHalfSpace(
    const double *x, const double *y, const double *z, std::size_t n_receivers,
    const double *p1, const double *p2, const double *p3,
    double strike_slip, double dip_slip, double tensile_slip,
    double shear_modulus, double lame_lambda,
    double *stress, double *strain);

// Evaluate three supplied TD slip modes with shared source preparation.
// slips[3 * mode + component] uses (strike, dip, tensile). Outputs use
// [receiver][mode][tensor component], i.e. 18 values per receiver, with each
// six-component tensor ordered xx, yy, zz, xy, xz, yz.
void TriangleDislocationStressHalfSpaceAllModes(
    const double *x, const double *y, const double *z, std::size_t n_receivers,
    const double *p1, const double *p2, const double *p3, const double *slips,
    double shear_modulus, double lame_lambda, double *stress, double *strain);

}  // namespace EQSim
