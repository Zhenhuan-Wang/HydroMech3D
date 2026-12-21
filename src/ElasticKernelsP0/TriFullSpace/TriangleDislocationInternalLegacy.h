#pragma once

#include <cstddef>
#include <vector>

// C++ implementation of the artefact-free triangular dislocation (TD)
// solution of
//   Nikkhoo, M. & Walter, T.R. (2015), "Triangular dislocation: an
//   analytical, artefact-free solution", Geophys. J. Int. 201, 1119-1141,
//   doi:10.1093/gji/ggv035.
//
// Internal vector-based routines shared between the full-space kernel and
// the half-space kernel (which adds the image and free-surface correction
// terms). Use the public TriangleDislocationStress* entry points instead.

namespace EQSim {
namespace td_internal {

// Rotate the six components of a symmetric second-order tensor by the
// rotation matrix A, in place ("TensTrans" in the original MATLAB code).
void TensTrans(std::vector<double> &Txx, std::vector<double> &Tyy,
               std::vector<double> &Tzz, std::vector<double> &Txy,
               std::vector<double> &Txz, std::vector<double> &Tyz,
               const double A[3][3], size_t n_pts);

// Full-space TD stress and strain ("TDstressFS").
void TDstressFS(const std::vector<double> &X, const std::vector<double> &Y,
                const std::vector<double> &Z, const std::vector<double> &P1,
                const std::vector<double> &P2, const std::vector<double> &P3,
                double Ss, double Ds, double Ts, double mu, double lambda_,
                std::vector<double> &Sxx, std::vector<double> &Syy,
                std::vector<double> &Szz, std::vector<double> &Sxy,
                std::vector<double> &Sxz, std::vector<double> &Syz,
                std::vector<double> &Exx, std::vector<double> &Eyy,
                std::vector<double> &Ezz, std::vector<double> &Exy,
                std::vector<double> &Exz, std::vector<double> &Eyz);

}  // namespace td_internal
}  // namespace EQSim
