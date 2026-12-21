#include "../TriCommon/TriangleCpuCompatibility.h"

#if HYDROMECH_TRIANGLE_CPU_LEGACY_FMA

// Original batched implementation for legacy floating-point behavior.
#include "TriangleDislocationFullSpaceLegacy.inc"

// Keep the original receiver batch intact for each supplied slip mode.
// Scatter only after the historical kernel has completed all arithmetic.
namespace EQSim {
void TriangleDislocationStressFullSpaceAllModes(
    const double *x, const double *y, const double *z, std::size_t n_receivers,
    const double *p1, const double *p2, const double *p3, const double *slips,
    double shear_modulus, double lame_lambda, double *stress, double *strain) {
  if (n_receivers == 0) return;
  std::vector<double> mode_stress(6 * n_receivers);
  std::vector<double> mode_strain(6 * n_receivers);
  for (std::size_t mode = 0; mode < 3; ++mode) {
    TriangleDislocationStressFullSpace(
        x, y, z, n_receivers, p1, p2, p3,
        slips[3 * mode], slips[3 * mode + 1], slips[3 * mode + 2],
        shear_modulus, lame_lambda, mode_stress.data(), mode_strain.data());
    for (std::size_t i = 0; i < n_receivers; ++i) {
      for (std::size_t k = 0; k < 6; ++k) {
        stress[18 * i + 6 * mode + k] = mode_stress[6 * i + k];
        strain[18 * i + 6 * mode + k] = mode_strain[6 * i + k];
      }
    }
  }
}
}  // namespace EQSim

#else

#include "TriangleDislocationFullSpace.h"

#include <cmath>

#include "TriangleDislocationInternal.h"

// C++ implementation of the artefact-free triangular dislocation (TD)
// solution of
//   Nikkhoo, M. & Walter, T.R. (2015), "Triangular dislocation: an
//   analytical, artefact-free solution", Geophys. J. Int. 201, 1119-1141,
//   doi:10.1093/gji/ggv035.

namespace EQSim {
namespace td_internal {

namespace {
constexpr double PI = 3.141592653589793;

// Scalar form of the original CPU angular strain expression. Keep its term
// ordering and singular branches unchanged when changing storage or batching.
Tensor6 AngDisStrain(const Vec3& coord, double alpha, double bx, double by,
                    double bz, double nu) {
  Tensor6 result{};
  double cosA = std::cos(alpha);
  double sinA = std::sin(alpha);

  double x = coord[0];
  double y = coord[1];
  double z = coord[2];

  double eta = y * cosA - z * sinA;
  double zeta = y * sinA + z * cosA;

  double x2 = x * x, y2 = y * y, z2 = z * z;
  double r2 = x2 + y2 + z2;
  double r = std::sqrt(r2);
  double r3 = r2 * r;
  double rz = r * (r - z);
  double r2z2 = r2 * (r - z) * (r - z);
  double r3z = r3 * (r - z);

  double W = zeta - r;
  double W2 = W * W;
  double Wr = W * r;
  double W2r = W2 * r;
  double Wr3 = W * r3;
  double W2r2 = W2 * r2;

  double C = (r * cosA - z) / Wr;
  double S = (r * sinA - y) / Wr;

  double rFi_rx = (eta / r / (r - zeta) - y / r / (r - z)) / 4.0 / PI;
  double rFi_ry = (x / r / (r - z) - cosA * x / r / (r - zeta)) / 4.0 / PI;
  double rFi_rz = (sinA * x / r / (r - zeta)) / 4.0 / PI;

  result[0] = bx * rFi_rx + bx / 8.0 / PI / (1 - nu) * (eta / Wr + eta * x2 / W2r2 - eta * x2 / Wr3 + y / rz - x2 * y / r2z2 - x2 * y / r3z)
          - by * x / 8.0 / PI / (1 - nu) * (((2 * nu + 1) / Wr + x2 / W2r2 - x2 / Wr3) * cosA + (2 * nu + 1) / rz - x2 / r2z2 - x2 / r3z)
          + bz * x * sinA / 8.0 / PI / (1 - nu) * ((2 * nu + 1) / Wr + x2 / W2r2 - x2 / Wr3);

  result[1] = by * rFi_ry + bx / 8.0 / PI / (1 - nu) * ((1.0 / Wr + S * S - y2 / Wr3) * eta + (2 * nu + 1) * y / rz - y2 * y / r2z2 - y2 * y / r3z - 2 * nu * cosA * S)
          - by * x / 8.0 / PI / (1 - nu) * (1.0 / rz - y2 / r2z2 - y2 / r3z + (1.0 / Wr + S * S - y2 / Wr3) * cosA)
          + bz * x * sinA / 8.0 / PI / (1 - nu) * (1.0 / Wr + S * S - y2 / Wr3);

  result[2] = bz * rFi_rz + bx / 8.0 / PI / (1 - nu) * (eta / W / r + eta * C * C - eta * z2 / Wr3 + y * z / r3 + 2 * nu * sinA * C)
          - by * x / 8.0 / PI / (1 - nu) * ((1.0 / Wr + C * C - z2 / Wr3) * cosA + z / r3)
          + bz * x * sinA / 8.0 / PI / (1 - nu) * (1.0 / Wr + C * C - z2 / Wr3);

  result[3] = bx * rFi_ry / 2 + by * rFi_rx / 2
          - bx / 8.0 / PI / (1 - nu) * (x * y2 / r2z2 - nu * x / rz + x * y2 / r3z - nu * x * cosA / Wr + eta * x * S / Wr + eta * x * y / Wr3)
          + by / 8.0 / PI / (1 - nu) * (x2 * y / r2z2 - nu * y / rz + x2 * y / r3z + nu * cosA * S + x2 * y * cosA / Wr3 + x2 * cosA * S / Wr)
          - bz * sinA / 8.0 / PI / (1 - nu) * (nu * S + x2 * S / Wr + x2 * y / Wr3);

  result[4] = bx * rFi_rz / 2 + bz * rFi_rx / 2
          - bx / 8.0 / PI / (1 - nu) * (-x * y / r3 + nu * x * sinA / Wr + eta * x * C / Wr + eta * x * z / Wr3)
          + by / 8.0 / PI / (1 - nu) * (-x2 / r3 + nu / r + nu * cosA * C + x2 * z * cosA / Wr3 + x2 * cosA * C / Wr)
          - bz * sinA / 8.0 / PI / (1 - nu) * (nu * C + x2 * C / Wr + x2 * z / Wr3);

  result[5] = by * rFi_rz / 2 + bz * rFi_ry / 2
          + bx / 8.0 / PI / (1 - nu) * (y2 / r3 - nu / r - nu * cosA * C + nu * sinA * S + eta * sinA * cosA / W2 - eta * (y * cosA + z * sinA) / W2r + eta * y * z / W2r2 - eta * y * z / Wr3)
          - by * x / 8.0 / PI / (1 - nu) * (y / r3 + sinA * cosA * cosA / W2 - cosA * (y * cosA + z * sinA) / W2r + y * z * cosA / W2r2 - y * z * cosA / Wr3)
          - bz * x * sinA / 8.0 / PI / (1 - nu) * (y * z / Wr3 - sinA * cosA / W2 + (y * cosA + z * sinA) / W2r - y * z / W2r2);
  return result;
}

Vec3 Opposite(const Vec3& v) { return {-v[0], -v[1], -v[2]}; }

int Trimode(const Vec3& coord, const Vec3& p1, const Vec3& p2,
            const Vec3& p3) {
  const double x1 = p1[1], x2 = p2[1], x3 = p3[1];
  const double y1 = p1[2], y2 = p2[2], y3 = p3[2];
  const double denom = (x1 - x3)*(y2 - y3) - (x2 - x3)*(y1 - y3);
  const double xp = coord[1], yp = coord[2], zp = coord[0];
  const double a = ((xp - x3)*(y2 - y3) - (x2 - x3)*(yp - y3)) / denom;
  const double b = ((x1 - x3)*(yp - y3) - (xp - x3)*(y1 - y3)) / denom;
  const double c = 1.0 - a - b;
  int mode = 1;
  if ((a <= 0) && (b > c) && (c > a)) mode = -1;
  else if ((b <= 0) && (c > a) && (a > b)) mode = -1;
  else if ((c <= 0) && (a > b) && (b > c)) mode = -1;
  else if ((a == 0) && (b >= 0) && (c >= 0)) mode = 0;
  else if ((a >= 0) && (b == 0) && (c >= 0)) mode = 0;
  else if ((a >= 0) && (b >= 0) && (c == 0)) mode = 0;
  if (mode == 0 && zp != 0) mode = 1;
  return mode;
}

Tensor6 TDSetupS(const Vec3& coord, double alpha, double bx, double by,
                 double bz, double nu, const Vec3& vertex,
                 const Vec3& side) {
  const double A[2][2] = {{side[2], -side[1]}, {side[1], side[2]}};
  const double r_in[2] = {coord[1] - vertex[1], coord[2] - vertex[2]};
  const Vec3 coord1{coord[0],
                    A[0][0] * r_in[0] + A[0][1] * r_in[1],
                    A[1][0] * r_in[0] + A[1][1] * r_in[1]};
  const double by1 = A[0][0] * by + A[0][1] * bz;
  const double bz1 = A[1][0] * by + A[1][1] * bz;
  const auto e = AngDisStrain(coord1, -PI + alpha, bx, by1, bz1, nu);
  const Vec3 B[3] = {{1.0, 0.0, 0.0},
                     {0.0, A[0][0], A[0][1]},
                     {0.0, A[1][0], A[1][1]}};
  return TensTrans(e, B);
}
}  // namespace

Tensor6 TensTrans(const Tensor6& tensor, const Vec3 A[3]) {
  Tensor6 result;
  result[0] = A[0][0] * A[0][0] * tensor[0] + 2 * A[0][0] * A[1][0] * tensor[3] + 2 * A[0][0] * A[2][0] * tensor[4] + 2 * A[1][0] * A[2][0] * tensor[5] + A[1][0] * A[1][0] * tensor[1] + A[2][0] * A[2][0] * tensor[2];

  result[1] = A[0][1] * A[0][1] * tensor[0] + 2 * A[0][1] * A[1][1] * tensor[3] + 2 * A[0][1] * A[2][1] * tensor[4] + 2 * A[1][1] * A[2][1] * tensor[5] + A[1][1] * A[1][1] * tensor[1] + A[2][1] * A[2][1] * tensor[2];

  result[2] = A[0][2] * A[0][2] * tensor[0] + 2 * A[0][2] * A[1][2] * tensor[3] + 2 * A[0][2] * A[2][2] * tensor[4] + 2 * A[1][2] * A[2][2] * tensor[5] + A[1][2] * A[1][2] * tensor[1] + A[2][2] * A[2][2] * tensor[2];

  result[3] = A[0][0] * A[0][1] * tensor[0] + (A[0][0] * A[1][1] + A[0][1] * A[1][0]) * tensor[3] + (A[0][0] * A[2][1] + A[0][1] * A[2][0]) * tensor[4] + (A[2][1] * A[1][0] + A[2][0] * A[1][1]) * tensor[5] + A[1][1] * A[1][0] * tensor[1] + A[2][0] * A[2][1] * tensor[2];

  result[4] = A[0][0] * A[0][2] * tensor[0] + (A[0][0] * A[1][2] + A[0][2] * A[1][0]) * tensor[3] + (A[0][0] * A[2][2] + A[0][2] * A[2][0]) * tensor[4] + (A[2][2] * A[1][0] + A[2][0] * A[1][2]) * tensor[5] + A[1][2] * A[1][0] * tensor[1] + A[2][0] * A[2][2] * tensor[2];

  result[5] = A[0][1] * A[0][2] * tensor[0] + (A[0][2] * A[1][1] + A[0][1] * A[1][2]) * tensor[3] + (A[0][2] * A[2][1] + A[0][1] * A[2][2]) * tensor[4] + (A[2][1] * A[1][2] + A[2][2] * A[1][1]) * tensor[5] + A[1][1] * A[1][2] * tensor[1] + A[2][1] * A[2][2] * tensor[2];
  return result;
}

Tensor6 StressFromStrain(const Tensor6& strain, double mu, double lambda) {
  const double trace = strain[0] + strain[1] + strain[2];
  return {2 * mu * strain[0] + lambda * trace,
          2 * mu * strain[1] + lambda * trace,
          2 * mu * strain[2] + lambda * trace,
          2 * mu * strain[3], 2 * mu * strain[4], 2 * mu * strain[5]};
}

void TriangleBasis(const double* P1, const double* P2, const double* P3,
                   Vec3 basis[3], bool guard_zero_normal) {
  Vec3& Vnorm = basis[0];
  Vnorm[0]=(P2[1]-P1[1])*(P3[2]-P1[2])-(P2[2]-P1[2])*(P3[1]-P1[1]);
  Vnorm[1]=(P2[2]-P1[2])*(P3[0]-P1[0])-(P2[0]-P1[0])*(P3[2]-P1[2]);
  Vnorm[2]=(P2[0]-P1[0])*(P3[1]-P1[1])-(P2[1]-P1[1])*(P3[0]-P1[0]);
  double norm = std::sqrt(Vnorm[0] * Vnorm[0] + Vnorm[1] * Vnorm[1] + Vnorm[2] * Vnorm[2]);
  if (!guard_zero_normal || norm != 0.0) {
    Vnorm[0] /= norm;
    Vnorm[1] /= norm;
    Vnorm[2] /= norm;
  }
  const Vec3 eX{1, 0, 0}, eZ{0, 0, 1};
  Vec3& Vstrike = basis[1];
  Vstrike[0] = eZ[1] * Vnorm[2] - eZ[2] * Vnorm[1];
  Vstrike[1] = eZ[2] * Vnorm[0] - eZ[0] * Vnorm[2];
  Vstrike[2] = eZ[0] * Vnorm[1] - eZ[1] * Vnorm[0];
  norm = std::sqrt(Vstrike[0] * Vstrike[0] + Vstrike[1] * Vstrike[1] + Vstrike[2] * Vstrike[2]);
  if (norm < 1.0e-5) {
    Vstrike[0] = eX[0] * Vnorm[2];
    Vstrike[1] = eX[1] * Vnorm[2];
    Vstrike[2] = eX[2] * Vnorm[2];
  } else {
    Vstrike[0] /= norm;
    Vstrike[1] /= norm;
    Vstrike[2] /= norm;
  }
  Vec3& Vdip = basis[2];
  Vdip[0] = Vnorm[1] * Vstrike[2] - Vnorm[2] * Vstrike[1];
  Vdip[1] = Vnorm[2] * Vstrike[0] - Vnorm[0] * Vstrike[2];
  Vdip[2] = Vnorm[0] * Vstrike[1] - Vnorm[1] * Vstrike[0];
}

FullSpaceGeometry PrepareFullSpace(const double* P1, const double* P2,
                                   const double* P3) {
  FullSpaceGeometry g;
  g.origin = {P2[0], P2[1], P2[2]};
  TriangleBasis(P1, P2, P3, g.basis, false);
  for (std::size_t i = 0; i < 3; ++i) {
    g.p1[i] = g.basis[i][0] * (P1[0] - P2[0]) + g.basis[i][1] * (P1[1] - P2[1]) + g.basis[i][2] * (P1[2] - P2[2]);
    g.p2[i] = 0.0;
    g.p3[i] = g.basis[i][0] * (P3[0] - P2[0]) + g.basis[i][1] * (P3[1] - P2[1]) + g.basis[i][2] * (P3[2] - P2[2]);
    g.e12[i] = g.p2[i] - g.p1[i];
    g.e13[i] = g.p3[i] - g.p1[i];
    g.e23[i] = g.p3[i] - g.p2[i];
  }
  const double norm_e12 = std::sqrt(g.e12[0] * g.e12[0] + g.e12[1] * g.e12[1] + g.e12[2] * g.e12[2]);
  g.e12[0] /= norm_e12; g.e12[1] /= norm_e12; g.e12[2] /= norm_e12;
  const double norm_e13 = std::sqrt(g.e13[0] * g.e13[0] + g.e13[1] * g.e13[1] + g.e13[2] * g.e13[2]);
  g.e13[0] /= norm_e13; g.e13[1] /= norm_e13; g.e13[2] /= norm_e13;
  const double norm_e23 = std::sqrt(g.e23[0] * g.e23[0] + g.e23[1] * g.e23[1] + g.e23[2] * g.e23[2]);
  g.e23[0] /= norm_e23; g.e23[1] /= norm_e23; g.e23[2] /= norm_e23;
  g.angles[0] = std::acos(g.e12[0] * g.e13[0] + g.e12[1] * g.e13[1] + g.e12[2] * g.e13[2]);
  g.angles[1] = std::acos((-g.e12[0]) * g.e23[0] + (-g.e12[1]) * g.e23[1] + (-g.e12[2]) * g.e23[2]);
  g.angles[2] = std::acos(g.e23[0] * g.e13[0] + g.e23[1] * g.e13[1] + g.e23[2] * g.e13[2]);
  return g;
}

StressStrain EvaluateFullSpace(const FullSpaceGeometry& g, const Vec3& observation,
                              double Ss, double Ds, double Ts,
                              double mu, double lambda) {
  const Vec3 delta{observation[0] - g.origin[0], observation[1] - g.origin[1],
                   observation[2] - g.origin[2]};
  Vec3 coord;
  for (std::size_t j = 0; j < 3; ++j) {
    coord[j] = g.basis[j][0] * delta[0] + g.basis[j][1] * delta[1] + g.basis[j][2] * delta[2];
  }
  const int mode = Trimode(coord, g.p1, g.p2, g.p3);
  Tensor6 strain{};
  // The original exact-edge branch leaves all six TD strain components zero.
  // Keep the final rotation even in that branch (including NaN propagation).
  if (mode != 0) {
    const double nu = 1.0 / (1.0 + lambda / mu) / 2.0;
    const auto first = TDSetupS(coord, g.angles[0], Ts, Ss, Ds, nu, g.p1,
                                mode == 1 ? Opposite(g.e13) : g.e13);
    const auto second = TDSetupS(coord, g.angles[1], Ts, Ss, Ds, nu, g.p2,
                                 mode == 1 ? g.e12 : Opposite(g.e12));
    const auto third = TDSetupS(coord, g.angles[2], Ts, Ss, Ds, nu, g.p3,
                                mode == 1 ? g.e23 : Opposite(g.e23));
    for (std::size_t i = 0; i < 6; ++i) strain[i] = first[i] + second[i] + third[i];
  }
  StressStrain result;
  result.strain = TensTrans(strain, g.basis);
  result.stress = StressFromStrain(result.strain, mu, lambda);
  return result;
}
}  // namespace td_internal

void TriangleDislocationStressFullSpace(
    const double *x, const double *y, const double *z, std::size_t n_receivers,
    const double *p1, const double *p2, const double *p3,
    double strike_slip, double dip_slip, double tensile_slip,
    double shear_modulus, double lame_lambda,
    double *stress, double *strain) {
  const auto geometry = td_internal::PrepareFullSpace(p1, p2, p3);
  for (std::size_t i = 0; i < n_receivers; ++i) {
    const auto value = td_internal::EvaluateFullSpace(
        geometry, {x[i], y[i], z[i]}, strike_slip, dip_slip, tensile_slip,
        shear_modulus, lame_lambda);
    for (std::size_t k = 0; k < 6; ++k) {
      stress[6 * i + k] = value.stress[k];
      strain[6 * i + k] = value.strain[k];
    }
  }
}
void TriangleDislocationStressFullSpaceAllModes(
    const double *x, const double *y, const double *z, std::size_t n_receivers,
    const double *p1, const double *p2, const double *p3, const double *slips,
    double shear_modulus, double lame_lambda, double *stress, double *strain) {
  const auto geometry = td_internal::PrepareFullSpace(p1, p2, p3);
  for (std::size_t i = 0; i < n_receivers; ++i) {
    for (std::size_t mode = 0; mode < 3; ++mode) {
      const auto value = td_internal::EvaluateFullSpace(
          geometry, {x[i], y[i], z[i]}, slips[3 * mode], slips[3 * mode + 1],
          slips[3 * mode + 2], shear_modulus, lame_lambda);
      for (std::size_t k = 0; k < 6; ++k) {
        stress[18 * i + 6 * mode + k] = value.stress[k];
        strain[18 * i + 6 * mode + k] = value.strain[k];
      }
    }
  }
}
}  // namespace EQSim

#endif  // HYDROMECH_TRIANGLE_CPU_LEGACY_FMA
