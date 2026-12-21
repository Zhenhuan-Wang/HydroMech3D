#include "../TriCommon/TriangleCpuCompatibility.h"

#if HYDROMECH_TRIANGLE_CPU_LEGACY_FMA

// Original batched implementation for legacy floating-point behavior.
#include "TriangleDislocationHalfSpaceLegacy.inc"

// Keep the original receiver batch intact for each supplied slip mode.
// Scatter only after the historical kernel has completed all arithmetic.
namespace EQSim {
void TriangleDislocationStressHalfSpaceAllModes(
    const double *x, const double *y, const double *z, std::size_t n_receivers,
    const double *p1, const double *p2, const double *p3, const double *slips,
    double shear_modulus, double lame_lambda, double *stress, double *strain) {
  if (n_receivers == 0) return;
  std::vector<double> mode_stress(6 * n_receivers);
  std::vector<double> mode_strain(6 * n_receivers);
  for (std::size_t mode = 0; mode < 3; ++mode) {
    TriangleDislocationStressHalfSpace(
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

#include "TriangleDislocationHalfSpace.h"

#include <algorithm>
#include <cmath>
#include <iostream>

#include "../TriFullSpace/TriangleDislocationInternal.h"
#include "../TriCommon/TriangleAngularCorrectionCpu.h"

// C++ implementation of the artefact-free triangular dislocation (TD)
// solution of
//   Nikkhoo, M. & Walter, T.R. (2015), "Triangular dislocation: an
//   analytical, artefact-free solution", Geophys. J. Int. 201, 1119-1141,
//   doi:10.1093/gji/ggv035.
//
// The half-space solution superposes the full-space TD ("main"), its image
// with respect to the free surface, and a harmonic free-surface correction
// built from angular dislocations (AngSetupFSC_S / AngDisStrainFSC).

namespace EQSim {
namespace td_internal {

using std::sin;
using std::cos;
using std::tan;
using std::sqrt;
using std::pow;

namespace {
constexpr double PI = 3.141592653589793;

// A lane is one source slip mode. Coefficients stay scalar; slip-weighted
// terms are evaluated together at assignment so the compiler sees the same
// multiplication/addition expression (including contraction opportunities) as
// the scalar kernel. Eager overloaded multiply/add operators would split it.
template <std::size_t Count, unsigned DividedMask> struct SlipTerms;
struct SlipModes {
  double values[3]{};
  SlipModes() = default;
  SlipModes(double value) : values{value, value, value} {}
  template <std::size_t Count, unsigned DividedMask>
  SlipModes& operator=(const SlipTerms<Count, DividedMask>& expression);
};
struct SlipTermData {
  SlipModes slip;
  double coefficient;
  SlipModes value;
};
template <bool Divided>
struct SlipTerm { SlipTermData data; };
template <std::size_t Count, unsigned DividedMask>
struct SlipTerms { std::array<SlipTermData, Count> terms; };

SlipModes operator+(SlipModes a) { return a; }
SlipTerm<false> operator*(SlipModes a, double coefficient) {
  return {{a, coefficient, {}}};
}
SlipModes operator/(SlipModes a, double divisor) {
  for (double& value : a.values) value /= divisor;
  return a;
}
template <bool Divided>
SlipTerm<true> operator/(SlipTerm<Divided> term, double divisor) {
  for (std::size_t mode = 0; mode < 3; ++mode) {
    if constexpr (!Divided) {
      term.data.value.values[mode] = term.data.slip.values[mode] * term.data.coefficient;
    }
    term.data.value.values[mode] /= divisor;
  }
  return {term.data};
}
template <bool LeftDivided, bool RightDivided>
SlipTerms<2, unsigned(LeftDivided) | (unsigned(RightDivided) << 1)>
operator+(const SlipTerm<LeftDivided>& a, const SlipTerm<RightDivided>& b) {
  return {{{a.data, b.data}}};
}
template <std::size_t Count, unsigned DividedMask, bool Divided>
SlipTerms<Count + 1, DividedMask | (unsigned(Divided) << Count)>
operator+(const SlipTerms<Count, DividedMask>& a, const SlipTerm<Divided>& b) {
  SlipTerms<Count + 1, DividedMask | (unsigned(Divided) << Count)> result;
  for (std::size_t i = 0; i < Count; ++i) result.terms[i] = a.terms[i];
  result.terms[Count] = b.data;
  return result;
}
template <std::size_t Count, unsigned DividedMask>
SlipModes& SlipModes::operator=(const SlipTerms<Count, DividedMask>& expression) {
  static_assert(Count == 3 || Count == 6, "Unexpected angular slip expression");
  static_assert(DividedMask == 0 || (Count == 6 && DividedMask == 2),
                "Unexpected division outside angular coefficient");
  const auto& t = expression.terms;
#define TD_SLIP_TERM(i) (t[i].slip.values[mode] * t[i].coefficient)
  for (std::size_t mode = 0; mode < 3; ++mode) {
    if constexpr (Count == 3) {
      values[mode] = TD_SLIP_TERM(0) + TD_SLIP_TERM(1) + TD_SLIP_TERM(2);
    } else if constexpr (DividedMask == 0) {
      values[mode] = TD_SLIP_TERM(0) + TD_SLIP_TERM(1) + TD_SLIP_TERM(2) +
                     TD_SLIP_TERM(3) + TD_SLIP_TERM(4) + TD_SLIP_TERM(5);
    } else {
      values[mode] = TD_SLIP_TERM(0) + t[1].value.values[mode] + TD_SLIP_TERM(2) +
                     TD_SLIP_TERM(3) + TD_SLIP_TERM(4) + TD_SLIP_TERM(5);
    }
  }
#undef TD_SLIP_TERM
  return *this;
}

// Scalar form of the original CPU harmonic-correction expression. The
// zero-radius branch returns the six zero-initialized vector entries, including
// those not assigned before the original continue statement.
template <class Slip>
std::array<Slip, 6> AngDisStrainFSCWithTrig(
    double y1, double y2, double y3, double sinB, double cosB, double cotB,
    Slip b1, Slip b2, Slip b3, double nu, double a) {
  std::array<Slip, 6> result{};
  double N1 = 1.0 - 2.0 * nu;

  double y3b = y3 + 2.0 * a;
  double z1b = y1 * cosB + y3b * sinB;
  double z3b = -y1 * sinB + y3b * cosB;

  double y1_sq = y1 * y1;
  double y2_sq = y2 * y2;
  double rb2 = y1_sq + y2_sq + y3b * y3b;
  double rb = sqrt(rb2);
  if (rb < 1e-12) {
    result[0] = 0.0;
    return result;
  }

  double rb3 = rb2 * rb;
  double rb5 = rb2 * rb2 * rb;
  double rb4 = rb2 * rb2;

  double W1 = rb * cosB + y3b;
  double W2 = cosB + a / rb;
  double W3 = cosB + y3b / rb;
  double W4 = nu + a / rb;
  double W5 = 2.0 * nu + a / rb;
  double W6 = rb + y3b;
  double W7 = rb + z3b;
  double W8 = y3 + a;
  double W9 = 1.0 + a / (rb * cosB);

  double rFib_ry2 = z1b / (rb * (rb + z3b)) - y1 / (rb * (rb + y3b));
  double rFib_ry1 = y2 / (rb * (rb + y3b)) - cosB * y2 / (rb * (rb + z3b));
  double rFib_ry3 = -sinB * y2 / (rb * (rb + z3b));
  result[0] =b1 * (1.0 / 4.0 * (
      (-2.0 + 2.0 * nu) * N1 * rFib_ry1 * cotB * cotB
      - N1 * y2 / (W6 * W6) * ((1.0 - W5) * cotB - y1 / W6 * W4) / rb * y1
      + N1 * y2 / W6 * (
          a / rb3 * y1 * cotB
          - 1.0 / W6 * W4
          + y1_sq / (W6 * W6) * W4 / rb
          + y1_sq / W6 * a / rb3
      )
      - N1 * y2 * cosB * cotB / (W7 * W7) * W2 * (y1 / rb - sinB)
      - N1 * y2 * cosB * cotB / W7 * a / rb3 * y1
      - 3.0 * a * y2 * W8 * cotB / rb5 * y1
      - y2 * W8 / (rb3 * W6) * (-N1 * cotB + y1 / W6 * W5 + a * y1 / rb2) * y1
      - y2 * W8 / (rb2 * W6 * W6) * (-N1 * cotB + y1 / W6 * W5 + a * y1 / rb2) * y1
      + y2 * W8 / (rb * W6) * (
          1.0 / W6 * W5
          - y1_sq / (W6 * W6) * W5 / rb
          - y1_sq / W6 * a / rb3
          + a / rb2
          - 2.0 * a * y1_sq / rb4
      )
      - y2 * W8 / (rb3 * W7) * (
          cosB / W7 * (
              W1 * (N1 * cosB - a / rb) * cotB +
              (2.0 - 2.0 * nu) * (rb * sinB - y1) * cosB
          ) - a * y3b * cosB * cotB / rb2
      ) * y1
      - y2 * W8 / (rb * W7 * W7) * (
          cosB / W7 * (
              W1 * (N1 * cosB - a / rb) * cotB +
              (2.0 - 2.0 * nu) * (rb * sinB - y1) * cosB
          ) - a * y3b * cosB * cotB / rb2
      ) * (y1 / rb - sinB)
      + y2 * W8 / (rb * W7) * (
          -cosB / (W7 * W7) * (
              W1 * (N1 * cosB - a / rb) * cotB +
              (2.0 - 2.0 * nu) * (rb * sinB - y1) * cosB
          ) * (y1 / rb - sinB)
          + cosB / W7 * (
              1.0 / rb * cosB * y1 * (N1 * cosB - a / rb) * cotB
              + W1 * a / rb3 * y1 * cotB
              + (2.0 - 2.0 * nu) * (1.0 / rb * sinB * y1 - 1.0) * cosB
          )
          + 2.0 * a * y3b * cosB * cotB / rb4 * y1
      )) / (PI * (1.0 - nu)))+
      b2 * (1. / 4 * (
          N1 * (((2 - 2 * nu) * cotB * cotB + nu) / rb * y1 / W6 -
              ((2 - 2 * nu) * cotB * cotB + 1) * cosB * (y1 / rb - sinB) / W7)
          - N1 / (W6 * W6) * (-N1 * y1 * cotB + nu * y3b - a + a * y1 * cotB / rb + y1 * y1 / W6 * W4) / rb * y1
          + N1 / W6 * (-N1 * cotB + a * cotB / rb - a * y1 * y1 * cotB / (rb * rb * rb)
              + 2. * y1 / W6 * W4 - y1 * y1 * y1 / (W6 * W6) * W4 / rb
              - y1 * y1 * y1 / W6 * a / (rb * rb * rb))
          + N1 * cotB / (W7 * W7) * (z1b * cosB - a * (rb * sinB - y1) / rb / cosB) * (y1 / rb - sinB)
          - N1 * cotB / W7 * (cosB * cosB - a * (1. / rb * sinB * y1 - 1) / rb / cosB
              + a * (rb * sinB - y1) / (rb * rb * rb) / cosB * y1)
          - a * W8 * cotB / (rb * rb * rb) + 3 * a * y1 * y1 * W8 * cotB / (rb * rb * rb * rb * rb)
          - W8 / (W6 * W6) * (2 * nu + 1. / rb * (N1 * y1 * cotB + a) - y1 * y1 / rb / W6 * W5 - a * y1 * y1 / (rb * rb * rb)) / rb * y1
          + W8 / W6 * (
              -1. / (rb * rb * rb) * (N1 * y1 * cotB + a) * y1
              + 1. / rb * N1 * cotB
              - 2. * y1 / rb / W6 * W5
              + y1 * y1 * y1 / (rb * rb * rb) / W6 * W5
              + y1 * y1 * y1 / (rb2) / (W6 * W6) * W5
              + y1 * y1 * y1 / (rb2 * rb2) / W6 * a
              - 2 * a / (rb * rb * rb) * y1
              + 3 * a * y1 * y1 * y1 / (rb * rb * rb * rb * rb))
          - W8 * cotB / (W7 * W7) * (-cosB * sinB
              + a * y1 * y3b / (rb * rb * rb) / cosB
              + (rb * sinB - y1) / rb * ((2 - 2 * nu) * cosB - W1 / W7 * W9)) * (y1 / rb - sinB)
          + W8 * cotB / W7 * (
              a * y3b / (rb * rb * rb) / cosB
              - 3 * a * y1 * y1 * y3b / (rb * rb * rb * rb * rb) / cosB
              + (1. / rb * sinB * y1 - 1) / rb * ((2 - 2 * nu) * cosB - W1 / W7 * W9)
              - (rb * sinB - y1) / (rb * rb * rb) * ((2 - 2 * nu) * cosB - W1 / W7 * W9) * y1
              + (rb * sinB - y1) / rb * (-1. / rb * cosB * y1 / W7 * W9
              + W1 / (W7 * W7) * W9 * (y1 / rb - sinB)
              + W1 / W7 * a / (rb * rb * rb) / cosB * y1)
          )
      ) / PI / (1 - nu))+
      b3 * (1.0 / 4.0 * (
          N1 * (
              - y2 / (W6 * W6) * (1 + a / rb) / rb * y1
              - y2 / W6 * a / (rb * rb * rb) * y1
              + y2 * cosB / (W7 * W7) * W2 * (y1 / rb - sinB)
              + y2 * cosB / W7 * a / (rb * rb * rb) * y1
          )
          + y2 * W8 / (rb * rb * rb) * (a / rb2 + 1.0 / W6) * y1
          - y2 * W8 / rb * (-2 * a / (rb2 * rb2) * y1 - 1.0 / (W6 * W6) / rb * y1)
          - y2 * W8 * cosB / (rb * rb * rb) / W7 * (W1 / W7 * W2 + a * y3b / rb2) * y1
          - y2 * W8 * cosB / rb / (W7 * W7) * (W1 / W7 * W2 + a * y3b / rb2) * (y1 / rb - sinB)
          + y2 * W8 * cosB / rb / W7 * (
              1.0 / rb * cosB * y1 / W7 * W2
              - W1 / (W7 * W7) * W2 * (y1 / rb - sinB)
              - W1 / W7 * a / (rb * rb * rb) * y1
              - 2 * a * y3b / (rb2 * rb2) * y1
          )) / PI / (1 - nu));

  result[1] = b1*(1.0/4.0*(N1*(((2.0-2.0*nu)*cotB*cotB-nu)/rb*y2/W6-((2.0-2.0*nu)*cotB*cotB+1.0-2.0*nu)*cosB/rb*y2/W7)+N1/W6/W6*(y1*cotB*(1.0-W5)+nu*y3b-a+y2*y2/W6*W4)/rb*y2-N1/W6*(a*y1*cotB/rb/rb/rb*y2+2.0*y2/W6*W4-y2*y2*y2/W6/W6*W4/rb-y2*y2*y2/W6*a/rb/rb/rb)+N1*z1b*cotB/W7/W7*W2/rb*y2+N1*z1b*cotB/W7*a/rb/rb/rb*y2+3.0*a*y2*W8*cotB/rb/rb/rb/rb/rb*y1-W8/W6/W6*(-2.0*nu+1.0/rb*(N1*y1*cotB-a)+y2*y2/rb/W6*W5+a*y2*y2/rb/rb/rb)/rb*y2+W8/W6*(-1.0/rb/rb/rb*(N1*y1*cotB-a)*y2+2.0*y2/rb/W6*W5-y2*y2*y2/rb/rb/rb/W6*W5-y2*y2*y2/rb2/W6/W6*W5-y2*y2*y2/rb2/rb2/W6*a+2.0*a/rb/rb/rb*y2-3.0*a*y2*y2*y2/rb/rb/rb/rb/rb)-W8/W7/W7*(cosB*cosB-1.0/rb*(N1*z1b*cotB+a*cosB)+a*y3b*z1b*cotB/rb/rb/rb-1.0/rb/W7*(y2*y2*cosB*cosB-a*z1b*cotB/rb*W1))/rb*y2+W8/W7*(1.0/rb/rb/rb*(N1*z1b*cotB+a*cosB)*y2-3.0*a*y3b*z1b*cotB/rb/rb/rb/rb/rb*y2+1.0/rb/rb/rb/W7*(y2*y2*cosB*cosB-a*z1b*cotB/rb*W1)*y2+1.0/rb2/W7/W7*(y2*y2*cosB*cosB-a*z1b*cotB/rb*W1)*y2-1.0/rb/W7*(2.0*y2*cosB*cosB+a*z1b*cotB/rb/rb/rb*W1*y2-a*z1b*cotB/rb2*cosB*y2)))/PI/(1.0-nu))+
  b2*(1.0/4.0*((2.0-2.0*nu)*N1*rFib_ry2*cotB*cotB+N1/W6*((W5-1)*cotB+y1/W6*W4)-N1*y2*y2/W6/W6*((W5-1)*cotB+y1/W6*W4)/rb+N1*y2/W6*(-a/rb/rb/rb*y2*cotB-y1/W6/W6*W4/rb*y2-y2/W6*a/rb/rb/rb*y1)-N1*cotB/W7*W9+N1*y2*y2*cotB/W7/W7*W9/rb+N1*y2*y2*cotB/W7*a/rb/rb/rb/cosB-a*W8*cotB/rb/rb/rb+3.0*a*y2*y2*W8*cotB/rb/rb/rb/rb/rb+W8/rb/W6*(N1*cotB-2.0*nu*y1/W6-a*y1/rb*(1.0/rb+1.0/W6))-y2*y2*W8/rb/rb/rb/W6*(N1*cotB-2.0*nu*y1/W6-a*y1/rb*(1.0/rb+1.0/W6))-y2*y2*W8/rb2/W6/W6*(N1*cotB-2.0*nu*y1/W6-a*y1/rb*(1.0/rb+1.0/W6))+y2*W8/rb/W6*(2.0*nu*y1/W6/W6/rb*y2+a*y1/rb/rb/rb*(1.0/rb+1.0/W6)*y2-a*y1/rb*(-1.0/rb/rb/rb*y2-1.0/W6/W6/rb*y2))+W8*cotB/rb/W7*((-2.0+2.0*nu)*cosB+W1/W7*W9+a*y3b/rb2/cosB)-y2*y2*W8*cotB/rb/rb/rb/W7*((-2.0+2.0*nu)*cosB+W1/W7*W9+a*y3b/rb2/cosB)-y2*y2*W8*cotB/rb2/W7/W7*((-2.0+2.0*nu)*cosB+W1/W7*W9+a*y3b/rb2/cosB)+y2*W8*cotB/rb/W7*(1.0/rb*cosB*y2/W7*W9-W1/W7/W7*W9/rb*y2-W1/W7*a/rb/rb/rb/cosB*y2-2.0*a*y3b/rb2/rb2/cosB*y2))/PI/(1.0-nu))+
  b3*(1.0/4.0*(N1*(-sinB/rb*y2/W7+y2/W6/W6*(1.0+a/rb)/rb*y1+y2/W6*a/rb/rb/rb*y1-z1b/W7/W7*W2/rb*y2-z1b/W7*a/rb/rb/rb*y2)-y2*W8/rb/rb/rb*(a/rb2+1.0/W6)*y1+y1*W8/rb*(-2.0*a/rb2/rb2*y2-1.0/W6/W6/rb*y2)+W8/W7/W7*(sinB*(cosB-a/rb)+z1b/rb*(1.0+a*y3b/rb2)-1.0/rb/W7*(y2*y2*cosB*sinB-a*z1b/rb*W1))/rb*y2-W8/W7*(sinB*a/rb/rb/rb*y2-z1b/rb/rb/rb*(1.0+a*y3b/rb2)*y2-2.0*z1b/rb/rb/rb/rb/rb*a*y3b*y2+1.0/rb/rb/rb/W7*(y2*y2*cosB*sinB-a*z1b/rb*W1)*y2+1.0/rb2/W7/W7*(y2*y2*cosB*sinB-a*z1b/rb*W1)*y2-1.0/rb/W7*(2.0*y2*cosB*sinB+a*z1b/rb/rb/rb*W1*y2-a*z1b/rb2*cosB*y2)))/PI/(1.0-nu));

  result[2] =b1 * (1.0 / 4.0 * (
      (2 - 2 * nu) * (
          N1 * rFib_ry3 * cotB
          - y2 / (W6 * W6) * W5 * (y3b / rb + 1)
          - 0.5 * y2 / W6 * a / (rb * rb * rb) * 2.0 * y3b
          + y2 * cosB / (W7 * W7) * W2 * W3
          + 0.5 * y2 * cosB / W7 * a / (rb * rb * rb) * 2.0 * y3b
      )
      + y2 / rb * (2 * nu / W6 + a / rb2)
      - 0.5 * y2 * W8 / (rb * rb * rb) * (2 * nu / W6 + a / rb2) * 2.0 * y3b
      + y2 * W8 / rb * (-2 * nu / (W6 * W6) * (y3b / rb + 1) - a / (rb2 * rb2) * 2.0 * y3b)
      + y2 * cosB / rb / W7 * (1 - 2 * nu - W1 / W7 * W2 - a * y3b / rb2)
      - 0.5 * y2 * W8 * cosB / (rb * rb * rb) / W7 * (1 - 2 * nu - W1 / W7 * W2 - a * y3b / rb2) * 2.0 * y3b
      - y2 * W8 * cosB / rb / (W7 * W7) * (1 - 2 * nu - W1 / W7 * W2 - a * y3b / rb2) * W3
      + y2 * W8 * cosB / rb / W7 * (
          -(cosB * y3b / rb + 1) / W7 * W2
          + W1 / (W7 * W7) * W2 * W3
          + 0.5 * W1 / W7 * a / (rb * rb * rb) * 2.0 * y3b
          - a / rb2
          + a * y3b / (rb2 * rb2) * 2.0 * y3b
      )
  ) / PI / (1 - nu))+
  b2 * (1.0 / 4.0 * (
      (-2 + 2 * nu) * N1 * cotB * ((y3b / rb + 1.0) / W6 - cosB * W3 / W7)
      + (2 - 2 * nu) * y1 / (W6 * W6) * W5 * (y3b / rb + 1.0)
      + 0.5 * (2 - 2 * nu) * y1 / W6 * a / (rb * rb * rb) * 2.0 * y3b
      + (2 - 2 * nu) * sinB / W7 * W2
      - (2 - 2 * nu) * z1b / (W7 * W7) * W2 * W3
      - 0.5 * (2 - 2 * nu) * z1b / W7 * a / (rb * rb * rb) * 2.0 * y3b
      + 1.0 / rb * (N1 * cotB - 2 * nu * y1 / W6 - a * y1 / rb2)
      - 0.5 * W8 / (rb * rb * rb) * (N1 * cotB - 2 * nu * y1 / W6 - a * y1 / rb2) * 2.0 * y3b
      + W8 / rb * (
          2 * nu * y1 / (W6 * W6) * (y3b / rb + 1.0)
          + a * y1 / (rb2 * rb2) * 2.0 * y3b
      )
      - 1.0 / W7 * (
          cosB * sinB
          + W1 * cotB / rb * ((2 - 2 * nu) * cosB - W1 / W7)
          + a / rb * (sinB - y3b * z1b / rb2 - z1b * W1 / rb / W7)
      )
      + W8 / (W7 * W7) * (
          cosB * sinB
          + W1 * cotB / rb * ((2 - 2 * nu) * cosB - W1 / W7)
          + a / rb * (sinB - y3b * z1b / rb2 - z1b * W1 / rb / W7)
      ) * W3
      - W8 / W7 * (
          (cosB * y3b / rb + 1.0) * cotB / rb * ((2 - 2 * nu) * cosB - W1 / W7)
          - 0.5 * W1 * cotB / (rb * rb * rb) * ((2 - 2 * nu) * cosB - W1 / W7) * 2.0 * y3b
          + W1 * cotB / rb * (-(cosB * y3b / rb + 1.0) / W7 + W1 / (W7 * W7) * W3)
          - 0.5 * a / (rb * rb * rb) * (sinB - y3b * z1b / rb2 - z1b * W1 / rb / W7) * 2.0 * y3b
          + a / rb * (
              -z1b / rb2
              - y3b * sinB / rb2
              + y3b * z1b / (rb2 * rb2) * 2.0 * y3b
              - sinB * W1 / rb / W7
              - z1b * (cosB * y3b / rb + 1.0) / rb / W7
              + 0.5 * z1b * W1 / (rb * rb * rb) / W7 * 2.0 * y3b
              + z1b * W1 / rb / (W7 * W7) * W3
          )
      )
  ) / PI / (1 - nu))+
  b3 * (1.0 / 4.0 * (
      (2 - 2 * nu) * rFib_ry3
      - (2 - 2 * nu) * y2 * sinB / (W7 * W7) * W2 * W3
      - 0.5 * (2 - 2 * nu) * y2 * sinB / W7 * a / (rb * rb * rb) * 2.0 * y3b
      + y2 * sinB / rb / W7 * (1.0 + W1 / W7 * W2 + a * y3b / rb2)
      - 0.5 * y2 * W8 * sinB / (rb * rb * rb) / W7 * (1.0 + W1 / W7 * W2 + a * y3b / rb2) * 2.0 * y3b
      - y2 * W8 * sinB / rb / (W7 * W7) * (1.0 + W1 / W7 * W2 + a * y3b / rb2) * W3
      + y2 * W8 * sinB / rb / W7 * (
          (cosB * y3b / rb + 1.0) / W7 * W2
          - W1 / (W7 * W7) * W2 * W3
          - 0.5 * W1 / W7 * a / (rb * rb * rb) * 2.0 * y3b
          + a / rb2
          - a * y3b / (rb2 * rb2) * 2.0 * y3b
      )
  ) / PI / (1 - nu));

  result[3] =
  b1 / 2.0 * (1.0 / 4.0 * (
      (-2 + 2 * nu) * N1 * rFib_ry2 * cotB * cotB
      + N1 / W6 * ((1 - W5) * cotB - y1 / W6 * W4)
      - N1 * pow(y2, 2) / (W6 * W6) * ((1 - W5) * cotB - y1 / W6 * W4) / rb
      + N1 * y2 / W6 * (
          a / pow(rb, 3) * y2 * cotB
          + y1 / (W6 * W6) * W4 / rb * y2
          + y2 / W6 * a / pow(rb, 3) * y1
      )
      + N1 * cosB * cotB / W7 * W2
      - N1 * pow(y2, 2) * cosB * cotB / (W7 * W7) * W2 / rb
      - N1 * pow(y2, 2) * cosB * cotB / W7 * a / pow(rb, 3)
      + a * W8 * cotB / pow(rb, 3)
      - 3 * a * pow(y2, 2) * W8 * cotB / pow(rb, 5)
      + W8 / rb / W6 * (-N1 * cotB + y1 / W6 * W5 + a * y1 / rb2)
      - pow(y2, 2) * W8 / pow(rb, 3) / W6 * (-N1 * cotB + y1 / W6 * W5 + a * y1 / rb2)
      - pow(y2, 2) * W8 / rb2 / (W6 * W6) * (-N1 * cotB + y1 / W6 * W5 + a * y1 / rb2)
      + y2 * W8 / rb / W6 * (
          - y1 / (W6 * W6) * W5 / rb * y2
          - y2 / W6 * a / pow(rb, 3) * y1
          - 2 * a * y1 / pow(rb2, 2) * y2
      )
      + W8 / rb / W7 * (
          cosB / W7 * (
              W1 * (N1 * cosB - a / rb) * cotB
              + (2 - 2 * nu) * (rb * sinB - y1) * cosB
          )
          - a * y3b * cosB * cotB / rb2
      )
      - pow(y2, 2) * W8 / pow(rb, 3) / W7 * (
          cosB / W7 * (
              W1 * (N1 * cosB - a / rb) * cotB
              + (2 - 2 * nu) * (rb * sinB - y1) * cosB
          )
          - a * y3b * cosB * cotB / rb2
      )
      - pow(y2, 2) * W8 / rb2 / (W7 * W7) * (
          cosB / W7 * (
              W1 * (N1 * cosB - a / rb) * cotB
              + (2 - 2 * nu) * (rb * sinB - y1) * cosB
          )
          - a * y3b * cosB * cotB / rb2
      )
      + y2 * W8 / rb / W7 * (
          - cosB / (W7 * W7) * (
              W1 * (N1 * cosB - a / rb) * cotB
              + (2 - 2 * nu) * (rb * sinB - y1) * cosB
          ) / rb * y2
          + cosB / W7 * (
              (1.0 / rb) * cosB * y2 * (N1 * cosB - a / rb) * cotB
              + W1 * a / pow(rb, 3) * y2 * cotB
              + (2 - 2 * nu) / rb * sinB * y2 * cosB
          )
          + 2 * a * y3b * cosB * cotB / pow(rb2, 2) * y2
      )
  ) / PI / (1 - nu))+
  + b2 / 2.0 * (1.0 / 4.0 * (
      N1 * (
          ((2 - 2 * nu) * cotB * cotB + nu) / rb * y2 / W6
          - ((2 - 2 * nu) * cotB * cotB + 1) * cosB / rb * y2 / W7
      )
      - N1 / (W6 * W6) * (
          -N1 * y1 * cotB
          + nu * y3b
          - a
          + a * y1 * cotB / rb
          + y1 * y1 / W6 * W4
      ) / rb * y2
      + N1 / W6 * (
          - a * y1 * cotB / (rb * rb * rb) * y2
          - y1 * y1 / (W6 * W6) * W4 / rb * y2
          - y1 * y1 / W6 * a / (rb * rb * rb) * y2
      )
      + N1 * cotB / (W7 * W7) * (z1b * cosB - a * (rb * sinB - y1) / rb / cosB) / rb * y2
      - N1 * cotB / W7 * (
          - a / rb2 * sinB * y2 / cosB
          + a * (rb * sinB - y1) / (rb * rb * rb) / cosB * y2
      )
      + 3 * a * y2 * W8 * cotB / (rb * rb * rb * rb * rb) * y1
      - W8 / (W6 * W6) * (
          2 * nu
          + 1.0 / rb * (N1 * y1 * cotB + a)
          - y1 * y1 / rb / W6 * W5
          - a * y1 * y1 / (rb * rb * rb)
      ) / rb * y2
      + W8 / W6 * (
          - 1.0 / (rb * rb * rb) * (N1 * y1 * cotB + a) * y2
          + y1 * y1 / (rb * rb * rb) / W6 * W5 * y2
          + y1 * y1 / rb2 / (W6 * W6) * W5 * y2
          + y1 * y1 / (rb2 * rb2) / W6 * a * y2
          + 3 * a * y1 * y1 / (rb * rb * rb * rb * rb) * y2
      )
      - W8 * cotB / (W7 * W7) * (
          - cosB * sinB
          + a * y1 * y3b / (rb * rb * rb) / cosB
          + (rb * sinB - y1) / rb * ((2 - 2 * nu) * cosB - W1 / W7 * W9)
      ) / rb * y2
      + W8 * cotB / W7 * (
          - 3 * a * y1 * y3b / (rb * rb * rb * rb * rb) / cosB * y2
          + 1.0 / rb2 * sinB * y2 * ((2 - 2 * nu) * cosB - W1 / W7 * W9)
          - (rb * sinB - y1) / (rb * rb * rb) * ((2 - 2 * nu) * cosB - W1 / W7 * W9) * y2
          + (rb * sinB - y1) / rb * (
              - 1.0 / rb * cosB * y2 / W7 * W9
              + W1 / (W7 * W7) * W9 / rb * y2
              + W1 / W7 * a / (rb * rb * rb) / cosB * y2
          )
      )
  ) / PI / (1 - nu))+
  b3 / 2 * (1.0 / 4.0 * (
      N1 * (
          1.0 / W6 * (1 + a / rb)
          - y2 * y2 / (W6 * W6) * (1 + a / rb) / rb
          - y2 * y2 / W6 * a / (rb * rb * rb)
          - cosB / W7 * W2
          + y2 * y2 * cosB / (W7 * W7) * W2 / rb
          + y2 * y2 * cosB / W7 * a / (rb * rb * rb)
      )
      - W8 / rb * (a / rb2 + 1.0 / W6)
      + y2 * y2 * W8 / (rb * rb * rb) * (a / rb2 + 1.0 / W6)
      - y2 * W8 / rb * (
          -2 * a / (rb2 * rb2) * y2
          - 1.0 / (W6 * W6) / rb * y2
      )
      + W8 * cosB / rb / W7 * (W1 / W7 * W2 + a * y3b / rb2)
      - y2 * y2 * W8 * cosB / (rb * rb * rb) / W7 * (W1 / W7 * W2 + a * y3b / rb2)
      - y2 * y2 * W8 * cosB / (rb2 * W7 * W7) * (W1 / W7 * W2 + a * y3b / rb2)
      + y2 * W8 * cosB / rb / W7 * (
          1.0 / rb * cosB * y2 / W7 * W2
          - W1 / (W7 * W7) * W2 / rb * y2
          - W1 / W7 * a / (rb * rb * rb) * y2
          - 2 * a * y3b / (rb2 * rb2) * y2
      )
  ) / PI / (1 - nu))+
  b1 / 2 * (1.0 / 4.0 * (
      N1 * (
          (((2 - 2 * nu) * cotB * cotB - nu) / rb * y1 / W6)
          - ((2 - 2 * nu) * cotB * cotB + 1 - 2 * nu) * cosB * (y1 / rb - sinB) / W7
      )
      + N1 / (W6 * W6) * (y1 * cotB * (1 - W5) + nu * y3b - a + y2 * y2 / W6 * W4) / rb * y1
      - N1 / W6 * (
          (1 - W5) * cotB
          + a * y1 * y1 * cotB / (rb * rb * rb)
          - y2 * y2 / (W6 * W6) * W4 / rb * y1
          - y2 * y2 / W6 * a / (rb * rb * rb) * y1
      )
      - N1 * cosB * cotB / W7 * W2
      + N1 * z1b * cotB / (W7 * W7) * W2 * (y1 / rb - sinB)
      + N1 * z1b * cotB / W7 * a / (rb * rb * rb) * y1
      - a * W8 * cotB / (rb * rb * rb)
      + 3 * a * y1 * y1 * W8 * cotB / (rb * rb * rb * rb * rb)
      - W8 / (W6 * W6) * (
          -2 * nu + 1.0 / rb * (N1 * y1 * cotB - a) + y2 * y2 / rb / W6 * W5 + a * y2 * y2 / (rb * rb * rb)
      ) / rb * y1
      + W8 / W6 * (
          -1.0 / (rb * rb * rb) * (N1 * y1 * cotB - a) * y1
          + 1.0 / rb * N1 * cotB
          - y2 * y2 / (rb * rb * rb) / W6 * W5 * y1
          - y2 * y2 / (rb2 * W6 * W6) * W5 * y1
          - y2 * y2 / (rb2 * rb2) / W6 * a * y1
          - 3 * a * y2 * y2 / (rb * rb * rb * rb * rb) * y1
      )
      - W8 / (W7 * W7) * (
          cosB * cosB
          - 1.0 / rb * (N1 * z1b * cotB + a * cosB)
          + a * y3b * z1b * cotB / (rb * rb * rb)
          - 1.0 / rb / W7 * (y2 * y2 * cosB * cosB - a * z1b * cotB / rb * W1)
      ) * (y1 / rb - sinB)
      + W8 / W7 * (
          1.0 / (rb * rb * rb) * (N1 * z1b * cotB + a * cosB) * y1
          - 1.0 / rb * N1 * cosB * cotB
          + a * y3b * cosB * cotB / (rb * rb * rb)
          - 3 * a * y3b * z1b * cotB / (rb * rb * rb * rb * rb) * y1
          + 1.0 / (rb * rb * rb) / W7 * (y2 * y2 * cosB * cosB - a * z1b * cotB / rb * W1) * y1
          + 1.0 / rb / (W7 * W7) * (y2 * y2 * cosB * cosB - a * z1b * cotB / rb * W1) * (y1 / rb - sinB)
          - 1.0 / rb / W7 * (
              -a * cosB * cotB / rb * W1
              + a * z1b * cotB / (rb * rb * rb) * W1 * y1
              - a * z1b * cotB / rb2 * cosB * y1
          )
      )
  ) / PI / (1 - nu))+
  b2 / 2 * (1.0 / 4.0 * (
      (2 - 2 * nu) * N1 * rFib_ry1 * cotB * cotB
      - N1 * y2 / (W6 * W6) * ((W5 - 1) * cotB + y1 / W6 * W4) / rb * y1
      + N1 * y2 / W6 * (
          -a / (rb * rb * rb) * y1 * cotB
          + 1.0 / W6 * W4
          - y1 * y1 / (W6 * W6) * W4 / rb
          - y1 * y1 / W6 * a / (rb * rb * rb)
      )
      + N1 * y2 * cotB / (W7 * W7) * W9 * (y1 / rb - sinB)
      + N1 * y2 * cotB / W7 * a / (rb * rb * rb) / cosB * y1
      + 3 * a * y2 * W8 * cotB / (rb * rb * rb * rb * rb) * y1
      - y2 * W8 / (rb * rb * rb) / W6 * (
          N1 * cotB - 2 * nu * y1 / W6 - a * y1 / rb * (1.0 / rb + 1.0 / W6)
      ) * y1
      - y2 * W8 / rb2 / (W6 * W6) * (
          N1 * cotB - 2 * nu * y1 / W6 - a * y1 / rb * (1.0 / rb + 1.0 / W6)
      ) * y1
      + y2 * W8 / rb / W6 * (
          -2 * nu / W6
          + 2 * nu * y1 * y1 / (W6 * W6) / rb
          - a / rb * (1.0 / rb + 1.0 / W6)
          + a * y1 * y1 / (rb * rb * rb) * (1.0 / rb + 1.0 / W6)
          - a * y1 / rb * (-1.0 / (rb * rb * rb) * y1 - 1.0 / (W6 * W6) / rb * y1)
      )
      - y2 * W8 * cotB / (rb * rb * rb) / W7 * (
          (-2 + 2 * nu) * cosB + W1 / W7 * W9 + a * y3b / rb2 / cosB
      ) * y1
      - y2 * W8 * cotB / rb / (W7 * W7) * (
          (-2 + 2 * nu) * cosB + W1 / W7 * W9 + a * y3b / rb2 / cosB
      ) * (y1 / rb - sinB)
      + y2 * W8 * cotB / rb / W7 * (
          1.0 / rb * cosB * y1 / W7 * W9
          - W1 / (W7 * W7) * W9 * (y1 / rb - sinB)
          - W1 / W7 * a / (rb * rb * rb) / cosB * y1
          - 2 * a * y3b / (rb2 * rb2) / cosB * y1
      )
  ) / PI / (1 - nu))+
  b3 / 2 * (1.0 / 4.0 * (
      N1 * (
          -sinB * (y1 / rb - sinB) / W7
          - 1.0 / W6 * (1.0 + a / rb)
          + y1 * y1 / (W6 * W6) * (1.0 + a / rb) / rb
          + y1 * y1 / W6 * a / (rb * rb * rb)
          + cosB / W7 * W2
          - z1b / (W7 * W7) * W2 * (y1 / rb - sinB)
          - z1b / W7 * a / (rb * rb * rb) * y1
      )
      + W8 / rb * (a / rb2 + 1.0 / W6)
      - y1 * y1 * W8 / (rb * rb * rb) * (a / rb2 + 1.0 / W6)
      + y1 * W8 / rb * (
          -2 * a / (rb2 * rb2) * y1
          - 1.0 / (W6 * W6) / rb * y1
      )
      + W8 / (W7 * W7) * (
          sinB * (cosB - a / rb)
          + z1b / rb * (1.0 + a * y3b / rb2)
          - 1.0 / rb / W7 * (y2 * y2 * cosB * sinB - a * z1b / rb * W1)
      ) * (y1 / rb - sinB)
      - W8 / W7 * (
          sinB * a / (rb * rb * rb) * y1
          + cosB / rb * (1.0 + a * y3b / rb2)
          - z1b / (rb * rb * rb) * (1.0 + a * y3b / rb2) * y1
          - 2 * z1b / (rb * rb * rb * rb * rb) * a * y3b * y1
          + 1.0 / (rb * rb * rb) / W7 * (y2 * y2 * cosB * sinB - a * z1b / rb * W1) * y1
          + 1.0 / rb / (W7 * W7) * (y2 * y2 * cosB * sinB - a * z1b / rb * W1) * (y1 / rb - sinB)
          - 1.0 / rb / W7 * (
              -a * cosB / rb * W1
              + a * z1b / (rb * rb * rb) * W1 * y1
              - a * z1b / rb2 * cosB * y1
          )
      )
  ) / PI / (1.0 - nu));

  result[4]=b1 / 2 * (1.0 / 4.0 * (
          (-2 + 2 * nu) * N1 * rFib_ry3 * cotB * cotB
          - N1 * y2 / (W6 * W6) * ((1 - W5) * cotB - y1 / W6 * W4) * (y3b / rb + 1)
          + N1 * y2 / W6 * (
              0.5 * a / (rb * rb * rb) * 2 * y3b * cotB
              + y1 / (W6 * W6) * W4 * (y3b / rb + 1)
              + 0.5 * y1 / W6 * a / (rb * rb * rb) * 2 * y3b
          )
          - N1 * y2 * cosB * cotB / (W7 * W7) * W2 * W3
          - 0.5 * N1 * y2 * cosB * cotB / W7 * a / (rb * rb * rb) * 2 * y3b
          + a / (rb * rb * rb) * y2 * cotB
          - 1.5 * a * y2 * W8 * cotB / (rb * rb * rb * rb * rb) * 2 * y3b
          + y2 / rb / W6 * (-N1 * cotB + y1 / W6 * W5 + a * y1 / rb2)
          - 0.5 * y2 * W8 / (rb * rb * rb) / W6 * (-N1 * cotB + y1 / W6 * W5 + a * y1 / rb2) * 2 * y3b
          - y2 * W8 / rb / (W6 * W6) * (-N1 * cotB + y1 / W6 * W5 + a * y1 / rb2) * (y3b / rb + 1)
          + y2 * W8 / rb / W6 * (
              - y1 / (W6 * W6) * W5 * (y3b / rb + 1)
              - 0.5 * y1 / W6 * a / (rb * rb * rb) * 2 * y3b
              - a * y1 / (rb2 * rb2) * 2 * y3b
          )
          + y2 / rb / W7 * (
              cosB / W7 * (
                  W1 * (N1 * cosB - a / rb) * cotB
                  + (2 - 2 * nu) * (rb * sinB - y1) * cosB
              )
              - a * y3b * cosB * cotB / rb2
          )
          - 0.5 * y2 * W8 / (rb * rb * rb) / W7 * (
              cosB / W7 * (
                  W1 * (N1 * cosB - a / rb) * cotB
                  + (2 - 2 * nu) * (rb * sinB - y1) * cosB
              )
              - a * y3b * cosB * cotB / rb2
          ) * 2 * y3b
          - y2 * W8 / rb / (W7 * W7) * (
              cosB / W7 * (
                  W1 * (N1 * cosB - a / rb) * cotB
                  + (2 - 2 * nu) * (rb * sinB - y1) * cosB
              )
              - a * y3b * cosB * cotB / rb2
          ) * W3
          + y2 * W8 / rb / W7 * (
              - cosB / (W7 * W7) * (
                  W1 * (N1 * cosB - a / rb) * cotB
                  + (2 - 2 * nu) * (rb * sinB - y1) * cosB
              ) * W3
              + cosB / W7 * (
                  (cosB * y3b / rb + 1) * (N1 * cosB - a / rb) * cotB
                  + 0.5 * W1 * a / (rb * rb * rb) * 2 * y3b * cotB
                  + 0.5 * (2 - 2 * nu) / rb * sinB * 2 * y3b * cosB
              )
              - a * cosB * cotB / rb2
              + a * y3b * cosB * cotB / (rb2 * rb2) * 2 * y3b
          )
      ) / PI / (1.0 - nu))+
      b2 / 2 * (1.0 / 4.0 * (
          N1 * (
              ((2 - 2 * nu) * cotB * cotB + nu) * (y3b / rb + 1) / W6
              - ((2 - 2 * nu) * cotB * cotB + 1) * cosB * W3 / W7
          )
          - N1 / (W6 * W6) * (
              -N1 * y1 * cotB + nu * y3b - a + a * y1 * cotB / rb + y1 * y1 / W6 * W4
          ) * (y3b / rb + 1)
          + N1 / W6 * (
              nu
              - 0.5 * a * y1 * cotB / (rb * rb * rb) * 2.0 * y3b
              - y1 * y1 / (W6 * W6) * W4 * (y3b / rb + 1)
              - 0.5 * y1 * y1 / W6 * a / (rb * rb * rb) * 2.0 * y3b
          )
          + N1 * cotB / (W7 * W7) * (z1b * cosB - a * (rb * sinB - y1) / rb / cosB) * W3
          - N1 * cotB / W7 * (
              cosB * sinB
              - 0.5 * a / rb2 * sinB * 2.0 * y3b / cosB
              + 0.5 * a * (rb * sinB - y1) / (rb * rb * rb) / cosB * 2.0 * y3b
          )
          - a / (rb * rb * rb) * y1 * cotB
          + 1.5 * a * y1 * W8 * cotB / (rb * rb * rb * rb * rb) * 2.0 * y3b
          + 1.0 / W6 * (
              2 * nu
              + 1.0 / rb * (N1 * y1 * cotB + a)
              - y1 * y1 / rb / W6 * W5
              - a * y1 * y1 / (rb * rb * rb)
          )
          - W8 / (W6 * W6) * (
              2 * nu
              + 1.0 / rb * (N1 * y1 * cotB + a)
              - y1 * y1 / rb / W6 * W5
              - a * y1 * y1 / (rb * rb * rb)
          ) * (y3b / rb + 1)
          + W8 / W6 * (
              -0.5 / (rb * rb * rb) * (N1 * y1 * cotB + a) * 2.0 * y3b
              + 0.5 * y1 * y1 / (rb * rb * rb) / W6 * W5 * 2.0 * y3b
              + y1 * y1 / rb / (W6 * W6) * W5 * (y3b / rb + 1)
              + 0.5 * y1 * y1 / (rb2 * rb2) / W6 * a * 2.0 * y3b
              + 1.5 * a * y1 * y1 / (rb * rb * rb * rb * rb) * 2.0 * y3b
          )
          + cotB / W7 * (
              -cosB * sinB
              + a * y1 * y3b / (rb * rb * rb) / cosB
              + (rb * sinB - y1) / rb * ((2 - 2 * nu) * cosB - W1 / W7 * W9)
          )
          - W8 * cotB / (W7 * W7) * (
              -cosB * sinB
              + a * y1 * y3b / (rb * rb * rb) / cosB
              + (rb * sinB - y1) / rb * ((2 - 2 * nu) * cosB - W1 / W7 * W9)
          ) * W3
          + W8 * cotB / W7 * (
              a / (rb * rb * rb) / cosB * y1
              - 1.5 * a * y1 * y3b / (rb * rb * rb * rb * rb) / cosB * 2.0 * y3b
              + 0.5 / rb2 * sinB * 2.0 * y3b * ((2 - 2 * nu) * cosB - W1 / W7 * W9)
              - 0.5 * (rb * sinB - y1) / (rb * rb * rb) * ((2 - 2 * nu) * cosB - W1 / W7 * W9) * 2.0 * y3b
              + (rb * sinB - y1) / rb * (
                  -(cosB * y3b / rb + 1) / W7 * W9
                  + W1 / (W7 * W7) * W9 * W3
                  + 0.5 * W1 / W7 * a / (rb * rb * rb) / cosB * 2.0 * y3b
              )
          )
      ) / PI / (1.0 - nu))+
  b3 / 2.0 * (1.0 / 4.0 * (
      N1 * (
          - y2 / (W6 * W6) * (1.0 + a / rb) * (y3b / rb + 1.0)
          - 0.5 * y2 / W6 * a / (rb * rb * rb) * 2.0 * y3b
          + y2 * cosB / (W7 * W7) * W2 * W3
          + 0.5 * y2 * cosB / W7 * a / (rb * rb * rb) * 2.0 * y3b
      )
      - y2 / rb * (a / rb2 + 1.0 / W6)
      + 0.5 * y2 * W8 / (rb * rb * rb) * (a / rb2 + 1.0 / W6) * 2.0 * y3b
      - y2 * W8 / rb * (- a / (rb2 * rb2) * 2.0 * y3b - 1.0 / (W6 * W6) * (y3b / rb + 1.0))
      + y2 * cosB / rb / W7 * (W1 / W7 * W2 + a * y3b / rb2)
      - 0.5 * y2 * W8 * cosB / (rb * rb * rb) / W7 * (W1 / W7 * W2 + a * y3b / rb2) * 2.0 * y3b
      - y2 * W8 * cosB / rb / (W7 * W7) * (W1 / W7 * W2 + a * y3b / rb2) * W3
      + y2 * W8 * cosB / rb / W7 * (
          (cosB * y3b / rb + 1.0) / W7 * W2
          - W1 / (W7 * W7) * W2 * W3
          - 0.5 * W1 / W7 * a / (rb * rb * rb) * 2.0 * y3b
          + a / rb2
          - a * y3b / (rb2 * rb2) * 2.0 * y3b
      )
  ) / PI / (1.0 - nu))+
  b1 / 2.0 * (1.0 / 4.0 * (
      (2.0 - 2.0 * nu) * (
          N1 * rFib_ry1 * cotB
          - y1 / (W6 * W6) * W5 / rb * y2
          - y2 / W6 * a / (rb * rb * rb) * y1
          + y2 * cosB / (W7 * W7) * W2 * (y1 / rb - sinB)
          + y2 * cosB / W7 * a / (rb * rb * rb) * y1
      )
      - y2 * W8 / (rb * rb * rb) * (2.0 * nu / W6 + a / rb2) * y1
      + y2 * W8 / rb * (
          -2.0 * nu / (W6 * W6) / rb * y1
          -2.0 * a / (rb2 * rb2) * y1
      )
      - y2 * W8 * cosB / (rb * rb * rb) / W7 * (1.0 - 2.0 * nu - W1 / W7 * W2 - a * y3b / rb2) * y1
      - y2 * W8 * cosB / rb / (W7 * W7) * (1.0 - 2.0 * nu - W1 / W7 * W2 - a * y3b / rb2) * (y1 / rb - sinB)
      + y2 * W8 * cosB / rb / W7 * (
          -1.0 / rb * cosB * y1 / W7 * W2
          + W1 / (W7 * W7) * W2 * (y1 / rb - sinB)
          + W1 / W7 * a / (rb * rb * rb) * y1
          + 2.0 * a * y3b / (rb2 * rb2) * y1
      )
  ) / PI / (1.0 - nu))+
  b2 / 2.0 * (1.0 / 4.0 * (
      (-2.0 + 2.0 * nu) * N1 * cotB * (
          1.0 / rb * y1 / W6 - cosB * (y1 / rb - sinB) / W7
      )
      - (2.0 - 2.0 * nu) / W6 * W5
      + (2.0 - 2.0 * nu) * y1 * y1 / (W6 * W6) * W5 / rb
      + (2.0 - 2.0 * nu) * y1 * y1 / W6 * a / (rb * rb * rb)
      + (2.0 - 2.0 * nu) * cosB / W7 * W2
      - (2.0 - 2.0 * nu) * z1b / (W7 * W7) * W2 * (y1 / rb - sinB)
      - (2.0 - 2.0 * nu) * z1b / W7 * a / (rb * rb * rb) * y1
      - W8 / (rb * rb * rb) * (N1 * cotB - 2.0 * nu * y1 / W6 - a * y1 / rb2) * y1
      + W8 / rb * (
          -2.0 * nu / W6 + 2.0 * nu * y1 * y1 / (W6 * W6) / rb
          - a / rb2 + 2.0 * a * y1 * y1 / (rb2 * rb2)
      )
      + W8 / (W7 * W7) * (
          cosB * sinB
          + W1 * cotB / rb * ((2.0 - 2.0 * nu) * cosB - W1 / W7)
          + a / rb * (sinB - y3b * z1b / rb2 - z1b * W1 / rb / W7)
      ) * (y1 / rb - sinB)
      - W8 / W7 * (
          1.0 / rb2 * cosB * y1 * cotB * ((2.0 - 2.0 * nu) * cosB - W1 / W7)
          - W1 * cotB / (rb * rb * rb) * ((2.0 - 2.0 * nu) * cosB - W1 / W7) * y1
          + W1 * cotB / rb * (
              -1.0 / rb * cosB * y1 / W7 + W1 / (W7 * W7) * (y1 / rb - sinB)
          )
          - a / (rb * rb * rb) * (sinB - y3b * z1b / rb2 - z1b * W1 / rb / W7) * y1
          + a / rb * (
              -y3b * cosB / rb2
              + 2.0 * y3b * z1b / (rb2 * rb2) * y1
              - cosB * W1 / rb / W7
              - z1b / rb2 * cosB * y1 / W7
              + z1b * W1 / (rb * rb * rb) / W7 * y1
              + z1b * W1 / rb / (W7 * W7) * (y1 / rb - sinB)
          )
      )
  ) / PI / (1.0 - nu))+
      b3 / 2 * (1.0 / 4 * ((2 - 2 * nu) * rFib_ry1
      - (2 - 2 * nu) * y2 * sinB / (W7 * W7) * W2 * (y1 / rb - sinB)
      - (2 - 2 * nu) * y2 * sinB / W7 * a / (rb * rb * rb) * y1
      - y2 * W8 * sinB / (rb * rb * rb) / W7 * (1 + W1 / W7 * W2 + a * y3b / rb2) * y1
      - y2 * W8 * sinB / rb / (W7 * W7) * (1 + W1 / W7 * W2 + a * y3b / rb2) * (y1 / rb - sinB)
      + y2 * W8 * sinB / rb / W7 * (1 / rb * cosB * y1 / W7 * W2
      - W1 / (W7 * W7) * W2 * (y1 / rb - sinB)
      - W1 / W7 * a / (rb * rb * rb) * y1
      - 2 * a * y3b / (rb2 * rb2) * y1))
      / PI / (1 - nu));

  result[5]=b1 / 2 * (1.0 / 4 * (N1 * (((2 - 2 * nu) * cotB * cotB - nu) * (y3b / rb + 1) / W6
      - ((2 - 2 * nu) * cotB * cotB + 1 - 2 * nu) * cosB * W3 / W7)
      + N1 / (W6 * W6) * (y1 * cotB * (1 - W5) + nu * y3b - a + y2 * y2 / W6 * W4) * (y3b / rb + 1)
      - N1 / W6 * (0.5 * a * y1 * cotB / (rb * rb * rb) * 2 * y3b + nu
      - y2 * y2 / (W6 * W6) * W4 * (y3b / rb + 1)
      - 0.5 * y2 * y2 / W6 * a / (rb * rb * rb) * 2 * y3b)
      - N1 * sinB * cotB / W7 * W2
      + N1 * z1b * cotB / (W7 * W7) * W2 * W3
      + 0.5 * N1 * z1b * cotB / W7 * a / (rb * rb * rb) * 2 * y3b
      - a / (rb * rb * rb) * y1 * cotB
      + 1.5 * a * y1 * W8 * cotB / (rb * rb * rb * rb * rb) * 2 * y3b
      + 1 / W6 * (-2 * nu + 1 / rb * (N1 * y1 * cotB - a)
      + y2 * y2 / rb / W6 * W5 + a * y2 * y2 / (rb * rb * rb))
      - W8 / (W6 * W6) * (-2 * nu + 1 / rb * (N1 * y1 * cotB - a)
      + y2 * y2 / rb / W6 * W5 + a * y2 * y2 / (rb * rb * rb)) * (y3b / rb + 1)
      + W8 / W6 * (-0.5 / (rb * rb * rb) * (N1 * y1 * cotB - a) * 2 * y3b
      - 0.5 * y2 * y2 / (rb * rb * rb) / W6 * W5 * 2 * y3b
      - y2 * y2 / rb / (W6 * W6) * W5 * (y3b / rb + 1)
      - 0.5 * y2 * y2 / (rb2 * rb2) / W6 * a * 2 * y3b
      - 1.5 * a * y2 * y2 / (rb * rb * rb * rb * rb) * 2 * y3b)
      + 1 / W7 * (cosB * cosB - 1 / rb * (N1 * z1b * cotB + a * cosB)
      + a * y3b * z1b * cotB / (rb * rb * rb)
      - 1 / rb / W7 * (y2 * y2 * cosB * cosB - a * z1b * cotB / rb * W1))
      - W8 / (W7 * W7) * (cosB * cosB - 1 / rb * (N1 * z1b * cotB + a * cosB)
      + a * y3b * z1b * cotB / (rb * rb * rb)
      - 1 / rb / W7 * (y2 * y2 * cosB * cosB - a * z1b * cotB / rb * W1)) * W3
      + W8 / W7 * (0.5 / (rb * rb * rb) * (N1 * z1b * cotB + a * cosB) * 2 * y3b
      - 1 / rb * N1 * sinB * cotB
      + a * z1b * cotB / (rb * rb * rb)
      + a * y3b * sinB * cotB / (rb * rb * rb)
      - 1.5 * a * y3b * z1b * cotB / (rb * rb * rb * rb * rb) * 2 * y3b
      + 0.5 / (rb * rb * rb) / W7 * (y2 * y2 * cosB * cosB - a * z1b * cotB / rb * W1) * 2 * y3b
      + 1 / rb / (W7 * W7) * (y2 * y2 * cosB * cosB - a * z1b * cotB / rb * W1) * W3
      - 1 / rb / W7 * (-a * sinB * cotB / rb * W1
      + 0.5 * a * z1b * cotB / (rb * rb * rb) * W1 * 2 * y3b
      - a * z1b * cotB / rb * (cosB * y3b / rb + 1))))
      / PI / (1 - nu))+
  b2 / 2 * (1.0 / 4 * ((2 - 2 * nu) * N1 * rFib_ry3 * cotB * cotB
      - N1 * y2 / (W6 * W6) * ((W5 - 1) * cotB + y1 / W6 * W4) * (y3b / rb + 1)
      + N1 * y2 / W6 * (-0.5 * a / pow(rb, 3) * 2 * y3b * cotB
      - y1 / (W6 * W6) * W4 * (y3b / rb + 1)
      - 0.5 * y1 / W6 * a / pow(rb, 3) * 2 * y3b)
      + N1 * y2 * cotB / (W7 * W7) * W9 * W3
      + 0.5 * N1 * y2 * cotB / W7 * a / pow(rb, 3) / cosB * 2 * y3b
      - a / pow(rb, 3) * y2 * cotB
      + 1.5 * a * y2 * W8 * cotB / pow(rb, 5) * 2 * y3b
      + y2 / rb / W6 * (N1 * cotB - 2 * nu * y1 / W6 - a * y1 / rb * (1 / rb + 1 / W6))
      - 0.5 * y2 * W8 / pow(rb, 3) / W6 * (N1 * cotB - 2 * nu * y1 / W6 - a * y1 / rb * (1 / rb + 1 / W6)) * 2 * y3b
      - y2 * W8 / rb / (W6 * W6) * (N1 * cotB - 2 * nu * y1 / W6 - a * y1 / rb * (1 / rb + 1 / W6)) * (y3b / rb + 1)
      + y2 * W8 / rb / W6 * (2 * nu * y1 / (W6 * W6) * (y3b / rb + 1)
      + 0.5 * a * y1 / pow(rb, 3) * (1 / rb + 1 / W6) * 2 * y3b
      - a * y1 / rb * (-0.5 / pow(rb, 3) * 2 * y3b - 1 / (W6 * W6) * (y3b / rb + 1)))
      + y2 * cotB / rb / W7 * ((-2 + 2 * nu) * cosB + W1 / W7 * W9 + a * y3b / rb2 / cosB)
      - 0.5 * y2 * W8 * cotB / pow(rb, 3) / W7 * ((-2 + 2 * nu) * cosB + W1 / W7 * W9 + a * y3b / rb2 / cosB) * 2 * y3b
      - y2 * W8 * cotB / rb / (W7 * W7) * ((-2 + 2 * nu) * cosB + W1 / W7 * W9 + a * y3b / rb2 / cosB) * W3
      + y2 * W8 * cotB / rb / W7 * ((cosB * y3b / rb + 1) / W7 * W9
      - W1 / (W7 * W7) * W9 * W3
      - 0.5 * W1 / W7 * a / pow(rb, 3) / cosB * 2 * y3b
      + a / rb2 / cosB
      - a * y3b / (rb2 * rb2) / cosB * 2 * y3b))) / PI / (1 - nu)+
  b3 / 2 * (1.0 / 4 * (N1 * (
      -sinB * W3 / W7
      + y1 / (W6 * W6) * (1 + a / rb) * (y3b / rb + 1)
      + 0.5 * y1 / W6 * a / pow(rb, 3) * 2 * y3b
      + sinB / W7 * W2
      - z1b / (W7 * W7) * W2 * W3
      - 0.5 * z1b / W7 * a / pow(rb, 3) * 2 * y3b)
      + y1 / rb * (a / rb2 + 1 / W6)
      - 0.5 * y1 * W8 / pow(rb, 3) * (a / rb2 + 1 / W6) * 2 * y3b
      + y1 * W8 / rb * (-a / (rb2 * rb2) * 2 * y3b - 1 / (W6 * W6) * (y3b / rb + 1))
      - 1 / W7 * (sinB * (cosB - a / rb) + z1b / rb * (1 + a * y3b / rb2) - 1.0 / rb / W7 * (y2 * y2 * cosB * sinB - a * z1b / rb * W1))
      + W8 / (W7 * W7) * (sinB * (cosB - a / rb) + z1b / rb * (1 + a * y3b / rb2) - 1 / rb / W7 * (y2 * y2 * cosB * sinB - a * z1b / rb * W1)) * W3
      - W8 / W7 * (
          0.5 * sinB * a / pow(rb, 3) * 2 * y3b
          + sinB / rb * (1 + a * y3b / rb2)
          - 0.5 * z1b / pow(rb, 3) * (1 + a * y3b / rb2) * 2 * y3b
          + z1b / rb * (a / rb2 - a * y3b / (rb2 * rb2) * 2 * y3b)
          + 0.5 / pow(rb, 3) / W7 * (y2 * y2 * cosB * sinB - a * z1b / rb * W1) * 2 * y3b
          + 1 / rb / (W7 * W7) * (y2 * y2 * cosB * sinB - a * z1b / rb * W1) * W3
          - 1.0 / rb / W7 * (-a * sinB / rb * W1 + 0.5 * a * z1b / pow(rb, 3) * W1 * 2 * y3b - a * z1b / rb * (cosB * y3b / rb + 1))))
      / PI / (1 - nu))+
  b1 / 2 * (1.0 / 4 * (
      (2 - 2 * nu) * (
          N1 * rFib_ry2 * cotB
          + 1.0 / W6 * W5
          - y2 * y2 / (W6 * W6) * W5 / rb
          - y2 * y2 / W6 * a / pow(rb, 3)
          - cosB / W7 * W2
          + y2 * y2 * cosB / (W7 * W7) * W2 / rb
          + y2 * y2 * cosB / W7 * a / pow(rb, 3)
      )
      + W8 / rb * (2 * nu / W6 + a / rb2)
      - y2 * y2 * W8 / pow(rb, 3) * (2 * nu / W6 + a / rb2)
      + y2 * W8 / rb * (-2 * nu / (W6 * W6) / rb * y2 - 2 * a / (rb2 * rb2) * y2)
      + W8 * cosB / rb / W7 * (1 - 2 * nu - W1 / W7 * W2 - a * y3b / rb2)
      - y2 * y2 * W8 * cosB / pow(rb, 3) / W7 * (1 - 2 * nu - W1 / W7 * W2 - a * y3b / rb2)
      - y2 * y2 * W8 * cosB / (rb2 * (W7 * W7)) * (1 - 2 * nu - W1 / W7 * W2 - a * y3b / rb2)
      + y2 * W8 * cosB / rb / W7 * (-1.0 / rb * cosB * y2 / W7 * W2 + W1 / (W7 * W7) * W2 / rb * y2 + W1 / W7 * a / pow(rb, 3) * y2 + 2 * a * y3b / (rb2 * rb2) * y2)
  ) / PI / (1 - nu))+
  b2 / 2 * (1.0 / 4 * (
      (-2 + 2 * nu) * N1 * cotB * (1.0 / rb * y2 / W6 - cosB / rb * y2 / W7)
      + (2 - 2 * nu) * y1 / (W6 * W6) * W5 / rb * y2
      + (2 - 2 * nu) * y1 / W6 * a / pow(rb, 3) * y2
      - (2 - 2 * nu) * z1b / (W7 * W7) * W2 / rb * y2
      - (2 - 2 * nu) * z1b / W7 * a / pow(rb, 3) * y2
      - W8 / pow(rb, 3) * (N1 * cotB - 2 * nu * y1 / W6 - a * y1 / rb2) * y2
      + W8 / rb * (2 * nu * y1 / (W6 * W6) / rb * y2 + 2 * a * y1 / (rb2 * rb2) * y2)
      + W8 / (W7 * W7) * (cosB * sinB + W1 * cotB / rb * ((2 - 2 * nu) * cosB - W1 / W7) + a / rb * (sinB - y3b * z1b / rb2 - z1b * W1 / rb / W7)) / rb * y2
      - W8 / W7 * (
          1.0 / (rb2) * cosB * y2 * cotB * ((2 - 2 * nu) * cosB - W1 / W7)
          - W1 * cotB / pow(rb, 3) * ((2 - 2 * nu) * cosB - W1 / W7) * y2
          + W1 * cotB / rb * (-cosB / rb * y2 / W7 + W1 / (W7 * W7) / rb * y2)
          - a / pow(rb, 3) * (sinB - y3b * z1b / rb2 - z1b * W1 / rb / W7) * y2
          + a / rb * (2 * y3b * z1b / (rb2 * rb2) * y2 - z1b / rb2 * cosB * y2 / W7 + z1b * W1 / pow(rb, 3) / W7 * y2 + z1b * W1 / (rb2 * (W7 * W7)) * y2)
      )
  ) / PI / (1 - nu))+
  b3 / 2 * (1.0 / 4 * (
      (2 - 2 * nu) * rFib_ry2
      + (2 - 2 * nu) * sinB / W7 * W2
      - (2 - 2 * nu) * y2 * y2 * sinB / (W7 * W7) * W2 / rb
      - (2 - 2 * nu) * y2 * y2 * sinB / W7 * a / pow(rb, 3)
      + W8 * sinB / rb / W7 * (1 + W1 / W7 * W2 + a * y3b / rb2)
      - y2 * y2 * W8 * sinB / pow(rb, 3) / W7 * (1 + W1 / W7 * W2 + a * y3b / rb2)
      - y2 * y2 * W8 * sinB / (rb2 * W7 * W7) * (1 + W1 / W7 * W2 + a * y3b / rb2)
      + y2 * W8 * sinB / rb / W7 * (
          1.0 / rb * cosB * y2 / W7 * W2
          - W1 / (W7 * W7) * W2 / rb * y2
          - W1 / W7 * a / pow(rb, 3) * y2
          - 2 * a * y3b / (rb2 * rb2) * y2
      )
  ) / PI / (1 - nu));

  return result;
}

// Preserve the legacy trig/pow evaluations for ineligible cache calls.
template <class Slip>
std::array<Slip, 6> AngDisStrainFSC(
    double y1, double y2, double y3, double beta,
    Slip b1, Slip b2, Slip b3, double nu, double a) {
  double sinB = sin(beta);
  double cosB = cos(beta);
  double cotB = 1.0 / tan(beta);
  return AngDisStrainFSCWithTrig(y1, y2, y3, sinB, cosB, cotB,
                                       b1, b2, b3, nu, a);
}

// Cache only the original runtime libm results, with the v4 eligibility guard.
// Cache hits do not reproduce per-call errno/exception-flag timing.
template <class Slip>
std::array<Slip, 6> AngDisStrainFSCCpu(
    double y1, double y2, double y3, double beta,
    Slip b1, Slip b2, Slip b3, double nu, double a) {
  if (!canCacheCpuAngularTrig(beta))
    return AngDisStrainFSC(y1, y2, y3, beta, b1, b2, b3, nu, a);
  const auto trig = cachedCpuAngularTrig(beta);
  return AngDisStrainFSCWithTrig(y1, y2, y3, trig.sinB, trig.cosB,
                                      trig.cotB, b1, b2, b3, nu, a);
}

struct EdgeGeometry {
  Vec3 pa{}, pb{};
  Vec3 rotation[3]{};
  Vec3 yAB{}, slip{};
  double beta{0.0};
  bool zero{false};
};

EdgeGeometry PrepareEdge(const double* PA, const double* PB, const Vec3& B_vec) {
  EdgeGeometry g;
  g.pa = {PA[0], PA[1], PA[2]};
  g.pb = {PB[0], PB[1], PB[2]};
  const Vec3 SideVec{PB[0] - PA[0], PB[1] - PA[1], PB[2] - PA[2]};
  const Vec3 eZ{0.0, 0.0, 1.0};
  const double dotVal = -(SideVec[0]*eZ[0] + SideVec[1]*eZ[1] + SideVec[2]*eZ[2]);
  const double normSide = std::sqrt(SideVec[0]*SideVec[0] + SideVec[1]*SideVec[1] + SideVec[2]*SideVec[2]);
  g.beta = std::acos(dotVal / normSide);
  const double eps = 2.2204e-16;
  g.zero = std::fabs(g.beta) < eps || std::fabs(PI - g.beta) < eps;
  if (g.zero) return g;

  Vec3 ey1{SideVec[0], SideVec[1], 0.0};
  const double ey1_len = std::sqrt(ey1[0]*ey1[0] + ey1[1]*ey1[1]);
  if (ey1_len != 0.0) {
    ey1[0] /= ey1_len;
    ey1[1] /= ey1_len;
  }
  const Vec3 ey3{-eZ[0], -eZ[1], -eZ[2]};
  const Vec3 ey2{ey3[1]*ey1[2] - ey3[2]*ey1[1],
                 ey3[2]*ey1[0] - ey3[0]*ey1[2],
                 ey3[0]*ey1[1] - ey3[1]*ey1[0]};
  g.rotation[0] = {ey1[0], ey2[0], ey3[0]};
  g.rotation[1] = {ey1[1], ey2[1], ey3[1]};
  g.rotation[2] = {ey1[2], ey2[2], ey3[2]};
  const auto& A = g.rotation;
  for (std::size_t i = 0; i < 3; ++i) {
    g.yAB[i] = SideVec[0]*A[0][i] + SideVec[1]*A[1][i] + SideVec[2]*A[2][i];
    g.slip[i] = A[0][i]*B_vec[0] + A[1][i]*B_vec[1] + A[2][i]*B_vec[2];
  }
  return g;
}

StressStrain EvaluateEdge(const EdgeGeometry& g, const Vec3& observation,
                          double mu, double lambda) {
  if (g.zero) return {};
  const double nu = 1.0 / (1.0 + lambda / mu) / 2.0;
  const double dx = observation[0] - g.pa[0];
  const double dy = observation[1] - g.pa[1];
  const double dz = observation[2] - g.pa[2];
  const auto& A = g.rotation;
  Vec3 yA, yB;
  for (std::size_t i = 0; i < 3; ++i) {
    yA[i] = dx * A[0][i] + dy * A[1][i] + dz * A[2][i];
    yB[i] = yA[i] - g.yAB[i];
  }
  const bool reverse = g.beta * yA[0] >= 0;
  auto bv = g.slip;
  if (reverse) {
    yA[0] = -yA[0]; yA[1] = -yA[1];
    yB[0] = -yB[0]; yB[1] = -yB[1];
    bv[0] = -bv[0]; bv[1] = -bv[1];
  }
  const double beta = reverse ? PI - g.beta : g.beta;
  auto eA = AngDisStrainFSCCpu(yA[0], yA[1], yA[2], beta,
                             bv[0], bv[1], bv[2], nu, -g.pa[2]);
  auto eB = AngDisStrainFSCCpu(yB[0], yB[1], yB[2], beta,
                             bv[0], bv[1], bv[2], nu, -g.pb[2]);
  if (reverse) {
    eA[4] = -eA[4]; eA[5] = -eA[5];
    eB[4] = -eB[4]; eB[5] = -eB[5];
  }
  Tensor6 strain;
  for (std::size_t i = 0; i < 6; ++i) strain[i] = eB[i] - eA[i];
  StressStrain result;
  result.strain = TensTrans(strain, A);
  result.stress = StressFromStrain(result.strain, mu, lambda);
  return result;
}

std::array<StressStrain, 3> EvaluateEdgeModes(
    const std::array<EdgeGeometry, 3>& modes, const Vec3& observation,
    double mu, double lambda) {
  const auto& g = modes[0];
  if (g.zero) return {};
  const double nu = 1.0 / (1.0 + lambda / mu) / 2.0;
  const double dx = observation[0] - g.pa[0];
  const double dy = observation[1] - g.pa[1];
  const double dz = observation[2] - g.pa[2];
  const auto& A = g.rotation;
  Vec3 yA, yB;
  for (std::size_t i = 0; i < 3; ++i) {
    yA[i] = dx * A[0][i] + dy * A[1][i] + dz * A[2][i];
    yB[i] = yA[i] - g.yAB[i];
  }
  const bool reverse = g.beta * yA[0] >= 0;
  SlipModes b1, b2, b3;
  for (std::size_t mode = 0; mode < 3; ++mode) {
    auto bv = modes[mode].slip;
    if (reverse) {
      bv[0] = -bv[0]; bv[1] = -bv[1];
    }
    b1.values[mode] = bv[0];
    b2.values[mode] = bv[1];
    b3.values[mode] = bv[2];
  }
  if (reverse) {
    yA[0] = -yA[0]; yA[1] = -yA[1];
    yB[0] = -yB[0]; yB[1] = -yB[1];
  }
  const double beta = reverse ? PI - g.beta : g.beta;
  const auto eA = AngDisStrainFSCCpu(yA[0], yA[1], yA[2], beta,
                                  b1, b2, b3, nu, -g.pa[2]);
  const auto eB = AngDisStrainFSCCpu(yB[0], yB[1], yB[2], beta,
                                  b1, b2, b3, nu, -g.pb[2]);
  std::array<StressStrain, 3> result;
  for (std::size_t mode = 0; mode < 3; ++mode) {
    Tensor6 strain;
    for (std::size_t i = 0; i < 6; ++i) {
      double a = eA[i].values[mode], b = eB[i].values[mode];
      if (reverse && i >= 4) { a = -a; b = -b; }
      strain[i] = b - a;
    }
    result[mode].strain = TensTrans(strain, A);
    result[mode].stress = StressFromStrain(result[mode].strain, mu, lambda);
  }
  return result;
}

Vec3 GlobalSlip(const double* p1, const double* p2, const double* p3,
                double Ss, double Ds, double Ts) {
  Vec3 basis[3];
  TriangleBasis(p1, p2, p3, basis, true);
  Vec3 slip;
  for (std::size_t i = 0; i < 3; ++i) {
    slip[i] = basis[0][i]*Ts + basis[1][i]*Ss + basis[2][i]*Ds;
  }
  return slip;
}
}  // namespace
}  // namespace td_internal

void TriangleDislocationStressHalfSpace(
    const double *x, const double *y, const double *z, std::size_t n_receivers,
    const double *p1, const double *p2, const double *p3,
    double strike_slip, double dip_slip, double tensile_slip,
    double shear_modulus, double lame_lambda,
    double *stress, double *strain) {
  if (n_receivers == 0) return;
  if (*std::max_element(z, z + n_receivers) > 0 ||
      p1[2] > 0 || p2[2] > 0 || p3[2] > 0) {
    std::cout << "Half-space solution: Z coordinates must be negative!" << std::endl;
  }
  const auto geometry = td_internal::PrepareFullSpace(p1, p2, p3);
  const td_internal::Vec3 p1_image{p1[0], p1[1], -p1[2]};
  const td_internal::Vec3 p2_image{p2[0], p2[1], -p2[2]};
  const td_internal::Vec3 p3_image{p3[0], p3[1], -p3[2]};
  const auto image_geometry = td_internal::PrepareFullSpace(
      p1_image.data(), p2_image.data(), p3_image.data());
  const auto slip = td_internal::GlobalSlip(p1, p2, p3, strike_slip,
                                            dip_slip, tensile_slip);
  const td_internal::EdgeGeometry edges[3] = {
      td_internal::PrepareEdge(p1, p2, slip),
      td_internal::PrepareEdge(p2, p3, slip),
      td_internal::PrepareEdge(p3, p1, slip)};
  const bool surface_triangle = p1[2] == 0 && p2[2] == 0 && p3[2] == 0;
  for (std::size_t i = 0; i < n_receivers; ++i) {
    const td_internal::Vec3 observation{x[i], y[i], z[i]};
    const auto main = td_internal::EvaluateFullSpace(
        geometry, observation, strike_slip, dip_slip, tensile_slip,
        shear_modulus, lame_lambda);
    td_internal::StressStrain correction;
    for (const auto& edge : edges) {
      const auto term = td_internal::EvaluateEdge(edge, observation,
                                                  shear_modulus, lame_lambda);
      // Stress and strain are accumulated separately, as in TDstress_HarFunc.
      // Converting their total afterward changes rounding in the cancellation
      // between the main, image, and free-surface terms.
      for (std::size_t k = 0; k < 6; ++k) {
        correction.strain[k] = correction.strain[k] + term.strain[k];
        correction.stress[k] = correction.stress[k] + term.stress[k];
      }
    }
    auto image = td_internal::EvaluateFullSpace(
        image_geometry, observation, strike_slip, dip_slip, tensile_slip,
        shear_modulus, lame_lambda);
    if (surface_triangle) {
      image.stress[4] = -image.stress[4]; image.stress[5] = -image.stress[5];
      image.strain[4] = -image.strain[4]; image.strain[5] = -image.strain[5];
    }
    for (std::size_t k = 0; k < 6; ++k) {
      stress[6 * i + k] = main.stress[k] + correction.stress[k] + image.stress[k];
      strain[6 * i + k] = main.strain[k] + correction.strain[k] + image.strain[k];
    }
  }
}
void TriangleDislocationStressHalfSpaceAllModes(
    const double *x, const double *y, const double *z, std::size_t n_receivers,
    const double *p1, const double *p2, const double *p3, const double *slips,
    double shear_modulus, double lame_lambda, double *stress, double *strain) {
  if (n_receivers == 0) return;
  if (*std::max_element(z, z + n_receivers) > 0 ||
      p1[2] > 0 || p2[2] > 0 || p3[2] > 0) {
    std::cout << "Half-space solution: Z coordinates must be negative!" << std::endl;
  }
  const auto geometry = td_internal::PrepareFullSpace(p1, p2, p3);
  const td_internal::Vec3 p1_image{p1[0], p1[1], -p1[2]};
  const td_internal::Vec3 p2_image{p2[0], p2[1], -p2[2]};
  const td_internal::Vec3 p3_image{p3[0], p3[1], -p3[2]};
  const auto image_geometry = td_internal::PrepareFullSpace(
      p1_image.data(), p2_image.data(), p3_image.data());
  std::array<td_internal::EdgeGeometry, 3> edges[3];
  for (std::size_t mode = 0; mode < 3; ++mode) {
    const auto slip = td_internal::GlobalSlip(p1, p2, p3, slips[3 * mode],
                                              slips[3 * mode + 1], slips[3 * mode + 2]);
    edges[0][mode] = td_internal::PrepareEdge(p1, p2, slip);
    edges[1][mode] = td_internal::PrepareEdge(p2, p3, slip);
    edges[2][mode] = td_internal::PrepareEdge(p3, p1, slip);
  }
  const bool surface_triangle = p1[2] == 0 && p2[2] == 0 && p3[2] == 0;
  for (std::size_t i = 0; i < n_receivers; ++i) {
    const td_internal::Vec3 observation{x[i], y[i], z[i]};
    std::array<td_internal::StressStrain, 3> correction;
    for (const auto& edge : edges) {
      const auto term = td_internal::EvaluateEdgeModes(edge, observation,
                                                       shear_modulus, lame_lambda);
      for (std::size_t mode = 0; mode < 3; ++mode) {
        for (std::size_t k = 0; k < 6; ++k) {
          correction[mode].strain[k] = correction[mode].strain[k] + term[mode].strain[k];
          correction[mode].stress[k] = correction[mode].stress[k] + term[mode].stress[k];
        }
      }
    }
    for (std::size_t mode = 0; mode < 3; ++mode) {
      const auto main = td_internal::EvaluateFullSpace(
          geometry, observation, slips[3 * mode], slips[3 * mode + 1],
          slips[3 * mode + 2], shear_modulus, lame_lambda);
      auto image = td_internal::EvaluateFullSpace(
          image_geometry, observation, slips[3 * mode], slips[3 * mode + 1],
          slips[3 * mode + 2], shear_modulus, lame_lambda);
      if (surface_triangle) {
        image.stress[4] = -image.stress[4]; image.stress[5] = -image.stress[5];
        image.strain[4] = -image.strain[4]; image.strain[5] = -image.strain[5];
      }
      for (std::size_t k = 0; k < 6; ++k) {
        stress[18 * i + 6 * mode + k] = main.stress[k] + correction[mode].stress[k] + image.stress[k];
        strain[18 * i + 6 * mode + k] = main.strain[k] + correction[mode].strain[k] + image.strain[k];
      }
    }
  }
}
}  // namespace EQSim

#endif  // HYDROMECH_TRIANGLE_CPU_LEGACY_FMA
