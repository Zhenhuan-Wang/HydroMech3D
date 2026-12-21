#include "TriangleDislocationHalfSpace.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>

#include "../TriFullSpace/TriangleDislocationInternal.h"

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

using std::array;
using std::vector;
using std::acos;
using std::cos;
using std::fabs;
using std::pow;
using std::sin;
using std::sqrt;
using std::tan;

namespace {

constexpr double PI = 3.141592653589793;
typedef array<double, 3> Vec3;

void AngDisStrainFSC(
    const vector<double>& y1,
    const vector<double>& y2,
    const vector<double>& y3,
    double beta,
    double b1, double b2, double b3,
    double nu,
    double a,
    vector<double>& v11,
    vector<double>& v22,
    vector<double>& v33,
    vector<double>& v12,
    vector<double>& v13,
    vector<double>& v23)
{
    size_t N = y1.size();

    v11.resize(N);
    v22.resize(N);
    v33.resize(N);
    v12.resize(N);
    v13.resize(N);
    v23.resize(N);
    double sinB = sin(beta);
    double cosB = cos(beta);
    double cotB = 1.0 / tan(beta);
    double N1 = 1.0 - 2.0 * nu;

    for (size_t i = 0; i < N; ++i) {
        double y3b = y3[i] + 2.0 * a;
        double z1b = y1[i] * cosB + y3b * sinB;
        double z3b = -y1[i] * sinB + y3b * cosB;

        double y1_sq = y1[i] * y1[i];
        double y2_sq = y2[i] * y2[i];
        double rb2 = y1_sq + y2_sq + y3b * y3b;
        double rb = sqrt(rb2);
        if (rb < 1e-12) {
            v11[i] = 0.0;
            continue;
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
        double W8 = y3[i] + a;
        double W9 = 1.0 + a / (rb * cosB);

        double rFib_ry2 = z1b / (rb * (rb + z3b)) - y1[i] / (rb * (rb + y3b));
        double rFib_ry1 = y2[i] / (rb * (rb + y3b)) - cosB * y2[i] / (rb * (rb + z3b));
        double rFib_ry3 = -sinB * y2[i] / (rb * (rb + z3b));
        v11[i] =b1 * (1.0 / 4.0 * (
            (-2.0 + 2.0 * nu) * N1 * rFib_ry1 * cotB * cotB
            - N1 * y2[i] / (W6 * W6) * ((1.0 - W5) * cotB - y1[i] / W6 * W4) / rb * y1[i]
            + N1 * y2[i] / W6 * (
                a / rb3 * y1[i] * cotB
                - 1.0 / W6 * W4
                + y1_sq / (W6 * W6) * W4 / rb
                + y1_sq / W6 * a / rb3
            )
            - N1 * y2[i] * cosB * cotB / (W7 * W7) * W2 * (y1[i] / rb - sinB)
            - N1 * y2[i] * cosB * cotB / W7 * a / rb3 * y1[i]
            - 3.0 * a * y2[i] * W8 * cotB / rb5 * y1[i]
            - y2[i] * W8 / (rb3 * W6) * (-N1 * cotB + y1[i] / W6 * W5 + a * y1[i] / rb2) * y1[i]
            - y2[i] * W8 / (rb2 * W6 * W6) * (-N1 * cotB + y1[i] / W6 * W5 + a * y1[i] / rb2) * y1[i]
            + y2[i] * W8 / (rb * W6) * (
                1.0 / W6 * W5
                - y1_sq / (W6 * W6) * W5 / rb
                - y1_sq / W6 * a / rb3
                + a / rb2
                - 2.0 * a * y1_sq / rb4
            )
            - y2[i] * W8 / (rb3 * W7) * (
                cosB / W7 * (
                    W1 * (N1 * cosB - a / rb) * cotB +
                    (2.0 - 2.0 * nu) * (rb * sinB - y1[i]) * cosB
                ) - a * y3b * cosB * cotB / rb2
            ) * y1[i]
            - y2[i] * W8 / (rb * W7 * W7) * (
                cosB / W7 * (
                    W1 * (N1 * cosB - a / rb) * cotB +
                    (2.0 - 2.0 * nu) * (rb * sinB - y1[i]) * cosB
                ) - a * y3b * cosB * cotB / rb2
            ) * (y1[i] / rb - sinB)
            + y2[i] * W8 / (rb * W7) * (
                -cosB / (W7 * W7) * (
                    W1 * (N1 * cosB - a / rb) * cotB +
                    (2.0 - 2.0 * nu) * (rb * sinB - y1[i]) * cosB
                ) * (y1[i] / rb - sinB)
                + cosB / W7 * (
                    1.0 / rb * cosB * y1[i] * (N1 * cosB - a / rb) * cotB
                    + W1 * a / rb3 * y1[i] * cotB
                    + (2.0 - 2.0 * nu) * (1.0 / rb * sinB * y1[i] - 1.0) * cosB
                )
                + 2.0 * a * y3b * cosB * cotB / rb4 * y1[i]
            )) / (PI * (1.0 - nu)))+
            b2 * (1. / 4 * (
                N1 * (((2 - 2 * nu) * cotB * cotB + nu) / rb * y1[i] / W6 -
                    ((2 - 2 * nu) * cotB * cotB + 1) * cosB * (y1[i] / rb - sinB) / W7)
                - N1 / (W6 * W6) * (-N1 * y1[i] * cotB + nu * y3b - a + a * y1[i] * cotB / rb + y1[i] * y1[i] / W6 * W4) / rb * y1[i]
                + N1 / W6 * (-N1 * cotB + a * cotB / rb - a * y1[i] * y1[i] * cotB / (rb * rb * rb)
                    + 2. * y1[i] / W6 * W4 - y1[i] * y1[i] * y1[i] / (W6 * W6) * W4 / rb
                    - y1[i] * y1[i] * y1[i] / W6 * a / (rb * rb * rb))
                + N1 * cotB / (W7 * W7) * (z1b * cosB - a * (rb * sinB - y1[i]) / rb / cosB) * (y1[i] / rb - sinB)
                - N1 * cotB / W7 * (cosB * cosB - a * (1. / rb * sinB * y1[i] - 1) / rb / cosB
                    + a * (rb * sinB - y1[i]) / (rb * rb * rb) / cosB * y1[i])
                - a * W8 * cotB / (rb * rb * rb) + 3 * a * y1[i] * y1[i] * W8 * cotB / (rb * rb * rb * rb * rb)
                - W8 / (W6 * W6) * (2 * nu + 1. / rb * (N1 * y1[i] * cotB + a) - y1[i] * y1[i] / rb / W6 * W5 - a * y1[i] * y1[i] / (rb * rb * rb)) / rb * y1[i]
                + W8 / W6 * (
                    -1. / (rb * rb * rb) * (N1 * y1[i] * cotB + a) * y1[i]
                    + 1. / rb * N1 * cotB
                    - 2. * y1[i] / rb / W6 * W5
                    + y1[i] * y1[i] * y1[i] / (rb * rb * rb) / W6 * W5
                    + y1[i] * y1[i] * y1[i] / (rb2) / (W6 * W6) * W5
                    + y1[i] * y1[i] * y1[i] / (rb2 * rb2) / W6 * a
                    - 2 * a / (rb * rb * rb) * y1[i]
                    + 3 * a * y1[i] * y1[i] * y1[i] / (rb * rb * rb * rb * rb))
                - W8 * cotB / (W7 * W7) * (-cosB * sinB
                    + a * y1[i] * y3b / (rb * rb * rb) / cosB
                    + (rb * sinB - y1[i]) / rb * ((2 - 2 * nu) * cosB - W1 / W7 * W9)) * (y1[i] / rb - sinB)
                + W8 * cotB / W7 * (
                    a * y3b / (rb * rb * rb) / cosB
                    - 3 * a * y1[i] * y1[i] * y3b / (rb * rb * rb * rb * rb) / cosB
                    + (1. / rb * sinB * y1[i] - 1) / rb * ((2 - 2 * nu) * cosB - W1 / W7 * W9)
                    - (rb * sinB - y1[i]) / (rb * rb * rb) * ((2 - 2 * nu) * cosB - W1 / W7 * W9) * y1[i]
                    + (rb * sinB - y1[i]) / rb * (-1. / rb * cosB * y1[i] / W7 * W9
                    + W1 / (W7 * W7) * W9 * (y1[i] / rb - sinB)
                    + W1 / W7 * a / (rb * rb * rb) / cosB * y1[i])
                )
            ) / PI / (1 - nu))+
            b3 * (1.0 / 4.0 * (
                N1 * (
                    - y2[i] / (W6 * W6) * (1 + a / rb) / rb * y1[i]
                    - y2[i] / W6 * a / (rb * rb * rb) * y1[i]
                    + y2[i] * cosB / (W7 * W7) * W2 * (y1[i] / rb - sinB)
                    + y2[i] * cosB / W7 * a / (rb * rb * rb) * y1[i]
                )
                + y2[i] * W8 / (rb * rb * rb) * (a / rb2 + 1.0 / W6) * y1[i]
                - y2[i] * W8 / rb * (-2 * a / (rb2 * rb2) * y1[i] - 1.0 / (W6 * W6) / rb * y1[i])
                - y2[i] * W8 * cosB / (rb * rb * rb) / W7 * (W1 / W7 * W2 + a * y3b / rb2) * y1[i]
                - y2[i] * W8 * cosB / rb / (W7 * W7) * (W1 / W7 * W2 + a * y3b / rb2) * (y1[i] / rb - sinB)
                + y2[i] * W8 * cosB / rb / W7 * (
                    1.0 / rb * cosB * y1[i] / W7 * W2
                    - W1 / (W7 * W7) * W2 * (y1[i] / rb - sinB)
                    - W1 / W7 * a / (rb * rb * rb) * y1[i]
                    - 2 * a * y3b / (rb2 * rb2) * y1[i]
                )) / PI / (1 - nu));

        v22[i] = b1*(1.0/4.0*(N1*(((2.0-2.0*nu)*cotB*cotB-nu)/rb*y2[i]/W6-((2.0-2.0*nu)*cotB*cotB+1.0-2.0*nu)*cosB/rb*y2[i]/W7)+N1/W6/W6*(y1[i]*cotB*(1.0-W5)+nu*y3b-a+y2[i]*y2[i]/W6*W4)/rb*y2[i]-N1/W6*(a*y1[i]*cotB/rb/rb/rb*y2[i]+2.0*y2[i]/W6*W4-y2[i]*y2[i]*y2[i]/W6/W6*W4/rb-y2[i]*y2[i]*y2[i]/W6*a/rb/rb/rb)+N1*z1b*cotB/W7/W7*W2/rb*y2[i]+N1*z1b*cotB/W7*a/rb/rb/rb*y2[i]+3.0*a*y2[i]*W8*cotB/rb/rb/rb/rb/rb*y1[i]-W8/W6/W6*(-2.0*nu+1.0/rb*(N1*y1[i]*cotB-a)+y2[i]*y2[i]/rb/W6*W5+a*y2[i]*y2[i]/rb/rb/rb)/rb*y2[i]+W8/W6*(-1.0/rb/rb/rb*(N1*y1[i]*cotB-a)*y2[i]+2.0*y2[i]/rb/W6*W5-y2[i]*y2[i]*y2[i]/rb/rb/rb/W6*W5-y2[i]*y2[i]*y2[i]/rb2/W6/W6*W5-y2[i]*y2[i]*y2[i]/rb2/rb2/W6*a+2.0*a/rb/rb/rb*y2[i]-3.0*a*y2[i]*y2[i]*y2[i]/rb/rb/rb/rb/rb)-W8/W7/W7*(cosB*cosB-1.0/rb*(N1*z1b*cotB+a*cosB)+a*y3b*z1b*cotB/rb/rb/rb-1.0/rb/W7*(y2[i]*y2[i]*cosB*cosB-a*z1b*cotB/rb*W1))/rb*y2[i]+W8/W7*(1.0/rb/rb/rb*(N1*z1b*cotB+a*cosB)*y2[i]-3.0*a*y3b*z1b*cotB/rb/rb/rb/rb/rb*y2[i]+1.0/rb/rb/rb/W7*(y2[i]*y2[i]*cosB*cosB-a*z1b*cotB/rb*W1)*y2[i]+1.0/rb2/W7/W7*(y2[i]*y2[i]*cosB*cosB-a*z1b*cotB/rb*W1)*y2[i]-1.0/rb/W7*(2.0*y2[i]*cosB*cosB+a*z1b*cotB/rb/rb/rb*W1*y2[i]-a*z1b*cotB/rb2*cosB*y2[i])))/PI/(1.0-nu))+
        b2*(1.0/4.0*((2.0-2.0*nu)*N1*rFib_ry2*cotB*cotB+N1/W6*((W5-1)*cotB+y1[i]/W6*W4)-N1*y2[i]*y2[i]/W6/W6*((W5-1)*cotB+y1[i]/W6*W4)/rb+N1*y2[i]/W6*(-a/rb/rb/rb*y2[i]*cotB-y1[i]/W6/W6*W4/rb*y2[i]-y2[i]/W6*a/rb/rb/rb*y1[i])-N1*cotB/W7*W9+N1*y2[i]*y2[i]*cotB/W7/W7*W9/rb+N1*y2[i]*y2[i]*cotB/W7*a/rb/rb/rb/cosB-a*W8*cotB/rb/rb/rb+3.0*a*y2[i]*y2[i]*W8*cotB/rb/rb/rb/rb/rb+W8/rb/W6*(N1*cotB-2.0*nu*y1[i]/W6-a*y1[i]/rb*(1.0/rb+1.0/W6))-y2[i]*y2[i]*W8/rb/rb/rb/W6*(N1*cotB-2.0*nu*y1[i]/W6-a*y1[i]/rb*(1.0/rb+1.0/W6))-y2[i]*y2[i]*W8/rb2/W6/W6*(N1*cotB-2.0*nu*y1[i]/W6-a*y1[i]/rb*(1.0/rb+1.0/W6))+y2[i]*W8/rb/W6*(2.0*nu*y1[i]/W6/W6/rb*y2[i]+a*y1[i]/rb/rb/rb*(1.0/rb+1.0/W6)*y2[i]-a*y1[i]/rb*(-1.0/rb/rb/rb*y2[i]-1.0/W6/W6/rb*y2[i]))+W8*cotB/rb/W7*((-2.0+2.0*nu)*cosB+W1/W7*W9+a*y3b/rb2/cosB)-y2[i]*y2[i]*W8*cotB/rb/rb/rb/W7*((-2.0+2.0*nu)*cosB+W1/W7*W9+a*y3b/rb2/cosB)-y2[i]*y2[i]*W8*cotB/rb2/W7/W7*((-2.0+2.0*nu)*cosB+W1/W7*W9+a*y3b/rb2/cosB)+y2[i]*W8*cotB/rb/W7*(1.0/rb*cosB*y2[i]/W7*W9-W1/W7/W7*W9/rb*y2[i]-W1/W7*a/rb/rb/rb/cosB*y2[i]-2.0*a*y3b/rb2/rb2/cosB*y2[i]))/PI/(1.0-nu))+
        b3*(1.0/4.0*(N1*(-sinB/rb*y2[i]/W7+y2[i]/W6/W6*(1.0+a/rb)/rb*y1[i]+y2[i]/W6*a/rb/rb/rb*y1[i]-z1b/W7/W7*W2/rb*y2[i]-z1b/W7*a/rb/rb/rb*y2[i])-y2[i]*W8/rb/rb/rb*(a/rb2+1.0/W6)*y1[i]+y1[i]*W8/rb*(-2.0*a/rb2/rb2*y2[i]-1.0/W6/W6/rb*y2[i])+W8/W7/W7*(sinB*(cosB-a/rb)+z1b/rb*(1.0+a*y3b/rb2)-1.0/rb/W7*(y2[i]*y2[i]*cosB*sinB-a*z1b/rb*W1))/rb*y2[i]-W8/W7*(sinB*a/rb/rb/rb*y2[i]-z1b/rb/rb/rb*(1.0+a*y3b/rb2)*y2[i]-2.0*z1b/rb/rb/rb/rb/rb*a*y3b*y2[i]+1.0/rb/rb/rb/W7*(y2[i]*y2[i]*cosB*sinB-a*z1b/rb*W1)*y2[i]+1.0/rb2/W7/W7*(y2[i]*y2[i]*cosB*sinB-a*z1b/rb*W1)*y2[i]-1.0/rb/W7*(2.0*y2[i]*cosB*sinB+a*z1b/rb/rb/rb*W1*y2[i]-a*z1b/rb2*cosB*y2[i])))/PI/(1.0-nu));

        v33[i] =b1 * (1.0 / 4.0 * (
            (2 - 2 * nu) * (
                N1 * rFib_ry3 * cotB
                - y2[i] / (W6 * W6) * W5 * (y3b / rb + 1)
                - 0.5 * y2[i] / W6 * a / (rb * rb * rb) * 2.0 * y3b
                + y2[i] * cosB / (W7 * W7) * W2 * W3
                + 0.5 * y2[i] * cosB / W7 * a / (rb * rb * rb) * 2.0 * y3b
            )
            + y2[i] / rb * (2 * nu / W6 + a / rb2)
            - 0.5 * y2[i] * W8 / (rb * rb * rb) * (2 * nu / W6 + a / rb2) * 2.0 * y3b
            + y2[i] * W8 / rb * (-2 * nu / (W6 * W6) * (y3b / rb + 1) - a / (rb2 * rb2) * 2.0 * y3b)
            + y2[i] * cosB / rb / W7 * (1 - 2 * nu - W1 / W7 * W2 - a * y3b / rb2)
            - 0.5 * y2[i] * W8 * cosB / (rb * rb * rb) / W7 * (1 - 2 * nu - W1 / W7 * W2 - a * y3b / rb2) * 2.0 * y3b
            - y2[i] * W8 * cosB / rb / (W7 * W7) * (1 - 2 * nu - W1 / W7 * W2 - a * y3b / rb2) * W3
            + y2[i] * W8 * cosB / rb / W7 * (
                -(cosB * y3b / rb + 1) / W7 * W2
                + W1 / (W7 * W7) * W2 * W3
                + 0.5 * W1 / W7 * a / (rb * rb * rb) * 2.0 * y3b
                - a / rb2
                + a * y3b / (rb2 * rb2) * 2.0 * y3b
            )
        ) / PI / (1 - nu))+
        b2 * (1.0 / 4.0 * (
            (-2 + 2 * nu) * N1 * cotB * ((y3b / rb + 1.0) / W6 - cosB * W3 / W7)
            + (2 - 2 * nu) * y1[i] / (W6 * W6) * W5 * (y3b / rb + 1.0)
            + 0.5 * (2 - 2 * nu) * y1[i] / W6 * a / (rb * rb * rb) * 2.0 * y3b
            + (2 - 2 * nu) * sinB / W7 * W2
            - (2 - 2 * nu) * z1b / (W7 * W7) * W2 * W3
            - 0.5 * (2 - 2 * nu) * z1b / W7 * a / (rb * rb * rb) * 2.0 * y3b
            + 1.0 / rb * (N1 * cotB - 2 * nu * y1[i] / W6 - a * y1[i] / rb2)
            - 0.5 * W8 / (rb * rb * rb) * (N1 * cotB - 2 * nu * y1[i] / W6 - a * y1[i] / rb2) * 2.0 * y3b
            + W8 / rb * (
                2 * nu * y1[i] / (W6 * W6) * (y3b / rb + 1.0)
                + a * y1[i] / (rb2 * rb2) * 2.0 * y3b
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
            - (2 - 2 * nu) * y2[i] * sinB / (W7 * W7) * W2 * W3
            - 0.5 * (2 - 2 * nu) * y2[i] * sinB / W7 * a / (rb * rb * rb) * 2.0 * y3b
            + y2[i] * sinB / rb / W7 * (1.0 + W1 / W7 * W2 + a * y3b / rb2)
            - 0.5 * y2[i] * W8 * sinB / (rb * rb * rb) / W7 * (1.0 + W1 / W7 * W2 + a * y3b / rb2) * 2.0 * y3b
            - y2[i] * W8 * sinB / rb / (W7 * W7) * (1.0 + W1 / W7 * W2 + a * y3b / rb2) * W3
            + y2[i] * W8 * sinB / rb / W7 * (
                (cosB * y3b / rb + 1.0) / W7 * W2
                - W1 / (W7 * W7) * W2 * W3
                - 0.5 * W1 / W7 * a / (rb * rb * rb) * 2.0 * y3b
                + a / rb2
                - a * y3b / (rb2 * rb2) * 2.0 * y3b
            )
        ) / PI / (1 - nu));

        v12[i] =
        b1 / 2.0 * (1.0 / 4.0 * (
            (-2 + 2 * nu) * N1 * rFib_ry2 * cotB * cotB
            + N1 / W6 * ((1 - W5) * cotB - y1[i] / W6 * W4)
            - N1 * pow(y2[i], 2) / (W6 * W6) * ((1 - W5) * cotB - y1[i] / W6 * W4) / rb
            + N1 * y2[i] / W6 * (
                a / pow(rb, 3) * y2[i] * cotB
                + y1[i] / (W6 * W6) * W4 / rb * y2[i]
                + y2[i] / W6 * a / pow(rb, 3) * y1[i]
            )
            + N1 * cosB * cotB / W7 * W2
            - N1 * pow(y2[i], 2) * cosB * cotB / (W7 * W7) * W2 / rb
            - N1 * pow(y2[i], 2) * cosB * cotB / W7 * a / pow(rb, 3)
            + a * W8 * cotB / pow(rb, 3)
            - 3 * a * pow(y2[i], 2) * W8 * cotB / pow(rb, 5)
            + W8 / rb / W6 * (-N1 * cotB + y1[i] / W6 * W5 + a * y1[i] / rb2)
            - pow(y2[i], 2) * W8 / pow(rb, 3) / W6 * (-N1 * cotB + y1[i] / W6 * W5 + a * y1[i] / rb2)
            - pow(y2[i], 2) * W8 / rb2 / (W6 * W6) * (-N1 * cotB + y1[i] / W6 * W5 + a * y1[i] / rb2)
            + y2[i] * W8 / rb / W6 * (
                - y1[i] / (W6 * W6) * W5 / rb * y2[i]
                - y2[i] / W6 * a / pow(rb, 3) * y1[i]
                - 2 * a * y1[i] / pow(rb2, 2) * y2[i]
            )
            + W8 / rb / W7 * (
                cosB / W7 * (
                    W1 * (N1 * cosB - a / rb) * cotB
                    + (2 - 2 * nu) * (rb * sinB - y1[i]) * cosB
                )
                - a * y3b * cosB * cotB / rb2
            )
            - pow(y2[i], 2) * W8 / pow(rb, 3) / W7 * (
                cosB / W7 * (
                    W1 * (N1 * cosB - a / rb) * cotB
                    + (2 - 2 * nu) * (rb * sinB - y1[i]) * cosB
                )
                - a * y3b * cosB * cotB / rb2
            )
            - pow(y2[i], 2) * W8 / rb2 / (W7 * W7) * (
                cosB / W7 * (
                    W1 * (N1 * cosB - a / rb) * cotB
                    + (2 - 2 * nu) * (rb * sinB - y1[i]) * cosB
                )
                - a * y3b * cosB * cotB / rb2
            )
            + y2[i] * W8 / rb / W7 * (
                - cosB / (W7 * W7) * (
                    W1 * (N1 * cosB - a / rb) * cotB
                    + (2 - 2 * nu) * (rb * sinB - y1[i]) * cosB
                ) / rb * y2[i]
                + cosB / W7 * (
                    (1.0 / rb) * cosB * y2[i] * (N1 * cosB - a / rb) * cotB
                    + W1 * a / pow(rb, 3) * y2[i] * cotB
                    + (2 - 2 * nu) / rb * sinB * y2[i] * cosB
                )
                + 2 * a * y3b * cosB * cotB / pow(rb2, 2) * y2[i]
            )
        ) / PI / (1 - nu))+
        + b2 / 2.0 * (1.0 / 4.0 * (
            N1 * (
                ((2 - 2 * nu) * cotB * cotB + nu) / rb * y2[i] / W6
                - ((2 - 2 * nu) * cotB * cotB + 1) * cosB / rb * y2[i] / W7
            )
            - N1 / (W6 * W6) * (
                -N1 * y1[i] * cotB
                + nu * y3b
                - a
                + a * y1[i] * cotB / rb
                + y1[i] * y1[i] / W6 * W4
            ) / rb * y2[i]
            + N1 / W6 * (
                - a * y1[i] * cotB / (rb * rb * rb) * y2[i]
                - y1[i] * y1[i] / (W6 * W6) * W4 / rb * y2[i]
                - y1[i] * y1[i] / W6 * a / (rb * rb * rb) * y2[i]
            )
            + N1 * cotB / (W7 * W7) * (z1b * cosB - a * (rb * sinB - y1[i]) / rb / cosB) / rb * y2[i]
            - N1 * cotB / W7 * (
                - a / rb2 * sinB * y2[i] / cosB
                + a * (rb * sinB - y1[i]) / (rb * rb * rb) / cosB * y2[i]
            )
            + 3 * a * y2[i] * W8 * cotB / (rb * rb * rb * rb * rb) * y1[i]
            - W8 / (W6 * W6) * (
                2 * nu
                + 1.0 / rb * (N1 * y1[i] * cotB + a)
                - y1[i] * y1[i] / rb / W6 * W5
                - a * y1[i] * y1[i] / (rb * rb * rb)
            ) / rb * y2[i]
            + W8 / W6 * (
                - 1.0 / (rb * rb * rb) * (N1 * y1[i] * cotB + a) * y2[i]
                + y1[i] * y1[i] / (rb * rb * rb) / W6 * W5 * y2[i]
                + y1[i] * y1[i] / rb2 / (W6 * W6) * W5 * y2[i]
                + y1[i] * y1[i] / (rb2 * rb2) / W6 * a * y2[i]
                + 3 * a * y1[i] * y1[i] / (rb * rb * rb * rb * rb) * y2[i]
            )
            - W8 * cotB / (W7 * W7) * (
                - cosB * sinB
                + a * y1[i] * y3b / (rb * rb * rb) / cosB
                + (rb * sinB - y1[i]) / rb * ((2 - 2 * nu) * cosB - W1 / W7 * W9)
            ) / rb * y2[i]
            + W8 * cotB / W7 * (
                - 3 * a * y1[i] * y3b / (rb * rb * rb * rb * rb) / cosB * y2[i]
                + 1.0 / rb2 * sinB * y2[i] * ((2 - 2 * nu) * cosB - W1 / W7 * W9)
                - (rb * sinB - y1[i]) / (rb * rb * rb) * ((2 - 2 * nu) * cosB - W1 / W7 * W9) * y2[i]
                + (rb * sinB - y1[i]) / rb * (
                    - 1.0 / rb * cosB * y2[i] / W7 * W9
                    + W1 / (W7 * W7) * W9 / rb * y2[i]
                    + W1 / W7 * a / (rb * rb * rb) / cosB * y2[i]
                )
            )
        ) / PI / (1 - nu))+
        b3 / 2 * (1.0 / 4.0 * (
            N1 * (
                1.0 / W6 * (1 + a / rb)
                - y2[i] * y2[i] / (W6 * W6) * (1 + a / rb) / rb
                - y2[i] * y2[i] / W6 * a / (rb * rb * rb)
                - cosB / W7 * W2
                + y2[i] * y2[i] * cosB / (W7 * W7) * W2 / rb
                + y2[i] * y2[i] * cosB / W7 * a / (rb * rb * rb)
            )
            - W8 / rb * (a / rb2 + 1.0 / W6)
            + y2[i] * y2[i] * W8 / (rb * rb * rb) * (a / rb2 + 1.0 / W6)
            - y2[i] * W8 / rb * (
                -2 * a / (rb2 * rb2) * y2[i]
                - 1.0 / (W6 * W6) / rb * y2[i]
            )
            + W8 * cosB / rb / W7 * (W1 / W7 * W2 + a * y3b / rb2)
            - y2[i] * y2[i] * W8 * cosB / (rb * rb * rb) / W7 * (W1 / W7 * W2 + a * y3b / rb2)
            - y2[i] * y2[i] * W8 * cosB / (rb2 * W7 * W7) * (W1 / W7 * W2 + a * y3b / rb2)
            + y2[i] * W8 * cosB / rb / W7 * (
                1.0 / rb * cosB * y2[i] / W7 * W2
                - W1 / (W7 * W7) * W2 / rb * y2[i]
                - W1 / W7 * a / (rb * rb * rb) * y2[i]
                - 2 * a * y3b / (rb2 * rb2) * y2[i]
            )
        ) / PI / (1 - nu))+
        b1 / 2 * (1.0 / 4.0 * (
            N1 * (
                (((2 - 2 * nu) * cotB * cotB - nu) / rb * y1[i] / W6)
                - ((2 - 2 * nu) * cotB * cotB + 1 - 2 * nu) * cosB * (y1[i] / rb - sinB) / W7
            )
            + N1 / (W6 * W6) * (y1[i] * cotB * (1 - W5) + nu * y3b - a + y2[i] * y2[i] / W6 * W4) / rb * y1[i]
            - N1 / W6 * (
                (1 - W5) * cotB
                + a * y1[i] * y1[i] * cotB / (rb * rb * rb)
                - y2[i] * y2[i] / (W6 * W6) * W4 / rb * y1[i]
                - y2[i] * y2[i] / W6 * a / (rb * rb * rb) * y1[i]
            )
            - N1 * cosB * cotB / W7 * W2
            + N1 * z1b * cotB / (W7 * W7) * W2 * (y1[i] / rb - sinB)
            + N1 * z1b * cotB / W7 * a / (rb * rb * rb) * y1[i]
            - a * W8 * cotB / (rb * rb * rb)
            + 3 * a * y1[i] * y1[i] * W8 * cotB / (rb * rb * rb * rb * rb)
            - W8 / (W6 * W6) * (
                -2 * nu + 1.0 / rb * (N1 * y1[i] * cotB - a) + y2[i] * y2[i] / rb / W6 * W5 + a * y2[i] * y2[i] / (rb * rb * rb)
            ) / rb * y1[i]
            + W8 / W6 * (
                -1.0 / (rb * rb * rb) * (N1 * y1[i] * cotB - a) * y1[i]
                + 1.0 / rb * N1 * cotB
                - y2[i] * y2[i] / (rb * rb * rb) / W6 * W5 * y1[i]
                - y2[i] * y2[i] / (rb2 * W6 * W6) * W5 * y1[i]
                - y2[i] * y2[i] / (rb2 * rb2) / W6 * a * y1[i]
                - 3 * a * y2[i] * y2[i] / (rb * rb * rb * rb * rb) * y1[i]
            )
            - W8 / (W7 * W7) * (
                cosB * cosB
                - 1.0 / rb * (N1 * z1b * cotB + a * cosB)
                + a * y3b * z1b * cotB / (rb * rb * rb)
                - 1.0 / rb / W7 * (y2[i] * y2[i] * cosB * cosB - a * z1b * cotB / rb * W1)
            ) * (y1[i] / rb - sinB)
            + W8 / W7 * (
                1.0 / (rb * rb * rb) * (N1 * z1b * cotB + a * cosB) * y1[i]
                - 1.0 / rb * N1 * cosB * cotB
                + a * y3b * cosB * cotB / (rb * rb * rb)
                - 3 * a * y3b * z1b * cotB / (rb * rb * rb * rb * rb) * y1[i]
                + 1.0 / (rb * rb * rb) / W7 * (y2[i] * y2[i] * cosB * cosB - a * z1b * cotB / rb * W1) * y1[i]
                + 1.0 / rb / (W7 * W7) * (y2[i] * y2[i] * cosB * cosB - a * z1b * cotB / rb * W1) * (y1[i] / rb - sinB)
                - 1.0 / rb / W7 * (
                    -a * cosB * cotB / rb * W1
                    + a * z1b * cotB / (rb * rb * rb) * W1 * y1[i]
                    - a * z1b * cotB / rb2 * cosB * y1[i]
                )
            )
        ) / PI / (1 - nu))+
        b2 / 2 * (1.0 / 4.0 * (
            (2 - 2 * nu) * N1 * rFib_ry1 * cotB * cotB
            - N1 * y2[i] / (W6 * W6) * ((W5 - 1) * cotB + y1[i] / W6 * W4) / rb * y1[i]
            + N1 * y2[i] / W6 * (
                -a / (rb * rb * rb) * y1[i] * cotB
                + 1.0 / W6 * W4
                - y1[i] * y1[i] / (W6 * W6) * W4 / rb
                - y1[i] * y1[i] / W6 * a / (rb * rb * rb)
            )
            + N1 * y2[i] * cotB / (W7 * W7) * W9 * (y1[i] / rb - sinB)
            + N1 * y2[i] * cotB / W7 * a / (rb * rb * rb) / cosB * y1[i]
            + 3 * a * y2[i] * W8 * cotB / (rb * rb * rb * rb * rb) * y1[i]
            - y2[i] * W8 / (rb * rb * rb) / W6 * (
                N1 * cotB - 2 * nu * y1[i] / W6 - a * y1[i] / rb * (1.0 / rb + 1.0 / W6)
            ) * y1[i]
            - y2[i] * W8 / rb2 / (W6 * W6) * (
                N1 * cotB - 2 * nu * y1[i] / W6 - a * y1[i] / rb * (1.0 / rb + 1.0 / W6)
            ) * y1[i]
            + y2[i] * W8 / rb / W6 * (
                -2 * nu / W6
                + 2 * nu * y1[i] * y1[i] / (W6 * W6) / rb
                - a / rb * (1.0 / rb + 1.0 / W6)
                + a * y1[i] * y1[i] / (rb * rb * rb) * (1.0 / rb + 1.0 / W6)
                - a * y1[i] / rb * (-1.0 / (rb * rb * rb) * y1[i] - 1.0 / (W6 * W6) / rb * y1[i])
            )
            - y2[i] * W8 * cotB / (rb * rb * rb) / W7 * (
                (-2 + 2 * nu) * cosB + W1 / W7 * W9 + a * y3b / rb2 / cosB
            ) * y1[i]
            - y2[i] * W8 * cotB / rb / (W7 * W7) * (
                (-2 + 2 * nu) * cosB + W1 / W7 * W9 + a * y3b / rb2 / cosB
            ) * (y1[i] / rb - sinB)
            + y2[i] * W8 * cotB / rb / W7 * (
                1.0 / rb * cosB * y1[i] / W7 * W9
                - W1 / (W7 * W7) * W9 * (y1[i] / rb - sinB)
                - W1 / W7 * a / (rb * rb * rb) / cosB * y1[i]
                - 2 * a * y3b / (rb2 * rb2) / cosB * y1[i]
            )
        ) / PI / (1 - nu))+
        b3 / 2 * (1.0 / 4.0 * (
            N1 * (
                -sinB * (y1[i] / rb - sinB) / W7
                - 1.0 / W6 * (1.0 + a / rb)
                + y1[i] * y1[i] / (W6 * W6) * (1.0 + a / rb) / rb
                + y1[i] * y1[i] / W6 * a / (rb * rb * rb)
                + cosB / W7 * W2
                - z1b / (W7 * W7) * W2 * (y1[i] / rb - sinB)
                - z1b / W7 * a / (rb * rb * rb) * y1[i]
            )
            + W8 / rb * (a / rb2 + 1.0 / W6)
            - y1[i] * y1[i] * W8 / (rb * rb * rb) * (a / rb2 + 1.0 / W6)
            + y1[i] * W8 / rb * (
                -2 * a / (rb2 * rb2) * y1[i]
                - 1.0 / (W6 * W6) / rb * y1[i]
            )
            + W8 / (W7 * W7) * (
                sinB * (cosB - a / rb)
                + z1b / rb * (1.0 + a * y3b / rb2)
                - 1.0 / rb / W7 * (y2[i] * y2[i] * cosB * sinB - a * z1b / rb * W1)
            ) * (y1[i] / rb - sinB)
            - W8 / W7 * (
                sinB * a / (rb * rb * rb) * y1[i]
                + cosB / rb * (1.0 + a * y3b / rb2)
                - z1b / (rb * rb * rb) * (1.0 + a * y3b / rb2) * y1[i]
                - 2 * z1b / (rb * rb * rb * rb * rb) * a * y3b * y1[i]
                + 1.0 / (rb * rb * rb) / W7 * (y2[i] * y2[i] * cosB * sinB - a * z1b / rb * W1) * y1[i]
                + 1.0 / rb / (W7 * W7) * (y2[i] * y2[i] * cosB * sinB - a * z1b / rb * W1) * (y1[i] / rb - sinB)
                - 1.0 / rb / W7 * (
                    -a * cosB / rb * W1
                    + a * z1b / (rb * rb * rb) * W1 * y1[i]
                    - a * z1b / rb2 * cosB * y1[i]
                )
            )
        ) / PI / (1.0 - nu));

        v13[i]=b1 / 2 * (1.0 / 4.0 * (
                (-2 + 2 * nu) * N1 * rFib_ry3 * cotB * cotB
                - N1 * y2[i] / (W6 * W6) * ((1 - W5) * cotB - y1[i] / W6 * W4) * (y3b / rb + 1)
                + N1 * y2[i] / W6 * (
                    0.5 * a / (rb * rb * rb) * 2 * y3b * cotB
                    + y1[i] / (W6 * W6) * W4 * (y3b / rb + 1)
                    + 0.5 * y1[i] / W6 * a / (rb * rb * rb) * 2 * y3b
                )
                - N1 * y2[i] * cosB * cotB / (W7 * W7) * W2 * W3
                - 0.5 * N1 * y2[i] * cosB * cotB / W7 * a / (rb * rb * rb) * 2 * y3b
                + a / (rb * rb * rb) * y2[i] * cotB
                - 1.5 * a * y2[i] * W8 * cotB / (rb * rb * rb * rb * rb) * 2 * y3b
                + y2[i] / rb / W6 * (-N1 * cotB + y1[i] / W6 * W5 + a * y1[i] / rb2)
                - 0.5 * y2[i] * W8 / (rb * rb * rb) / W6 * (-N1 * cotB + y1[i] / W6 * W5 + a * y1[i] / rb2) * 2 * y3b
                - y2[i] * W8 / rb / (W6 * W6) * (-N1 * cotB + y1[i] / W6 * W5 + a * y1[i] / rb2) * (y3b / rb + 1)
                + y2[i] * W8 / rb / W6 * (
                    - y1[i] / (W6 * W6) * W5 * (y3b / rb + 1)
                    - 0.5 * y1[i] / W6 * a / (rb * rb * rb) * 2 * y3b
                    - a * y1[i] / (rb2 * rb2) * 2 * y3b
                )
                + y2[i] / rb / W7 * (
                    cosB / W7 * (
                        W1 * (N1 * cosB - a / rb) * cotB
                        + (2 - 2 * nu) * (rb * sinB - y1[i]) * cosB
                    )
                    - a * y3b * cosB * cotB / rb2
                )
                - 0.5 * y2[i] * W8 / (rb * rb * rb) / W7 * (
                    cosB / W7 * (
                        W1 * (N1 * cosB - a / rb) * cotB
                        + (2 - 2 * nu) * (rb * sinB - y1[i]) * cosB
                    )
                    - a * y3b * cosB * cotB / rb2
                ) * 2 * y3b
                - y2[i] * W8 / rb / (W7 * W7) * (
                    cosB / W7 * (
                        W1 * (N1 * cosB - a / rb) * cotB
                        + (2 - 2 * nu) * (rb * sinB - y1[i]) * cosB
                    )
                    - a * y3b * cosB * cotB / rb2
                ) * W3
                + y2[i] * W8 / rb / W7 * (
                    - cosB / (W7 * W7) * (
                        W1 * (N1 * cosB - a / rb) * cotB
                        + (2 - 2 * nu) * (rb * sinB - y1[i]) * cosB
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
                    -N1 * y1[i] * cotB + nu * y3b - a + a * y1[i] * cotB / rb + y1[i] * y1[i] / W6 * W4
                ) * (y3b / rb + 1)
                + N1 / W6 * (
                    nu
                    - 0.5 * a * y1[i] * cotB / (rb * rb * rb) * 2.0 * y3b
                    - y1[i] * y1[i] / (W6 * W6) * W4 * (y3b / rb + 1)
                    - 0.5 * y1[i] * y1[i] / W6 * a / (rb * rb * rb) * 2.0 * y3b
                )
                + N1 * cotB / (W7 * W7) * (z1b * cosB - a * (rb * sinB - y1[i]) / rb / cosB) * W3
                - N1 * cotB / W7 * (
                    cosB * sinB
                    - 0.5 * a / rb2 * sinB * 2.0 * y3b / cosB
                    + 0.5 * a * (rb * sinB - y1[i]) / (rb * rb * rb) / cosB * 2.0 * y3b
                )
                - a / (rb * rb * rb) * y1[i] * cotB
                + 1.5 * a * y1[i] * W8 * cotB / (rb * rb * rb * rb * rb) * 2.0 * y3b
                + 1.0 / W6 * (
                    2 * nu
                    + 1.0 / rb * (N1 * y1[i] * cotB + a)
                    - y1[i] * y1[i] / rb / W6 * W5
                    - a * y1[i] * y1[i] / (rb * rb * rb)
                )
                - W8 / (W6 * W6) * (
                    2 * nu
                    + 1.0 / rb * (N1 * y1[i] * cotB + a)
                    - y1[i] * y1[i] / rb / W6 * W5
                    - a * y1[i] * y1[i] / (rb * rb * rb)
                ) * (y3b / rb + 1)
                + W8 / W6 * (
                    -0.5 / (rb * rb * rb) * (N1 * y1[i] * cotB + a) * 2.0 * y3b
                    + 0.5 * y1[i] * y1[i] / (rb * rb * rb) / W6 * W5 * 2.0 * y3b
                    + y1[i] * y1[i] / rb / (W6 * W6) * W5 * (y3b / rb + 1)
                    + 0.5 * y1[i] * y1[i] / (rb2 * rb2) / W6 * a * 2.0 * y3b
                    + 1.5 * a * y1[i] * y1[i] / (rb * rb * rb * rb * rb) * 2.0 * y3b
                )
                + cotB / W7 * (
                    -cosB * sinB
                    + a * y1[i] * y3b / (rb * rb * rb) / cosB
                    + (rb * sinB - y1[i]) / rb * ((2 - 2 * nu) * cosB - W1 / W7 * W9)
                )
                - W8 * cotB / (W7 * W7) * (
                    -cosB * sinB
                    + a * y1[i] * y3b / (rb * rb * rb) / cosB
                    + (rb * sinB - y1[i]) / rb * ((2 - 2 * nu) * cosB - W1 / W7 * W9)
                ) * W3
                + W8 * cotB / W7 * (
                    a / (rb * rb * rb) / cosB * y1[i]
                    - 1.5 * a * y1[i] * y3b / (rb * rb * rb * rb * rb) / cosB * 2.0 * y3b
                    + 0.5 / rb2 * sinB * 2.0 * y3b * ((2 - 2 * nu) * cosB - W1 / W7 * W9)
                    - 0.5 * (rb * sinB - y1[i]) / (rb * rb * rb) * ((2 - 2 * nu) * cosB - W1 / W7 * W9) * 2.0 * y3b
                    + (rb * sinB - y1[i]) / rb * (
                        -(cosB * y3b / rb + 1) / W7 * W9
                        + W1 / (W7 * W7) * W9 * W3
                        + 0.5 * W1 / W7 * a / (rb * rb * rb) / cosB * 2.0 * y3b
                    )
                )
            ) / PI / (1.0 - nu))+
        b3 / 2.0 * (1.0 / 4.0 * (
            N1 * (
                - y2[i] / (W6 * W6) * (1.0 + a / rb) * (y3b / rb + 1.0)
                - 0.5 * y2[i] / W6 * a / (rb * rb * rb) * 2.0 * y3b
                + y2[i] * cosB / (W7 * W7) * W2 * W3
                + 0.5 * y2[i] * cosB / W7 * a / (rb * rb * rb) * 2.0 * y3b
            )
            - y2[i] / rb * (a / rb2 + 1.0 / W6)
            + 0.5 * y2[i] * W8 / (rb * rb * rb) * (a / rb2 + 1.0 / W6) * 2.0 * y3b
            - y2[i] * W8 / rb * (- a / (rb2 * rb2) * 2.0 * y3b - 1.0 / (W6 * W6) * (y3b / rb + 1.0))
            + y2[i] * cosB / rb / W7 * (W1 / W7 * W2 + a * y3b / rb2)
            - 0.5 * y2[i] * W8 * cosB / (rb * rb * rb) / W7 * (W1 / W7 * W2 + a * y3b / rb2) * 2.0 * y3b
            - y2[i] * W8 * cosB / rb / (W7 * W7) * (W1 / W7 * W2 + a * y3b / rb2) * W3
            + y2[i] * W8 * cosB / rb / W7 * (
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
                - y1[i] / (W6 * W6) * W5 / rb * y2[i]
                - y2[i] / W6 * a / (rb * rb * rb) * y1[i]
                + y2[i] * cosB / (W7 * W7) * W2 * (y1[i] / rb - sinB)
                + y2[i] * cosB / W7 * a / (rb * rb * rb) * y1[i]
            )
            - y2[i] * W8 / (rb * rb * rb) * (2.0 * nu / W6 + a / rb2) * y1[i]
            + y2[i] * W8 / rb * (
                -2.0 * nu / (W6 * W6) / rb * y1[i]
                -2.0 * a / (rb2 * rb2) * y1[i]
            )
            - y2[i] * W8 * cosB / (rb * rb * rb) / W7 * (1.0 - 2.0 * nu - W1 / W7 * W2 - a * y3b / rb2) * y1[i]
            - y2[i] * W8 * cosB / rb / (W7 * W7) * (1.0 - 2.0 * nu - W1 / W7 * W2 - a * y3b / rb2) * (y1[i] / rb - sinB)
            + y2[i] * W8 * cosB / rb / W7 * (
                -1.0 / rb * cosB * y1[i] / W7 * W2
                + W1 / (W7 * W7) * W2 * (y1[i] / rb - sinB)
                + W1 / W7 * a / (rb * rb * rb) * y1[i]
                + 2.0 * a * y3b / (rb2 * rb2) * y1[i]
            )
        ) / PI / (1.0 - nu))+
        b2 / 2.0 * (1.0 / 4.0 * (
            (-2.0 + 2.0 * nu) * N1 * cotB * (
                1.0 / rb * y1[i] / W6 - cosB * (y1[i] / rb - sinB) / W7
            )
            - (2.0 - 2.0 * nu) / W6 * W5
            + (2.0 - 2.0 * nu) * y1[i] * y1[i] / (W6 * W6) * W5 / rb
            + (2.0 - 2.0 * nu) * y1[i] * y1[i] / W6 * a / (rb * rb * rb)
            + (2.0 - 2.0 * nu) * cosB / W7 * W2
            - (2.0 - 2.0 * nu) * z1b / (W7 * W7) * W2 * (y1[i] / rb - sinB)
            - (2.0 - 2.0 * nu) * z1b / W7 * a / (rb * rb * rb) * y1[i]
            - W8 / (rb * rb * rb) * (N1 * cotB - 2.0 * nu * y1[i] / W6 - a * y1[i] / rb2) * y1[i]
            + W8 / rb * (
                -2.0 * nu / W6 + 2.0 * nu * y1[i] * y1[i] / (W6 * W6) / rb
                - a / rb2 + 2.0 * a * y1[i] * y1[i] / (rb2 * rb2)
            )
            + W8 / (W7 * W7) * (
                cosB * sinB
                + W1 * cotB / rb * ((2.0 - 2.0 * nu) * cosB - W1 / W7)
                + a / rb * (sinB - y3b * z1b / rb2 - z1b * W1 / rb / W7)
            ) * (y1[i] / rb - sinB)
            - W8 / W7 * (
                1.0 / rb2 * cosB * y1[i] * cotB * ((2.0 - 2.0 * nu) * cosB - W1 / W7)
                - W1 * cotB / (rb * rb * rb) * ((2.0 - 2.0 * nu) * cosB - W1 / W7) * y1[i]
                + W1 * cotB / rb * (
                    -1.0 / rb * cosB * y1[i] / W7 + W1 / (W7 * W7) * (y1[i] / rb - sinB)
                )
                - a / (rb * rb * rb) * (sinB - y3b * z1b / rb2 - z1b * W1 / rb / W7) * y1[i]
                + a / rb * (
                    -y3b * cosB / rb2
                    + 2.0 * y3b * z1b / (rb2 * rb2) * y1[i]
                    - cosB * W1 / rb / W7
                    - z1b / rb2 * cosB * y1[i] / W7
                    + z1b * W1 / (rb * rb * rb) / W7 * y1[i]
                    + z1b * W1 / rb / (W7 * W7) * (y1[i] / rb - sinB)
                )
            )
        ) / PI / (1.0 - nu))+
            b3 / 2 * (1.0 / 4 * ((2 - 2 * nu) * rFib_ry1
            - (2 - 2 * nu) * y2[i] * sinB / (W7 * W7) * W2 * (y1[i] / rb - sinB)
            - (2 - 2 * nu) * y2[i] * sinB / W7 * a / (rb * rb * rb) * y1[i]
            - y2[i] * W8 * sinB / (rb * rb * rb) / W7 * (1 + W1 / W7 * W2 + a * y3b / rb2) * y1[i]
            - y2[i] * W8 * sinB / rb / (W7 * W7) * (1 + W1 / W7 * W2 + a * y3b / rb2) * (y1[i] / rb - sinB)
            + y2[i] * W8 * sinB / rb / W7 * (1 / rb * cosB * y1[i] / W7 * W2
            - W1 / (W7 * W7) * W2 * (y1[i] / rb - sinB)
            - W1 / W7 * a / (rb * rb * rb) * y1[i]
            - 2 * a * y3b / (rb2 * rb2) * y1[i]))
            / PI / (1 - nu));

        v23[i]=b1 / 2 * (1.0 / 4 * (N1 * (((2 - 2 * nu) * cotB * cotB - nu) * (y3b / rb + 1) / W6
            - ((2 - 2 * nu) * cotB * cotB + 1 - 2 * nu) * cosB * W3 / W7)
            + N1 / (W6 * W6) * (y1[i] * cotB * (1 - W5) + nu * y3b - a + y2[i] * y2[i] / W6 * W4) * (y3b / rb + 1)
            - N1 / W6 * (0.5 * a * y1[i] * cotB / (rb * rb * rb) * 2 * y3b + nu
            - y2[i] * y2[i] / (W6 * W6) * W4 * (y3b / rb + 1)
            - 0.5 * y2[i] * y2[i] / W6 * a / (rb * rb * rb) * 2 * y3b)
            - N1 * sinB * cotB / W7 * W2
            + N1 * z1b * cotB / (W7 * W7) * W2 * W3
            + 0.5 * N1 * z1b * cotB / W7 * a / (rb * rb * rb) * 2 * y3b
            - a / (rb * rb * rb) * y1[i] * cotB
            + 1.5 * a * y1[i] * W8 * cotB / (rb * rb * rb * rb * rb) * 2 * y3b
            + 1 / W6 * (-2 * nu + 1 / rb * (N1 * y1[i] * cotB - a)
            + y2[i] * y2[i] / rb / W6 * W5 + a * y2[i] * y2[i] / (rb * rb * rb))
            - W8 / (W6 * W6) * (-2 * nu + 1 / rb * (N1 * y1[i] * cotB - a)
            + y2[i] * y2[i] / rb / W6 * W5 + a * y2[i] * y2[i] / (rb * rb * rb)) * (y3b / rb + 1)
            + W8 / W6 * (-0.5 / (rb * rb * rb) * (N1 * y1[i] * cotB - a) * 2 * y3b
            - 0.5 * y2[i] * y2[i] / (rb * rb * rb) / W6 * W5 * 2 * y3b
            - y2[i] * y2[i] / rb / (W6 * W6) * W5 * (y3b / rb + 1)
            - 0.5 * y2[i] * y2[i] / (rb2 * rb2) / W6 * a * 2 * y3b
            - 1.5 * a * y2[i] * y2[i] / (rb * rb * rb * rb * rb) * 2 * y3b)
            + 1 / W7 * (cosB * cosB - 1 / rb * (N1 * z1b * cotB + a * cosB)
            + a * y3b * z1b * cotB / (rb * rb * rb)
            - 1 / rb / W7 * (y2[i] * y2[i] * cosB * cosB - a * z1b * cotB / rb * W1))
            - W8 / (W7 * W7) * (cosB * cosB - 1 / rb * (N1 * z1b * cotB + a * cosB)
            + a * y3b * z1b * cotB / (rb * rb * rb)
            - 1 / rb / W7 * (y2[i] * y2[i] * cosB * cosB - a * z1b * cotB / rb * W1)) * W3
            + W8 / W7 * (0.5 / (rb * rb * rb) * (N1 * z1b * cotB + a * cosB) * 2 * y3b
            - 1 / rb * N1 * sinB * cotB
            + a * z1b * cotB / (rb * rb * rb)
            + a * y3b * sinB * cotB / (rb * rb * rb)
            - 1.5 * a * y3b * z1b * cotB / (rb * rb * rb * rb * rb) * 2 * y3b
            + 0.5 / (rb * rb * rb) / W7 * (y2[i] * y2[i] * cosB * cosB - a * z1b * cotB / rb * W1) * 2 * y3b
            + 1 / rb / (W7 * W7) * (y2[i] * y2[i] * cosB * cosB - a * z1b * cotB / rb * W1) * W3
            - 1 / rb / W7 * (-a * sinB * cotB / rb * W1
            + 0.5 * a * z1b * cotB / (rb * rb * rb) * W1 * 2 * y3b
            - a * z1b * cotB / rb * (cosB * y3b / rb + 1))))
            / PI / (1 - nu))+
        b2 / 2 * (1.0 / 4 * ((2 - 2 * nu) * N1 * rFib_ry3 * cotB * cotB
            - N1 * y2[i] / (W6 * W6) * ((W5 - 1) * cotB + y1[i] / W6 * W4) * (y3b / rb + 1)
            + N1 * y2[i] / W6 * (-0.5 * a / pow(rb, 3) * 2 * y3b * cotB
            - y1[i] / (W6 * W6) * W4 * (y3b / rb + 1)
            - 0.5 * y1[i] / W6 * a / pow(rb, 3) * 2 * y3b)
            + N1 * y2[i] * cotB / (W7 * W7) * W9 * W3
            + 0.5 * N1 * y2[i] * cotB / W7 * a / pow(rb, 3) / cosB * 2 * y3b
            - a / pow(rb, 3) * y2[i] * cotB
            + 1.5 * a * y2[i] * W8 * cotB / pow(rb, 5) * 2 * y3b
            + y2[i] / rb / W6 * (N1 * cotB - 2 * nu * y1[i] / W6 - a * y1[i] / rb * (1 / rb + 1 / W6))
            - 0.5 * y2[i] * W8 / pow(rb, 3) / W6 * (N1 * cotB - 2 * nu * y1[i] / W6 - a * y1[i] / rb * (1 / rb + 1 / W6)) * 2 * y3b
            - y2[i] * W8 / rb / (W6 * W6) * (N1 * cotB - 2 * nu * y1[i] / W6 - a * y1[i] / rb * (1 / rb + 1 / W6)) * (y3b / rb + 1)
            + y2[i] * W8 / rb / W6 * (2 * nu * y1[i] / (W6 * W6) * (y3b / rb + 1)
            + 0.5 * a * y1[i] / pow(rb, 3) * (1 / rb + 1 / W6) * 2 * y3b
            - a * y1[i] / rb * (-0.5 / pow(rb, 3) * 2 * y3b - 1 / (W6 * W6) * (y3b / rb + 1)))
            + y2[i] * cotB / rb / W7 * ((-2 + 2 * nu) * cosB + W1 / W7 * W9 + a * y3b / rb2 / cosB)
            - 0.5 * y2[i] * W8 * cotB / pow(rb, 3) / W7 * ((-2 + 2 * nu) * cosB + W1 / W7 * W9 + a * y3b / rb2 / cosB) * 2 * y3b
            - y2[i] * W8 * cotB / rb / (W7 * W7) * ((-2 + 2 * nu) * cosB + W1 / W7 * W9 + a * y3b / rb2 / cosB) * W3
            + y2[i] * W8 * cotB / rb / W7 * ((cosB * y3b / rb + 1) / W7 * W9
            - W1 / (W7 * W7) * W9 * W3
            - 0.5 * W1 / W7 * a / pow(rb, 3) / cosB * 2 * y3b
            + a / rb2 / cosB
            - a * y3b / (rb2 * rb2) / cosB * 2 * y3b))) / PI / (1 - nu)+
        b3 / 2 * (1.0 / 4 * (N1 * (
            -sinB * W3 / W7
            + y1[i] / (W6 * W6) * (1 + a / rb) * (y3b / rb + 1)
            + 0.5 * y1[i] / W6 * a / pow(rb, 3) * 2 * y3b
            + sinB / W7 * W2
            - z1b / (W7 * W7) * W2 * W3
            - 0.5 * z1b / W7 * a / pow(rb, 3) * 2 * y3b)
            + y1[i] / rb * (a / rb2 + 1 / W6)
            - 0.5 * y1[i] * W8 / pow(rb, 3) * (a / rb2 + 1 / W6) * 2 * y3b
            + y1[i] * W8 / rb * (-a / (rb2 * rb2) * 2 * y3b - 1 / (W6 * W6) * (y3b / rb + 1))
            - 1 / W7 * (sinB * (cosB - a / rb) + z1b / rb * (1 + a * y3b / rb2) - 1.0 / rb / W7 * (y2[i] * y2[i] * cosB * sinB - a * z1b / rb * W1))
            + W8 / (W7 * W7) * (sinB * (cosB - a / rb) + z1b / rb * (1 + a * y3b / rb2) - 1 / rb / W7 * (y2[i] * y2[i] * cosB * sinB - a * z1b / rb * W1)) * W3
            - W8 / W7 * (
                0.5 * sinB * a / pow(rb, 3) * 2 * y3b
                + sinB / rb * (1 + a * y3b / rb2)
                - 0.5 * z1b / pow(rb, 3) * (1 + a * y3b / rb2) * 2 * y3b
                + z1b / rb * (a / rb2 - a * y3b / (rb2 * rb2) * 2 * y3b)
                + 0.5 / pow(rb, 3) / W7 * (y2[i] * y2[i] * cosB * sinB - a * z1b / rb * W1) * 2 * y3b
                + 1 / rb / (W7 * W7) * (y2[i] * y2[i] * cosB * sinB - a * z1b / rb * W1) * W3
                - 1.0 / rb / W7 * (-a * sinB / rb * W1 + 0.5 * a * z1b / pow(rb, 3) * W1 * 2 * y3b - a * z1b / rb * (cosB * y3b / rb + 1))))
            / PI / (1 - nu))+
        b1 / 2 * (1.0 / 4 * (
            (2 - 2 * nu) * (
                N1 * rFib_ry2 * cotB
                + 1.0 / W6 * W5
                - y2[i] * y2[i] / (W6 * W6) * W5 / rb
                - y2[i] * y2[i] / W6 * a / pow(rb, 3)
                - cosB / W7 * W2
                + y2[i] * y2[i] * cosB / (W7 * W7) * W2 / rb
                + y2[i] * y2[i] * cosB / W7 * a / pow(rb, 3)
            )
            + W8 / rb * (2 * nu / W6 + a / rb2)
            - y2[i] * y2[i] * W8 / pow(rb, 3) * (2 * nu / W6 + a / rb2)
            + y2[i] * W8 / rb * (-2 * nu / (W6 * W6) / rb * y2[i] - 2 * a / (rb2 * rb2) * y2[i])
            + W8 * cosB / rb / W7 * (1 - 2 * nu - W1 / W7 * W2 - a * y3b / rb2)
            - y2[i] * y2[i] * W8 * cosB / pow(rb, 3) / W7 * (1 - 2 * nu - W1 / W7 * W2 - a * y3b / rb2)
            - y2[i] * y2[i] * W8 * cosB / (rb2 * (W7 * W7)) * (1 - 2 * nu - W1 / W7 * W2 - a * y3b / rb2)
            + y2[i] * W8 * cosB / rb / W7 * (-1.0 / rb * cosB * y2[i] / W7 * W2 + W1 / (W7 * W7) * W2 / rb * y2[i] + W1 / W7 * a / pow(rb, 3) * y2[i] + 2 * a * y3b / (rb2 * rb2) * y2[i])
        ) / PI / (1 - nu))+
        b2 / 2 * (1.0 / 4 * (
            (-2 + 2 * nu) * N1 * cotB * (1.0 / rb * y2[i] / W6 - cosB / rb * y2[i] / W7)
            + (2 - 2 * nu) * y1[i] / (W6 * W6) * W5 / rb * y2[i]
            + (2 - 2 * nu) * y1[i] / W6 * a / pow(rb, 3) * y2[i]
            - (2 - 2 * nu) * z1b / (W7 * W7) * W2 / rb * y2[i]
            - (2 - 2 * nu) * z1b / W7 * a / pow(rb, 3) * y2[i]
            - W8 / pow(rb, 3) * (N1 * cotB - 2 * nu * y1[i] / W6 - a * y1[i] / rb2) * y2[i]
            + W8 / rb * (2 * nu * y1[i] / (W6 * W6) / rb * y2[i] + 2 * a * y1[i] / (rb2 * rb2) * y2[i])
            + W8 / (W7 * W7) * (cosB * sinB + W1 * cotB / rb * ((2 - 2 * nu) * cosB - W1 / W7) + a / rb * (sinB - y3b * z1b / rb2 - z1b * W1 / rb / W7)) / rb * y2[i]
            - W8 / W7 * (
                1.0 / (rb2) * cosB * y2[i] * cotB * ((2 - 2 * nu) * cosB - W1 / W7)
                - W1 * cotB / pow(rb, 3) * ((2 - 2 * nu) * cosB - W1 / W7) * y2[i]
                + W1 * cotB / rb * (-cosB / rb * y2[i] / W7 + W1 / (W7 * W7) / rb * y2[i])
                - a / pow(rb, 3) * (sinB - y3b * z1b / rb2 - z1b * W1 / rb / W7) * y2[i]
                + a / rb * (2 * y3b * z1b / (rb2 * rb2) * y2[i] - z1b / rb2 * cosB * y2[i] / W7 + z1b * W1 / pow(rb, 3) / W7 * y2[i] + z1b * W1 / (rb2 * (W7 * W7)) * y2[i])
            )
        ) / PI / (1 - nu))+
        b3 / 2 * (1.0 / 4 * (
            (2 - 2 * nu) * rFib_ry2
            + (2 - 2 * nu) * sinB / W7 * W2
            - (2 - 2 * nu) * y2[i] * y2[i] * sinB / (W7 * W7) * W2 / rb
            - (2 - 2 * nu) * y2[i] * y2[i] * sinB / W7 * a / pow(rb, 3)
            + W8 * sinB / rb / W7 * (1 + W1 / W7 * W2 + a * y3b / rb2)
            - y2[i] * y2[i] * W8 * sinB / pow(rb, 3) / W7 * (1 + W1 / W7 * W2 + a * y3b / rb2)
            - y2[i] * y2[i] * W8 * sinB / (rb2 * W7 * W7) * (1 + W1 / W7 * W2 + a * y3b / rb2)
            + y2[i] * W8 * sinB / rb / W7 * (
                1.0 / rb * cosB * y2[i] / W7 * W2
                - W1 / (W7 * W7) * W2 / rb * y2[i]
                - W1 / W7 * a / pow(rb, 3) * y2[i]
                - 2 * a * y3b / (rb2 * rb2) * y2[i]
            )
        ) / PI / (1 - nu));

    }
}

void AngSetupFSC_S(
    const vector<double>& X,
    const vector<double>& Y,
    const vector<double>& Z,
    const vector<double>& B_vec,
    const vector<double>& PA,
    const vector<double>& PB,
    double mu,
    double lambda_,
    std::vector<double>& Sxx, std::vector<double>& Syy, std::vector<double>& Szz,
    std::vector<double>& Sxy, std::vector<double>& Sxz, std::vector<double>& Syz,
    std::vector<double>& Exx, std::vector<double>& Eyy, std::vector<double>& Ezz,
    std::vector<double>& Exy, std::vector<double>& Exz, std::vector<double>& Eyz)
{

    double nu = 1.0 / (1.0 + lambda_ / mu) / 2.0;

    Vec3 SideVec = {
        PB[0] - PA[0],
        PB[1] - PA[1],
        PB[2] - PA[2]
    };

    Vec3 eZ = {0.0, 0.0, 1.0};

    double dotVal = -(SideVec[0]*eZ[0] + SideVec[1]*eZ[1] + SideVec[2]*eZ[2]);
    double normSide = sqrt(SideVec[0]*SideVec[0] + SideVec[1]*SideVec[1] + SideVec[2]*SideVec[2]);
    double beta = acos(dotVal / normSide);

    double eps = 2.2204e-16;
    size_t N = X.size();
    if (fabs(beta) < eps || fabs(PI - beta) < eps) {
        size_t n = X.size();
        Sxx.resize(N);
        Syy.resize(N);
        Szz.resize(N);
        Sxy.resize(N);
        Sxz.resize(N);
        Syz.resize(N);
        Exx.resize(N);
        Eyy.resize(N);
        Ezz.resize(N);
        Exy.resize(N);
        Exz.resize(N);
        Eyz.resize(N);
        for (size_t i = 0; i < N; ++i)
        {
            Sxx[i] = 0;Syy[i] = 0;Szz[i] = 0;
            Sxy[i] = 0;Sxz[i] = 0;Syz[i] = 0;
            Exx[i] = 0;Eyy[i] = 0;Ezz[i] = 0;
            Exy[i] = 0;Exz[i] = 0;Eyz[i] = 0;

        }

    }
    else
    {

        Vec3 ey1 = { SideVec[0], SideVec[1], 0.0 };
        double ey1_len = sqrt(ey1[0]*ey1[0] + ey1[1]*ey1[1]);
        if (ey1_len != 0.0) {
            ey1[0] /= ey1_len;
            ey1[1] /= ey1_len;
        }

        Vec3 ey3 = { -eZ[0], -eZ[1], -eZ[2] };

        Vec3 ey2 = {
            ey3[1]*ey1[2] - ey3[2]*ey1[1],
            ey3[2]*ey1[0] - ey3[0]*ey1[2],
            ey3[0]*ey1[1] - ey3[1]*ey1[0]
        };

        double A[3][3] = {
            { ey1[0], ey2[0], ey3[0] },
            { ey1[1], ey2[1], ey3[1] },
            { ey1[2], ey2[2], ey3[2] }
        };

        vector<array<double, 3>> yA(N);
        for (size_t i = 0; i < N; ++i) {
            double dx = X[i] - PA[0];
            double dy = Y[i] - PA[1];
            double dz = Z[i] - PA[2];

            yA[i][0] = dx * A[0][0] + dy * A[1][0] + dz * A[2][0];
            yA[i][1] = dx * A[0][1] + dy * A[1][1] + dz * A[2][1];
            yA[i][2] = dx * A[0][2] + dy * A[1][2] + dz * A[2][2];
        }

        double yAB[3] = {
            SideVec[0]*A[0][0] + SideVec[1]*A[1][0] + SideVec[2]*A[2][0],
            SideVec[0]*A[0][1] + SideVec[1]*A[1][1] + SideVec[2]*A[2][1],
            SideVec[0]*A[0][2] + SideVec[1]*A[1][2] + SideVec[2]*A[2][2]
        };

        vector<array<double, 3>> yB(N);
        for (size_t i = 0; i < N; ++i) {
            yB[i][0] = yA[i][0] - yAB[0];
            yB[i][1] = yA[i][1] - yAB[1];
            yB[i][2] = yA[i][2] - yAB[2];
        }

        double bv[3] = {
            A[0][0]*B_vec[0] + A[1][0]*B_vec[1] + A[2][0]*B_vec[2],
            A[0][1]*B_vec[0] + A[1][1]*B_vec[1] + A[2][1]*B_vec[2],
            A[0][2]*B_vec[0] + A[1][2]*B_vec[1] + A[2][2]*B_vec[2]
        };

        vector<bool> I(N, false);
        vector<bool> NI(N, false);
        bool judI=false;
        bool judNI=false;
        for (size_t i = 0; i < N; ++i) {
            if (beta * yA[i][0] >= 0) {
                I[i] = true;
                judI=true;
            } else {
                NI[i] = true;
                judNI=true;
            }
        }

        vector<double> v11A(N, 0.0), v22A(N, 0.0), v33A(N, 0.0);
        vector<double> v12A(N, 0.0), v13A(N, 0.0), v23A(N, 0.0);

        vector<double> v11B(N, 0.0), v22B(N, 0.0), v33B(N, 0.0);
        vector<double> v12B(N, 0.0), v13B(N, 0.0), v23B(N, 0.0);

        if(judI==true)
        {
            vector<double> y1A, y2A, y3A,y1B, y2B, y3B;
            vector<int> indexI;
            for (size_t i = 0; i < I.size(); ++i) {
                if (I[i]) {
                    y1A.push_back(-yA[i][0]);
                    y2A.push_back(-yA[i][1]);
                    y3A.push_back( yA[i][2]);
                    y1B.push_back(-yB[i][0]);
                    y2B.push_back(-yB[i][1]);
                    y3B.push_back( yB[i][2]);
                    indexI.push_back(i);
                }
            }

            vector<double> v11_partA, v22_partA, v33_partA;
            vector<double> v12_partA, v13_partA, v23_partA;
            vector<double> v11_partB, v22_partB, v33_partB;
            vector<double> v12_partB, v13_partB, v23_partB;
            AngDisStrainFSC(y1A, y2A, y3A,PI-beta,-bv[0], -bv[1],  bv[2], nu,-PA[2],
                            v11_partA, v22_partA, v33_partA,v12_partA, v13_partA, v23_partA);

            AngDisStrainFSC(y1B, y2B, y3B,PI-beta,-bv[0], -bv[1],  bv[2], nu,-PB[2],
                            v11_partB, v22_partB, v33_partB,v12_partB, v13_partB, v23_partB);

            for (size_t i = 0; i < v11_partA.size(); ++i) {
                v13_partA[i]=-v13_partA[i];
                v23_partA[i]=-v23_partA[i];
                v13_partB[i]=-v13_partB[i];
                v23_partB[i]=-v23_partB[i];
                v11A[indexI[i]]=v11_partA[i];v22A[indexI[i]]=v22_partA[i];v33A[indexI[i]]=v33_partA[i];
                v12A[indexI[i]]=v12_partA[i];v13A[indexI[i]]=v13_partA[i];v23A[indexI[i]]=v23_partA[i];
                v11B[indexI[i]]=v11_partB[i];v22B[indexI[i]]=v22_partB[i];v33B[indexI[i]]=v33_partB[i];
                v12B[indexI[i]]=v12_partB[i];v13B[indexI[i]]=v13_partB[i];v23B[indexI[i]]=v23_partB[i];
            }

        }
        if(judNI==true)
        {
            vector<int> indexNI;
            vector<double> y1A, y2A, y3A,y1B, y2B, y3B;
            for (size_t i = 0; i < NI.size(); ++i) {
                if (NI[i]) {
                    y1A.push_back( yA[i][0]);
                    y2A.push_back( yA[i][1]);
                    y3A.push_back( yA[i][2]);
                    y1B.push_back( yB[i][0]);
                    y2B.push_back( yB[i][1]);
                    y3B.push_back( yB[i][2]);
                    indexNI.push_back(i);
                }
            }

            vector<double> v11_partA, v22_partA, v33_partA;
            vector<double> v12_partA, v13_partA, v23_partA;
            vector<double> v11_partB, v22_partB, v33_partB;
            vector<double> v12_partB, v13_partB, v23_partB;

            AngDisStrainFSC(y1A, y2A, y3A,beta,bv[0], bv[1],  bv[2], nu,-PA[2],
                        v11_partA, v22_partA, v33_partA,v12_partA, v13_partA, v23_partA);

            AngDisStrainFSC(y1B, y2B, y3B,beta,bv[0], bv[1],  bv[2], nu,-PB[2],
                        v11_partB, v22_partB, v33_partB,v12_partB, v13_partB, v23_partB);

            for (size_t i = 0; i < v11_partA.size(); ++i) {
                v11A[indexNI[i]]=v11_partA[i];v22A[indexNI[i]]=v22_partA[i];v33A[indexNI[i]]=v33_partA[i];
                v12A[indexNI[i]]=v12_partA[i];v13A[indexNI[i]]=v13_partA[i];v23A[indexNI[i]]=v23_partA[i];
                v11B[indexNI[i]]=v11_partB[i];v22B[indexNI[i]]=v22_partB[i];v33B[indexNI[i]]=v33_partB[i];
                v12B[indexNI[i]]=v12_partB[i];v13B[indexNI[i]]=v13_partB[i];v23B[indexNI[i]]=v23_partB[i];
            }
        }
        Sxx.resize(N);
        Syy.resize(N);
        Szz.resize(N);
        Sxy.resize(N);
        Sxz.resize(N);
        Syz.resize(N);
        Exx.resize(N);
        Eyy.resize(N);
        Ezz.resize(N);
        Exy.resize(N);
        Exz.resize(N);
        Eyz.resize(N);
        for (size_t i = 0; i < I.size(); ++i)
        {
            if (I[i])
            {
                Exx[i]=v11B[i]-v11A[i];
                Eyy[i]=v22B[i]-v22A[i];
                Ezz[i]=v33B[i]-v33A[i];
                Exy[i]=v12B[i]-v12A[i];
                Exz[i]=v13B[i]-v13A[i];
                Eyz[i]=v23B[i]-v23A[i];
            }
            else if(NI[i])
            {
                Exx[i]=v11B[i]-v11A[i];
                Eyy[i]=v22B[i]-v22A[i];
                Ezz[i]=v33B[i]-v33A[i];
                Exy[i]=v12B[i]-v12A[i];
                Exz[i]=v13B[i]-v13A[i];
                Eyz[i]=v23B[i]-v23A[i];
            }

        }
        TensTrans(Exx,Eyy,Ezz,Exy,Exz,Eyz, A, Exx.size());
        for (size_t i = 0; i < N; ++i)
        {
            double trace = Exx[i] + Eyy[i] + Ezz[i];
            Sxx[i] = 2 * mu * Exx[i] + lambda_ * trace;
            Syy[i] = 2 * mu * Eyy[i] + lambda_ * trace;
            Szz[i] = 2 * mu * Ezz[i] + lambda_ * trace;
            Sxy[i] = 2 * mu * Exy[i];
            Sxz[i] = 2 * mu * Exz[i];
            Syz[i] = 2 * mu * Eyz[i];
        }

    }
}

void TDstress_HarFunc(const std::vector<double>& X,
                const std::vector<double>& Y,
                const std::vector<double>& Z,
                const std::vector<double>& P1,
                const std::vector<double>& P2,
                const std::vector<double>& P3,
                double Ss, double Ds, double Ts,
                double mu, double lambda_,
                std::vector<double>& StsFSCxx, std::vector<double>& StsFSCyy, std::vector<double>& StsFSCzz,
                std::vector<double>& StsFSCxy, std::vector<double>& StsFSCxz, std::vector<double>& StsFSCyz,
                std::vector<double>& StrFSCxx, std::vector<double>& StrFSCyy, std::vector<double>& StrFSCzz,
                std::vector<double>& StrFSCxy, std::vector<double>& StrFSCxz, std::vector<double>& StrFSCyz)
{
    double bx = Ts;
    double by = Ss;
    double bz = Ds;

    Vec3 u = {P2[0] - P1[0], P2[1] - P1[1], P2[2] - P1[2]};
    Vec3 v = {P3[0] - P1[0], P3[1] - P1[1], P3[2] - P1[2]};
    Vec3 Vnorm = {
        u[1]*v[2] - u[2]*v[1],
        u[2]*v[0] - u[0]*v[2],
        u[0]*v[1] - u[1]*v[0]
    };
    double Vnorm_len = sqrt(Vnorm[0]*Vnorm[0] + Vnorm[1]*Vnorm[1] + Vnorm[2]*Vnorm[2]);
    if (Vnorm_len != 0.0) {
        Vnorm[0] /= Vnorm_len;
        Vnorm[1] /= Vnorm_len;
        Vnorm[2] /= Vnorm_len;
    }

    Vec3 eX = {1.0, 0.0, 0.0};
    Vec3 eZ = {0.0, 0.0, 1.0};
    Vec3 Vstrike = {
        eZ[1]*Vnorm[2] - eZ[2]*Vnorm[1],
        eZ[2]*Vnorm[0] - eZ[0]*Vnorm[2],
        eZ[0]*Vnorm[1] - eZ[1]*Vnorm[0]
    };
    double Vstrike_len = sqrt(Vstrike[0]*Vstrike[0] + Vstrike[1]*Vstrike[1] + Vstrike[2]*Vstrike[2]);

    if (Vstrike_len < 1.0e-5) {
        Vstrike[0] = eX[0] * Vnorm[2];
        Vstrike[1] = eX[1] * Vnorm[2];
        Vstrike[2] = eX[2] * Vnorm[2];
    } else {
        Vstrike[0] /= Vstrike_len;
        Vstrike[1] /= Vstrike_len;
        Vstrike[2] /= Vstrike_len;
    }

    Vec3 Vdip = {
        Vnorm[1]*Vstrike[2] - Vnorm[2]*Vstrike[1],
        Vnorm[2]*Vstrike[0] - Vnorm[0]*Vstrike[2],
        Vnorm[0]*Vstrike[1] - Vnorm[1]*Vstrike[0]
    };

    std::vector<double> B_vec(3);
    B_vec[0] = Vnorm[0]*bx + Vstrike[0]*by + Vdip[0]*bz;
    B_vec[1] = Vnorm[1]*bx + Vstrike[1]*by + Vdip[1]*bz;
    B_vec[2] = Vnorm[2]*bx + Vstrike[2]*by + Vdip[2]*bz;

    vector<double> Sxx, Syy, Szz, Sxy, Sxz, Syz;
    vector<double> Exx, Eyy, Ezz, Exy, Exz, Eyz;
    int N=X.size();
    StsFSCxx.resize(N);StsFSCyy.resize(N);StsFSCzz.resize(N);
    StsFSCxy.resize(N);StsFSCxz.resize(N);StsFSCyz.resize(N);
    StrFSCxx.resize(N);StrFSCyy.resize(N);StrFSCzz.resize(N);
    StrFSCxy.resize(N);StrFSCxz.resize(N);StrFSCyz.resize(N);

    AngSetupFSC_S(X,Y,Z,B_vec,P1,P2,mu,lambda_,Sxx, Syy, Szz, Sxy, Sxz, Syz,
                                Exx, Eyy, Ezz, Exy, Exz, Eyz);
    for (size_t i = 0; i < Exx.size(); ++i)
    {
        StrFSCxx[i]=StrFSCxx[i]+Exx[i];
        StrFSCyy[i]=StrFSCyy[i]+Eyy[i];
        StrFSCzz[i]=StrFSCzz[i]+Ezz[i];
        StrFSCxy[i]=StrFSCxy[i]+Exy[i];
        StrFSCxz[i]=StrFSCxz[i]+Exz[i];
        StrFSCyz[i]=StrFSCyz[i]+Eyz[i];
        StsFSCxx[i]=StsFSCxx[i]+Sxx[i];
        StsFSCyy[i]=StsFSCyy[i]+Syy[i];
        StsFSCzz[i]=StsFSCzz[i]+Szz[i];
        StsFSCxy[i]=StsFSCxy[i]+Sxy[i];
        StsFSCxz[i]=StsFSCxz[i]+Sxz[i];
        StsFSCyz[i]=StsFSCyz[i]+Syz[i];
    }
    AngSetupFSC_S(X,Y,Z,B_vec,P2,P3,mu,lambda_,Sxx, Syy, Szz, Sxy, Sxz, Syz,
                                Exx, Eyy, Ezz, Exy, Exz, Eyz);
    for (size_t i = 0; i < Exx.size(); ++i)
    {

        StrFSCxx[i]=StrFSCxx[i]+Exx[i];
        StrFSCyy[i]=StrFSCyy[i]+Eyy[i];
        StrFSCzz[i]=StrFSCzz[i]+Ezz[i];
        StrFSCxy[i]=StrFSCxy[i]+Exy[i];
        StrFSCxz[i]=StrFSCxz[i]+Exz[i];
        StrFSCyz[i]=StrFSCyz[i]+Eyz[i];
        StsFSCxx[i]=StsFSCxx[i]+Sxx[i];
        StsFSCyy[i]=StsFSCyy[i]+Syy[i];
        StsFSCzz[i]=StsFSCzz[i]+Szz[i];
        StsFSCxy[i]=StsFSCxy[i]+Sxy[i];
        StsFSCxz[i]=StsFSCxz[i]+Sxz[i];
        StsFSCyz[i]=StsFSCyz[i]+Syz[i];
    }
    AngSetupFSC_S(X,Y,Z,B_vec,P3,P1,mu,lambda_,Sxx, Syy, Szz, Sxy, Sxz, Syz,
                                Exx, Eyy, Ezz, Exy, Exz, Eyz);
    for (size_t i = 0; i < Exx.size(); ++i)
    {
        StrFSCxx[i]=StrFSCxx[i]+Exx[i];
        StrFSCyy[i]=StrFSCyy[i]+Eyy[i];
        StrFSCzz[i]=StrFSCzz[i]+Ezz[i];
        StrFSCxy[i]=StrFSCxy[i]+Exy[i];
        StrFSCxz[i]=StrFSCxz[i]+Exz[i];
        StrFSCyz[i]=StrFSCyz[i]+Eyz[i];
        StsFSCxx[i]=StsFSCxx[i]+Sxx[i];
        StsFSCyy[i]=StsFSCyy[i]+Syy[i];
        StsFSCzz[i]=StsFSCzz[i]+Szz[i];
        StsFSCxy[i]=StsFSCxy[i]+Sxy[i];
        StsFSCxz[i]=StsFSCxz[i]+Sxz[i];
        StsFSCyz[i]=StsFSCyz[i]+Syz[i];
    }
}

void TDstressHS(const std::vector<double>& X,
                const std::vector<double>& Y,
                const std::vector<double>& Z,
                const std::vector<double>& P1,
                const std::vector<double>& P2,
                const std::vector<double>& P3,
                double Ss, double Ds, double Ts,
                double mu, double lambda_,
                std::vector<double>& Sxx, std::vector<double>& Syy, std::vector<double>& Szz,
                std::vector<double>& Sxy, std::vector<double>& Sxz, std::vector<double>& Syz,
                std::vector<double>& Exx, std::vector<double>& Eyy, std::vector<double>& Ezz,
                std::vector<double>& Exy, std::vector<double>& Exz, std::vector<double>& Eyz)

{
    if (*std::max_element(Z.begin(), Z.end()) > 0 ||
        P1[2] > 0 || P2[2] > 0 || P3[2] > 0)
    {
        std::cout << "Half-space solution: Z coordinates must be negative!" << std::endl;
    }
    size_t n = X.size();
    std::vector<double> Sxxv(n), Syyv(n), Szzv(n);
    std::vector<double> Sxyv(n), Sxzv(n), Syzv(n);
    std::vector<double> Exxv(n), Eyyv(n), Ezzv(n);
    std::vector<double> Exyv(n), Exzv(n), Eyzv(n);

    std::vector<double> StsFSCxx(n), StsFSCyy(n), StsFSCzz(n);
    std::vector<double> StsFSCxy(n), StsFSCxz(n), StsFSCyz(n);
    std::vector<double> StrFSCxx(n), StrFSCyy(n), StrFSCzz(n);
    std::vector<double> StrFSCxy(n), StrFSCxz(n), StrFSCyz(n);

    TDstressFS(X, Y, Z,
                P1, P2, P3,
                Ss, Ds, Ts,
                mu, lambda_,
                Sxx, Syy, Szz, Sxy, Sxz, Syz,
                Exx, Eyy, Ezz, Exy, Exz, Eyz);
    TDstress_HarFunc(X, Y, Z, P1, P2, P3, Ss, Ds, Ts, mu, lambda_,
                                StsFSCxx, StsFSCyy, StsFSCzz, StsFSCxy, StsFSCxz, StsFSCyz,
                                StrFSCxx, StrFSCyy, StrFSCzz, StrFSCxy, StrFSCxz, StrFSCyz);

    vector<double> P1_ = P1,P2_ = P2,P3_ = P3;
    P1_[2] = -P1[2];
    P2_[2] = -P2[2];
    P3_[2] = -P3[2];

    TDstressFS(X, Y, Z,
                P1_, P2_, P3_,
                Ss, Ds, Ts,
                mu, lambda_,
                Sxxv, Syyv, Szzv, Sxyv, Sxzv, Syzv,
                Exxv, Eyyv, Ezzv, Exyv, Exzv, Eyzv);

    if (P1[2] == 0 && P2[2] == 0 && P3[2] == 0)
    {
        for (size_t i = 0; i < Sxyv.size(); ++i)
        {
            Sxzv[i] = -Sxzv[i];
            Syzv[i] = -Syzv[i];
            Exzv[i] = -Exzv[i];
            Eyzv[i] = -Eyzv[i];
        }
    }
    for (size_t i = 0; i < Sxx.size(); ++i)
    {
        Exx[i]=Exx[i]+StrFSCxx[i]+Exxv[i];
        Eyy[i]=Eyy[i]+StrFSCyy[i]+Eyyv[i];
        Ezz[i]=Ezz[i]+StrFSCzz[i]+Ezzv[i];
        Exy[i]=Exy[i]+StrFSCxy[i]+Exyv[i];
        Exz[i]=Exz[i]+StrFSCxz[i]+Exzv[i];
        Eyz[i]=Eyz[i]+StrFSCyz[i]+Eyzv[i];
        Sxx[i]=Sxx[i]+StsFSCxx[i]+Sxxv[i];
        Syy[i]=Syy[i]+StsFSCyy[i]+Syyv[i];
        Szz[i]=Szz[i]+StsFSCzz[i]+Szzv[i];
        Sxy[i]=Sxy[i]+StsFSCxy[i]+Sxyv[i];
        Sxz[i]=Sxz[i]+StsFSCxz[i]+Sxzv[i];
        Syz[i]=Syz[i]+StsFSCyz[i]+Syzv[i];
    }

}

}  // namespace

}  // namespace td_internal

void TriangleDislocationStressHalfSpace(
    const double *x, const double *y, const double *z, std::size_t n_receivers,
    const double *p1, const double *p2, const double *p3,
    double strike_slip, double dip_slip, double tensile_slip,
    double shear_modulus, double lame_lambda,
    double *stress, double *strain) {
  const std::vector<double> X(x, x + n_receivers);
  const std::vector<double> Y(y, y + n_receivers);
  const std::vector<double> Z(z, z + n_receivers);
  const std::vector<double> P1(p1, p1 + 3);
  const std::vector<double> P2(p2, p2 + 3);
  const std::vector<double> P3(p3, p3 + 3);

  std::vector<double> Sxx(n_receivers), Syy(n_receivers), Szz(n_receivers);
  std::vector<double> Sxy(n_receivers), Sxz(n_receivers), Syz(n_receivers);
  std::vector<double> Exx(n_receivers), Eyy(n_receivers), Ezz(n_receivers);
  std::vector<double> Exy(n_receivers), Exz(n_receivers), Eyz(n_receivers);

  td_internal::TDstressHS(X, Y, Z, P1, P2, P3, strike_slip, dip_slip,
                          tensile_slip, shear_modulus, lame_lambda, Sxx, Syy,
                          Szz, Sxy, Sxz, Syz, Exx, Eyy, Ezz, Exy, Exz, Eyz);

  for (std::size_t i = 0; i < n_receivers; ++i) {
    stress[6 * i + 0] = Sxx[i];
    stress[6 * i + 1] = Syy[i];
    stress[6 * i + 2] = Szz[i];
    stress[6 * i + 3] = Sxy[i];
    stress[6 * i + 4] = Sxz[i];
    stress[6 * i + 5] = Syz[i];
    strain[6 * i + 0] = Exx[i];
    strain[6 * i + 1] = Eyy[i];
    strain[6 * i + 2] = Ezz[i];
    strain[6 * i + 3] = Exy[i];
    strain[6 * i + 4] = Exz[i];
    strain[6 * i + 5] = Eyz[i];
  }
}

}  // namespace EQSim
