#include "TriangleDislocationFullSpace.h"

#include <array>
#include <cmath>
#include <vector>

#include "TriangleDislocationInternal.h"

// C++ implementation of the artefact-free triangular dislocation (TD)
// solution of
//   Nikkhoo, M. & Walter, T.R. (2015), "Triangular dislocation: an
//   analytical, artefact-free solution", Geophys. J. Int. 201, 1119-1141,
//   doi:10.1093/gji/ggv035.

namespace EQSim {
namespace td_internal {

using std::array;
using std::vector;
using std::acos;
using std::cos;
using std::sin;
using std::sqrt;

namespace {

constexpr double PI = 3.141592653589793;

void AngDisStrain(
    const std::vector<std::array<double, 3>>& coord,
    double alpha, double bx, double by, double bz, double nu,
    std::vector<double>& Exx, std::vector<double>& Eyy, std::vector<double>& Ezz,
    std::vector<double>& Exy, std::vector<double>& Exz, std::vector<double>& Eyz)
{
    size_t n = coord.size();
    Exx.resize(n); Eyy.resize(n); Ezz.resize(n);
    Exy.resize(n); Exz.resize(n); Eyz.resize(n);

    double cosA = std::cos(alpha);
    double sinA = std::sin(alpha);

    for (size_t i = 0; i < n; ++i) {
        double x = coord[i][0];
        double y = coord[i][1];
        double z = coord[i][2];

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

        Exx[i] = bx * rFi_rx + bx / 8.0 / PI / (1 - nu) * (eta / Wr + eta * x2 / W2r2 - eta * x2 / Wr3 + y / rz - x2 * y / r2z2 - x2 * y / r3z)
                - by * x / 8.0 / PI / (1 - nu) * (((2 * nu + 1) / Wr + x2 / W2r2 - x2 / Wr3) * cosA + (2 * nu + 1) / rz - x2 / r2z2 - x2 / r3z)
                + bz * x * sinA / 8.0 / PI / (1 - nu) * ((2 * nu + 1) / Wr + x2 / W2r2 - x2 / Wr3);

        Eyy[i] = by * rFi_ry + bx / 8.0 / PI / (1 - nu) * ((1.0 / Wr + S * S - y2 / Wr3) * eta + (2 * nu + 1) * y / rz - y2 * y / r2z2 - y2 * y / r3z - 2 * nu * cosA * S)
                - by * x / 8.0 / PI / (1 - nu) * (1.0 / rz - y2 / r2z2 - y2 / r3z + (1.0 / Wr + S * S - y2 / Wr3) * cosA)
                + bz * x * sinA / 8.0 / PI / (1 - nu) * (1.0 / Wr + S * S - y2 / Wr3);

        Ezz[i] = bz * rFi_rz + bx / 8.0 / PI / (1 - nu) * (eta / W / r + eta * C * C - eta * z2 / Wr3 + y * z / r3 + 2 * nu * sinA * C)
                - by * x / 8.0 / PI / (1 - nu) * ((1.0 / Wr + C * C - z2 / Wr3) * cosA + z / r3)
                + bz * x * sinA / 8.0 / PI / (1 - nu) * (1.0 / Wr + C * C - z2 / Wr3);

        Exy[i] = bx * rFi_ry / 2 + by * rFi_rx / 2
                - bx / 8.0 / PI / (1 - nu) * (x * y2 / r2z2 - nu * x / rz + x * y2 / r3z - nu * x * cosA / Wr + eta * x * S / Wr + eta * x * y / Wr3)
                + by / 8.0 / PI / (1 - nu) * (x2 * y / r2z2 - nu * y / rz + x2 * y / r3z + nu * cosA * S + x2 * y * cosA / Wr3 + x2 * cosA * S / Wr)
                - bz * sinA / 8.0 / PI / (1 - nu) * (nu * S + x2 * S / Wr + x2 * y / Wr3);

        Exz[i] = bx * rFi_rz / 2 + bz * rFi_rx / 2
                - bx / 8.0 / PI / (1 - nu) * (-x * y / r3 + nu * x * sinA / Wr + eta * x * C / Wr + eta * x * z / Wr3)
                + by / 8.0 / PI / (1 - nu) * (-x2 / r3 + nu / r + nu * cosA * C + x2 * z * cosA / Wr3 + x2 * cosA * C / Wr)
                - bz * sinA / 8.0 / PI / (1 - nu) * (nu * C + x2 * C / Wr + x2 * z / Wr3);

        Eyz[i] = by * rFi_rz / 2 + bz * rFi_ry / 2
                + bx / 8.0 / PI / (1 - nu) * (y2 / r3 - nu / r - nu * cosA * C + nu * sinA * S + eta * sinA * cosA / W2 - eta * (y * cosA + z * sinA) / W2r + eta * y * z / W2r2 - eta * y * z / Wr3)
                - by * x / 8.0 / PI / (1 - nu) * (y / r3 + sinA * cosA * cosA / W2 - cosA * (y * cosA + z * sinA) / W2r + y * z * cosA / W2r2 - y * z * cosA / Wr3)
                - bz * x * sinA / 8.0 / PI / (1 - nu) * (y * z / Wr3 - sinA * cosA / W2 + (y * cosA + z * sinA) / W2r - y * z / W2r2);
    }
}

std::vector<int> trimodefinder(
    const std::vector<std::array<double, 3>>& coord,
    const std::vector<double>& p1,
    const std::vector<double>& p2,
    const std::vector<double>& p3
) {
    size_t N = coord.size();
    std::vector<int> trimode(N, 1);

    double x1 = p1[1], x2 = p2[1], x3 = p3[1];
    double y1 = p1[2], y2 = p2[2], y3 = p3[2];

    double denom = (x1 - x3)*(y2 - y3) - (x2 - x3)*(y1 - y3);

    for (size_t i = 0; i < N; ++i) {
        double xp = coord[i][1];
        double yp = coord[i][2];
        double zp = coord[i][0];

        double a = ((xp - x3)*(y2 - y3) - (x2 - x3)*(yp - y3)) / denom;
        double b = ((x1 - x3)*(yp - y3) - (xp - x3)*(y1 - y3)) / denom;
        double c = 1.0 - a - b;

        if ((a <= 0) && (b > c) && (c > a))
            trimode[i] = -1;
        else if ((b <= 0) && (c > a) && (a > b))
            trimode[i] = -1;
        else if ((c <= 0) && (a > b) && (b > c))
            trimode[i] = -1;
        else if ((a == 0) && (b >= 0) && (c >= 0))
            trimode[i] = 0;
        else if ((a >= 0) && (b == 0) && (c >= 0))
            trimode[i] = 0;
        else if ((a >= 0) && (b >= 0) && (c == 0))
            trimode[i] = 0;

        if (trimode[i] == 0 && zp != 0)
            trimode[i] = 1;
    }

    return trimode;
}

void mat2x2_mul_vec2(const double A[2][2], const double v[2], double result[2]) {
    result[0] = A[0][0] * v[0] + A[0][1] * v[1];
    result[1] = A[1][0] * v[0] + A[1][1] * v[1];
}

void vec2_mul_mat2x2(const double A[2][2], const double v[2], double result[2]) {
    result[0] = A[0][0] * v[0] + A[1][0] * v[1];
    result[1] = A[0][1] * v[0] + A[1][1] * v[1];
}

void mat2x2_transpose(const double A[2][2], double AT[2][2]) {
    AT[0][0] = A[0][0]; AT[0][1] = A[1][0];
    AT[1][0] = A[0][1]; AT[1][1] = A[1][1];
}

}  // namespace

void TensTrans(std::vector<double>& Txx, std::vector<double>& Tyy, std::vector<double>& Tzz,
               std::vector<double>& Txy, std::vector<double>& Txz, std::vector<double>& Tyz,
               const double A[3][3], size_t n_pts) {
    for (size_t i = 0; i < n_pts; ++i) {
        double Txx2 = 0, Tyy2 = 0, Tzz2 = 0, Txy2 = 0, Txz2 = 0, Tyz2 = 0;

        Txx2 = A[0][0] * A[0][0] * Txx[i] + 2 * A[0][0] * A[1][0] * Txy[i] + 2 * A[0][0] * A[2][0] * Txz[i] + 2 * A[1][0] * A[2][0] * Tyz[i] + A[1][0] * A[1][0] * Tyy[i] + A[2][0] * A[2][0] * Tzz[i];

        Tyy2 = A[0][1] * A[0][1] * Txx[i] + 2 * A[0][1] * A[1][1] * Txy[i] + 2 * A[0][1] * A[2][1] * Txz[i] + 2 * A[1][1] * A[2][1] * Tyz[i] + A[1][1] * A[1][1] * Tyy[i] + A[2][1] * A[2][1] * Tzz[i];

        Tzz2 = A[0][2] * A[0][2] * Txx[i] + 2 * A[0][2] * A[1][2] * Txy[i] + 2 * A[0][2] * A[2][2] * Txz[i] + 2 * A[1][2] * A[2][2] * Tyz[i] + A[1][2] * A[1][2] * Tyy[i] + A[2][2] * A[2][2] * Tzz[i];

        Txy2 = A[0][0] * A[0][1] * Txx[i] + (A[0][0] * A[1][1] + A[0][1] * A[1][0]) * Txy[i] + (A[0][0] * A[2][1] + A[0][1] * A[2][0]) * Txz[i] + (A[2][1] * A[1][0] + A[2][0] * A[1][1]) * Tyz[i] + A[1][1] * A[1][0] * Tyy[i] + A[2][0] * A[2][1] * Tzz[i];

        Txz2 = A[0][0] * A[0][2] * Txx[i] + (A[0][0] * A[1][2] + A[0][2] * A[1][0]) * Txy[i] + (A[0][0] * A[2][2] + A[0][2] * A[2][0]) * Txz[i] + (A[2][2] * A[1][0] + A[2][0] * A[1][2]) * Tyz[i] + A[1][2] * A[1][0] * Tyy[i] + A[2][0] * A[2][2] * Tzz[i];

        Tyz2 = A[0][1] * A[0][2] * Txx[i] + (A[0][2] * A[1][1] + A[0][1] * A[1][2]) * Txy[i] + (A[0][2] * A[2][1] + A[0][1] * A[2][2]) * Txz[i] + (A[2][1] * A[1][2] + A[2][2] * A[1][1]) * Tyz[i] + A[1][1] * A[1][2] * Tyy[i] + A[2][1] * A[2][2] * Tzz[i];

        Txx[i] = Txx2;
        Tyy[i] = Tyy2;
        Tzz[i] = Tzz2;
        Txy[i] = Txy2;
        Txz[i] = Txz2;
        Tyz[i] = Tyz2;
    }
}

namespace {

void TDSetupS(const std::vector<std::array<double, 3>>& coord,
              double alpha, double bx, double by, double bz,
              double nu,
              const std::vector<double> TriVertex,
              const std::vector<double> SideVec,
              std::vector<double>& Exx,
              std::vector<double>& Eyy,
              std::vector<double>& Ezz,
              std::vector<double>& Exy,
              std::vector<double>& Exz,
              std::vector<double>& Eyz) {

    size_t n_pts = coord.size();

    double A[2][2] = {
        { SideVec[2], -SideVec[1] },
        { SideVec[1],  SideVec[2] }
    };

    std::vector<std::array<double, 3>> coord1 = coord;
    double AT[2][2];
    mat2x2_transpose(A, AT);

    for (size_t i = 0; i < n_pts; ++i) {
        double r_in[2] = { coord[i][1] - TriVertex[1], coord[i][2] - TriVertex[2] };
        double r_out[2];
        vec2_mul_mat2x2(AT, r_in, r_out);
        coord1[i][1] = r_out[0];
        coord1[i][2] = r_out[1];
    }

    double slip_in[2] = { by, bz };
    double slip_out[2];
    mat2x2_mul_vec2(A, slip_in, slip_out);
    double by1 = slip_out[0];
    double bz1 = slip_out[1];

    Exx.resize(n_pts);
    Eyy.resize(n_pts);
    Ezz.resize(n_pts);
    Exy.resize(n_pts);
    Exz.resize(n_pts);
    Eyz.resize(n_pts);
    AngDisStrain(coord1, -PI + alpha, bx, by1, bz1, nu,
                 Exx, Eyy, Ezz, Exy, Exz, Eyz);
    double B[3][3] = {0};
    B[0][0] = 1.0;
    B[1][1] = A[0][0];
    B[1][2] = A[0][1];
    B[2][1] = A[1][0];
    B[2][2] = A[1][1];

    TensTrans(Exx, Eyy, Ezz, Exy, Exz, Eyz, B, n_pts);
}

std::vector<double> vectorOpposite(const std::vector<double>& v) {
    return {-v[0], -v[1], -v[2]};
}

}  // namespace

void TDstressFS(const std::vector<double>& X, const std::vector<double>& Y, const std::vector<double>& Z,
                const std::vector<double>& P1, const std::vector<double>& P2, const std::vector<double>& P3,
                double Ss, double Ds, double Ts, double mu, double lambda_,
                std::vector<double>& Sxx, std::vector<double>& Syy, std::vector<double>& Szz,
                std::vector<double>& Sxy, std::vector<double>& Sxz, std::vector<double>& Syz,
                std::vector<double>& Exx, std::vector<double>& Eyy, std::vector<double>& Ezz,
                std::vector<double>& Exy, std::vector<double>& Exz, std::vector<double>& Eyz)
{
    size_t n = X.size();
    std::vector<std::vector<double>> coords(n, std::vector<double>(3));
    for (size_t i = 0; i < n; ++i) {
        coords[i] = {X[i], Y[i], Z[i]};
    }

    double bx = Ts;
    double by = Ss;
    double bz = Ds;
    double nu = 1.0 / (1.0 + lambda_ / mu) / 2.0;

    std::vector<double> Vnorm(3);
    Vnorm[0]=(P2[1]-P1[1])*(P3[2]-P1[2])-(P2[2]-P1[2])*(P3[1]-P1[1]);
    Vnorm[1]=(P2[2]-P1[2])*(P3[0]-P1[0])-(P2[0]-P1[0])*(P3[2]-P1[2]);
    Vnorm[2]=(P2[0]-P1[0])*(P3[1]-P1[1])-(P2[1]-P1[1])*(P3[0]-P1[0]);

    double norm = std::sqrt(Vnorm[0] * Vnorm[0] + Vnorm[1] * Vnorm[1] + Vnorm[2] * Vnorm[2]);
    Vnorm[0] /= norm;
    Vnorm[1] /= norm;
    Vnorm[2] /= norm;

    std::vector<double> eX = {1, 0, 0};
    std::vector<double> eZ = {0, 0, 1};

    std::vector<double> Vstrike(3);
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

    std::vector<double> Vdip(3);
    Vdip[0] = Vnorm[1] * Vstrike[2] - Vnorm[2] * Vstrike[1];
    Vdip[1] = Vnorm[2] * Vstrike[0] - Vnorm[0] * Vstrike[2];
    Vdip[2] = Vnorm[0] * Vstrike[1] - Vnorm[1] * Vstrike[0];

    double At[3][3] = {0};
    At[0][0] = Vnorm[0]; At[0][1] = Vstrike[0]; At[0][2] = Vdip[0];
    At[1][0] = Vnorm[1]; At[1][1] = Vstrike[1]; At[1][2] = Vdip[1];
    At[2][0] = Vnorm[2]; At[2][1] = Vstrike[2]; At[2][2] = Vdip[2];

    std::vector<std::array<double, 3>> X1(n);

    for (size_t i = 0; i < n; ++i) {
        std::vector<double> delta = {
            coords[i][0] - P2[0],
            coords[i][1] - P2[1],
            coords[i][2] - P2[2]
        };

        for (size_t j = 0; j < 3; ++j) {
            X1[i][j] = At[0][j] * delta[0] + At[1][j] * delta[1] + At[2][j] * delta[2];
        }
    }

    std::vector<double> p1(3), p2(3), p3(3);
    for (size_t i = 0; i < 3; ++i) {
        p1[i] = At[0][i] * (P1[0] - P2[0]) + At[1][i] * (P1[1] - P2[1]) + At[2][i] * (P1[2] - P2[2]);
        p2[i] = 0.0;
        p3[i] = At[0][i] * (P3[0] - P2[0]) + At[1][i] * (P3[1] - P2[1]) + At[2][i] * (P3[2] - P2[2]);
    }

    std::vector<double> e12 = {(p2[0] - p1[0]), (p2[1] - p1[1]), (p2[2] - p1[2])};
    std::vector<double> e13 = {(p3[0] - p1[0]), (p3[1] - p1[1]), (p3[2] - p1[2])};
    std::vector<double> e23 = {(p3[0] - p2[0]), (p3[1] - p2[1]), (p3[2] - p2[2])};

    double norm_e12 = std::sqrt(e12[0] * e12[0] + e12[1] * e12[1] + e12[2] * e12[2]);
    e12[0] /= norm_e12; e12[1] /= norm_e12; e12[2] /= norm_e12;

    double norm_e13 = std::sqrt(e13[0] * e13[0] + e13[1] * e13[1] + e13[2] * e13[2]);
    e13[0] /= norm_e13; e13[1] /= norm_e13; e13[2] /= norm_e13;

    double norm_e23 = std::sqrt(e23[0] * e23[0] + e23[1] * e23[1] + e23[2] * e23[2]);
    e23[0] /= norm_e23; e23[1] /= norm_e23; e23[2] /= norm_e23;

    double A_angle = std::acos(e12[0] * e13[0] + e12[1] * e13[1] + e12[2] * e13[2]);
    double B_angle = std::acos((-e12[0]) * e23[0] + (-e12[1]) * e23[1] + (-e12[2]) * e23[2]);
    double C_angle = std::acos(e23[0] * e13[0] + e23[1] * e13[1] + e23[2] * e13[2]);

    std::vector<int> Trimode = trimodefinder(X1, p1, p2, p3);

    Exx.resize(n, 0.0);
    Eyy.resize(n, 0.0);
    Ezz.resize(n, 0.0);
    Exy.resize(n, 0.0);
    Exz.resize(n, 0.0);
    Eyz.resize(n, 0.0);

    std::vector<bool> casepLog(X1.size()), casenLog(X1.size()), casezLog(X1.size());
    for (size_t i = 0; i < X1.size(); ++i) {
        casepLog[i] = (Trimode[i] == 1);
        casenLog[i] = (Trimode[i] == -1);
        casezLog[i] = (Trimode[i] == 0);
    }
    std::vector<std::array<double, 3>> Xp, Xn;
    for (size_t i = 0; i < X1.size(); ++i) {
        if (casepLog[i]) Xp.push_back(X1[i]);
        else if (casenLog[i]) Xn.push_back(X1[i]);
    }
    std::vector<double> Exx1Tp, Eyy1Tp, Ezz1Tp, Exy1Tp, Exz1Tp, Eyz1Tp;
    std::vector<double> Exx2Tp, Eyy2Tp, Ezz2Tp, Exy2Tp, Exz2Tp, Eyz2Tp;
    std::vector<double> Exx3Tp, Eyy3Tp, Ezz3Tp, Exy3Tp, Exz3Tp, Eyz3Tp;
    std::vector<double> Exx1Tn, Eyy1Tn, Ezz1Tn, Exy1Tn, Exz1Tn, Eyz1Tn;
    std::vector<double> Exx2Tn, Eyy2Tn, Ezz2Tn, Exy2Tn, Exz2Tn, Eyz2Tn;
    std::vector<double> Exx3Tn, Eyy3Tn, Ezz3Tn, Exy3Tn, Exz3Tn, Eyz3Tn;

    if (!Xp.empty()) {
        TDSetupS(Xp, A_angle, bx, by, bz, nu, p1, vectorOpposite(e13), Exx1Tp, Eyy1Tp, Ezz1Tp, Exy1Tp, Exz1Tp, Eyz1Tp);
        TDSetupS(Xp, B_angle, bx, by, bz, nu, p2, e12, Exx2Tp, Eyy2Tp, Ezz2Tp, Exy2Tp, Exz2Tp, Eyz2Tp);
        TDSetupS(Xp, C_angle, bx, by, bz, nu, p3, e23, Exx3Tp, Eyy3Tp, Ezz3Tp, Exy3Tp, Exz3Tp, Eyz3Tp);
    }

    if (!Xn.empty()) {
        TDSetupS(Xn, A_angle, bx, by, bz, nu, p1, e13, Exx1Tn, Eyy1Tn, Ezz1Tn, Exy1Tn, Exz1Tn, Eyz1Tn);
        TDSetupS(Xn, B_angle, bx, by, bz, nu, p2, vectorOpposite(e12), Exx2Tn, Eyy2Tn, Ezz2Tn, Exy2Tn, Exz2Tn, Eyz2Tn);
        TDSetupS(Xn, C_angle, bx, by, bz, nu, p3, vectorOpposite(e23), Exx3Tn, Eyy3Tn, Ezz3Tn, Exy3Tn, Exz3Tn, Eyz3Tn);
    }

    std::vector<double> exx(Trimode.size(), 0.0);
    std::vector<double> eyy(Trimode.size(), 0.0);
    std::vector<double> ezz(Trimode.size(), 0.0);
    std::vector<double> exy(Trimode.size(), 0.0);
    std::vector<double> exz(Trimode.size(), 0.0);
    std::vector<double> eyz(Trimode.size(), 0.0);

    for (size_t i = 0, p = 0; i < Trimode.size(); ++i) {
        if (Trimode[i] == 1) {
            exx[i] = Exx1Tp[p] + Exx2Tp[p] + Exx3Tp[p];
            eyy[i] = Eyy1Tp[p] + Eyy2Tp[p] + Eyy3Tp[p];
            ezz[i] = Ezz1Tp[p] + Ezz2Tp[p] + Ezz3Tp[p];
            exy[i] = Exy1Tp[p] + Exy2Tp[p] + Exy3Tp[p];
            exz[i] = Exz1Tp[p] + Exz2Tp[p] + Exz3Tp[p];
            eyz[i] = Eyz1Tp[p] + Eyz2Tp[p] + Eyz3Tp[p];
            ++p;
        }
    }

    for (size_t i = 0, n = 0; i < Trimode.size(); ++i) {
        if (Trimode[i] == -1) {
            exx[i] = Exx1Tn[n] + Exx2Tn[n] + Exx3Tn[n];
            eyy[i] = Eyy1Tn[n] + Eyy2Tn[n] + Eyy3Tn[n];
            ezz[i] = Ezz1Tn[n] + Ezz2Tn[n] + Ezz3Tn[n];
            exy[i] = Exy1Tn[n] + Exy2Tn[n] + Exy3Tn[n];
            exz[i] = Exz1Tn[n] + Exz2Tn[n] + Exz3Tn[n];
            eyz[i] = Eyz1Tn[n] + Eyz2Tn[n] + Eyz3Tn[n];
            ++n;
        }
    }

    double A[3][3] = {
    { Vnorm[0], Vnorm[1], Vnorm[2] },
    { Vstrike[0], Vstrike[1], Vstrike[2] },
    { Vdip[0], Vdip[1], Vdip[2] }
    };

    TensTrans(exx, eyy, ezz, exy, exz, eyz, A, exx.size());

    Sxx.resize(n);
    Syy.resize(n);
    Szz.resize(n);
    Sxy.resize(n);
    Sxz.resize(n);
    Syz.resize(n);

    for (size_t i = 0; i < n; ++i) {
        double trace = exx[i] + eyy[i] + ezz[i];
        Sxx[i] = 2 * mu * exx[i] + lambda_ * trace;
        Syy[i] = 2 * mu * eyy[i] + lambda_ * trace;
        Szz[i] = 2 * mu * ezz[i] + lambda_ * trace;
        Sxy[i] = 2 * mu * exy[i];
        Sxz[i] = 2 * mu * exz[i];
        Syz[i] = 2 * mu * eyz[i];
        Exx[i]=exx[i];
        Eyy[i]=eyy[i];
        Ezz[i]=ezz[i];
        Exy[i]=exy[i];
        Exz[i]=exz[i];
        Eyz[i]=eyz[i];
    }
}

}  // namespace td_internal

void TriangleDislocationStressFullSpace(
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

  td_internal::TDstressFS(X, Y, Z, P1, P2, P3, strike_slip, dip_slip,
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
