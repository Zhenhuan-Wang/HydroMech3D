#include "ElasticKernelsP0/TriHalfSpace/TriangleHalfSpaceKernelP0.h"

#include <array>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ElasticKernelsP0/TriHalfSpace/TriangleDislocationHalfSpace.h"

namespace EQSim {

namespace {

using Vec3 = std::array<double, 3>;
using Mat3Cols = std::array<Vec3, 3>;

Vec3 ToVec3(const arma::vec &v) { return {v[0], v[1], v[2]}; }

double Dot(const Vec3 &a, const Vec3 &b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Vec3 Cross(const Vec3 &a, const Vec3 &b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}

double Norm(const Vec3 &v) { return std::sqrt(Dot(v, v)); }

double TraceStress(const std::array<double, 6> &stress) {
  return stress[0] + stress[1] + stress[2];
}

Vec3 Normalize(const Vec3 &v, const char *what) {
  const double n = Norm(v);
  if (n <= 0.0) {
    std::ostringstream oss;
    oss << "Cannot normalize degenerate vector for " << what;
    throw std::runtime_error(oss.str());
  }
  return {v[0] / n, v[1] / n, v[2] / n};
}

struct ElementCache {
  Vec3 centroid{};
  Vec3 p1{};
  Vec3 p2{};
  Vec3 p3{};
  Vec3 s1{};
  Vec3 s2{};
  Vec3 n{};
  Mat3Cols source_modes_pyquake{};
};

ElementCache BuildElementCache(const Mesh &mesh, arma::uword element_id) {
  if (mesh.getNodesPerElement() != 3) {
    throw std::runtime_error(
        "TriangleHalfSpaceKernelP0 requires triangular mesh connectivity");
  }

  const arma::imat connectivity = mesh.getNodesConnettivity();
  const arma::mat coordinates = mesh.getCoordinates();
  const ElementData element_data = mesh.getElementData(element_id);

  ElementCache cache;
  cache.centroid = ToVec3(element_data.getCentroidElt());
  cache.s1 = ToVec3(element_data.getS1());
  cache.s2 = ToVec3(element_data.getS2());
  cache.n = ToVec3(element_data.getN());

  const arma::uword n0 =
      static_cast<arma::uword>(connectivity(element_id, 0));
  const arma::uword n1 =
      static_cast<arma::uword>(connectivity(element_id, 1));
  const arma::uword n2 =
      static_cast<arma::uword>(connectivity(element_id, 2));
  cache.p1 = {coordinates(n0, 0), coordinates(n0, 1), coordinates(n0, 2)};
  cache.p2 = {coordinates(n1, 0), coordinates(n1, 1), coordinates(n1, 2)};
  cache.p3 = {coordinates(n2, 0), coordinates(n2, 1), coordinates(n2, 2)};

  const Vec3 kernel_normal =
      Normalize(Cross({cache.p2[0] - cache.p1[0], cache.p2[1] - cache.p1[1],
                       cache.p2[2] - cache.p1[2]},
                      {cache.p3[0] - cache.p1[0], cache.p3[1] - cache.p1[1],
                       cache.p3[2] - cache.p1[2]}),
                "triangle normal");
  const Vec3 e_x{1.0, 0.0, 0.0};
  const Vec3 e_z{0.0, 0.0, 1.0};

  Vec3 kernel_strike = Cross(e_z, kernel_normal);
  double strike_norm = Norm(kernel_strike);
  if (strike_norm < 1.0e-5) {
    kernel_strike = {e_x[0] * kernel_normal[2], e_x[1] * kernel_normal[2],
                     e_x[2] * kernel_normal[2]};
    strike_norm = Norm(kernel_strike);
  }
  if (strike_norm <= 0.0) {
    throw std::runtime_error(
        "Failed to construct strike direction for triangle element");
  }
  kernel_strike = {kernel_strike[0] / strike_norm,
                   kernel_strike[1] / strike_norm,
                   kernel_strike[2] / strike_norm};
  const Vec3 kernel_dip =
      Normalize(Cross(kernel_normal, kernel_strike), "triangle dip");

  const Mat3Cols hydromech_basis{cache.s1, cache.s2, cache.n};
  for (std::size_t mode = 0; mode < hydromech_basis.size(); ++mode) {
    const Vec3 &slip_global = hydromech_basis[mode];
    cache.source_modes_pyquake[mode] = {
        Dot(slip_global, kernel_strike), Dot(slip_global, kernel_dip),
        Dot(slip_global, kernel_normal)};
  }

  return cache;
}

Vec3 ProjectStressToLocalTraction(const std::array<double, 6> &stress,
                                  const ElementCache &receiver) {
  const Vec3 traction_global = {
      stress[0] * receiver.n[0] + stress[3] * receiver.n[1] +
          stress[4] * receiver.n[2],
      stress[3] * receiver.n[0] + stress[1] * receiver.n[1] +
          stress[5] * receiver.n[2],
      stress[4] * receiver.n[0] + stress[5] * receiver.n[1] +
          stress[2] * receiver.n[2]};

  return {Dot(receiver.s1, traction_global), Dot(receiver.s2, traction_global),
          Dot(receiver.n, traction_global)};
}

}  // namespace

struct TriangleHalfSpaceKernelP0::Impl {
  double mu_{0.0};
  double lambda_{0.0};
  std::vector<ElementCache> elements_;

  Impl(const Mesh &mesh, double E, double nu) {
    if (mesh.getElementType() != MeshElementType::Triangle ||
        mesh.getNodesPerElement() != 3) {
      throw std::runtime_error(
          "TriangleHalfSpaceKernelP0 only supports P0 triangular meshes");
    }

    mu_ = E / (2.0 * (1.0 + nu));
    lambda_ = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));

    elements_.reserve(mesh.getNumberOfElts());
    for (arma::uword element_id = 0; element_id < mesh.getNumberOfElts();
         ++element_id) {
      elements_.push_back(BuildElementCache(mesh, element_id));
    }
  }

  struct BlockResponse {
    std::array<double, 18> stress{};
    std::array<double, 9> traction{};
  };

  std::vector<std::array<double, 6>> stressBlocksAtPointsForSourceMode(
      const std::vector<Vec3> &receiver_points, arma::uword source_element,
      std::size_t source_mode) const {
    if (source_mode >= 3) {
      throw std::out_of_range(
          "Triangle half-space source mode must be in [0, 3)");
    }
    if (receiver_points.empty()) {
      return {};
    }

    const ElementCache &source = elements_.at(source_element);
    std::vector<double> x(receiver_points.size());
    std::vector<double> y(receiver_points.size());
    std::vector<double> z(receiver_points.size());
    for (std::size_t i = 0; i < receiver_points.size(); ++i) {
      x[i] = receiver_points[i][0];
      y[i] = receiver_points[i][1];
      z[i] = receiver_points[i][2];
    }

    const double p1[3] = {source.p1[0], source.p1[1], source.p1[2]};
    const double p2[3] = {source.p2[0], source.p2[1], source.p2[2]};
    const double p3[3] = {source.p3[0], source.p3[1], source.p3[2]};
    const Vec3 &slip = source.source_modes_pyquake[source_mode];
    std::vector<double> stress(6 * receiver_points.size());
    std::vector<double> strain(6 * receiver_points.size());
    EQSim::TriangleDislocationStressHalfSpace(
        x.data(), y.data(), z.data(), receiver_points.size(), p1, p2, p3,
        slip[0], slip[1], slip[2], mu_, lambda_, stress.data(), strain.data());

    std::vector<std::array<double, 6>> response(receiver_points.size());
    for (std::size_t i = 0; i < receiver_points.size(); ++i) {
      for (std::size_t component = 0; component < 6; ++component) {
        response[i][component] = stress[6 * i + component];
      }
    }
    return response;
  }

  std::array<double, 18> stressBlockAtPoint(const Vec3 &receiver_point,
                                            arma::uword source_element) const {
    const ElementCache &source = elements_.at(source_element);

    const double x[1] = {receiver_point[0]};
    const double y[1] = {receiver_point[1]};
    const double z[1] = {receiver_point[2]};
    const double p1[3] = {source.p1[0], source.p1[1], source.p1[2]};
    const double p2[3] = {source.p2[0], source.p2[1], source.p2[2]};
    const double p3[3] = {source.p3[0], source.p3[1], source.p3[2]};

    std::array<double, 18> response{};
    for (std::size_t source_mode = 0; source_mode < 3; ++source_mode) {
      const Vec3 &slip = source.source_modes_pyquake[source_mode];
      std::array<double, 6> stress{};
      std::array<double, 6> strain{};
      EQSim::TriangleDislocationStressHalfSpace(
          x, y, z, 1, p1, p2, p3, slip[0], slip[1], slip[2], mu_, lambda_,
          stress.data(), strain.data());

      for (std::size_t stress_component = 0; stress_component < 6;
           ++stress_component) {
        response[source_mode * 6 + stress_component] = stress[stress_component];
      }
    }
    return response;
  }

  BlockResponse evaluateBlock(arma::uword receiver_element,
                              arma::uword source_element) const {
    const ElementCache &receiver = elements_.at(receiver_element);
    BlockResponse response;
    response.stress = stressBlockAtPoint(receiver.centroid, source_element);
    for (std::size_t source_mode = 0; source_mode < 3; ++source_mode) {
      std::array<double, 6> stress{};
      for (std::size_t stress_component = 0; stress_component < 6;
           ++stress_component) {
        stress[stress_component] =
            response.stress[source_mode * 6 + stress_component];
      }
      const Vec3 local_traction = ProjectStressToLocalTraction(stress, receiver);
      for (std::size_t receiver_mode = 0; receiver_mode < 3; ++receiver_mode) {
        response.traction[source_mode * 3 + receiver_mode] =
            local_traction[receiver_mode];
      }
    }
    return response;
  }

  std::array<double, 3> traceBlockAtPoint(const Vec3 &receiver_point,
                                          arma::uword source_element) const {
    const std::array<double, 18> stress =
        stressBlockAtPoint(receiver_point, source_element);
    std::array<double, 3> trace{};
    for (std::size_t source_mode = 0; source_mode < 3; ++source_mode) {
      std::array<double, 6> source_stress{};
      for (std::size_t stress_component = 0; stress_component < 6;
           ++stress_component) {
        source_stress[stress_component] =
            stress[source_mode * 6 + stress_component];
      }
      trace[source_mode] = TraceStress(source_stress);
    }
    return trace;
  }

  std::array<double, 18> stressBlock(arma::uword receiver_element,
                                     arma::uword source_element) const {
    return evaluateBlock(receiver_element, source_element).stress;
  }

  std::array<double, 9> tractionBlock(arma::uword receiver_element,
                                      arma::uword source_element) const {
    return evaluateBlock(receiver_element, source_element).traction;
  }

  std::vector<std::array<double, 3>> tractionBlocksForSourceMode(
      const std::vector<arma::uword> &receiver_elements,
      arma::uword source_element, std::size_t source_mode) const {
    std::vector<Vec3> receiver_points(receiver_elements.size());
    for (std::size_t i = 0; i < receiver_elements.size(); ++i) {
      receiver_points[i] = elements_.at(receiver_elements[i]).centroid;
    }
    const std::vector<std::array<double, 6>> stress =
        stressBlocksAtPointsForSourceMode(receiver_points, source_element,
                                          source_mode);

    std::vector<std::array<double, 3>> traction(receiver_elements.size());
    for (std::size_t i = 0; i < receiver_elements.size(); ++i) {
      traction[i] = ProjectStressToLocalTraction(
          stress[i], elements_.at(receiver_elements[i]));
    }
    return traction;
  }

  std::vector<double> traceBlocksAtPointsForSourceMode(
      const std::vector<Vec3> &receiver_points, arma::uword source_element,
      std::size_t source_mode) const {
    const std::vector<std::array<double, 6>> stress =
        stressBlocksAtPointsForSourceMode(receiver_points, source_element,
                                          source_mode);
    std::vector<double> trace(stress.size());
    for (std::size_t i = 0; i < stress.size(); ++i) {
      trace[i] = TraceStress(stress[i]);
    }
    return trace;
  }
};

TriangleHalfSpaceKernelP0::TriangleHalfSpaceKernelP0(const Mesh &mesh, double E,
                                                     double nu)
    : impl_(std::make_unique<Impl>(mesh, E, nu)) {}

TriangleHalfSpaceKernelP0::~TriangleHalfSpaceKernelP0() = default;

std::array<double, 3> TriangleHalfSpaceKernelP0::traceBlockAtPoint(
    const std::array<double, 3> &observation_point,
    arma::uword source_element) const {
  return impl_->traceBlockAtPoint(observation_point, source_element);
}

std::array<double, 18> TriangleHalfSpaceKernelP0::stressBlock(
    arma::uword receiver_element, arma::uword source_element) const {
  return impl_->stressBlock(receiver_element, source_element);
}

std::array<double, 9> TriangleHalfSpaceKernelP0::tractionBlock(
    arma::uword receiver_element, arma::uword source_element) const {
  return impl_->tractionBlock(receiver_element, source_element);
}

std::vector<std::array<double, 3>>
TriangleHalfSpaceKernelP0::tractionBlocksForSourceMode(
    const std::vector<arma::uword> &receiver_elements,
    arma::uword source_element, std::size_t source_mode) const {
  return impl_->tractionBlocksForSourceMode(receiver_elements, source_element,
                                             source_mode);
}

std::vector<double>
TriangleHalfSpaceKernelP0::traceBlocksAtPointsForSourceMode(
    const std::vector<std::array<double, 3>> &observation_points,
    arma::uword source_element, std::size_t source_mode) const {
  return impl_->traceBlocksAtPointsForSourceMode(
      observation_points, source_element, source_mode);
}

}  // namespace EQSim
