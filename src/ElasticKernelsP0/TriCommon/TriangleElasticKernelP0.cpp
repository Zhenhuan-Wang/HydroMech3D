#include "ElasticKernelsP0/TriCommon/TriangleElasticKernelP0.h"

#include <array>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "ElasticKernelsP0/TriFullSpace/TriangleDislocationFullSpace.h"
#include "ElasticKernelsP0/TriHalfSpace/TriangleDislocationHalfSpace.h"

namespace EQSim {
namespace {

using Vec3 = std::array<double, 3>;
using Stress6 = std::array<double, 6>;
using StressModes = std::array<Stress6, 3>;

Vec3 toVec3(const arma::vec& value) {
  return {value[0], value[1], value[2]};
}

double dot(const Vec3& first, const Vec3& second) {
  return first[0] * second[0] + first[1] * second[1] +
         first[2] * second[2];
}

Vec3 subtract(const Vec3& first, const Vec3& second) {
  return {first[0] - second[0], first[1] - second[1],
          first[2] - second[2]};
}

Vec3 scale(const Vec3& value, double factor) {
  return {factor * value[0], factor * value[1], factor * value[2]};
}

Vec3 cross(const Vec3& first, const Vec3& second) {
  return {first[1] * second[2] - first[2] * second[1],
          first[2] * second[0] - first[0] * second[2],
          first[0] * second[1] - first[1] * second[0]};
}

double norm(const Vec3& value) { return std::sqrt(dot(value, value)); }

Vec3 normalized(const Vec3& value, const char* description) {
  const double magnitude = norm(value);
  if (!(magnitude > 0.0)) {
    std::ostringstream message;
    message << "Cannot construct " << description
            << " for a degenerate triangle.";
    throw std::runtime_error(message.str());
  }
  return scale(value, 1.0 / magnitude);
}

double trace(const Stress6& stress) {
  return stress[0] + stress[1] + stress[2];
}

struct TriangleGeometry {
  Vec3 centroid{};
  Vec3 vertex0{};
  Vec3 vertex1{};
  Vec3 vertex2{};
  Vec3 s1{};
  Vec3 s2{};
  Vec3 normal{};
  std::array<Vec3, 3> dislocation_slip_modes{};
};

TriangleGeometry buildGeometry(const Mesh& mesh, arma::uword element_id) {
  const arma::imat& connectivity = mesh.getNodesConnettivity();
  const arma::mat& coordinates = mesh.getCoordinates();
  const ElementData basis = mesh.getElementData(element_id);
  TriangleGeometry geometry;
  geometry.centroid = toVec3(basis.getCentroidElt());
  geometry.s1 = toVec3(basis.getS1());
  geometry.s2 = toVec3(basis.getS2());
  geometry.normal = toVec3(basis.getN());

  auto vertex = [&](arma::uword local_node) {
    const arma::uword node =
        static_cast<arma::uword>(connectivity(element_id, local_node));
    return Vec3{coordinates(node, 0), coordinates(node, 1),
                coordinates(node, 2)};
  };
  geometry.vertex0 = vertex(0);
  geometry.vertex1 = vertex(1);
  geometry.vertex2 = vertex(2);

  const Vec3 dislocation_normal = normalized(
      cross(subtract(geometry.vertex1, geometry.vertex0),
            subtract(geometry.vertex2, geometry.vertex0)),
      "triangle normal");
  const Vec3 vertical{0.0, 0.0, 1.0};
  Vec3 dislocation_strike = cross(vertical, dislocation_normal);
  if (norm(dislocation_strike) < 1.0e-8) {
    const Vec3 global_x{1.0, 0.0, 0.0};
    dislocation_strike =
        subtract(global_x,
                 scale(dislocation_normal,
                       dot(global_x, dislocation_normal)));
  }
  dislocation_strike =
      normalized(dislocation_strike, "triangle strike");
  const Vec3 dislocation_dip =
      normalized(cross(dislocation_normal, dislocation_strike),
                 "triangle dip");

  const std::array<Vec3, 3> hydromech_modes{
      geometry.s1, geometry.s2, geometry.normal};
  for (std::size_t mode = 0; mode < hydromech_modes.size(); ++mode) {
    geometry.dislocation_slip_modes[mode] = {
        dot(hydromech_modes[mode], dislocation_strike),
        dot(hydromech_modes[mode], dislocation_dip),
        dot(hydromech_modes[mode], dislocation_normal)};
  }
  return geometry;
}

Vec3 localTraction(const Stress6& stress,
                   const TriangleGeometry& receiver) {
  const Vec3 global_traction{
      stress[0] * receiver.normal[0] +
          stress[3] * receiver.normal[1] +
          stress[4] * receiver.normal[2],
      stress[3] * receiver.normal[0] +
          stress[1] * receiver.normal[1] +
          stress[5] * receiver.normal[2],
      stress[4] * receiver.normal[0] +
          stress[5] * receiver.normal[1] +
          stress[2] * receiver.normal[2]};
  return {dot(receiver.s1, global_traction),
          dot(receiver.s2, global_traction),
          dot(receiver.normal, global_traction)};
}

}  // namespace

struct TriangleElasticKernelP0::Impl {
  ElasticKernelDomain domain{ElasticKernelDomain::FullSpace};
  double shear_modulus{0.0};
  double lame_lambda{0.0};
  std::vector<TriangleGeometry> geometry;

  Impl(const Mesh& mesh, double young_modulus, double poisson_ratio)
      : domain(mesh.getElasticKernelDomain()),
        shear_modulus(young_modulus / (2.0 * (1.0 + poisson_ratio))),
        lame_lambda(young_modulus * poisson_ratio /
                    ((1.0 + poisson_ratio) *
                     (1.0 - 2.0 * poisson_ratio))) {
    if (mesh.getElementType() != MeshElementType::Triangle ||
        mesh.getNodesPerElement() != 3) {
      throw std::invalid_argument(
          "TriangleElasticKernelP0 requires P0 triangular elements.");
    }
    geometry.reserve(mesh.getNumberOfElts());
    for (arma::uword element = 0; element < mesh.getNumberOfElts();
         ++element) {
      geometry.push_back(buildGeometry(mesh, element));
    }
  }

  Stress6 stressAtPoint(const Vec3& receiver_point,
                        arma::uword source_element,
                        std::size_t source_mode) const {
    if (source_mode >= 3) {
      throw std::out_of_range("Triangle source mode must be in [0, 3).");
    }
    const TriangleGeometry& source = geometry.at(source_element);
    const Vec3& slip = source.dislocation_slip_modes[source_mode];
    Stress6 stress{}, strain{};
    const auto evaluate = domain == ElasticKernelDomain::HalfSpace
                              ? TriangleDislocationStressHalfSpace
                              : TriangleDislocationStressFullSpace;
    evaluate(&receiver_point[0], &receiver_point[1], &receiver_point[2], 1,
             source.vertex0.data(), source.vertex1.data(), source.vertex2.data(),
             slip[0], slip[1], slip[2], shear_modulus, lame_lambda,
             stress.data(), strain.data());
    return stress;
  }

  std::vector<StressModes> stressAtPointsAllModes(
      const std::vector<Vec3>& receiver_points, arma::uword source_element) const {
    if (receiver_points.empty()) return {};
    const TriangleGeometry& source = geometry.at(source_element);
    double slips[9];
    for (std::size_t mode = 0; mode < 3; ++mode) {
      for (std::size_t k = 0; k < 3; ++k) {
        slips[3 * mode + k] = source.dislocation_slip_modes[mode][k];
      }
    }
    const auto evaluate = domain == ElasticKernelDomain::HalfSpace
                              ? TriangleDislocationStressHalfSpaceAllModes
                              : TriangleDislocationStressFullSpaceAllModes;
    if (receiver_points.size() == 1) {
      double stress[18], strain[18];
      const auto& point = receiver_points[0];
      evaluate(&point[0], &point[1], &point[2], 1, source.vertex0.data(),
               source.vertex1.data(), source.vertex2.data(), slips,
               shear_modulus, lame_lambda, stress, strain);
      StressModes result;
      for (std::size_t mode = 0; mode < 3; ++mode) {
        for (std::size_t k = 0; k < 6; ++k) result[mode][k] = stress[6 * mode + k];
      }
      return {result};
    }
    std::vector<double> x(receiver_points.size()), y(receiver_points.size()),
                        z(receiver_points.size());
    for (std::size_t i = 0; i < receiver_points.size(); ++i) {
      x[i] = receiver_points[i][0]; y[i] = receiver_points[i][1];
      z[i] = receiver_points[i][2];
    }
    std::vector<double> stress(18 * receiver_points.size());
    std::vector<double> strain(18 * receiver_points.size());
    evaluate(x.data(), y.data(), z.data(), receiver_points.size(),
             source.vertex0.data(), source.vertex1.data(), source.vertex2.data(),
             slips, shear_modulus, lame_lambda, stress.data(), strain.data());
    std::vector<StressModes> result(receiver_points.size());
    for (std::size_t receiver = 0; receiver < receiver_points.size(); ++receiver) {
      for (std::size_t mode = 0; mode < 3; ++mode) {
        for (std::size_t k = 0; k < 6; ++k) {
          result[receiver][mode][k] = stress[18 * receiver + 6 * mode + k];
        }
      }
    }
    return result;
  }

  std::vector<Stress6> stressAtPoints(
      const std::vector<Vec3>& receiver_points, arma::uword source_element,
      std::size_t source_mode) const {
    if (source_mode >= 3) {
      throw std::out_of_range("Triangle source mode must be in [0, 3).");
    }
    if (receiver_points.empty()) {
      return {};
    }
    if (receiver_points.size() == 1) {
      // ACA singleton requests need only the returned-vector allocation.
      return {stressAtPoint(receiver_points[0], source_element, source_mode)};
    }
    const TriangleGeometry& source = geometry.at(source_element);
    std::vector<double> x(receiver_points.size());
    std::vector<double> y(receiver_points.size());
    std::vector<double> z(receiver_points.size());
    for (std::size_t i = 0; i < receiver_points.size(); ++i) {
      x[i] = receiver_points[i][0];
      y[i] = receiver_points[i][1];
      z[i] = receiver_points[i][2];
    }
    const double p0[3] = {source.vertex0[0], source.vertex0[1],
                          source.vertex0[2]};
    const double p1[3] = {source.vertex1[0], source.vertex1[1],
                          source.vertex1[2]};
    const double p2[3] = {source.vertex2[0], source.vertex2[1],
                          source.vertex2[2]};
    const Vec3& slip = source.dislocation_slip_modes[source_mode];
    std::vector<double> stress(6 * receiver_points.size());
    std::vector<double> strain(6 * receiver_points.size());
    if (domain == ElasticKernelDomain::HalfSpace) {
      TriangleDislocationStressHalfSpace(
          x.data(), y.data(), z.data(), receiver_points.size(), p0, p1, p2,
          slip[0], slip[1], slip[2], shear_modulus, lame_lambda,
          stress.data(), strain.data());
    } else {
      TriangleDislocationStressFullSpace(
          x.data(), y.data(), z.data(), receiver_points.size(), p0, p1, p2,
          slip[0], slip[1], slip[2], shear_modulus, lame_lambda,
          stress.data(), strain.data());
    }
    std::vector<Stress6> result(receiver_points.size());
    for (std::size_t receiver = 0; receiver < receiver_points.size();
         ++receiver) {
      for (std::size_t component = 0; component < 6; ++component) {
        result[receiver][component] =
            stress[6 * receiver + component];
      }
    }
    return result;
  }
};

TriangleElasticKernelP0::TriangleElasticKernelP0(
    const Mesh& mesh, double young_modulus, double poisson_ratio)
    : impl_(
          std::make_unique<Impl>(mesh, young_modulus, poisson_ratio)) {}

TriangleElasticKernelP0::~TriangleElasticKernelP0() = default;

std::vector<std::array<double, 3>>
TriangleElasticKernelP0::tractionBlocksForSourceMode(
    const std::vector<arma::uword>& receiver_elements,
    arma::uword source_element, std::size_t source_mode) const {
  if (receiver_elements.size() == 1) {
    const auto& receiver = impl_->geometry.at(receiver_elements[0]);
    return {localTraction(impl_->stressAtPoint(receiver.centroid, source_element,
                                               source_mode),
                          receiver)};
  }
  std::vector<Vec3> receiver_points(receiver_elements.size());
  for (std::size_t i = 0; i < receiver_elements.size(); ++i) {
    receiver_points[i] =
        impl_->geometry.at(receiver_elements[i]).centroid;
  }
  const std::vector<Stress6> stress =
      impl_->stressAtPoints(receiver_points, source_element, source_mode);
  std::vector<Vec3> traction(stress.size());
  for (std::size_t i = 0; i < stress.size(); ++i) {
    traction[i] =
        localTraction(stress[i],
                      impl_->geometry.at(receiver_elements[i]));
  }
  return traction;
}

std::vector<double>
TriangleElasticKernelP0::traceBlocksAtPointsForSourceMode(
    const std::vector<std::array<double, 3>>& receiver_points,
    arma::uword source_element, std::size_t source_mode) const {
  if (receiver_points.size() == 1) {
    return {trace(impl_->stressAtPoint(receiver_points[0], source_element,
                                      source_mode))};
  }
  const std::vector<Stress6> stress =
      impl_->stressAtPoints(receiver_points, source_element, source_mode);
  std::vector<double> result(stress.size());
  for (std::size_t i = 0; i < stress.size(); ++i) {
    result[i] = trace(stress[i]);
  }
  return result;
}

std::vector<std::array<double, 6>>
TriangleElasticKernelP0::stressBlocksAtPointsForSourceMode(
    const std::vector<std::array<double, 3>>& receiver_points,
    arma::uword source_element, std::size_t source_mode) const {
  return impl_->stressAtPoints(receiver_points, source_element,
                               source_mode);
}

std::vector<std::array<double, 9>>
TriangleElasticKernelP0::tractionBlocksForAllSourceModes(
    const std::vector<arma::uword>& receiver_elements,
    arma::uword source_element) const {
  std::vector<Vec3> receiver_points(receiver_elements.size());
  for (std::size_t i = 0; i < receiver_elements.size(); ++i) {
    receiver_points[i] = impl_->geometry.at(receiver_elements[i]).centroid;
  }
  const auto stress = impl_->stressAtPointsAllModes(receiver_points, source_element);
  std::vector<std::array<double, 9>> result(stress.size());
  for (std::size_t i = 0; i < stress.size(); ++i) {
    const auto& receiver = impl_->geometry.at(receiver_elements[i]);
    for (std::size_t mode = 0; mode < 3; ++mode) {
      const auto traction = localTraction(stress[i][mode], receiver);
      for (std::size_t k = 0; k < 3; ++k) result[i][3 * k + mode] = traction[k];
    }
  }
  return result;
}

std::vector<std::array<std::array<double, 6>, 3>>
TriangleElasticKernelP0::stressBlocksAtPointsForAllSourceModes(
    const std::vector<std::array<double, 3>>& receiver_points,
    arma::uword source_element) const {
  return impl_->stressAtPointsAllModes(receiver_points, source_element);
}

std::vector<std::array<double, 3>>
TriangleElasticKernelP0::traceBlocksAtPointsForAllSourceModes(
    const std::vector<std::array<double, 3>>& receiver_points,
    arma::uword source_element) const {
  const auto stress = impl_->stressAtPointsAllModes(receiver_points, source_element);
  std::vector<Vec3> result(stress.size());
  for (std::size_t i = 0; i < stress.size(); ++i) {
    for (std::size_t mode = 0; mode < 3; ++mode) result[i][mode] = trace(stress[i][mode]);
  }
  return result;
}

}  // namespace EQSim
