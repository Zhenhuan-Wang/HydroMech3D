#include "Poroelasticity/OffFaultPressureTractionHMatrix.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "HMatrix/CompressedOperator.h"
#include "Mesh/Mesh.h"
#include "Poroelasticity/OffFaultPoroelasticity.h"

namespace EQSim {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
using hierarchical::BuildOptions;
using hierarchical::CompressedOperator;
using hierarchical::InteractionProvider;
using hierarchical::SupportBox;
using Vec3 = std::array<double, 3>;
using Stress3 = std::array<std::array<double, 3>, 3>;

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

void includePoint(SupportBox& box, const Vec3& point) {
  for (std::size_t axis = 0; axis < 3; ++axis) {
    box.lower[axis] = std::min(box.lower[axis], point[axis]);
    box.upper[axis] = std::max(box.upper[axis], point[axis]);
  }
}

std::vector<SupportBox> elementSupportBoxes(const Mesh& mesh) {
  const arma::mat& coordinates = mesh.getCoordinates();
  const arma::imat& connectivity = mesh.getNodesConnettivity();
  std::vector<SupportBox> boxes(connectivity.n_rows);
  for (arma::uword element = 0; element < connectivity.n_rows; ++element) {
    SupportBox box;
    box.lower.fill(std::numeric_limits<double>::infinity());
    box.upper.fill(-std::numeric_limits<double>::infinity());
    for (arma::uword local_node = 0; local_node < connectivity.n_cols;
         ++local_node) {
      const arma::uword node =
          static_cast<arma::uword>(connectivity(element, local_node));
      includePoint(box, {coordinates(node, 0), coordinates(node, 1),
                         coordinates(node, 2)});
    }
    boxes[element] = box;
  }
  return boxes;
}

struct FaultReceiver {
  Vec3 centroid;
  Vec3 s1;
  Vec3 s2;
  Vec3 normal;
};

struct CellFaceForce {
  Vec3 center;
  Vec3 force_per_pressure;
};

Stress3 kelvinStress(const Vec3& observation, const Vec3& source,
                     const Vec3& force, double poisson_ratio,
                     double regularization_length) {
  const Vec3 radius = subtract(observation, source);
  const double radius_squared =
      dot(radius, radius) +
      regularization_length * regularization_length;
  if (!(radius_squared > 0.0)) {
    throw std::runtime_error(
        "Off-fault pressure traction is singular at a fault receiver; set "
        "a positive regularization length.");
  }
  const double radius_length = std::sqrt(radius_squared);
  const double radius_cubed = radius_squared * radius_length;
  const double radius_fifth = radius_cubed * radius_squared;
  const double force_dot_radius = dot(force, radius);
  const double coefficient =
      -1.0 / (8.0 * kPi * (1.0 - poisson_ratio));
  const double compressibility_factor = 1.0 - 2.0 * poisson_ratio;

  Stress3 stress{};
  for (std::size_t row = 0; row < 3; ++row) {
    for (std::size_t column = 0; column < 3; ++column) {
      const double identity = row == column ? 1.0 : 0.0;
      stress[row][column] =
          coefficient *
          (compressibility_factor *
               (force[row] * radius[column] +
                force[column] * radius[row] -
                identity * force_dot_radius) /
               radius_cubed +
           3.0 * force_dot_radius * radius[row] * radius[column] /
               radius_fifth);
    }
  }
  return stress;
}

Vec3 projectTraction(const Stress3& stress,
                     const FaultReceiver& receiver) {
  const Vec3 global{
      stress[0][0] * receiver.normal[0] +
          stress[0][1] * receiver.normal[1] +
          stress[0][2] * receiver.normal[2],
      stress[1][0] * receiver.normal[0] +
          stress[1][1] * receiver.normal[1] +
          stress[1][2] * receiver.normal[2],
      stress[2][0] * receiver.normal[0] +
          stress[2][1] * receiver.normal[1] +
          stress[2][2] * receiver.normal[2]};
  return {dot(receiver.s1, global), dot(receiver.s2, global),
          dot(receiver.normal, global)};
}

std::vector<std::vector<CellFaceForce>> buildCellForces(
    arma::uword cell_count, const std::vector<OffFaultBulkFace>& faces,
    double biot_coefficient) {
  std::vector<std::vector<CellFaceForce>> result(cell_count);
  for (const OffFaultBulkFace& face : faces) {
    if (face.left_cell >= cell_count || face.right_cell >= cell_count) {
      throw std::invalid_argument(
          "Off-fault face references an invalid bulk cell.");
    }
    Vec3 left{};
    Vec3 right{};
    for (std::size_t component = 0; component < 3; ++component) {
      // F_f = -alpha A_f (p_R - p_L) n_f.
      left[component] =
          biot_coefficient * face.area * face.normal[component];
      right[component] = -left[component];
    }
    result[face.left_cell].push_back({face.center, left});
    result[face.right_cell].push_back({face.center, right});
  }
  return result;
}

class PressureTractionProvider final : public InteractionProvider {
 public:
  PressureTractionProvider(
      const Mesh& fault_mesh, const arma::mat& cell_centers,
      const std::vector<OffFaultBulkFace>& faces, double biot_coefficient,
      double poisson_ratio, double regularization_length)
      : receiver_supports_(elementSupportBoxes(fault_mesh)),
        cell_forces_(buildCellForces(cell_centers.n_rows, faces,
                                    biot_coefficient)),
        poisson_ratio_(poisson_ratio),
        regularization_length_(regularization_length) {
    if (fault_mesh.getElementType() != MeshElementType::Rectangle ||
        fault_mesh.getElasticKernelDomain() !=
            ElasticKernelDomain::FullSpace) {
      throw std::invalid_argument(
          "OffFaultPressureTractionHMatrix requires a rectangular "
          "full-space fault mesh.");
    }
    if (cell_centers.n_cols != 3 || cell_centers.n_rows == 0 ||
        biot_coefficient < 0.0 || !std::isfinite(biot_coefficient) ||
        poisson_ratio <= -1.0 || poisson_ratio >= 0.5 ||
        !std::isfinite(poisson_ratio) ||
        regularization_length < 0.0 ||
        !std::isfinite(regularization_length)) {
      throw std::invalid_argument(
          "OffFaultPressureTractionHMatrix received invalid geometry or "
          "physical parameters.");
    }

    receivers_.reserve(fault_mesh.getNumberOfElts());
    for (arma::uword i = 0; i < fault_mesh.getNumberOfElts(); ++i) {
      const ElementData element = fault_mesh.getElementData(i);
      receivers_.push_back(
          {toVec3(element.getCentroidElt()), toVec3(element.getS1()),
           toVec3(element.getS2()), toVec3(element.getN())});
    }
    source_supports_.resize(cell_centers.n_rows);
    for (arma::uword cell = 0; cell < cell_centers.n_rows; ++cell) {
      const Vec3 center{
          cell_centers(cell, 0), cell_centers(cell, 1),
          cell_centers(cell, 2)};
      SupportBox support = SupportBox::point(center);
      for (const CellFaceForce& force : cell_forces_[cell]) {
        includePoint(support, force.center);
      }
      source_supports_[cell] = support;
    }
  }

  std::size_t receiverCount() const override { return receivers_.size(); }
  std::size_t sourceCount() const override { return cell_forces_.size(); }
  std::size_t receiverComponents() const override { return 3; }
  std::size_t sourceComponents() const override { return 1; }

  SupportBox receiverSupport(std::size_t receiver) const override {
    return receiver_supports_.at(receiver);
  }
  SupportBox sourceSupport(std::size_t source) const override {
    return source_supports_.at(source);
  }

  void fillInteractions(
      const std::vector<std::size_t>& receivers,
      const std::vector<std::size_t>& sources,
      std::vector<double>& values) const override {
    const std::size_t columns = sources.size();
    values.assign(3 * receivers.size() * columns, 0.0);
    for (std::size_t receiver_position = 0;
         receiver_position < receivers.size(); ++receiver_position) {
      const FaultReceiver& receiver =
          receivers_.at(receivers[receiver_position]);
      for (std::size_t source_position = 0;
           source_position < sources.size(); ++source_position) {
        Vec3 response{};
        for (const CellFaceForce& force :
             cell_forces_.at(sources[source_position])) {
          const Vec3 traction = projectTraction(
              kelvinStress(receiver.centroid, force.center,
                           force.force_per_pressure, poisson_ratio_,
                           regularization_length_),
              receiver);
          for (std::size_t component = 0; component < 3; ++component) {
            response[component] += traction[component];
          }
        }
        for (std::size_t component = 0; component < 3; ++component) {
          values[(3 * receiver_position + component) * columns +
                 source_position] = response[component];
        }
      }
    }
  }

 private:
  std::vector<FaultReceiver> receivers_;
  std::vector<SupportBox> receiver_supports_;
  std::vector<SupportBox> source_supports_;
  std::vector<std::vector<CellFaceForce>> cell_forces_;
  double poisson_ratio_{0.25};
  double regularization_length_{0.0};
};

}  // namespace

struct OffFaultPressureTractionHMatrix::Impl {
  arma::uword source_count{0};
  CompressedOperator matrix;

  Impl(const Mesh& fault_mesh, const arma::mat& cell_centers,
       const std::vector<OffFaultBulkFace>& faces,
       double biot_coefficient, double poisson_ratio,
       double regularization_length, std::size_t leaf_size, double eta,
       double eps_aca, int n_threads)
      : source_count(cell_centers.n_rows),
        matrix(
            std::make_shared<PressureTractionProvider>(
                fault_mesh, cell_centers, faces, biot_coefficient,
                poisson_ratio, regularization_length),
            BuildOptions{leaf_size, eta, eps_aca, 0, n_threads,
                         "off-fault-pressure-traction"}) {}

  arma::vec multiply(const arma::vec& bulk_pressure) const {
    if (bulk_pressure.n_elem != source_count) {
      throw std::invalid_argument(
          "OffFaultPressureTractionHMatrix::multiply expects one pressure "
          "value per bulk cell.");
    }
    // Only pressure jumps generate equivalent internal face forces.  Remove
    // the constant mode explicitly so compression cannot create a response
    // to spatially uniform pressure.
    const double pressure_mean = arma::mean(bulk_pressure);
    std::vector<double> centered(source_count);
    for (arma::uword cell = 0; cell < source_count; ++cell) {
      centered[cell] = bulk_pressure[cell] - pressure_mean;
    }
    arma::vec result(matrix.rows());
    matrix.multiplyInto(centered.data(), centered.size(), result.memptr(),
                        result.n_elem);
    return result;
  }
};

OffFaultPressureTractionHMatrix::OffFaultPressureTractionHMatrix(
    const Mesh& fault_mesh, const arma::mat& cell_centers,
    const std::vector<OffFaultBulkFace>& faces, double biot_coefficient,
    double poisson_ratio, double regularization_length,
    std::size_t leaf_size, double eta, double eps_aca, int n_threads)
    : impl_(std::make_unique<Impl>(
          fault_mesh, cell_centers, faces, biot_coefficient,
          poisson_ratio, regularization_length, leaf_size, eta, eps_aca,
          n_threads)) {}

OffFaultPressureTractionHMatrix::~OffFaultPressureTractionHMatrix() =
    default;

arma::vec OffFaultPressureTractionHMatrix::multiply(
    const arma::vec& bulk_pressure) const {
  return impl_->multiply(bulk_pressure);
}

double OffFaultPressureTractionHMatrix::compressionRatio() const {
  return impl_->matrix.statistics().storageRatio();
}

}  // namespace EQSim
