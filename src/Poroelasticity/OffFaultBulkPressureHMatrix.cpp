#include "Poroelasticity/OffFaultBulkPressureHMatrix.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDxP0.h"
#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDyP0.h"
#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDzP0.h"
#include "HMatrix/CompressedOperator.h"
#include "Mesh/Mesh.h"

namespace EQSim {
namespace {

using hierarchical::BuildOptions;
using hierarchical::CompressedOperator;
using hierarchical::InteractionProvider;
using hierarchical::SupportBox;
using Vec3 = std::array<double, 3>;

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
      for (arma::uword axis = 0; axis < 3; ++axis) {
        box.lower[axis] =
            std::min(box.lower[axis], coordinates(node, axis));
        box.upper[axis] =
            std::max(box.upper[axis], coordinates(node, axis));
      }
    }
    boxes[element] = box;
  }
  return boxes;
}

struct SourceElement {
  Vec3 centroid;
  Vec3 s1;
  Vec3 s2;
  Vec3 normal;
  double half_length{0.0};
  double half_width{0.0};
};

class BulkPressureProvider final : public InteractionProvider {
 public:
  BulkPressureProvider(const Mesh& fault_mesh,
                       const arma::mat& cell_centers,
                       double young_modulus, double poisson_ratio,
                       double skempton_coefficient,
                       double regularization_length,
                       bool shear_only_sources)
      : source_supports_(elementSupportBoxes(fault_mesh)),
        poisson_ratio_(poisson_ratio),
        shear_modulus_(young_modulus /
                       (2.0 * (1.0 + poisson_ratio))),
        pressure_scale_(skempton_coefficient / 3.0),
        regularization_length_(regularization_length),
        shear_only_sources_(shear_only_sources) {
    if (fault_mesh.getElementType() != MeshElementType::Rectangle ||
        fault_mesh.getElasticKernelDomain() !=
            ElasticKernelDomain::FullSpace) {
      throw std::invalid_argument(
          "OffFaultBulkPressureHMatrix requires a rectangular full-space "
          "fault mesh.");
    }
    if (cell_centers.n_cols != 3 || cell_centers.n_rows == 0) {
      throw std::invalid_argument(
          "OffFaultBulkPressureHMatrix requires cell centers with three "
          "coordinates.");
    }
    if (!(young_modulus > 0.0) || !std::isfinite(young_modulus) ||
        poisson_ratio <= -1.0 || poisson_ratio >= 0.5 ||
        !std::isfinite(poisson_ratio) ||
        !std::isfinite(skempton_coefficient) ||
        regularization_length < 0.0 ||
        !std::isfinite(regularization_length)) {
      throw std::invalid_argument(
          "OffFaultBulkPressureHMatrix received invalid physical "
          "parameters.");
    }

    sources_.reserve(fault_mesh.getNumberOfElts());
    for (arma::uword i = 0; i < fault_mesh.getNumberOfElts(); ++i) {
      const ElementData element = fault_mesh.getElementData(i);
      sources_.push_back(SourceElement{
          toVec3(element.getCentroidElt()), toVec3(element.getS1()),
          toVec3(element.getS2()), toVec3(element.getN()), element.getA(),
          element.getB()});
    }
    receiver_points_.reserve(cell_centers.n_rows);
    for (arma::uword i = 0; i < cell_centers.n_rows; ++i) {
      receiver_points_.push_back(
          {cell_centers(i, 0), cell_centers(i, 1), cell_centers(i, 2)});
    }
  }

  std::size_t receiverCount() const override {
    return receiver_points_.size();
  }
  std::size_t sourceCount() const override { return sources_.size(); }
  std::size_t receiverComponents() const override { return 1; }
  std::size_t sourceComponents() const override { return 3; }

  SupportBox receiverSupport(std::size_t receiver) const override {
    return SupportBox::point(receiver_points_.at(receiver));
  }
  SupportBox sourceSupport(std::size_t source) const override {
    return source_supports_.at(source);
  }

  void fillInteractions(
      const std::vector<std::size_t>& receivers,
      const std::vector<std::size_t>& sources,
      std::vector<double>& values) const override {
    const std::size_t columns = 3 * sources.size();
    values.assign(receivers.size() * columns, 0.0);
    for (std::size_t receiver_position = 0;
         receiver_position < receivers.size(); ++receiver_position) {
      const Vec3& observation =
          receiver_points_.at(receivers[receiver_position]);
      for (std::size_t source_position = 0;
           source_position < sources.size(); ++source_position) {
        const SourceElement& source =
            sources_.at(sources[source_position]);
        for (std::size_t source_mode = 0; source_mode < 3; ++source_mode) {
          if (shear_only_sources_ && source_mode == 2) {
            continue;
          }
          values[receiver_position * columns + 3 * source_position +
                 source_mode] =
              pressure_scale_ *
              traceAtPoint(observation, source, source_mode);
        }
      }
    }
  }

 private:
  double traceAtPoint(const Vec3& observation, const SourceElement& source,
                      std::size_t mode) const {
    const Vec3 relative = subtract(observation, source.centroid);
    double x = dot(source.s1, relative);
    double y = dot(source.s2, relative);
    double z = dot(source.normal, relative);
    if (regularization_length_ > 0.0 &&
        std::abs(z) < regularization_length_) {
      z = z < 0.0 ? -regularization_length_
                  : regularization_length_;
    }
    if (mode == 0) {
      return RectStressTrace(StressTensorDueToDDxOnSingleEltP0Components(
          source.half_length, source.half_width, x, y, z,
          poisson_ratio_, shear_modulus_));
    }
    if (mode == 1) {
      return RectStressTrace(StressTensorDueToDDyOnSingleEltP0Components(
          source.half_length, source.half_width, x, y, z,
          poisson_ratio_, shear_modulus_));
    }
    return RectStressTrace(StressTensorDueToDDzOnSingleEltP0Components(
        source.half_length, source.half_width, x, y, z,
        poisson_ratio_, shear_modulus_));
  }

  std::vector<SourceElement> sources_;
  std::vector<Vec3> receiver_points_;
  std::vector<SupportBox> source_supports_;
  double poisson_ratio_{0.25};
  double shear_modulus_{0.0};
  double pressure_scale_{0.0};
  double regularization_length_{0.0};
  bool shear_only_sources_{false};
};

arma::vec multiplyArma(const CompressedOperator& matrix,
                       const arma::vec& source) {
  arma::vec result(matrix.rows());
  matrix.multiplyInto(source.memptr(), source.n_elem, result.memptr(),
                      result.n_elem);
  return result;
}

}  // namespace

struct OffFaultBulkPressureHMatrix::Impl {
  arma::uword source_count{0};
  CompressedOperator matrix;

  Impl(const Mesh& fault_mesh, const arma::mat& cell_centers,
       double young_modulus, double poisson_ratio,
       double skempton_coefficient, double regularization_length,
       bool shear_only_sources, std::size_t leaf_size, double eta,
       double eps_aca, int n_threads)
      : source_count(fault_mesh.getNumberOfElts()),
        matrix(
            std::make_shared<BulkPressureProvider>(
                fault_mesh, cell_centers, young_modulus, poisson_ratio,
                skempton_coefficient, regularization_length,
                shear_only_sources),
            BuildOptions{leaf_size, eta, eps_aca, 0, n_threads,
                         "off-fault-bulk-pressure"}) {}

  arma::vec multiply(const arma::vec& dds_change) const {
    if (dds_change.n_elem != 3 * source_count) {
      throw std::invalid_argument(
          "OffFaultBulkPressureHMatrix::multiply expects three fault dofs "
          "per element.");
    }
    return multiplyArma(matrix, dds_change);
  }
};

OffFaultBulkPressureHMatrix::OffFaultBulkPressureHMatrix(
    const Mesh& fault_mesh, const arma::mat& cell_centers,
    double young_modulus, double poisson_ratio,
    double skempton_coefficient, double regularization_length,
    std::size_t leaf_size, double eta, double eps_aca, int n_threads,
    bool shear_only_sources)
    : impl_(std::make_unique<Impl>(
          fault_mesh, cell_centers, young_modulus, poisson_ratio,
          skempton_coefficient, regularization_length, shear_only_sources,
          leaf_size, eta, eps_aca, n_threads)) {}

OffFaultBulkPressureHMatrix::~OffFaultBulkPressureHMatrix() = default;

arma::vec OffFaultBulkPressureHMatrix::multiply(
    const arma::vec& dds_change) const {
  return impl_->multiply(dds_change);
}

double OffFaultBulkPressureHMatrix::compressionRatio() const {
  return impl_->matrix.statistics().storageRatio();
}

}  // namespace EQSim
