#include "Elasticity/MeanStressOperator.h"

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

Vec3 addScaled(const Vec3& point, const Vec3& direction, double scale) {
  return {point[0] + scale * direction[0],
          point[1] + scale * direction[1],
          point[2] + scale * direction[2]};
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

struct RectSource {
  Vec3 centroid;
  Vec3 s1;
  Vec3 s2;
  Vec3 normal;
  double half_length{0.0};
  double half_width{0.0};
};

class MeanStressPhysics {
 public:
  MeanStressPhysics(const Mesh& mesh, double young_modulus,
                    double poisson_ratio, double receiver_offset,
                    double receiver_size_scale)
      : source_supports_(elementSupportBoxes(mesh)),
        receiver_supports_(source_supports_),
        poisson_ratio_(poisson_ratio),
        shear_modulus_(young_modulus /
                       (2.0 * (1.0 + poisson_ratio))) {
    if (mesh.getElementType() != MeshElementType::Rectangle ||
        mesh.getElasticKernelDomain() !=
            ElasticKernelDomain::FullSpace) {
      throw std::invalid_argument(
          "MeanStressOperator requires a rectangular full-space mesh.");
    }
    if (receiver_offset < 0.0 || receiver_size_scale < 0.0) {
      throw std::invalid_argument(
          "Mean-stress receiver offsets must be non-negative.");
    }
    sources_.reserve(mesh.getNumberOfElts());
    receiver_offsets_.resize(mesh.getNumberOfElts());
    for (arma::uword i = 0; i < mesh.getNumberOfElts(); ++i) {
      const ElementData element = mesh.getElementData(i);
      sources_.push_back(
          {toVec3(element.getCentroidElt()), toVec3(element.getS1()),
           toVec3(element.getS2()), toVec3(element.getN()),
           element.getA(), element.getB()});
      receiver_offsets_[i] =
          receiver_offset +
          receiver_size_scale *
              (2.0 * std::min(element.getA(), element.getB()));
      const Vec3 positive =
          addScaled(sources_.back().centroid, sources_.back().normal,
                    receiver_offsets_[i]);
      const Vec3 negative =
          addScaled(sources_.back().centroid, sources_.back().normal,
                    -receiver_offsets_[i]);
      for (std::size_t axis = 0; axis < 3; ++axis) {
        receiver_supports_[i].lower[axis] =
            std::min({receiver_supports_[i].lower[axis], positive[axis],
                      negative[axis]});
        receiver_supports_[i].upper[axis] =
            std::max({receiver_supports_[i].upper[axis], positive[axis],
                      negative[axis]});
      }
    }
  }

  std::size_t size() const { return sources_.size(); }
  SupportBox receiverSupport(std::size_t receiver) const {
    return receiver_supports_.at(receiver);
  }
  SupportBox sourceSupport(std::size_t source) const {
    return source_supports_.at(source);
  }

  std::array<double, 3> coefficient(std::size_t receiver_id,
                                    std::size_t source_id) const {
    const RectSource& receiver = sources_.at(receiver_id);
    const RectSource& source = sources_.at(source_id);
    std::array<double, 3> result{};
    for (double side : {1.0, -1.0}) {
      const Vec3 observation =
          addScaled(receiver.centroid, receiver.normal,
                    side * receiver_offsets_[receiver_id]);
      const auto one_side = traceBlock(observation, source);
      for (std::size_t component = 0; component < 3; ++component) {
        result[component] += one_side[component] / 6.0;
      }
    }
    return result;
  }

 private:
  std::array<double, 3> traceBlock(
      const Vec3& observation, const RectSource& source) const {
    const Vec3 relative = subtract(observation, source.centroid);
    const double x = dot(relative, source.s1);
    const double y = dot(relative, source.s2);
    const double z = dot(relative, source.normal);
    return {
        RectStressTrace(StressTensorDueToDDxOnSingleEltP0Components(
            source.half_length, source.half_width, x, y, z,
            poisson_ratio_, shear_modulus_)),
        RectStressTrace(StressTensorDueToDDyOnSingleEltP0Components(
            source.half_length, source.half_width, x, y, z,
            poisson_ratio_, shear_modulus_)),
        RectStressTrace(StressTensorDueToDDzOnSingleEltP0Components(
            source.half_length, source.half_width, x, y, z,
            poisson_ratio_, shear_modulus_))};
  }

  std::vector<RectSource> sources_;
  std::vector<double> receiver_offsets_;
  std::vector<SupportBox> source_supports_;
  std::vector<SupportBox> receiver_supports_;
  double poisson_ratio_{0.25};
  double shear_modulus_{0.0};
};

class MeanStressProvider final : public InteractionProvider {
 public:
  explicit MeanStressProvider(std::shared_ptr<const MeanStressPhysics> physics)
      : physics_(std::move(physics)) {}

  std::size_t receiverCount() const override { return physics_->size(); }
  std::size_t sourceCount() const override { return physics_->size(); }
  std::size_t receiverComponents() const override { return 1; }
  std::size_t sourceComponents() const override { return 3; }

  SupportBox receiverSupport(std::size_t receiver) const override {
    return physics_->receiverSupport(receiver);
  }
  SupportBox sourceSupport(std::size_t source) const override {
    return physics_->sourceSupport(source);
  }

  void fillInteractions(
      const std::vector<std::size_t>& receivers,
      const std::vector<std::size_t>& sources,
      std::vector<double>& values) const override {
    const std::size_t columns = 3 * sources.size();
    values.assign(receivers.size() * columns, 0.0);
    for (std::size_t receiver_position = 0;
         receiver_position < receivers.size(); ++receiver_position) {
      for (std::size_t source_position = 0;
           source_position < sources.size(); ++source_position) {
        const auto block = physics_->coefficient(
            receivers[receiver_position], sources[source_position]);
        for (std::size_t component = 0; component < 3; ++component) {
          values[receiver_position * columns + 3 * source_position +
                 component] = block[component];
        }
      }
    }
  }

 private:
  std::shared_ptr<const MeanStressPhysics> physics_;
};

arma::vec multiplyArma(const CompressedOperator& matrix,
                       const arma::vec& source) {
  arma::vec result(matrix.rows());
  matrix.multiplyInto(source.memptr(), source.n_elem, result.memptr(),
                      result.n_elem);
  return result;
}

}  // namespace

struct MeanStressOperator::Impl {
  std::size_t element_count{0};
  CompressedOperator matrix;

  Impl(const Mesh& mesh, double young_modulus, double poisson_ratio,
       double receiver_offset, double receiver_size_scale,
       std::size_t leaf_size, double eta, double eps_aca, int n_threads)
      : element_count(mesh.getNumberOfElts()),
        matrix(
            std::make_shared<MeanStressProvider>(
                std::make_shared<MeanStressPhysics>(
                    mesh, young_modulus, poisson_ratio, receiver_offset,
                    receiver_size_scale)),
            BuildOptions{leaf_size, eta, eps_aca, 0, n_threads,
                         "fault-mean-stress"}) {}

  arma::vec multiply(const arma::vec& dds) const {
    if (dds.n_elem != 3 * element_count) {
      throw std::invalid_argument(
          "MeanStressOperator expects three fault dofs per element.");
    }
    return multiplyArma(matrix, dds);
  }
};

struct DirectMeanStressOperator::Impl {
  std::shared_ptr<const MeanStressPhysics> physics;

  Impl(const Mesh& mesh, double young_modulus, double poisson_ratio,
       double receiver_offset, double receiver_size_scale)
      : physics(std::make_shared<MeanStressPhysics>(
            mesh, young_modulus, poisson_ratio, receiver_offset,
            receiver_size_scale)) {}

  arma::vec multiply(const arma::vec& dds) const {
    if (dds.n_elem != 3 * physics->size()) {
      throw std::invalid_argument(
          "DirectMeanStressOperator expects three fault dofs per element.");
    }
    arma::vec result(physics->size(), arma::fill::zeros);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t receiver = 0;
         receiver < static_cast<std::ptrdiff_t>(physics->size());
         ++receiver) {
      double value = 0.0;
      for (std::size_t source = 0; source < physics->size(); ++source) {
        const auto block = physics->coefficient(
            static_cast<std::size_t>(receiver), source);
        for (std::size_t component = 0; component < 3; ++component) {
          value += block[component] * dds[3 * source + component];
        }
      }
      result[static_cast<arma::uword>(receiver)] = value;
    }
    return result;
  }
};

MeanStressOperator::MeanStressOperator(
    const Mesh& fault_mesh, double youngs_modulus, double poisson_ratio,
    double receiver_offset, double receiver_size_scale,
    std::size_t leaf_size, double eta, double eps_aca, int n_threads)
    : impl_(std::make_unique<Impl>(
          fault_mesh, youngs_modulus, poisson_ratio, receiver_offset,
          receiver_size_scale, leaf_size, eta, eps_aca, n_threads)) {}

MeanStressOperator::~MeanStressOperator() = default;

arma::vec MeanStressOperator::multiplyMeanStress(
    const arma::vec& dds) const {
  return impl_->multiply(dds);
}

double MeanStressOperator::compressionRatio() const {
  return impl_->matrix.statistics().storageRatio();
}

DirectMeanStressOperator::DirectMeanStressOperator(
    const Mesh& fault_mesh, double youngs_modulus, double poisson_ratio,
    double receiver_offset, double receiver_size_scale)
    : impl_(std::make_unique<Impl>(
          fault_mesh, youngs_modulus, poisson_ratio, receiver_offset,
          receiver_size_scale)) {}

DirectMeanStressOperator::~DirectMeanStressOperator() = default;

arma::vec DirectMeanStressOperator::multiplyMeanStress(
    const arma::vec& dds) const {
  return impl_->multiply(dds);
}

double DirectMeanStressOperator::compressionRatio() const { return 1.0; }

}  // namespace EQSim
