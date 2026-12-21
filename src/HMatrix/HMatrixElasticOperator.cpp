#include "HMatrix/HMatrixElasticOperator.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDxP0.h"
#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDyP0.h"
#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDzP0.h"
#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceTractionKernelP0.h"
#include "ElasticKernelsP0/TriCommon/TriangleElasticKernelP0.h"
#include "Elasticity/ElasticOperator.h"
#include "HMatrix/CompressedOperator.h"
#include "Mesh/Mesh.h"
#include "Parallel/MpiContext.h"
#include "Elasticity/SolidMatrixProperties.h"

#ifndef HYDROMECH_HMATRIX_PLOT_SCRIPT
#define HYDROMECH_HMATRIX_PLOT_SCRIPT ""
#endif

namespace EQSim {
namespace {

using hierarchical::BuildOptions;
using hierarchical::CompressedOperator;
using hierarchical::InteractionProvider;
using hierarchical::MatvecProfile;
using hierarchical::SupportBox;
using Vec3 = std::array<double, 3>;

Vec3 toVec3(const arma::vec& value) {
  return {value[0], value[1], value[2]};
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

double dot(const Vec3& first, const Vec3& second) {
  return first[0] * second[0] + first[1] * second[1] +
         first[2] * second[2];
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

struct RectElement {
  Vec3 centroid;
  Vec3 s1;
  Vec3 s2;
  Vec3 normal;
  double half_length{0.0};
  double half_width{0.0};
};

std::vector<RectElement> rectangleGeometry(const Mesh& mesh) {
  std::vector<RectElement> geometry;
  geometry.reserve(mesh.getNumberOfElts());
  for (arma::uword i = 0; i < mesh.getNumberOfElts(); ++i) {
    const ElementData element = mesh.getElementData(i);
    geometry.push_back(RectElement{
        toVec3(element.getCentroidElt()), toVec3(element.getS1()),
        toVec3(element.getS2()), toVec3(element.getN()),
        element.getA(), element.getB()});
  }
  return geometry;
}

class RectangleTractionProvider final : public InteractionProvider {
 public:
  RectangleTractionProvider(const Mesh& mesh,
                            const SolidMatrixProperties& properties)
      : geometry_(rectangleGeometry(mesh)),
        supports_(elementSupportBoxes(mesh)),
        poisson_ratio_(properties.getPoissonRatio()),
        shear_modulus_(properties.getShearModulus()) {}

  std::size_t receiverCount() const override { return geometry_.size(); }
  std::size_t sourceCount() const override { return geometry_.size(); }
  std::size_t receiverComponents() const override { return 3; }
  std::size_t sourceComponents() const override { return 3; }

  SupportBox receiverSupport(std::size_t receiver) const override {
    return supports_.at(receiver);
  }
  SupportBox sourceSupport(std::size_t source) const override {
    return supports_.at(source);
  }

  void fillInteractions(
      const std::vector<std::size_t>& receivers,
      const std::vector<std::size_t>& sources,
      std::vector<double>& values) const override {
    const std::size_t columns = 3 * sources.size();
    values.assign(3 * receivers.size() * columns, 0.0);
    for (std::size_t source_position = 0;
         source_position < sources.size(); ++source_position) {
      const RectElement& source = geometry_.at(sources[source_position]);
      for (std::size_t receiver_position = 0;
           receiver_position < receivers.size(); ++receiver_position) {
        const RectElement& receiver =
            geometry_.at(receivers[receiver_position]);
        const Vec3 relative = subtract(receiver.centroid, source.centroid);
        const Vec3 relative_local{
            dot(relative, source.s1), dot(relative, source.s2),
            dot(relative, source.normal)};
        const Vec3 receiver_s1_local{
            dot(receiver.s1, source.s1), dot(receiver.s1, source.s2),
            dot(receiver.s1, source.normal)};
        const Vec3 receiver_s2_local{
            dot(receiver.s2, source.s1), dot(receiver.s2, source.s2),
            dot(receiver.s2, source.normal)};
        const Vec3 receiver_normal_local{
            dot(receiver.normal, source.s1),
            dot(receiver.normal, source.s2),
            dot(receiver.normal, source.normal)};
        const RectTractionBlock block = TractionBlockDueToDDsOnSingleEltP0(
            source.half_length, source.half_width, relative_local,
            receiver_s1_local, receiver_s2_local, receiver_normal_local,
            poisson_ratio_, shear_modulus_);
        for (std::size_t receiver_component = 0; receiver_component < 3;
             ++receiver_component) {
          const std::size_t row =
              3 * receiver_position + receiver_component;
          for (std::size_t source_component = 0; source_component < 3;
               ++source_component) {
            const std::size_t column =
                3 * source_position + source_component;
            values[row * columns + column] =
                block[3 * receiver_component + source_component];
          }
        }
      }
    }
  }

 private:
  std::vector<RectElement> geometry_;
  std::vector<SupportBox> supports_;
  double poisson_ratio_{0.25};
  double shear_modulus_{0.0};
};

class RectangleMeanStressProvider final : public InteractionProvider {
 public:
  RectangleMeanStressProvider(const Mesh& mesh, double young_modulus,
                              double poisson_ratio, double receiver_offset,
                              double receiver_size_scale)
      : geometry_(rectangleGeometry(mesh)),
        receiver_supports_(elementSupportBoxes(mesh)),
        source_supports_(receiver_supports_),
        poisson_ratio_(poisson_ratio),
        shear_modulus_(young_modulus / (2.0 * (1.0 + poisson_ratio))) {
    if (receiver_offset < 0.0 || receiver_size_scale < 0.0) {
      throw std::invalid_argument(
          "Mean-stress receiver offsets must be non-negative.");
    }
    receiver_offsets_.resize(geometry_.size());
    for (std::size_t i = 0; i < geometry_.size(); ++i) {
      const double length_scale =
          2.0 *
          std::min(geometry_[i].half_length, geometry_[i].half_width);
      receiver_offsets_[i] =
          receiver_offset + receiver_size_scale * length_scale;
      const Vec3 positive = addScaled(geometry_[i].centroid,
                                      geometry_[i].normal,
                                      receiver_offsets_[i]);
      const Vec3 negative = addScaled(geometry_[i].centroid,
                                      geometry_[i].normal,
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

  std::size_t receiverCount() const override { return geometry_.size(); }
  std::size_t sourceCount() const override { return geometry_.size(); }
  std::size_t receiverComponents() const override { return 1; }
  std::size_t sourceComponents() const override { return 3; }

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
    const std::size_t columns = 3 * sources.size();
    values.assign(receivers.size() * columns, 0.0);
    for (std::size_t receiver_position = 0;
         receiver_position < receivers.size(); ++receiver_position) {
      const std::size_t receiver_id = receivers[receiver_position];
      const RectElement& receiver = geometry_.at(receiver_id);
      for (std::size_t source_position = 0;
           source_position < sources.size(); ++source_position) {
        const RectElement& source = geometry_.at(sources[source_position]);
        std::array<double, 3> trace_sum{};
        for (double side_sign : {1.0, -1.0}) {
          const Vec3 observation =
              addScaled(receiver.centroid, receiver.normal,
                        side_sign * receiver_offsets_[receiver_id]);
          const auto one_side = traceBlock(observation, source);
          for (std::size_t component = 0; component < 3; ++component) {
            trace_sum[component] += one_side[component];
          }
        }
        for (std::size_t source_component = 0; source_component < 3;
             ++source_component) {
          values[receiver_position * columns + 3 * source_position +
                 source_component] = trace_sum[source_component] / 6.0;
        }
      }
    }
  }

 private:
  std::array<double, 3> traceBlock(const Vec3& observation,
                                   const RectElement& source) const {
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

  std::vector<RectElement> geometry_;
  std::vector<SupportBox> receiver_supports_;
  std::vector<SupportBox> source_supports_;
  std::vector<double> receiver_offsets_;
  double poisson_ratio_{0.25};
  double shear_modulus_{0.0};
};

class TriangleTractionProvider final : public InteractionProvider {
 public:
  TriangleTractionProvider(const Mesh& mesh, double young_modulus,
                           double poisson_ratio)
      : kernel_(std::make_shared<TriangleElasticKernelP0>(
            mesh, young_modulus, poisson_ratio)),
        supports_(elementSupportBoxes(mesh)) {}

  std::size_t receiverCount() const override { return supports_.size(); }
  std::size_t sourceCount() const override { return supports_.size(); }
  std::size_t receiverComponents() const override { return 3; }
  std::size_t sourceComponents() const override { return 3; }

  SupportBox receiverSupport(std::size_t receiver) const override {
    return supports_.at(receiver);
  }
  SupportBox sourceSupport(std::size_t source) const override {
    return supports_.at(source);
  }

  bool tryFillInteractionColumn(
      const std::vector<std::size_t>& receivers, std::size_t source,
      std::size_t source_component,
      std::vector<double>& values) const override {
    if (source_component >= sourceComponents()) {
      throw std::out_of_range("Triangle traction source component is invalid.");
    }
    const std::vector<arma::uword> receiver_ids(receivers.begin(),
                                               receivers.end());
    const auto traction = kernel_->tractionBlocksForSourceMode(
        receiver_ids, static_cast<arma::uword>(source), source_component);
    values.resize(3 * receivers.size());
    for (std::size_t receiver = 0; receiver < receivers.size(); ++receiver) {
      for (std::size_t component = 0; component < 3; ++component) {
        // Match fillInteractions: analytical TD slip has the opposite sign
        // to HydroMech3D's triangular displacement discontinuity.
        values[3 * receiver + component] = -traction[receiver][component];
      }
    }
    return true;
  }

  void fillInteractions(
      const std::vector<std::size_t>& receivers,
      const std::vector<std::size_t>& sources,
      std::vector<double>& values) const override {
    std::vector<arma::uword> receiver_ids(receivers.begin(),
                                          receivers.end());
    const std::size_t columns = 3 * sources.size();
    values.assign(3 * receivers.size() * columns, 0.0);
    for (std::size_t source_position = 0;
         source_position < sources.size(); ++source_position) {
      const auto traction = kernel_->tractionBlocksForAllSourceModes(
          receiver_ids, static_cast<arma::uword>(sources[source_position]));
      for (std::size_t source_component = 0; source_component < 3;
           ++source_component) {
        for (std::size_t receiver_position = 0;
             receiver_position < receivers.size(); ++receiver_position) {
          for (std::size_t receiver_component = 0;
               receiver_component < 3; ++receiver_component) {
            const std::size_t row =
                3 * receiver_position + receiver_component;
            const std::size_t column =
                3 * source_position + source_component;
            // HydroMech3D's triangular DD convention is opposite to the
            // positive slip convention of the analytical TD solution.
            values[row * columns + column] =
                -traction[receiver_position][3 * receiver_component +
                                              source_component];
          }
        }
      }
    }
  }

 private:
  std::shared_ptr<TriangleElasticKernelP0> kernel_;
  std::vector<SupportBox> supports_;
};

class TriangleMeanStressProvider final : public InteractionProvider {
 public:
  TriangleMeanStressProvider(const Mesh& mesh, double young_modulus,
                             double poisson_ratio, double receiver_offset)
      : kernel_(std::make_shared<TriangleElasticKernelP0>(
            mesh, young_modulus, poisson_ratio)),
        receiver_supports_(elementSupportBoxes(mesh)),
        source_supports_(receiver_supports_) {
    if (receiver_offset < 0.0) {
      throw std::invalid_argument(
          "Triangle mean-stress offset must be non-negative.");
    }
    receiver_points_.resize(mesh.getNumberOfElts());
    normals_.resize(mesh.getNumberOfElts());
    for (arma::uword i = 0; i < mesh.getNumberOfElts(); ++i) {
      const ElementData element = mesh.getElementData(i);
      receiver_points_[i] = toVec3(element.getCentroidElt());
      normals_[i] = toVec3(element.getN());
    }
    receiver_offset_ = receiver_offset;
  }

  std::size_t receiverCount() const override {
    return receiver_points_.size();
  }
  std::size_t sourceCount() const override {
    return source_supports_.size();
  }
  std::size_t receiverComponents() const override { return 1; }
  std::size_t sourceComponents() const override { return 3; }

  SupportBox receiverSupport(std::size_t receiver) const override {
    return receiver_supports_.at(receiver);
  }
  SupportBox sourceSupport(std::size_t source) const override {
    return source_supports_.at(source);
  }

  bool tryFillInteractionColumn(
      const std::vector<std::size_t>& receivers, std::size_t source,
      std::size_t source_component,
      std::vector<double>& values) const override {
    if (source_component >= sourceComponents()) {
      throw std::out_of_range("Triangle mean-stress source component is invalid.");
    }
    values.assign(receivers.size(), 0.0);
    std::vector<Vec3> observations(receivers.size());
    for (double side_sign : {1.0, -1.0}) {
      for (std::size_t position = 0; position < receivers.size(); ++position) {
        const std::size_t receiver = receivers[position];
        observations[position] =
            addScaled(receiver_points_[receiver], normals_[receiver],
                      side_sign * receiver_offset_);
      }
      const auto trace = kernel_->traceBlocksAtPointsForSourceMode(
          observations, static_cast<arma::uword>(source), source_component);
      for (std::size_t receiver = 0; receiver < receivers.size(); ++receiver) {
        // The established mean-stress coupling uses analytical stress sign;
        // divide by three for mean stress and two for the two-sided average.
        values[receiver] += trace[receiver] / 6.0;
      }
    }
    return true;
  }

  void fillInteractions(
      const std::vector<std::size_t>& receivers,
      const std::vector<std::size_t>& sources,
      std::vector<double>& values) const override {
    const std::size_t columns = 3 * sources.size();
    values.assign(receivers.size() * columns, 0.0);
    for (double side_sign : {1.0, -1.0}) {
      std::vector<Vec3> observations(receivers.size());
      for (std::size_t receiver_position = 0;
           receiver_position < receivers.size(); ++receiver_position) {
        const std::size_t receiver = receivers[receiver_position];
        observations[receiver_position] =
            addScaled(receiver_points_[receiver], normals_[receiver],
                      side_sign * receiver_offset_);
      }
      for (std::size_t source_position = 0;
           source_position < sources.size(); ++source_position) {
        const auto trace = kernel_->traceBlocksAtPointsForAllSourceModes(
            observations,
            static_cast<arma::uword>(sources[source_position]));
        for (std::size_t source_component = 0; source_component < 3;
             ++source_component) {
          for (std::size_t receiver_position = 0;
               receiver_position < receivers.size(); ++receiver_position) {
            values[receiver_position * columns + 3 * source_position +
                   source_component] +=
                trace[receiver_position][source_component] / 6.0;
          }
        }
      }
    }
  }

 private:
  std::shared_ptr<TriangleElasticKernelP0> kernel_;
  std::vector<SupportBox> receiver_supports_;
  std::vector<SupportBox> source_supports_;
  std::vector<Vec3> receiver_points_;
  std::vector<Vec3> normals_;
  double receiver_offset_{0.0};
};

void multiplyArmaInto(const CompressedOperator& matrix,
                      const arma::vec& source, arma::vec& result,
                      bool zero_normal_source_component,
                      ElasticMultiplyProfile* profile) {
  result.set_size(matrix.rows());
  MatvecProfile matvec_profile;
  matrix.multiplyInto(source.memptr(), source.n_elem, result.memptr(),
                      result.n_elem, profile != nullptr ? &matvec_profile
                                                       : nullptr,
                      zero_normal_source_component);
  if (profile != nullptr) {
    profile->non_leaf_seconds += matvec_profile.non_leaf_seconds;
  }
}

BuildOptions buildOptions(const ElasticOperatorConfig& config) {
  BuildOptions options;
  options.leaf_entities = config.hmatrix_leaf_size;
  options.admissibility_eta = config.hmatrix_eta;
  options.relative_tolerance = config.hmatrix_eps_aca;
  options.threads = config.n_threads;
  return options;
}

class SignatureHash {
 public:
  void bytes(const void* data, std::size_t size) {
    const auto* values = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) {
      value_ ^= values[i];
      value_ *= 1099511628211ULL;
    }
  }

  void text(const std::string& value) {
    integer(value.size());
    bytes(value.data(), value.size());
  }

  void integer(std::uint64_t value) { bytes(&value, sizeof(value)); }

  void real(double value) {
    std::uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value),
                  "Cache signatures require binary64 doubles.");
    std::memcpy(&bits, &value, sizeof(bits));
    integer(bits);
  }

  std::string hex() const {
    std::ostringstream output;
    output << std::hex << std::setfill('0') << std::setw(16) << value_;
    return output.str();
  }

 private:
  std::uint64_t value_{1469598103934665603ULL};
};

std::string operatorDigest(const Mesh& mesh,
                           const SolidMatrixProperties& properties,
                           const BuildOptions& options,
                           const std::string& operator_tag) {
  SignatureHash hash;
  // Bump this identity whenever a kernel convention or persistent format
  // changes in a way that can alter numerical entries.
  // Preserve the v1 hash salt byte-for-byte for existing matrix caches.
  hash.text("HydroMech3D native elastic operator cache v1");
  hash.text(operator_tag);
  hash.integer(static_cast<std::uint64_t>(mesh.getElementType()));
  hash.integer(static_cast<std::uint64_t>(mesh.getElasticKernelDomain()));
  hash.integer(mesh.getInterpolationOrder());
  hash.real(properties.getYoungModulus());
  hash.real(properties.getPoissonRatio());
  hash.integer(options.leaf_entities);
  hash.real(options.admissibility_eta);
  hash.real(options.relative_tolerance);
  hash.integer(options.maximum_rank);

  const arma::mat& coordinates = mesh.getCoordinates();
  hash.integer(coordinates.n_rows);
  hash.integer(coordinates.n_cols);
  for (arma::uword row = 0; row < coordinates.n_rows; ++row) {
    for (arma::uword column = 0; column < coordinates.n_cols; ++column) {
      hash.real(coordinates(row, column));
    }
  }
  const arma::imat& connectivity = mesh.getNodesConnettivity();
  hash.integer(connectivity.n_rows);
  hash.integer(connectivity.n_cols);
  for (arma::uword row = 0; row < connectivity.n_rows; ++row) {
    for (arma::uword column = 0; column < connectivity.n_cols; ++column) {
      hash.integer(static_cast<std::uint64_t>(connectivity(row, column)));
    }
  }
  return hash.hex();
}

std::string safeFilePart(const std::string& value,
                         const std::string& fallback) {
  std::string result;
  result.reserve(value.size());
  for (const unsigned char character : value) {
    if (std::isalnum(character) || character == '-' || character == '_' ||
        character == '.') {
      result.push_back(static_cast<char>(character));
    } else {
      result.push_back('_');
    }
  }
  return result.empty() ? fallback : result;
}

std::filesystem::path cacheShardPath(const ElasticOperatorConfig& config,
                                     const std::string& operator_tag,
                                     const std::string& signature) {
  std::ostringstream shard;
  // The compatibility signature already identifies the mesh, material,
  // kernel, and build options. Do not include the simulation base name here:
  // the same physical operator should be reusable by differently named runs.
  shard << operator_tag << '-' << signature << ".rank-" << std::setfill('0')
        << std::setw(5) << parallel::MpiContext::rank() << "-of-"
        << std::setw(5) << parallel::MpiContext::size() << ".hmat";
  return std::filesystem::path(config.hmatrix_matrix_directory) / shard.str();
}

CompressedOperator makeCompressedOperator(
    std::shared_ptr<const InteractionProvider> provider,
    const Mesh& mesh, const SolidMatrixProperties& properties,
    const ElasticOperatorConfig& config, const std::string& operator_tag) {
  BuildOptions options = buildOptions(config);
  options.progress_label = operator_tag;
  if (!config.hmatrix_matrix_directory.empty()) {
    const auto digest = operatorDigest(mesh, properties, options, operator_tag);
    const auto signature = "hmatrix-elastic-v1-" + digest;
    const auto cache_path = cacheShardPath(config, operator_tag, signature);
    const auto ranks = static_cast<std::uint64_t>(parallel::MpiContext::size());
    const auto complete = [ranks](const std::filesystem::path& path) {
      std::uint64_t shards = std::filesystem::is_regular_file(path) ? 1U : 0U;
      parallel::MpiContext::sumInPlace(&shards, 1);
      return shards == ranks;
    };

    // All ranks must read the same generation. An older cache has its
    // original signature in both the filename and the validated file header.
    const bool current = complete(cache_path);
    const auto load_signature =
        current ? signature : "native-elastic-v1-" + digest;
    const auto load_path =
        current ? cache_path : cacheShardPath(config, operator_tag, load_signature);
    if (current || complete(load_path)) {
      std::unique_ptr<CompressedOperator> loaded;
      std::uint64_t local_loaded = 0;
      try {
        loaded = std::make_unique<CompressedOperator>(
            CompressedOperator::load(load_path, load_signature, options));
        local_loaded = 1;
      } catch (const std::exception& error) {
        std::cerr << "Warning: rank " << parallel::MpiContext::rank()
                  << " could not load " << load_path << ": " << error.what()
                  << std::endl;
      }
      std::uint64_t loaded_shards = local_loaded;
      parallel::MpiContext::sumInPlace(&loaded_shards, 1);
      if (loaded_shards == ranks) {
        return std::move(*loaded);
      }
      if (parallel::MpiContext::isRoot()) {
        std::cerr << "Stored H-matrix is incomplete or invalid; rebuilding "
                  << operator_tag << "." << std::endl;
      }
    }

    CompressedOperator matrix(std::move(provider), options);
    matrix.save(cache_path, signature);
    parallel::MpiContext::barrier();
    return matrix;
  }
  return CompressedOperator(std::move(provider), options);
}

std::string shellQuote(const std::string& value) {
  std::string quoted{"'"};
  for (const char character : value) {
    if (character == '\'') {
      quoted += "'\\''";
    } else {
      quoted += character;
    }
  }
  quoted += '\'';
  return quoted;
}

void exportAndPlotStructure(const CompressedOperator& matrix,
                            const ElasticOperatorConfig& config,
                            const std::string& operator_tag,
                            const std::string& operator_name) {
  if ((!config.hmatrix_export_structure &&
       !config.hmatrix_plot_structure) ||
      !parallel::MpiContext::isRoot()) {
    return;
  }
  const std::filesystem::path directory =
      config.hmatrix_matrix_directory.empty()
          ? std::filesystem::path(config.hmatrix_output_directory)
          : std::filesystem::path(config.hmatrix_matrix_directory);
  if (directory.empty()) {
    throw std::runtime_error(
        "H-matrix structure export requires an output directory.");
  }
  const std::string stem =
      safeFilePart(config.hmatrix_file_prefix, "hmatrix") + '-' +
      operator_tag + "-hmatrix-structure";
  const std::filesystem::path structure_path = directory / (stem + ".json");
  matrix.exportStructure(structure_path, operator_name);
  std::cout << "H-matrix structure exported to " << structure_path
            << std::endl;

  if (!config.hmatrix_plot_structure) {
    return;
  }
  const std::string plot_script = HYDROMECH_HMATRIX_PLOT_SCRIPT;
  if (plot_script.empty()) {
    std::cerr << "Warning: H-matrix plotting was requested, but the plotting "
                 "script location is not configured in this build."
              << std::endl;
    return;
  }
  const std::filesystem::path plot_path = directory / (stem + ".png");
  const std::string command =
      "python " + shellQuote(plot_script) + " " +
      shellQuote(structure_path.string()) + " --output " +
      shellQuote(plot_path.string());
  const int status = std::system(command.c_str());
  if (status != 0) {
    std::cerr << "Warning: H-matrix plotting command failed with status "
              << status << ". Structure data remains available at "
              << structure_path << std::endl;
  } else {
    std::cout << "H-matrix structure plot written to " << plot_path
              << std::endl;
  }
}

class RectFullSpaceHMatrixOperator final : public ElasticOperator {
 public:
  RectFullSpaceHMatrixOperator(
      const Mesh& mesh, const SolidMatrixProperties& properties,
      const ElasticOperatorConfig& config)
      : shear_only_sources_(config.shear_only_sources),
        has_mean_stress_(config.need_mean_stress),
        traction_(makeCompressedOperator(
            std::make_shared<RectangleTractionProvider>(mesh, properties),
            mesh, properties, config, "fault-traction")) {
    if (has_mean_stress_) {
      mean_stress_ = std::make_unique<CompressedOperator>(
          makeCompressedOperator(
              std::make_shared<RectangleMeanStressProvider>(
                  mesh, properties.getYoungModulus(),
                  properties.getPoissonRatio(), /*receiver_offset=*/0.0,
                  /*receiver_size_scale=*/0.0),
              mesh, properties, config, "fault-mean-stress"));
    }
    std::cout << "Rectangular H-matrix "
              << (traction_.statistics().loaded_from_storage ? "loaded" :
                                                              "constructed")
              << ": "
              << traction_.rows() << " x " << traction_.columns()
              << ", storage ratio=" << traction_.statistics().storageRatio()
              << (traction_.statistics().loaded_from_storage
                      ? ", load seconds="
                      : ", build seconds=")
              << traction_.statistics().construction_seconds;
    if (traction_.statistics().distribution_ranks > 1) {
      std::cout << ", ranks=" << traction_.statistics().distribution_ranks
                << ", local blocks="
                << traction_.statistics().local_terminal_blocks << "/"
                << traction_.statistics().terminal_blocks
                << ", local scalars="
                << traction_.statistics().local_stored_scalars
                << ", load imbalance="
                << traction_.statistics().loadImbalance();
    }
    std::cout << std::endl;
    exportAndPlotStructure(traction_, config, "fault-traction",
                           "Fault traction");
    if (mean_stress_) {
      std::cout << "Mean-stress H-matrix "
                << (mean_stress_->statistics().loaded_from_storage
                        ? "loaded"
                        : "constructed")
                << ": "
                << mean_stress_->rows() << " x "
                << mean_stress_->columns() << ", storage ratio="
                << mean_stress_->statistics().storageRatio() << std::endl;
      exportAndPlotStructure(*mean_stress_, config, "fault-mean-stress",
                             "Fault mean stress");
    }
  }

  void multiplyInto(const arma::vec& dds, arma::vec& result,
                    ElasticMultiplyProfile* profile) const override {
    multiplyArmaInto(traction_, dds, result, shear_only_sources_, profile);
  }

  bool hasMeanStress() const override { return has_mean_stress_; }

  arma::vec multiplyMeanStress(const arma::vec& dds) const override {
    if (!mean_stress_) {
      throw std::runtime_error(
          "H-matrix elastic operator was not built with mean stress.");
    }
    if (shear_only_sources_) {
      arma::vec result;
      multiplyArmaInto(*mean_stress_, dds, result,
                       /*zero_normal_source_component=*/true,
                       /*profile=*/nullptr);
      return result;
    }
    arma::vec result;
    multiplyArmaInto(*mean_stress_, dds, result,
                     /*zero_normal_source_component=*/false,
                     /*profile=*/nullptr);
    return result;
  }

 private:
  bool shear_only_sources_{false};
  bool has_mean_stress_{false};
  CompressedOperator traction_;
  std::unique_ptr<CompressedOperator> mean_stress_;
};

class TriangleHMatrixOperator final : public ElasticOperator {
 public:
  TriangleHMatrixOperator(const Mesh& mesh,
                          const SolidMatrixProperties& properties,
                          const ElasticOperatorConfig& config)
      : shear_only_sources_(config.shear_only_sources),
        has_mean_stress_(config.need_mean_stress),
        traction_(makeCompressedOperator(
            std::make_shared<TriangleTractionProvider>(
                mesh, properties.getYoungModulus(),
                properties.getPoissonRatio()),
            mesh, properties, config, "fault-traction")) {
    if (has_mean_stress_) {
      mean_stress_ = std::make_unique<CompressedOperator>(
          makeCompressedOperator(
              std::make_shared<TriangleMeanStressProvider>(
                  mesh, properties.getYoungModulus(),
                  properties.getPoissonRatio(), /*receiver_offset=*/0.0),
              mesh, properties, config, "fault-mean-stress"));
    }
    std::cout << "Triangle "
              << (mesh.usesHalfSpaceKernel() ? "half-space" : "full-space")
              << " H-matrix "
              << (traction_.statistics().loaded_from_storage ? "loaded" :
                                                              "constructed")
              << ": " << traction_.rows() << " x "
              << traction_.columns() << ", storage ratio="
              << traction_.statistics().storageRatio()
              << (traction_.statistics().loaded_from_storage
                      ? ", load seconds="
                      : ", build seconds=")
              << traction_.statistics().construction_seconds;
    if (traction_.statistics().distribution_ranks > 1) {
      std::cout << ", ranks=" << traction_.statistics().distribution_ranks
                << ", local blocks="
                << traction_.statistics().local_terminal_blocks << "/"
                << traction_.statistics().terminal_blocks
                << ", local scalars="
                << traction_.statistics().local_stored_scalars
                << ", load imbalance="
                << traction_.statistics().loadImbalance();
    }
    std::cout << std::endl;
    exportAndPlotStructure(traction_, config, "fault-traction",
                           "Fault traction");
    if (mean_stress_) {
      exportAndPlotStructure(*mean_stress_, config, "fault-mean-stress",
                             "Fault mean stress");
    }
  }

  void multiplyInto(const arma::vec& dds, arma::vec& result,
                    ElasticMultiplyProfile* profile) const override {
    multiplyArmaInto(traction_, dds, result, shear_only_sources_, profile);
  }

  bool hasMeanStress() const override { return has_mean_stress_; }

  arma::vec multiplyMeanStress(const arma::vec& dds) const override {
    if (!mean_stress_) {
      throw std::runtime_error(
          "Triangle H-matrix operator was not built with mean stress.");
    }
    if (shear_only_sources_) {
      arma::vec result;
      multiplyArmaInto(*mean_stress_, dds, result,
                       /*zero_normal_source_component=*/true,
                       /*profile=*/nullptr);
      return result;
    }
    arma::vec result;
    multiplyArmaInto(*mean_stress_, dds, result,
                     /*zero_normal_source_component=*/false,
                     /*profile=*/nullptr);
    return result;
  }

 private:
  bool shear_only_sources_{false};
  bool has_mean_stress_{false};
  CompressedOperator traction_;
  std::unique_ptr<CompressedOperator> mean_stress_;
};

}  // namespace

std::unique_ptr<ElasticOperator> MakeHMatrixElasticOperator(
    const Mesh& mesh, const SolidMatrixProperties& solid_properties,
    const ElasticOperatorConfig& config) {
  if (mesh.getElementType() == MeshElementType::Rectangle &&
      mesh.getElasticKernelDomain() == ElasticKernelDomain::FullSpace) {
    return std::make_unique<RectFullSpaceHMatrixOperator>(
        mesh, solid_properties, config);
  }
  if (mesh.getElementType() == MeshElementType::Triangle) {
    return std::make_unique<TriangleHMatrixOperator>(
        mesh, solid_properties, config);
  }
  if (mesh.getElementType() == MeshElementType::Rectangle) {
    throw std::runtime_error(
        "The H-matrix backend does not have a rectangular half-space "
        "kernel.");
  }
  throw std::runtime_error(
      "The H-matrix backend received an unsupported mesh type.");
}

}  // namespace EQSim
