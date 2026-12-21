#include "Output/ExportBackgroundStress.h"
#include "Output/JsonFile.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceTractionKernelP0.h"
#include "ElasticKernelsP0/TriCommon/TriangleElasticKernelP0.h"
#include "HMatrix/CompressedOperator.h"
#include "Parallel/MpiContext.h"

namespace EQSim {
namespace {

using json = nlohmann::json;
using hierarchical::BuildOptions;
using hierarchical::CompressedOperator;
using hierarchical::InteractionProvider;
using hierarchical::SupportBox;
using Vec3 = std::array<double, 3>;
using Stress6 = std::array<double, 6>;

Vec3 toVec3(const arma::vec& value) {
  return {value[0], value[1], value[2]};
}

double dot(const Vec3& first, const Vec3& second) {
  return first[0] * second[0] + first[1] * second[1] +
         first[2] * second[2];
}

Vec3 add(const Vec3& first, const Vec3& second) {
  return {first[0] + second[0], first[1] + second[1],
          first[2] + second[2]};
}

Vec3 subtract(const Vec3& first, const Vec3& second) {
  return {first[0] - second[0], first[1] - second[1],
          first[2] - second[2]};
}

Vec3 scale(const Vec3& value, double factor) {
  return {factor * value[0], factor * value[1], factor * value[2]};
}

std::vector<SupportBox> elementSupportBoxes(const Mesh& mesh,
                                            const Vec3& translation = {}) {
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
        const double coordinate = coordinates(node, axis) + translation[axis];
        box.lower[axis] = std::min(box.lower[axis], coordinate);
        box.upper[axis] = std::max(box.upper[axis], coordinate);
      }
    }
    boxes[element] = box;
  }
  return boxes;
}

struct ElementFrame {
  Vec3 centroid;
  Vec3 s1;
  Vec3 s2;
  Vec3 normal;
  double half_length{0.0};
  double half_width{0.0};
};

std::vector<ElementFrame> elementFrames(const Mesh& mesh,
                                        const Vec3& translation = {}) {
  std::vector<ElementFrame> result;
  result.reserve(mesh.getNumberOfElts());
  for (arma::uword i = 0; i < mesh.getNumberOfElts(); ++i) {
    const ElementData element = mesh.getElementData(i);
    result.push_back(
        {add(toVec3(element.getCentroidElt()), translation),
         toVec3(element.getS1()), toVec3(element.getS2()),
         toVec3(element.getN()), element.getA(), element.getB()});
  }
  return result;
}

Vec3 projectStressToTraction(const Stress6& stress,
                             const ElementFrame& receiver) {
  const Vec3 global{
      stress[0] * receiver.normal[0] +
          stress[3] * receiver.normal[1] +
          stress[4] * receiver.normal[2],
      stress[3] * receiver.normal[0] +
          stress[1] * receiver.normal[1] +
          stress[5] * receiver.normal[2],
      stress[4] * receiver.normal[0] +
          stress[5] * receiver.normal[1] +
          stress[2] * receiver.normal[2]};
  return {dot(receiver.s1, global), dot(receiver.s2, global),
          dot(receiver.normal, global)};
}

class MeshTractionProvider final : public InteractionProvider {
 public:
  MeshTractionProvider(const Mesh& fault_mesh,
                       const Mesh& observation_mesh, double young_modulus,
                       double poisson_ratio)
      : source_type_(fault_mesh.getElementType()),
        poisson_ratio_(poisson_ratio),
        shear_modulus_(young_modulus /
                       (2.0 * (1.0 + poisson_ratio))) {
    if (fault_mesh.getElementType() != observation_mesh.getElementType()) {
      throw std::invalid_argument(
          "Fault and observation meshes must use the same element type.");
    }
    const Vec3 receiver_translation =
        scale(toVec3(fault_mesh.getElementData(0).getN()), 1.0e-3);
    sources_ = elementFrames(fault_mesh);
    receivers_ =
        elementFrames(observation_mesh, receiver_translation);
    source_supports_ = elementSupportBoxes(fault_mesh);
    receiver_supports_ =
        elementSupportBoxes(observation_mesh, receiver_translation);

    if (source_type_ == MeshElementType::Triangle) {
      triangle_kernel_ = std::make_shared<TriangleElasticKernelP0>(
          fault_mesh, young_modulus, poisson_ratio);
    } else if (fault_mesh.getElasticKernelDomain() !=
               ElasticKernelDomain::FullSpace) {
      throw std::invalid_argument(
          "Rectangular background-stress export requires a full-space "
          "kernel.");
    }
  }

  std::size_t receiverCount() const override { return receivers_.size(); }
  std::size_t sourceCount() const override { return sources_.size(); }
  std::size_t receiverComponents() const override { return 3; }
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
    if (source_type_ == MeshElementType::Triangle) {
      fillTriangles(receivers, sources, values);
    } else {
      fillRectangles(receivers, sources, values);
    }
  }

 private:
  void fillRectangles(const std::vector<std::size_t>& receiver_ids,
                      const std::vector<std::size_t>& source_ids,
                      std::vector<double>& values) const {
    const std::size_t columns = 3 * source_ids.size();
    values.assign(3 * receiver_ids.size() * columns, 0.0);
    for (std::size_t source_position = 0;
         source_position < source_ids.size(); ++source_position) {
      const ElementFrame& source = sources_.at(source_ids[source_position]);
      for (std::size_t receiver_position = 0;
           receiver_position < receiver_ids.size(); ++receiver_position) {
        const ElementFrame& receiver =
            receivers_.at(receiver_ids[receiver_position]);
        const Vec3 relative = subtract(receiver.centroid, source.centroid);
        const Vec3 relative_local{
            dot(relative, source.s1), dot(relative, source.s2),
            dot(relative, source.normal)};
        const Vec3 s1_local{
            dot(receiver.s1, source.s1), dot(receiver.s1, source.s2),
            dot(receiver.s1, source.normal)};
        const Vec3 s2_local{
            dot(receiver.s2, source.s1), dot(receiver.s2, source.s2),
            dot(receiver.s2, source.normal)};
        const Vec3 normal_local{
            dot(receiver.normal, source.s1),
            dot(receiver.normal, source.s2),
            dot(receiver.normal, source.normal)};
        const RectTractionBlock block = TractionBlockDueToDDsOnSingleEltP0(
            source.half_length, source.half_width, relative_local,
            s1_local, s2_local, normal_local, poisson_ratio_,
            shear_modulus_);
        for (std::size_t receiver_component = 0; receiver_component < 3;
             ++receiver_component) {
          const std::size_t row =
              3 * receiver_position + receiver_component;
          for (std::size_t source_component = 0; source_component < 3;
               ++source_component) {
            values[row * columns + 3 * source_position +
                   source_component] =
                block[3 * receiver_component + source_component];
          }
        }
      }
    }
  }

  void fillTriangles(const std::vector<std::size_t>& receiver_ids,
                     const std::vector<std::size_t>& source_ids,
                     std::vector<double>& values) const {
    const std::size_t columns = 3 * source_ids.size();
    values.assign(3 * receiver_ids.size() * columns, 0.0);
    std::vector<Vec3> observation_points(receiver_ids.size());
    for (std::size_t i = 0; i < receiver_ids.size(); ++i) {
      observation_points[i] = receivers_.at(receiver_ids[i]).centroid;
    }
    for (std::size_t source_position = 0;
         source_position < source_ids.size(); ++source_position) {
      for (std::size_t source_component = 0; source_component < 3;
           ++source_component) {
        const auto stresses =
            triangle_kernel_->stressBlocksAtPointsForSourceMode(
                observation_points,
                static_cast<arma::uword>(source_ids[source_position]),
                source_component);
        for (std::size_t receiver_position = 0;
             receiver_position < receiver_ids.size(); ++receiver_position) {
          const Vec3 traction = projectStressToTraction(
              stresses[receiver_position],
              receivers_.at(receiver_ids[receiver_position]));
          for (std::size_t receiver_component = 0;
               receiver_component < 3; ++receiver_component) {
            const std::size_t row =
                3 * receiver_position + receiver_component;
            values[row * columns + 3 * source_position +
                   source_component] = -traction[receiver_component];
          }
        }
      }
    }
  }

  MeshElementType source_type_{MeshElementType::Unknown};
  std::vector<ElementFrame> sources_;
  std::vector<ElementFrame> receivers_;
  std::vector<SupportBox> source_supports_;
  std::vector<SupportBox> receiver_supports_;
  double poisson_ratio_{0.25};
  double shear_modulus_{0.0};
  std::shared_ptr<TriangleElasticKernelP0> triangle_kernel_;
};

}  // namespace

struct ExportBackgroundStress::Impl {
  Mesh observation_mesh;
  CompressedOperator matrix;

  Impl(const Mesh& fault_mesh, const Mesh& observation, double young_modulus,
       double poisson_ratio, std::size_t leaf_size, double eta,
       double eps_aca, int n_threads)
      : observation_mesh(observation),
        matrix(
            std::make_shared<MeshTractionProvider>(
                fault_mesh, observation, young_modulus, poisson_ratio),
            BuildOptions{leaf_size, eta, eps_aca, 0, n_threads,
                         "observation-traction"}) {}

  arma::vec multiply(const arma::vec& source) const {
    arma::vec result(matrix.rows());
    matrix.multiplyInto(source.memptr(), source.n_elem, result.memptr(),
                        result.n_elem);
    return result;
  }

  void computeAndExport(const std::vector<double>& slip,
                        const std::string& filename, double current_time) {
    std::vector<double> traction(matrix.rows());
    matrix.multiplyInto(slip.data(), slip.size(), traction.data(),
                        traction.size());
    const arma::uword receiver_count =
        observation_mesh.getNumberOfElts();
    if (traction.size() !=
        static_cast<std::size_t>(3 * receiver_count)) {
      throw std::runtime_error(
          "Off-fault traction size mismatch during export.");
    }

    // All ranks participate in the matvec. Only root constructs the JSON.
    if (!parallel::MpiContext::isRoot()) return;
    json shear_traction_1 = json::array();
    json shear_traction_2 = json::array();
    json normal_traction = json::array();
    for (arma::uword i = 0; i < receiver_count; ++i) {
      shear_traction_1[i] = traction[3 * i];
      shear_traction_2[i] = traction[3 * i + 1];
      normal_traction[i] = traction[3 * i + 2];
    }

    const arma::mat& coordinates = observation_mesh.getCoordinates();
    const arma::imat& connectivity =
        observation_mesh.getNodesConnettivity();
    json coordinates_json = json::array();
    for (arma::uword i = 0; i < coordinates.n_rows; ++i) {
      coordinates_json[i] = {
          coordinates(i, 0), coordinates(i, 1), coordinates(i, 2)};
    }
    json connectivity_json = json::array();
    for (arma::uword element = 0; element < connectivity.n_rows;
         ++element) {
      json row = json::array();
      for (arma::uword local_node = 0;
           local_node < observation_mesh.getNodesPerElement();
           ++local_node) {
        row.push_back(connectivity(element, local_node));
      }
      connectivity_json[element] = row;
    }
    const json mesh_json = {
        {"Interpolation order", observation_mesh.getInterpolationOrder()},
        {"Problem", observation_mesh.getProblemTag()},
        {"Kernel domain", observation_mesh.getKernelDomainTag()},
        {"Node coordinates", coordinates_json},
        {"Connectivity Nodes", connectivity_json}};
    const json output = {
        {"Current Time", current_time},
        {"Observation Mesh", mesh_json},
        {"ShearTraction1", shear_traction_1},
        {"ShearTraction2", shear_traction_2},
        {"NormalTraction", normal_traction},
        {"Tau1", shear_traction_1},
        {"Tau2", shear_traction_2},
        {"SigmaN", normal_traction}};

    WriteJsonFile(filename, output);
  }
};

ExportBackgroundStress::ExportBackgroundStress(
    const Mesh& fault_mesh, const Mesh& observation_mesh, double E,
    double nu, std::size_t leaf_size, double eta, double eps_aca,
    int n_threads)
    : impl_(std::make_unique<Impl>(
          fault_mesh, observation_mesh, E, nu, leaf_size, eta, eps_aca,
          n_threads)) {}

ExportBackgroundStress::~ExportBackgroundStress() = default;

void ExportBackgroundStress::ComputeAndExport(
    const std::vector<double>& slip, const std::string& filename,
    double current_time) {
  impl_->computeAndExport(slip, filename, current_time);
}

arma::vec ExportBackgroundStress::multiply(const arma::vec& source) const {
  return impl_->multiply(source);
}

}  // namespace EQSim
