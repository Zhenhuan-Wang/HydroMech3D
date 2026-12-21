#include "Output/OffFaultTensorPostprocessor.h"
#include "Input/InputKeywords.h"

#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDxP0.h"
#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDyP0.h"
#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDzP0.h"
#include "ElasticKernelsP0/TriFullSpace/TriangleDislocationFullSpace.h"
#include "ElasticKernelsP0/TriHalfSpace/TriangleDislocationHalfSpace.h"
#include "HMatrix/CompressedOperator.h"
#include "Mesh/Mesh.h"

#include <nlohmann/json.hpp>
#ifdef USE_NETCDF
#include <netcdf>
#endif

#include <armadillo>

#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace EQSim {

namespace {

using json = nlohmann::json;
using Tensor6 = std::array<double, 6>;
using Vec3 = std::array<double, 3>;
using Mat3Cols = std::array<Vec3, 3>;

struct SimulationInput {
  json document;
  Mesh fault_mesh;
  double young_modulus{0.0};
  double poisson_ratio{0.0};
  std::string base_name;
};

struct SlipFrame {
  double time{0.0};
  std::vector<double> slip;
};

struct TensorFrames {
  std::vector<double> times;
  arma::mat observation_points;
  std::vector<double> stress;
  std::vector<double> strain;
  std::size_t frame_count{0};
  std::size_t observation_count{0};
};

struct RectSourceCache {
  Vec3 centroid{};
  Vec3 s1{};
  Vec3 s2{};
  Vec3 n{};
  double a{0.0};
  double b{0.0};
};

double Dot(const Vec3 &a, const Vec3 &b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Vec3 Cross(const Vec3 &a, const Vec3 &b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}

double Norm(const Vec3 &v) { return std::sqrt(Dot(v, v)); }

Vec3 Normalize(const Vec3 &v, const char *what) {
  const double n = Norm(v);
  if (n <= 0.0) {
    std::ostringstream oss;
    oss << "Cannot normalize degenerate vector for " << what;
    throw std::runtime_error(oss.str());
  }
  return {v[0] / n, v[1] / n, v[2] / n};
}

Vec3 ToVec3(const arma::vec &v) { return {v[0], v[1], v[2]}; }

Vec3 ToVec3(const arma::rowvec &v) { return {v[0], v[1], v[2]}; }

Vec3 Subtract(const Vec3 &a, const Vec3 &b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

Tensor6 RotateLocalTensorToGlobal(const Tensor6 &local_tensor,
                                  const Vec3 &s1, const Vec3 &s2,
                                  const Vec3 &n) {
  const Mat3Cols basis{s1, s2, n};
  auto component = [&](std::size_t row, std::size_t column) {
    if (row == column) {
      return local_tensor[row];
    }
    if (row > column) {
      std::swap(row, column);
    }
    return local_tensor[row == 0 ? column + 2 : 5];
  };
  auto rotated = [&](std::size_t row, std::size_t column) {
    double value = 0.0;
    for (std::size_t local_row = 0; local_row < 3; ++local_row) {
      for (std::size_t local_column = 0; local_column < 3;
           ++local_column) {
        value += basis[local_row][row] *
                 component(local_row, local_column) *
                 basis[local_column][column];
      }
    }
    return value;
  };
  return {rotated(0, 0), rotated(1, 1), rotated(2, 2),
          rotated(0, 1), rotated(0, 2), rotated(1, 2)};
}

void AddScaledTensor(Tensor6 &target, const Tensor6 &value, double scale) {
  for (std::size_t i = 0; i < target.size(); ++i) {
    target[i] += scale * value[i];
  }
}

std::vector<RectSourceCache> BuildRectSourceCache(const Mesh &fault_mesh) {
  std::vector<RectSourceCache> sources;
  sources.reserve(fault_mesh.getNumberOfElts());
  for (arma::uword i = 0; i < fault_mesh.getNumberOfElts(); ++i) {
    const ElementData element = fault_mesh.getElementData(i);
    sources.push_back(RectSourceCache{ToVec3(element.getCentroidElt()),
                                      ToVec3(element.getS1()),
                                      ToVec3(element.getS2()),
                                      ToVec3(element.getN()),
                                      element.getA(),
                                      element.getB()});
  }
  return sources;
}

Tensor6 RectStressBlockAtPoint(const RectSourceCache &source,
                               const Vec3 &observation_point,
                               std::size_t source_mode,
                               double poisson_ratio,
                               double shear_modulus) {
  const Vec3 relative = Subtract(observation_point, source.centroid);
  const double x_local = Dot(relative, source.s1);
  const double y_local = Dot(relative, source.s2);
  const double z_local = Dot(relative, source.n);
  Tensor6 local_tensor;
  if (source_mode == 0) {
    local_tensor = StressTensorDueToDDxOnSingleEltP0Components(
        source.a, source.b, x_local, y_local, z_local, poisson_ratio,
        shear_modulus);
  } else if (source_mode == 1) {
    local_tensor = StressTensorDueToDDyOnSingleEltP0Components(
        source.a, source.b, x_local, y_local, z_local, poisson_ratio,
        shear_modulus);
  } else if (source_mode == 2) {
    local_tensor = StressTensorDueToDDzOnSingleEltP0Components(
        source.a, source.b, x_local, y_local, z_local, poisson_ratio,
        shear_modulus);
  } else {
    throw std::runtime_error("Invalid rectangular source mode.");
  }
  return RotateLocalTensorToGlobal(local_tensor, source.s1, source.s2, source.n);
}

Tensor6 StressToStrain(const Tensor6 &stress, double young_modulus,
                       double poisson_ratio) {
  const double trace = stress[0] + stress[1] + stress[2];
  Tensor6 strain{};
  strain[0] = (stress[0] - poisson_ratio * (trace - stress[0])) /
              young_modulus;
  strain[1] = (stress[1] - poisson_ratio * (trace - stress[1])) /
              young_modulus;
  strain[2] = (stress[2] - poisson_ratio * (trace - stress[2])) /
              young_modulus;
  const double shear_compliance = (1.0 + poisson_ratio) / young_modulus;
  strain[3] = shear_compliance * stress[3];
  strain[4] = shear_compliance * stress[4];
  strain[5] = shear_compliance * stress[5];
  return strain;
}

std::string Lower(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return value;
}

bool EndsWith(const std::string &value, const std::string &suffix) {
  return value.size() >= suffix.size() &&
         value.compare(value.size() - suffix.size(), suffix.size(), suffix) ==
             0;
}

std::filesystem::path FindInputFile(const std::filesystem::path &results_path) {
  std::vector<std::filesystem::path> candidates;
  for (const auto &entry : std::filesystem::directory_iterator(results_path)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    const std::string name = entry.path().filename().string();
    if (EndsWith(name, "-in.json")) {
      candidates.push_back(entry.path());
    }
  }
  if (candidates.empty()) {
    throw std::runtime_error(
        "Could not find a copied *-in.json file in the result folder; pass "
        "--input explicitly.");
  }
  if (candidates.size() > 1) {
    throw std::runtime_error(
        "Found more than one *-in.json file in the result folder; pass "
        "--input explicitly.");
  }
  return candidates.front();
}

json LoadJsonFile(const std::filesystem::path &path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("Could not open JSON file: " + path.string());
  }
  json document;
  input >> document;
  return document;
}

std::string GetStringIfPresent(const json &j,
                               const std::vector<std::string> &keys) {
  for (const auto &key : keys) {
    if (j.count(key) == 1 && j[key].is_string()) {
      return j[key].get<std::string>();
    }
  }
  return "";
}

MeshElementType MeshTypeFromJson(const json &mesh_json,
                                 arma::uword nodes_per_element) {
  const std::string problem = NormalizeMeshProblemToken(GetStringIfPresent(
      mesh_json, {"Problem", "problem", "Problem type", "Problem tag",
                  "Element type", "Mesh type"}));
  if (!problem.empty()) {
    if (problem.find("tri") != std::string::npos) {
      return MeshElementType::Triangle;
    }
    if (problem.find("rect") != std::string::npos ||
        problem.find("quad") != std::string::npos) {
      return MeshElementType::Rectangle;
    }
  }
  return nodes_per_element == 3 ? MeshElementType::Triangle
                                : MeshElementType::Rectangle;
}

ElasticKernelDomain KernelDomainFromJson(const json &mesh_json) {
  std::string token =
      Lower(GetStringIfPresent(mesh_json, {"Kernel domain", "kernel domain",
                                           "Kernel Domain",
                                           "Elastic kernel domain",
                                           "elastic kernel domain", "Domain",
                                           "domain", "Problem", "problem"}));
  if (token.find("half") != std::string::npos) {
    return ElasticKernelDomain::HalfSpace;
  }
  return ElasticKernelDomain::FullSpace;
}

Mesh LoadMeshFromJson(json mesh_json) {
  if (mesh_json.count("Mesh") == 1) {
    mesh_json = mesh_json["Mesh"];
  }
  if (mesh_json.count("Node coordinates") != 1 ||
      mesh_json.count("Connectivity Nodes") != 1 ||
      mesh_json.count("Interpolation order") != 1) {
    throw std::runtime_error(
        "Mesh JSON must contain Node coordinates, Connectivity Nodes, and "
        "Interpolation order.");
  }

  const arma::uword node_count = mesh_json["Node coordinates"].size();
  const arma::uword element_count = mesh_json["Connectivity Nodes"].size();
  const arma::uword nodes_per_element =
      mesh_json["Connectivity Nodes"].at(0).size();
  if (nodes_per_element != 3 && nodes_per_element != 4) {
    throw std::runtime_error(
        "Observation/source mesh connectivity must have 3 or 4 nodes per "
        "element.");
  }

  arma::mat coordinates(node_count, 3, arma::fill::zeros);
  for (arma::uword i = 0; i < node_count; ++i) {
    if (!mesh_json["Node coordinates"][i].is_array() ||
        mesh_json["Node coordinates"][i].size() != 3) {
      throw std::runtime_error("Each node coordinate row must have 3 values.");
    }
    for (arma::uword j = 0; j < 3; ++j) {
      coordinates(i, j) = mesh_json["Node coordinates"][i][j].get<double>();
    }
  }

  arma::imat connectivity(element_count, nodes_per_element, arma::fill::zeros);
  for (arma::uword i = 0; i < element_count; ++i) {
    if (!mesh_json["Connectivity Nodes"][i].is_array() ||
        mesh_json["Connectivity Nodes"][i].size() != nodes_per_element) {
      throw std::runtime_error(
          "All mesh connectivity rows must have the same width.");
    }
    for (arma::uword j = 0; j < nodes_per_element; ++j) {
      const int node_index =
          mesh_json["Connectivity Nodes"][i][j].get<int>();
      if (node_index < 0 ||
          static_cast<arma::uword>(node_index) >= node_count) {
        throw std::runtime_error("Mesh connectivity index is out of bounds.");
      }
      connectivity(i, j) = node_index;
    }
  }

  arma::uword interpolation_order =
      mesh_json["Interpolation order"].get<arma::uword>();
  return Mesh(coordinates, connectivity, interpolation_order,
              MeshTypeFromJson(mesh_json, nodes_per_element),
              KernelDomainFromJson(mesh_json));
}

SimulationInput LoadSimulationInput(const OffFaultTensorPostprocessorOptions &o) {
  const std::filesystem::path input_file =
      o.input_file.empty() ? FindInputFile(o.results_path) : o.input_file;
  json document = LoadJsonFile(input_file);
  if (document.count("Mesh") != 1) {
    throw std::runtime_error("Input JSON does not contain a Mesh object.");
  }
  if (document.count("Model parameters") != 1 ||
      document["Model parameters"].count("Rock properties") != 1) {
    throw std::runtime_error(
        "Input JSON does not contain Model parameters / Rock properties.");
  }

  const json &rock = document["Model parameters"]["Rock properties"];
  SimulationInput input;
  input.document = document;
  input.fault_mesh = LoadMeshFromJson(document["Mesh"]);
  input.young_modulus = rock.at("Young's modulus").get<double>();
  input.poisson_ratio = rock.at("Poisson's ratio").get<double>();
  input.base_name = document.at("Base name").get<std::string>();
  return input;
}

std::filesystem::path FindFinalSolutionJson(
    const std::filesystem::path &results_path) {
  const std::filesystem::path output_json = results_path / "output_json";
  if (!std::filesystem::exists(output_json)) {
    throw std::runtime_error("No output_json directory found in result folder.");
  }

  std::filesystem::path best_path;
  double best_time = -std::numeric_limits<double>::infinity();
  for (const auto &entry : std::filesystem::directory_iterator(output_json)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    const std::string name = entry.path().filename().string();
    if (name.find("Solution_at_time_") == std::string::npos ||
        !EndsWith(name, ".json")) {
      continue;
    }
    json solution = LoadJsonFile(entry.path());
    const double time = solution.value("Current Time", 0.0);
    if (best_path.empty() || time > best_time) {
      best_path = entry.path();
      best_time = time;
    }
  }
  if (best_path.empty()) {
    throw std::runtime_error("No *Solution_at_time_*.json file found.");
  }
  return best_path;
}

std::vector<double> CombineSlipComponents(const json &solution,
                                          arma::uword element_count) {
  const json &slip1 = solution.at("Slip1");
  const json &slip2 = solution.at("Slip2");
  const json *opening = nullptr;
  if (solution.count("Cumul. increment of opening") == 1) {
    opening = &solution["Cumul. increment of opening"];
  }
  std::vector<double> slip(3 * element_count, 0.0);
  if (slip1.size() != element_count || slip2.size() != element_count ||
      (opening != nullptr && opening->size() != element_count)) {
    throw std::runtime_error(
        "Solution slip arrays do not match source mesh element count.");
  }
  for (arma::uword i = 0; i < element_count; ++i) {
    slip[3 * i + 0] = slip1[i].get<double>();
    slip[3 * i + 1] = slip2[i].get<double>();
    slip[3 * i + 2] = opening == nullptr ? 0.0 : (*opening)[i].get<double>();
  }
  return slip;
}

std::vector<SlipFrame> ReadSlipFramesFromFinalJson(
    const std::filesystem::path &results_path, arma::uword element_count) {
  const std::filesystem::path solution_path = FindFinalSolutionJson(results_path);
  json solution = LoadJsonFile(solution_path);
  return {{solution.value("Current Time", 0.0),
           CombineSlipComponents(solution, element_count)}};
}

#ifdef USE_NETCDF
std::vector<double> ReadNcVector(netCDF::NcVar &var) {
  const auto dims = var.getDims();
  if (dims.size() != 1) {
    throw std::runtime_error("Expected a one-dimensional NetCDF variable.");
  }
  std::vector<double> values(dims[0].getSize(), 0.0);
  var.getVar(values.data());
  return values;
}

std::vector<double> ReadNcRow(netCDF::NcVar &var, std::size_t row,
                              std::size_t element_count) {
  std::vector<double> values(element_count, 0.0);
  var.getVar({row, 0}, {1, element_count}, values.data());
  return values;
}

std::size_t SelectNetCDFIndex(const std::vector<double> &times,
                              const std::string &selection) {
  if (times.empty()) {
    throw std::runtime_error("NetCDF output contains no time samples.");
  }
  if (selection == "final") {
    return times.size() - 1;
  }
  if (selection.rfind("index:", 0) == 0) {
    const auto index = static_cast<std::size_t>(
        std::stoull(selection.substr(std::string("index:").size())));
    if (index >= times.size()) {
      throw std::runtime_error("Requested time index is outside NetCDF range.");
    }
    return index;
  }
  if (selection.rfind("time:", 0) == 0) {
    const double requested =
        std::stod(selection.substr(std::string("time:").size()));
    std::size_t best = 0;
    double best_distance = std::abs(times[0] - requested);
    for (std::size_t i = 1; i < times.size(); ++i) {
      const double distance = std::abs(times[i] - requested);
      if (distance < best_distance) {
        best = i;
        best_distance = distance;
      }
    }
    return best;
  }
  throw std::runtime_error(
      "Unsupported --time selection. Use final, all, index:N, or time:T.");
}

std::vector<SlipFrame> ReadSlipFramesFromNetCDF(
    const std::filesystem::path &nc_path, const std::string &time_selection,
    arma::uword element_count) {
  netCDF::NcFile file(nc_path.string(), netCDF::NcFile::read);
  netCDF::NcVar time_var = file.getVar("time");
  netCDF::NcVar slip1_var = file.getVar("slip1");
  netCDF::NcVar slip2_var = file.getVar("slip2");
  netCDF::NcVar opening_var = file.getVar("cumulIncrementOfOpening");
  if (time_var.isNull() || slip1_var.isNull() || slip2_var.isNull()) {
    throw std::runtime_error(
        "NetCDF output must contain time, slip1, and slip2 variables.");
  }

  const std::vector<double> times = ReadNcVector(time_var);
  std::vector<std::size_t> indices;
  if (time_selection == "all") {
    indices.resize(times.size());
    for (std::size_t i = 0; i < times.size(); ++i) {
      indices[i] = i;
    }
  } else {
    indices.push_back(SelectNetCDFIndex(times, time_selection));
  }

  std::vector<SlipFrame> frames;
  frames.reserve(indices.size());
  for (std::size_t index : indices) {
    std::vector<double> slip1 = ReadNcRow(slip1_var, index, element_count);
    std::vector<double> slip2 = ReadNcRow(slip2_var, index, element_count);
    std::vector<double> opening(element_count, 0.0);
    if (!opening_var.isNull()) {
      opening = ReadNcRow(opening_var, index, element_count);
    }
    SlipFrame frame;
    frame.time = times[index];
    frame.slip.resize(3 * element_count, 0.0);
    for (arma::uword i = 0; i < element_count; ++i) {
      frame.slip[3 * i + 0] = slip1[i];
      frame.slip[3 * i + 1] = slip2[i];
      frame.slip[3 * i + 2] = opening[i];
    }
    frames.push_back(std::move(frame));
  }
  return frames;
}
#endif

std::vector<SlipFrame> ReadSlipFrames(
    const OffFaultTensorPostprocessorOptions &options,
    const SimulationInput &input) {
  if (options.time_selection != "final") {
#ifndef USE_NETCDF
    throw std::runtime_error(
        "Only --time final is available without a USE_NETCDF build.");
#endif
  }
#ifdef USE_NETCDF
  const std::filesystem::path nc_path =
      options.results_path / "output_nc" / (input.base_name + ".nc");
  if (std::filesystem::exists(nc_path)) {
    return ReadSlipFramesFromNetCDF(nc_path, options.time_selection,
                                    input.fault_mesh.getNumberOfElts());
  }
  if (options.time_selection != "final") {
    throw std::runtime_error("Requested non-final time selection, but no "
                             "NetCDF output file was found: " +
                             nc_path.string());
  }
#endif
  return ReadSlipFramesFromFinalJson(options.results_path,
                                     input.fault_mesh.getNumberOfElts());
}

struct TriangleSourceCache {
  Vec3 p1{};
  Vec3 p2{};
  Vec3 p3{};
  Mat3Cols source_modes_pyquake{};
};

TriangleSourceCache BuildTriangleSourceCache(const Mesh &mesh,
                                             arma::uword element_id) {
  const arma::imat connectivity = mesh.getNodesConnettivity();
  const arma::mat coordinates = mesh.getCoordinates();
  const ElementData element_data = mesh.getElementData(element_id);

  TriangleSourceCache cache;
  const arma::uword n0 = static_cast<arma::uword>(connectivity(element_id, 0));
  const arma::uword n1 = static_cast<arma::uword>(connectivity(element_id, 1));
  const arma::uword n2 = static_cast<arma::uword>(connectivity(element_id, 2));
  cache.p1 = {coordinates(n0, 0), coordinates(n0, 1), coordinates(n0, 2)};
  cache.p2 = {coordinates(n1, 0), coordinates(n1, 1), coordinates(n1, 2)};
  cache.p3 = {coordinates(n2, 0), coordinates(n2, 1), coordinates(n2, 2)};

  const Vec3 kernel_normal =
      Normalize(Cross(Subtract(cache.p2, cache.p1),
                      Subtract(cache.p3, cache.p1)),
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
        "Failed to construct strike direction for triangle element.");
  }
  kernel_strike = {kernel_strike[0] / strike_norm,
                   kernel_strike[1] / strike_norm,
                   kernel_strike[2] / strike_norm};
  const Vec3 kernel_dip =
      Normalize(Cross(kernel_normal, kernel_strike), "triangle dip");

  const Mat3Cols hydromech_basis{ToVec3(element_data.getS1()),
                                 ToVec3(element_data.getS2()),
                                 ToVec3(element_data.getN())};
  for (std::size_t mode = 0; mode < hydromech_basis.size(); ++mode) {
    const Vec3 &slip_global = hydromech_basis[mode];
    cache.source_modes_pyquake[mode] = {
        Dot(slip_global, kernel_strike), Dot(slip_global, kernel_dip),
        Dot(slip_global, kernel_normal)};
  }
  return cache;
}

std::vector<hierarchical::SupportBox> TensorSourceSupportBoxes(
    const Mesh &mesh) {
  const arma::mat &coordinates = mesh.getCoordinates();
  const arma::imat &connectivity = mesh.getNodesConnettivity();
  std::vector<hierarchical::SupportBox> boxes(connectivity.n_rows);
  for (arma::uword element = 0; element < connectivity.n_rows; ++element) {
    hierarchical::SupportBox box;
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

class RectTensorProvider final
    : public hierarchical::InteractionProvider {
 public:
  RectTensorProvider(const Mesh &fault_mesh,
                     const arma::mat &observation_points,
                     double young_modulus, double poisson_ratio)
      : sources_(BuildRectSourceCache(fault_mesh)),
        source_supports_(TensorSourceSupportBoxes(fault_mesh)),
        poisson_ratio_(poisson_ratio),
        shear_modulus_(young_modulus /
                       (2.0 * (1.0 + poisson_ratio))) {
    receiver_points_.reserve(observation_points.n_rows);
    for (arma::uword i = 0; i < observation_points.n_rows; ++i) {
      receiver_points_.push_back(
          {observation_points(i, 0), observation_points(i, 1),
           observation_points(i, 2)});
    }
  }

  std::size_t receiverCount() const override {
    return receiver_points_.size();
  }
  std::size_t sourceCount() const override { return sources_.size(); }
  std::size_t receiverComponents() const override { return 6; }
  std::size_t sourceComponents() const override { return 3; }

  hierarchical::SupportBox receiverSupport(
      std::size_t receiver) const override {
    return hierarchical::SupportBox::point(
        receiver_points_.at(receiver));
  }
  hierarchical::SupportBox sourceSupport(
      std::size_t source) const override {
    return source_supports_.at(source);
  }

  void fillInteractions(
      const std::vector<std::size_t> &receivers,
      const std::vector<std::size_t> &sources,
      std::vector<double> &values) const override {
    const std::size_t columns = 3 * sources.size();
    values.assign(6 * receivers.size() * columns, 0.0);
    for (std::size_t receiver_position = 0;
         receiver_position < receivers.size(); ++receiver_position) {
      const Vec3 &observation =
          receiver_points_.at(receivers[receiver_position]);
      for (std::size_t source_position = 0;
           source_position < sources.size(); ++source_position) {
        const RectSourceCache &source =
            sources_.at(sources[source_position]);
        for (std::size_t source_mode = 0; source_mode < 3; ++source_mode) {
          const Tensor6 block =
              RectStressBlockAtPoint(source, observation, source_mode,
                                     poisson_ratio_, shear_modulus_);
          for (std::size_t component = 0; component < 6; ++component) {
            values[(6 * receiver_position + component) * columns +
                   3 * source_position + source_mode] = block[component];
          }
        }
      }
    }
  }

 private:
  std::vector<RectSourceCache> sources_;
  std::vector<Vec3> receiver_points_;
  std::vector<hierarchical::SupportBox> source_supports_;
  double poisson_ratio_{0.25};
  double shear_modulus_{0.0};
};

class RectFullSpaceTensorHMatrixEvaluator {
 public:
  RectFullSpaceTensorHMatrixEvaluator(
      const Mesh &fault_mesh, const arma::mat &observation_points,
      double young_modulus, double poisson_ratio,
      const OffFaultTensorPostprocessorOptions &options)
      : observation_count_(observation_points.n_rows),
        source_count_(fault_mesh.getNumberOfElts()),
        matrix_(
            std::make_shared<RectTensorProvider>(
                fault_mesh, observation_points, young_modulus,
                poisson_ratio),
            hierarchical::BuildOptions{
                options.hmatrix_leaf_size, options.hmatrix_eta,
                options.hmatrix_eps_aca, 0, options.hmatrix_threads,
                "off-fault-stress-tensor"}) {
    std::cout << "Using rectangular tensor H-matrix: "
              << matrix_.rows() << " x " << matrix_.columns()
              << ", storage ratio="
              << matrix_.statistics().storageRatio()
              << ", build seconds="
              << matrix_.statistics().construction_seconds << "."
              << std::endl;
  }

  void evaluate(const std::vector<SlipFrame> &slip_frames,
                double young_modulus, double poisson_ratio,
                TensorFrames &out) const {
    std::vector<double> response(6 * observation_count_);
    for (std::size_t frame_id = 0; frame_id < slip_frames.size();
         ++frame_id) {
      if (slip_frames[frame_id].slip.size() != 3 * source_count_) {
        throw std::runtime_error(
            "Slip vector size does not match source mesh.");
      }
      matrix_.multiplyInto(
          slip_frames[frame_id].slip.data(),
          slip_frames[frame_id].slip.size(), response.data(),
          response.size());
      if (response.size() != 6 * observation_count_) {
        throw std::runtime_error(
            "Tensor H-matrix returned an unexpected size.");
      }
      for (std::size_t observation = 0;
           observation < observation_count_; ++observation) {
        const std::size_t output_offset =
            (frame_id * observation_count_ + observation) * 6;
        const std::size_t response_offset = observation * 6;
        Tensor6 stress{};
        for (std::size_t component = 0; component < 6; ++component) {
          stress[component] = response[response_offset + component];
          out.stress[output_offset + component] = stress[component];
        }
        const Tensor6 strain =
            StressToStrain(stress, young_modulus, poisson_ratio);
        for (std::size_t component = 0; component < 6; ++component) {
          out.strain[output_offset + component] = strain[component];
        }
      }
    }
  }

 private:
  std::size_t observation_count_{0};
  std::size_t source_count_{0};
  hierarchical::CompressedOperator matrix_;
};

void EvaluateRectFullSpace(const Mesh &fault_mesh,
                           const arma::mat &observation_points,
                           const std::vector<double> &slip, double young_modulus,
                           double poisson_ratio,
                           std::vector<Tensor6> &stress,
                           std::vector<Tensor6> &strain) {
  const double shear_modulus = young_modulus / (2.0 * (1.0 + poisson_ratio));
  const std::vector<RectSourceCache> sources = BuildRectSourceCache(fault_mesh);
  const std::size_t source_count = sources.size();
  const arma::uword observation_count = observation_points.n_rows;
  stress.assign(observation_count, Tensor6{});
  strain.assign(observation_count, Tensor6{});

  std::cout << "Using direct rectangular full-space tensor backend";
#ifdef _OPENMP
  std::cout << " with OpenMP observation-point parallelism";
#endif
  std::cout << "." << std::endl;

#pragma omp parallel for schedule(dynamic)
  for (arma::sword obs_id_signed = 0;
       obs_id_signed < static_cast<arma::sword>(observation_count);
       ++obs_id_signed) {
    const arma::uword obs_id = static_cast<arma::uword>(obs_id_signed);
    const Vec3 point{observation_points(obs_id, 0),
                     observation_points(obs_id, 1),
                     observation_points(obs_id, 2)};
    Tensor6 stress_obs{};
    for (std::size_t source_id = 0; source_id < source_count; ++source_id) {
      for (std::size_t source_mode = 0; source_mode < 3; ++source_mode) {
        const double amplitude = slip[3 * source_id + source_mode];
        if (amplitude == 0.0) {
          continue;
        }
        const Tensor6 block =
            RectStressBlockAtPoint(sources[source_id], point, source_mode,
                                   poisson_ratio, shear_modulus);
        AddScaledTensor(stress_obs, block, amplitude);
      }
    }
    stress[obs_id] = stress_obs;
    strain[obs_id] =
        StressToStrain(stress_obs, young_modulus, poisson_ratio);
  }
}

void EvaluateTriangularTDstress(const Mesh &fault_mesh,
                                const arma::mat &observation_points,
                                const std::vector<double> &slip,
                                double young_modulus, double poisson_ratio,
                                std::vector<Tensor6> &stress,
                                std::vector<Tensor6> &strain) {
  const arma::uword source_count = fault_mesh.getNumberOfElts();
  const arma::uword observation_count = observation_points.n_rows;
  stress.assign(observation_count, Tensor6{});
  strain.assign(observation_count, Tensor6{});

  std::vector<double> x(observation_count), y(observation_count),
      z(observation_count);
  for (arma::uword i = 0; i < observation_count; ++i) {
    x[i] = observation_points(i, 0);
    y[i] = observation_points(i, 1);
    z[i] = observation_points(i, 2);
  }

  const double mu = young_modulus / (2.0 * (1.0 + poisson_ratio));
  const double lambda =
      young_modulus * poisson_ratio /
      ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio));
  const bool half_space = fault_mesh.usesHalfSpaceKernel();

  std::vector<double> stress_buffer(6 * observation_count, 0.0);
  std::vector<double> strain_buffer(6 * observation_count, 0.0);
  for (arma::uword source_id = 0; source_id < source_count; ++source_id) {
    const TriangleSourceCache source =
        BuildTriangleSourceCache(fault_mesh, source_id);
    Vec3 pyquake_slip{0.0, 0.0, 0.0};
    for (std::size_t mode = 0; mode < 3; ++mode) {
      const double amplitude = slip[3 * source_id + mode];
      for (std::size_t component = 0; component < 3; ++component) {
        pyquake_slip[component] +=
            amplitude * source.source_modes_pyquake[mode][component];
      }
    }
    if (Norm(pyquake_slip) == 0.0) {
      continue;
    }

    std::fill(stress_buffer.begin(), stress_buffer.end(), 0.0);
    std::fill(strain_buffer.begin(), strain_buffer.end(), 0.0);
    if (half_space) {
      EQSim::TriangleDislocationStressHalfSpace(
          x.data(), y.data(), z.data(), observation_count, source.p1.data(),
          source.p2.data(), source.p3.data(), pyquake_slip[0],
          pyquake_slip[1], pyquake_slip[2], mu, lambda, stress_buffer.data(),
          strain_buffer.data());
    } else {
      EQSim::TriangleDislocationStressFullSpace(
          x.data(), y.data(), z.data(), observation_count, source.p1.data(),
          source.p2.data(), source.p3.data(), pyquake_slip[0],
          pyquake_slip[1], pyquake_slip[2], mu, lambda, stress_buffer.data(),
          strain_buffer.data());
    }

    for (arma::uword obs_id = 0; obs_id < observation_count; ++obs_id) {
      for (std::size_t component = 0; component < 6; ++component) {
        stress[obs_id][component] += stress_buffer[6 * obs_id + component];
        strain[obs_id][component] += strain_buffer[6 * obs_id + component];
      }
    }
  }
}

void EvaluateTensorFrame(const Mesh &fault_mesh,
                         const arma::mat &observation_points,
                         const std::vector<double> &slip, double young_modulus,
                         double poisson_ratio,
                         std::vector<Tensor6> &stress,
                         std::vector<Tensor6> &strain) {
  if (slip.size() != 3 * fault_mesh.getNumberOfElts()) {
    throw std::runtime_error("Slip vector size does not match source mesh.");
  }
  if (fault_mesh.getElementType() == MeshElementType::Rectangle &&
      fault_mesh.getElasticKernelDomain() == ElasticKernelDomain::FullSpace) {
    EvaluateRectFullSpace(fault_mesh, observation_points, slip, young_modulus,
                          poisson_ratio, stress, strain);
    return;
  }
  if (fault_mesh.getElementType() == MeshElementType::Triangle) {
    EvaluateTriangularTDstress(fault_mesh, observation_points, slip,
                               young_modulus, poisson_ratio, stress, strain);
    return;
  }
  throw std::runtime_error(
      "Off-fault tensor postprocessing does not support rectangular "
      "half-space kernels because no full stress/strain kernel is available.");
}

TensorFrames EvaluateFrames(const SimulationInput &input,
                            const Mesh &observation_mesh,
                            const std::vector<SlipFrame> &slip_frames,
                            const OffFaultTensorPostprocessorOptions &options) {
  TensorFrames out;
  out.frame_count = slip_frames.size();
  out.observation_points = observation_mesh.getCentroids();
  out.observation_count = out.observation_points.n_rows;
  out.times.reserve(out.frame_count);
  out.stress.assign(out.frame_count * out.observation_count * 6, 0.0);
  out.strain.assign(out.frame_count * out.observation_count * 6, 0.0);
  for (const SlipFrame &frame : slip_frames) {
    out.times.push_back(frame.time);
  }

  const auto backend = NormalizeBackendToken(options.backend);
  if (backend != "direct" && backend != "hmatrix" && backend != "auto") {
    throw std::runtime_error("--backend must be direct, hmatrix, or auto.");
  }
  const bool rectangular_fullspace =
      input.fault_mesh.getElementType() == MeshElementType::Rectangle &&
      input.fault_mesh.getElasticKernelDomain() == ElasticKernelDomain::FullSpace;

  if ((backend == "hmatrix" || backend == "auto") &&
      rectangular_fullspace) {
    RectFullSpaceTensorHMatrixEvaluator evaluator(
        input.fault_mesh, out.observation_points, input.young_modulus,
        input.poisson_ratio, options);
    evaluator.evaluate(slip_frames, input.young_modulus, input.poisson_ratio,
                       out);
  } else {
    if (backend == "hmatrix" && !rectangular_fullspace) {
      throw std::runtime_error(
          "The H-matrix off-fault tensor backend currently supports only rectangular full-space meshes.");
    }
    if (backend == "auto" && !rectangular_fullspace) {
      std::cout << "H-matrix backend is unavailable for this mesh; falling "
                   "back to direct tensor evaluation."
                << std::endl;
    }
    for (std::size_t frame_id = 0; frame_id < slip_frames.size(); ++frame_id) {
      std::vector<Tensor6> stress_frame;
      std::vector<Tensor6> strain_frame;
      EvaluateTensorFrame(input.fault_mesh, out.observation_points,
                          slip_frames[frame_id].slip, input.young_modulus,
                          input.poisson_ratio, stress_frame, strain_frame);
      for (std::size_t obs_id = 0; obs_id < out.observation_count; ++obs_id) {
        for (std::size_t component = 0; component < 6; ++component) {
          const std::size_t offset =
              (frame_id * out.observation_count + obs_id) * 6 + component;
          out.stress[offset] = stress_frame[obs_id][component];
          out.strain[offset] = strain_frame[obs_id][component];
        }
      }
    }
  }

  for (std::size_t frame_id = 0; frame_id < slip_frames.size(); ++frame_id) {
    for (std::size_t obs_id = 0; obs_id < out.observation_count; ++obs_id) {
      for (std::size_t component = 0; component < 6; ++component) {
        const std::size_t offset =
            (frame_id * out.observation_count + obs_id) * 6 + component;
        if (!std::isfinite(out.stress[offset]) ||
            !std::isfinite(out.strain[offset])) {
          std::ostringstream oss;
          oss << "Non-finite off-fault tensor value at time index "
              << frame_id << ", observation " << obs_id
              << ", component " << component
              << ". Move observation points away from source edges/corners or "
                 "singular source locations.";
          throw std::runtime_error(oss.str());
        }
      }
    }
  }
  return out;
}

json MeshToJson(const Mesh &mesh) {
  json coordinates = json::array();
  const arma::mat coords = mesh.getCoordinates();
  for (arma::uword i = 0; i < coords.n_rows; ++i) {
    coordinates.push_back({coords(i, 0), coords(i, 1), coords(i, 2)});
  }
  json connectivity = json::array();
  const arma::imat conn = mesh.getNodesConnettivity();
  for (arma::uword i = 0; i < conn.n_rows; ++i) {
    json row = json::array();
    for (arma::uword j = 0; j < conn.n_cols; ++j) {
      row.push_back(conn(i, j));
    }
    connectivity.push_back(row);
  }
  return {{"Interpolation order", mesh.getInterpolationOrder()},
          {"Problem", mesh.getProblemTag()},
          {"Kernel domain", mesh.getKernelDomainTag()},
          {"Node coordinates", coordinates},
          {"Connectivity Nodes", connectivity}};
}

void WriteJsonOutput(const std::filesystem::path &path,
                     const TensorFrames &frames, const Mesh &observation_mesh) {
  json j;
  j["component_order"] = {"xx", "yy", "zz", "xy", "xz", "yz"};
  j["stress_units"] = "Pa";
  j["strain_units"] = "dimensionless";
  j["time"] = frames.times;
  j["Observation Mesh"] = MeshToJson(observation_mesh);

  json points = json::array();
  for (arma::uword i = 0; i < frames.observation_points.n_rows; ++i) {
    points.push_back({frames.observation_points(i, 0),
                      frames.observation_points(i, 1),
                      frames.observation_points(i, 2)});
  }
  j["observation_points"] = points;

  json stress = json::array();
  json strain = json::array();
  for (std::size_t frame_id = 0; frame_id < frames.frame_count; ++frame_id) {
    json stress_frame = json::array();
    json strain_frame = json::array();
    for (std::size_t obs_id = 0; obs_id < frames.observation_count; ++obs_id) {
      json stress_tensor = json::array();
      json strain_tensor = json::array();
      for (std::size_t component = 0; component < 6; ++component) {
        const std::size_t offset =
            (frame_id * frames.observation_count + obs_id) * 6 + component;
        stress_tensor.push_back(frames.stress[offset]);
        strain_tensor.push_back(frames.strain[offset]);
      }
      stress_frame.push_back(stress_tensor);
      strain_frame.push_back(strain_tensor);
    }
    stress.push_back(stress_frame);
    strain.push_back(strain_frame);
  }
  j["stress"] = stress;
  j["strain"] = strain;

  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path());
  }
  std::ofstream output(path);
  output << std::setw(2) << j << '\n';
}

#ifdef USE_NETCDF
void WriteNetCDFOutput(const std::filesystem::path &path,
                       const TensorFrames &frames) {
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path());
  }
  netCDF::NcFile file(path.string(), netCDF::NcFile::replace);
  auto time_dim = file.addDim("time", frames.frame_count);
  auto obs_dim = file.addDim("observation", frames.observation_count);
  auto component_dim = file.addDim("component", 6);

  auto time_var = file.addVar("time", netCDF::ncDouble, time_dim);
  auto x_var = file.addVar("x", netCDF::ncDouble, obs_dim);
  auto y_var = file.addVar("y", netCDF::ncDouble, obs_dim);
  auto z_var = file.addVar("z", netCDF::ncDouble, obs_dim);
  auto stress_var =
      file.addVar("stress", netCDF::ncDouble, {time_dim, obs_dim, component_dim});
  auto strain_var =
      file.addVar("strain", netCDF::ncDouble, {time_dim, obs_dim, component_dim});

  file.putAtt("component_order", "xx,yy,zz,xy,xz,yz");
  stress_var.putAtt("units", "Pa");
  strain_var.putAtt("units", "dimensionless");
  x_var.putAtt("units", "m");
  y_var.putAtt("units", "m");
  z_var.putAtt("units", "m");

  std::vector<double> x(frames.observation_count), y(frames.observation_count),
      z(frames.observation_count);
  for (std::size_t i = 0; i < frames.observation_count; ++i) {
    x[i] = frames.observation_points(i, 0);
    y[i] = frames.observation_points(i, 1);
    z[i] = frames.observation_points(i, 2);
  }
  time_var.putVar(frames.times.data());
  x_var.putVar(x.data());
  y_var.putVar(y.data());
  z_var.putVar(z.data());
  stress_var.putVar(frames.stress.data());
  strain_var.putVar(frames.strain.data());
}
#endif

std::filesystem::path DefaultOutputPath(
    const OffFaultTensorPostprocessorOptions &options) {
  const std::filesystem::path output_dir =
      options.results_path / "off_fault_tensors";
#ifdef USE_NETCDF
  if (options.time_selection == "all") {
    return output_dir / "off_fault_tensors.nc";
  }
#endif
  return output_dir / "off_fault_tensors.json";
}

void WriteOutput(const OffFaultTensorPostprocessorOptions &options,
                 const TensorFrames &frames, const Mesh &observation_mesh) {
  const std::filesystem::path output_path =
      options.output_file.empty() ? DefaultOutputPath(options)
                                  : options.output_file;
  const std::string extension = Lower(output_path.extension().string());
  if (extension == ".nc") {
#ifdef USE_NETCDF
    WriteNetCDFOutput(output_path, frames);
#else
    throw std::runtime_error(
        "NetCDF output requested, but this executable was built without "
        "USE_NETCDF.");
#endif
  } else {
    WriteJsonOutput(output_path, frames, observation_mesh);
  }
  std::cout << "Off-fault tensor output written to: " << output_path
            << std::endl;
}

}  // namespace

void RunOffFaultTensorPostprocessor(
    const OffFaultTensorPostprocessorOptions &options) {
  if (options.results_path.empty() || options.observation_mesh_file.empty()) {
    throw std::runtime_error("--results and --obs are required.");
  }
  if (!std::filesystem::exists(options.results_path)) {
    throw std::runtime_error("Result folder does not exist: " +
                             options.results_path.string());
  }

  const SimulationInput input = LoadSimulationInput(options);
  const Mesh observation_mesh =
      LoadMeshFromJson(LoadJsonFile(options.observation_mesh_file));
  const std::vector<SlipFrame> slip_frames = ReadSlipFrames(options, input);

  std::cout << "Evaluating " << slip_frames.size() << " time frame(s) at "
            << observation_mesh.getNumberOfElts()
            << " observation centroids using HydroMech3D tensor kernels."
            << std::endl;

  const TensorFrames frames =
      EvaluateFrames(input, observation_mesh, slip_frames, options);
  WriteOutput(options, frames, observation_mesh);
}

}  // namespace EQSim
