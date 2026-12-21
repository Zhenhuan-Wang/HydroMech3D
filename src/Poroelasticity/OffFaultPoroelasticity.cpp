#include "Poroelasticity/OffFaultPoroelasticity.h"

#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDxP0.h"
#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDyP0.h"
#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDzP0.h"
#include "Input/InputKeywords.h"
#include "Mesh/Mesh.h"
#include "Poroelasticity/OffFaultBulkPressureHMatrix.h"
#include "Poroelasticity/OffFaultPressureTractionHMatrix.h"

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

using Vec3 = std::array<double, 3>;

double Dot(const Vec3& a, const Vec3& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

double Dot(const arma::vec& a, const Vec3& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Vec3 ToVec3(const arma::vec& v) { return {v[0], v[1], v[2]}; }

Vec3 ToVec3(const arma::rowvec& v) { return {v[0], v[1], v[2]}; }

Vec3 Subtract(const Vec3& a, const Vec3& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

}  // namespace

namespace EQSim {

OffFaultPoroelasticity::OffFaultPoroelasticity(
    const Mesh& fault_mesh, double young_modulus, double poisson_ratio,
    const OffFaultPoroelasticOptions& options)
    : poisson_ratio_(poisson_ratio),
      shear_modulus_(young_modulus / (2.0 * (1.0 + poisson_ratio))),
      biot_coefficient_(options.biot_coefficient),
      skempton_coefficient_(options.skempton_coefficient) {
  if (fault_mesh.getElementType() != MeshElementType::Rectangle ||
      fault_mesh.getElasticKernelDomain() != ElasticKernelDomain::FullSpace) {
    throw std::invalid_argument(
        "Off-fault poroelasticity currently supports rectangular full-space "
        "fault meshes only");
  }
  if (young_modulus <= 0.0 || !std::isfinite(young_modulus) ||
      poisson_ratio <= -1.0 || poisson_ratio >= 0.5 ||
      !std::isfinite(poisson_ratio)) {
    throw std::invalid_argument(
        "Off-fault poroelasticity requires finite elastic moduli with "
        "-1 < nu < 0.5");
  }
  if (biot_coefficient_ < 0.0 || !std::isfinite(biot_coefficient_) ||
      skempton_coefficient_ < 0.0 ||
      !std::isfinite(skempton_coefficient_)) {
    throw std::invalid_argument(
        "Off-fault poroelastic coefficients must be finite and non-negative");
  }

  const arma::uword n_elts = fault_mesh.getNumberOfElts();
  fault_elements_.reserve(n_elts);
  for (arma::uword i = 0; i < n_elts; ++i) {
    const ElementData element = fault_mesh.getElementData(i);
    fault_elements_.push_back(FaultElementCache{
        ToVec3(element.getCentroidElt()), element.getS1(), element.getS2(),
        element.getN(), element.getA(), element.getB()});
  }

  buildBulkMesh(fault_mesh, options);

  if (options.point_force_regularization_length >= 0.0) {
    regularization_length_ = options.point_force_regularization_length;
  } else {
    regularization_length_ =
        0.25 * std::min({cell_sizes_[0], cell_sizes_[1], cell_sizes_[2]});
  }

  operator_backend_ = NormalizeBackendToken(options.operator_backend);
  if (operator_backend_ == "dense") operator_backend_ = "direct";
  if (operator_backend_ != "direct" && operator_backend_ != "hmatrix" &&
      operator_backend_ != "auto") {
    throw std::invalid_argument(
        "Off-fault poroelastic operator backend must be direct, hmatrix, or auto");
  }

  if (operator_backend_ == "hmatrix" || operator_backend_ == "auto") {
    try {
      if (skempton_coefficient_ > 0.0) {
        bulk_pressure_hmatrix_ =
            std::make_unique<OffFaultBulkPressureHMatrix>(
                fault_mesh, cell_centers_, young_modulus, poisson_ratio_,
                skempton_coefficient_, regularization_length_,
                options.hmatrix_leaf_size, options.hmatrix_eta,
                options.hmatrix_eps_aca, options.hmatrix_threads,
                options.shear_only_sources);
      }
      if (biot_coefficient_ > 0.0 && !faces_.empty()) {
        pressure_traction_hmatrix_ =
            std::make_unique<OffFaultPressureTractionHMatrix>(
                fault_mesh, cell_centers_, faces_, biot_coefficient_,
                poisson_ratio_, regularization_length_,
                options.hmatrix_leaf_size, options.hmatrix_eta,
                options.hmatrix_eps_aca, options.hmatrix_threads);
      }
      operator_backend_ = "hmatrix";
    } catch (const std::exception& e) {
      bulk_pressure_hmatrix_.reset();
      pressure_traction_hmatrix_.reset();
      if (operator_backend_ == "hmatrix") {
        throw;
      }
      operator_backend_ = "direct";
      std::cout << "Off-fault poroelastic H-matrix operators unavailable; "
                   "falling back to direct evaluation. Reason: "
                << e.what() << std::endl;
    }
  }
}

OffFaultPoroelasticity::~OffFaultPoroelasticity() = default;

void OffFaultPoroelasticity::buildBulkMesh(
    const Mesh& fault_mesh, const OffFaultPoroelasticOptions& options) {
  cell_counts_ = options.cell_counts;
  if (cell_counts_[0] <= 0 || cell_counts_[1] <= 0 || cell_counts_[2] <= 0) {
    throw std::invalid_argument(
        "Off-fault poroelastic bulk mesh requires positive cell counts");
  }
  for (double padding : options.padding) {
    if (padding < 0.0 || !std::isfinite(padding)) {
      throw std::invalid_argument(
          "Off-fault poroelastic bulk mesh padding must be finite and "
          "non-negative");
    }
  }

  const arma::mat coordinates = fault_mesh.getCoordinates();
  std::array<double, 3> min_coord{{coordinates(0, 0), coordinates(0, 1),
                                   coordinates(0, 2)}};
  std::array<double, 3> max_coord = min_coord;
  for (arma::uword i = 1; i < coordinates.n_rows; ++i) {
    for (std::size_t d = 0; d < 3; ++d) {
      min_coord[d] = std::min(min_coord[d], coordinates(i, d));
      max_coord[d] = std::max(max_coord[d], coordinates(i, d));
    }
  }

  std::array<double, 3> lower{{min_coord[0] - options.padding[0],
                               min_coord[1] - options.padding[2],
                               min_coord[2] - options.padding[4]}};
  std::array<double, 3> upper{{max_coord[0] + options.padding[1],
                               max_coord[1] + options.padding[3],
                               max_coord[2] + options.padding[5]}};
  for (std::size_t d = 0; d < 3; ++d) {
    if (!(upper[d] > lower[d])) {
      throw std::invalid_argument(
          "Off-fault poroelastic bulk mesh has zero extent; increase padding "
          "around flat fault dimensions");
    }
    cell_sizes_[d] =
        (upper[d] - lower[d]) / static_cast<double>(cell_counts_[d]);
  }

  const arma::uword nx = static_cast<arma::uword>(cell_counts_[0]);
  const arma::uword ny = static_cast<arma::uword>(cell_counts_[1]);
  const arma::uword nz = static_cast<arma::uword>(cell_counts_[2]);
  const auto cell_id = [nx, ny](arma::uword i, arma::uword j, arma::uword k) {
    return i + nx * (j + ny * k);
  };

  cell_centers_.set_size(nx * ny * nz, 3);
  for (arma::uword k = 0; k < nz; ++k) {
    for (arma::uword j = 0; j < ny; ++j) {
      for (arma::uword i = 0; i < nx; ++i) {
        const arma::uword id = cell_id(i, j, k);
        cell_centers_(id, 0) = lower[0] + (static_cast<double>(i) + 0.5) *
                                              cell_sizes_[0];
        cell_centers_(id, 1) = lower[1] + (static_cast<double>(j) + 0.5) *
                                              cell_sizes_[1];
        cell_centers_(id, 2) = lower[2] + (static_cast<double>(k) + 0.5) *
                                              cell_sizes_[2];
      }
    }
  }

  faces_.clear();
  faces_.reserve(static_cast<std::size_t>((nx - 1) * ny * nz +
                                          nx * (ny - 1) * nz +
                                          nx * ny * (nz - 1)));
  for (arma::uword k = 0; k < nz; ++k) {
    for (arma::uword j = 0; j < ny; ++j) {
      for (arma::uword i = 0; i + 1 < nx; ++i) {
        const double x = lower[0] + static_cast<double>(i + 1) * cell_sizes_[0];
        faces_.push_back(OffFaultBulkFace{
            cell_id(i, j, k), cell_id(i + 1, j, k),
            {x, lower[1] + (static_cast<double>(j) + 0.5) * cell_sizes_[1],
             lower[2] + (static_cast<double>(k) + 0.5) * cell_sizes_[2]},
            {1.0, 0.0, 0.0}, cell_sizes_[1] * cell_sizes_[2]});
      }
    }
  }
  for (arma::uword k = 0; k < nz; ++k) {
    for (arma::uword j = 0; j + 1 < ny; ++j) {
      for (arma::uword i = 0; i < nx; ++i) {
        const double y = lower[1] + static_cast<double>(j + 1) * cell_sizes_[1];
        faces_.push_back(OffFaultBulkFace{
            cell_id(i, j, k), cell_id(i, j + 1, k),
            {lower[0] + (static_cast<double>(i) + 0.5) * cell_sizes_[0], y,
             lower[2] + (static_cast<double>(k) + 0.5) * cell_sizes_[2]},
            {0.0, 1.0, 0.0}, cell_sizes_[0] * cell_sizes_[2]});
      }
    }
  }
  for (arma::uword k = 0; k + 1 < nz; ++k) {
    for (arma::uword j = 0; j < ny; ++j) {
      for (arma::uword i = 0; i < nx; ++i) {
        const double z = lower[2] + static_cast<double>(k + 1) * cell_sizes_[2];
        faces_.push_back(OffFaultBulkFace{
            cell_id(i, j, k), cell_id(i, j, k + 1),
            {lower[0] + (static_cast<double>(i) + 0.5) * cell_sizes_[0],
             lower[1] + (static_cast<double>(j) + 0.5) * cell_sizes_[1], z},
            {0.0, 0.0, 1.0}, cell_sizes_[0] * cell_sizes_[1]});
      }
    }
  }
}

double OffFaultPoroelasticity::traceDueToSlipModeAtPoint(
    const FaultElementCache& source, const std::array<double, 3>& observation,
    std::size_t mode) const {
  const Vec3 relative = Subtract(observation, source.centroid);
  double x1 = Dot(source.s1, relative);
  double x2 = Dot(source.s2, relative);
  double x3 = Dot(source.n, relative);
  if (regularization_length_ > 0.0 &&
      std::abs(x3) < regularization_length_) {
    x3 = (x3 < 0.0 ? -regularization_length_ : regularization_length_);
  }

  if (mode == 0) {
    return RectStressTrace(StressTensorDueToDDxOnSingleEltP0Components(
        source.a, source.b, x1, x2, x3, poisson_ratio_, shear_modulus_));
  }
  if (mode == 1) {
    return RectStressTrace(StressTensorDueToDDyOnSingleEltP0Components(
        source.a, source.b, x1, x2, x3, poisson_ratio_, shear_modulus_));
  }
  if (mode == 2) {
    return RectStressTrace(StressTensorDueToDDzOnSingleEltP0Components(
        source.a, source.b, x1, x2, x3, poisson_ratio_, shear_modulus_));
  }
  throw std::invalid_argument("Invalid fault slip mode");
}

arma::vec OffFaultPoroelasticity::computeBulkPressureFromSlipChange(
    const arma::vec& dds_change) const {
  if (dds_change.n_elem != 3 * fault_elements_.size()) {
    throw std::invalid_argument(
        "OffFaultPoroelasticity::computeBulkPressureFromSlipChange expects "
        "three fault dofs per element");
  }

  if (skempton_coefficient_ == 0.0) {
    return arma::vec(cell_centers_.n_rows, arma::fill::zeros);
  }
  if (bulk_pressure_hmatrix_) {
    return bulk_pressure_hmatrix_->multiply(dds_change);
  }

  arma::vec bulk_pressure(cell_centers_.n_rows, arma::fill::zeros);
  for (arma::uword cell = 0; cell < cell_centers_.n_rows; ++cell) {
    const Vec3 observation{cell_centers_(cell, 0), cell_centers_(cell, 1),
                           cell_centers_(cell, 2)};
    double trace_change = 0.0;
    for (std::size_t source_id = 0; source_id < fault_elements_.size();
         ++source_id) {
      for (std::size_t mode = 0; mode < 3; ++mode) {
        const double slip = dds_change[3 * source_id + mode];
        if (slip == 0.0) {
          continue;
        }
        trace_change += slip * traceDueToSlipModeAtPoint(
                                   fault_elements_[source_id], observation,
                                   mode);
      }
    }
    bulk_pressure[cell] = skempton_coefficient_ * trace_change / 3.0;
  }
  return bulk_pressure;
}

double OffFaultPoroelasticity::bulkPressureHMatrixCompressionRatio() const {
  return bulk_pressure_hmatrix_ ? bulk_pressure_hmatrix_->compressionRatio()
                                : 1.0;
}

double OffFaultPoroelasticity::pressureTractionHMatrixCompressionRatio() const {
  return pressure_traction_hmatrix_
             ? pressure_traction_hmatrix_->compressionRatio()
             : 1.0;
}

arma::vec OffFaultPoroelasticity::assembleFaceForcesFromBulkPressure(
    const arma::vec& bulk_pressure) const {
  if (bulk_pressure.n_elem != cell_centers_.n_rows) {
    throw std::invalid_argument(
        "OffFaultPoroelasticity::assembleFaceForcesFromBulkPressure received "
        "a pressure vector with the wrong size");
  }

  arma::vec face_forces(3 * faces_.size(), arma::fill::zeros);
  for (std::size_t face_id = 0; face_id < faces_.size(); ++face_id) {
    const OffFaultBulkFace& face = faces_[face_id];
    const double jump =
        biot_coefficient_ *
        (bulk_pressure[face.right_cell] - bulk_pressure[face.left_cell]);
    for (std::size_t component = 0; component < 3; ++component) {
      face_forces[3 * face_id + component] =
          -face.area * jump * face.normal[component];
    }
  }
  return face_forces;
}

arma::mat OffFaultPoroelasticity::kelvinStressFromPointForce(
    const std::array<double, 3>& observation_point,
    const std::array<double, 3>& source_point,
    const std::array<double, 3>& force) const {
  const Vec3 r = Subtract(observation_point, source_point);
  const double r2 = Dot(r, r);
  const double eps2 = regularization_length_ * regularization_length_;
  const double r2_eff = r2 + eps2;
  if (r2_eff <= 0.0) {
    throw std::runtime_error(
        "Off-fault poroelastic point force is singular at a fault receiver; "
        "set a positive point-force regularization length");
  }
  const double r_eff = std::sqrt(r2_eff);
  const double r3 = r2_eff * r_eff;
  const double r5 = r3 * r2_eff;
  const double fdotr = Dot(force, r);
  const double coefficient = -1.0 / (8.0 * kPi * (1.0 - poisson_ratio_));
  const double c = 1.0 - 2.0 * poisson_ratio_;

  arma::mat stress(3, 3, arma::fill::zeros);
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      const double delta = (i == j) ? 1.0 : 0.0;
      stress(i, j) = coefficient *
                     (c * (force[i] * r[j] + force[j] * r[i] -
                           delta * fdotr) /
                          r3 +
                      3.0 * fdotr * r[i] * r[j] / r5);
    }
  }
  return stress;
}

arma::mat OffFaultPoroelasticity::evaluatePointForceStress(
    const std::array<double, 3>& observation_point,
    const std::array<double, 3>& source_point,
    const std::array<double, 3>& force) const {
  return kelvinStressFromPointForce(observation_point, source_point, force);
}

arma::vec OffFaultPoroelasticity::projectStressToFaultTraction(
    const arma::mat& stress, const FaultElementCache& receiver) const {
  const arma::vec traction_global = {
      stress(0, 0) * receiver.n[0] + stress(0, 1) * receiver.n[1] +
          stress(0, 2) * receiver.n[2],
      stress(1, 0) * receiver.n[0] + stress(1, 1) * receiver.n[1] +
          stress(1, 2) * receiver.n[2],
      stress(2, 0) * receiver.n[0] + stress(2, 1) * receiver.n[1] +
          stress(2, 2) * receiver.n[2]};
  arma::vec local_traction(3, arma::fill::zeros);
  local_traction[0] = arma::dot(receiver.s1, traction_global);
  local_traction[1] = arma::dot(receiver.s2, traction_global);
  local_traction[2] = arma::dot(receiver.n, traction_global);
  return local_traction;
}

arma::vec OffFaultPoroelasticity::computeFaultTractionsFromBulkPressure(
    const arma::vec& bulk_pressure) const {
  if (pressure_traction_hmatrix_) {
    return pressure_traction_hmatrix_->multiply(bulk_pressure);
  }
  const arma::vec face_forces =
      assembleFaceForcesFromBulkPressure(bulk_pressure);
  return computeFaultTractionsFromFaceForcesDirect(face_forces);
}

arma::vec OffFaultPoroelasticity::computeFaultTractionsFromFaceForcesDirect(
    const arma::vec& face_forces) const {
  if (face_forces.n_elem != 3 * faces_.size()) {
    throw std::invalid_argument(
        "OffFaultPoroelasticity::computeFaultTractionsFromFaceForcesDirect "
        "expects three force components per bulk face");
  }

  arma::vec fault_tractions(3 * fault_elements_.size(), arma::fill::zeros);
  const auto receiver_count =
      static_cast<std::ptrdiff_t>(fault_elements_.size());
#pragma omp parallel for schedule(static)
  for (std::ptrdiff_t receiver_id_signed = 0;
       receiver_id_signed < receiver_count; ++receiver_id_signed) {
    const auto receiver_id = static_cast<std::size_t>(receiver_id_signed);
    const FaultElementCache& receiver = fault_elements_[receiver_id];
    arma::vec local_sum(3, arma::fill::zeros);
    for (std::size_t face_id = 0; face_id < faces_.size(); ++face_id) {
      const Vec3 force{face_forces[3 * face_id],
                       face_forces[3 * face_id + 1],
                       face_forces[3 * face_id + 2]};
      if (force[0] == 0.0 && force[1] == 0.0 && force[2] == 0.0) {
        continue;
      }
      const arma::mat stress =
          kelvinStressFromPointForce(receiver.centroid, faces_[face_id].center,
                                     force);
      local_sum += projectStressToFaultTraction(stress, receiver);
    }
    for (std::size_t component = 0; component < 3; ++component) {
      fault_tractions[3 * receiver_id + component] = local_sum[component];
    }
  }
  return fault_tractions;
}

arma::vec OffFaultPoroelasticity::computeFaultTractionsFromSlipChange(
    const arma::vec& dds_change) const {
  return computeFaultTractionsFromBulkPressure(
      computeBulkPressureFromSlipChange(dds_change));
}

}  // namespace EQSim
