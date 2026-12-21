#pragma once

#include <armadillo>

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace EQSim {

class Mesh;
class OffFaultBulkPressureHMatrix;
class OffFaultPressureTractionHMatrix;

struct OffFaultPoroelasticOptions {
  std::array<double, 6> padding{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  std::array<int, 3> cell_counts{{0, 0, 0}};
  double biot_coefficient{1.0};
  double skempton_coefficient{0.0};
  double point_force_regularization_length{-1.0};
  bool shear_only_sources{false};
  std::string operator_backend{"hmatrix"};
  std::size_t hmatrix_leaf_size{64};
  double hmatrix_eta{2.0};
  double hmatrix_eps_aca{1.0e-4};
  int hmatrix_threads{-1};
};

struct OffFaultBulkFace {
  arma::uword left_cell{0};
  arma::uword right_cell{0};
  std::array<double, 3> center{{0.0, 0.0, 0.0}};
  std::array<double, 3> normal{{0.0, 0.0, 0.0}};
  double area{0.0};
};

class OffFaultPoroelasticity {
 public:
  OffFaultPoroelasticity(const Mesh& fault_mesh, double young_modulus,
                         double poisson_ratio,
                         const OffFaultPoroelasticOptions& options);
  ~OffFaultPoroelasticity();

  arma::vec computeBulkPressureFromSlipChange(
      const arma::vec& dds_change) const;
  arma::vec assembleFaceForcesFromBulkPressure(
      const arma::vec& bulk_pressure) const;
  arma::vec computeFaultTractionsFromBulkPressure(
      const arma::vec& bulk_pressure) const;
  arma::vec computeFaultTractionsFromSlipChange(
      const arma::vec& dds_change) const;

  // Diagnostic evaluation of the regularized Kelvin stress kernel used by
  // the off-fault pressure-to-traction operator. Coordinates are in metres,
  // force is in newtons, and the returned tension-positive stress is in Pa.
  arma::mat evaluatePointForceStress(
      const std::array<double, 3>& observation_point,
      const std::array<double, 3>& source_point,
      const std::array<double, 3>& force) const;

  const arma::mat& cellCenters() const { return cell_centers_; }
  const std::vector<OffFaultBulkFace>& faces() const { return faces_; }
  double regularizationLength() const { return regularization_length_; }
  bool usingBulkPressureHMatrix() const {
    return static_cast<bool>(bulk_pressure_hmatrix_);
  }
  bool usingPressureTractionHMatrix() const {
    return static_cast<bool>(pressure_traction_hmatrix_);
  }
  double bulkPressureHMatrixCompressionRatio() const;
  double pressureTractionHMatrixCompressionRatio() const;
  const std::string& operatorBackend() const { return operator_backend_; }
  const std::string& pressureBackend() const { return operator_backend_; }
  arma::uword cellCount() const { return cell_centers_.n_rows; }
  arma::uword faceCount() const {
    return static_cast<arma::uword>(faces_.size());
  }

 private:
  struct FaultElementCache {
    std::array<double, 3> centroid{{0.0, 0.0, 0.0}};
    arma::vec s1;
    arma::vec s2;
    arma::vec n;
    double a{0.0};
    double b{0.0};
  };

  void buildBulkMesh(const Mesh& fault_mesh,
                     const OffFaultPoroelasticOptions& options);
  arma::mat kelvinStressFromPointForce(
      const std::array<double, 3>& observation_point,
      const std::array<double, 3>& source_point,
      const std::array<double, 3>& force) const;
  arma::vec projectStressToFaultTraction(
      const arma::mat& stress, const FaultElementCache& receiver) const;
  arma::vec computeFaultTractionsFromFaceForcesDirect(
      const arma::vec& face_forces) const;
  double traceDueToSlipModeAtPoint(
      const FaultElementCache& source,
      const std::array<double, 3>& observation_point,
      std::size_t mode) const;

  std::vector<FaultElementCache> fault_elements_;
  arma::mat cell_centers_;
  std::vector<OffFaultBulkFace> faces_;
  std::array<int, 3> cell_counts_{{0, 0, 0}};
  std::array<double, 3> cell_sizes_{{0.0, 0.0, 0.0}};
  double poisson_ratio_{0.25};
  double shear_modulus_{0.0};
  double biot_coefficient_{1.0};
  double skempton_coefficient_{0.0};
  double regularization_length_{0.0};
  std::string operator_backend_{"hmatrix"};
  std::unique_ptr<OffFaultBulkPressureHMatrix> bulk_pressure_hmatrix_;
  std::unique_ptr<OffFaultPressureTractionHMatrix> pressure_traction_hmatrix_;
};

}  // namespace EQSim
