#ifndef EXPORT_BACKGROUND_STRESS_H
#define EXPORT_BACKGROUND_STRESS_H

#include <armadillo>

#include <memory>
#include <string>
#include <vector>

#include "Mesh/Mesh.h"

namespace EQSim {

class ExportBackgroundStress {
 public:
  ExportBackgroundStress(const Mesh &faultMesh, const Mesh &observationMesh,
                         double E, double nu, std::size_t leaf_size = 64,
                         double eta = 2.0, double eps_aca = 1.0e-4,
                         int n_threads = -1);
  ~ExportBackgroundStress();

  void ComputeAndExport(const std::vector<double> &slip,
                        const std::string &filename, double current_time);
  arma::vec multiply(const arma::vec &x) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace EQSim

#endif  // EXPORT_BACKGROUND_STRESS_H
