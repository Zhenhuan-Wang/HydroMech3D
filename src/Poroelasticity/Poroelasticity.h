#pragma once

#include <armadillo>

#include <functional>
#include <stdexcept>

namespace EQSim {

inline arma::vec ComputeUndrainedPoroelasticPressureFromStressChange(
    const arma::vec& current_dds, const arma::vec& reference_dds,
    double skempton_coefficient,
    const std::function<arma::vec(const arma::vec&)>& mean_stress_fn) {
  if (current_dds.n_elem != reference_dds.n_elem) {
    throw std::invalid_argument(
        "ComputeUndrainedPoroelasticPressureFromStressChange expects "
        "current and reference DD vectors with identical sizes");
  }

  return skempton_coefficient *
         mean_stress_fn(current_dds - reference_dds);
}

inline arma::vec ComputeUndrainedPoroelasticPressureRateFromSlipRate(
    const arma::vec& dds_rate, double skempton_coefficient,
    const std::function<arma::vec(const arma::vec&)>& mean_stress_fn) {
  return skempton_coefficient * mean_stress_fn(dds_rate);
}

}  // namespace EQSim
