#pragma once

#include <armadillo>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace EQSim::rkf45 {

// The controlling field determines both the reported error and the order
// of the local estimate used to propose the next trial duration.
struct TrialError {
  double magnitude;
  arma::uword element;
  const char *field;
  int order;

  double stepFactor(double tolerance) const {
    constexpr double safety = 0.9;
    constexpr double minimum = 0.2;
    constexpr double maximum = 2.0;
    if (!std::isfinite(magnitude) || magnitude <= 0.0) {
      return magnitude <= 0.0 ? maximum : minimum;
    }
    const double factor =
        safety * std::pow(tolerance / magnitude, 1.0 / static_cast<double>(order));
    return std::clamp(factor, minimum, maximum);
  }
};

// Fourth- and fifth-order estimates are physical fields, while the first
// increment and accepted starting value are already in log10 coordinates.
struct LogFieldEstimates {
  const arma::vec &order4;
  const arma::vec &order5;
  const arma::vec &initial_log;
  const arma::vec &first_log_increment;

  double error(arma::uword i) const {
    constexpr double floor = std::numeric_limits<double>::min();
    const double scale = std::abs(initial_log[i]) +
                         std::abs(first_log_increment[i]) + floor;
    return std::abs(std::log10(std::max(order5[i], floor)) -
                    std::log10(std::max(order4[i], floor))) / scale;
  }
};

class MechanicalErrorEstimator {
 public:
  // Reserve reduction slots once per solve. The OpenMP team can be
  // smaller on any given trial, so clear all slots before each reduction.
  MechanicalErrorEstimator()
#ifdef _OPENMP
      : thread_maxima_(omp_get_max_threads()) {}
#else
      : thread_maxima_(1) {}
#endif

  TrialError evaluate(const LogFieldEstimates &speed,
                      const LogFieldEstimates &state,
                      const arma::vec &vector_slip_errors) {
    std::fill(thread_maxima_.begin(), thread_maxima_.end(), Maxima{});
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
      int thread = 0;
#ifdef _OPENMP
      thread = omp_get_thread_num();
#endif
      Maxima local;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (arma::uword i = 0; i < vector_slip_errors.n_elem; ++i) {
        local.slip.include(std::max(speed.error(i), vector_slip_errors[i]), i);
        local.state.include(state.error(i), i);
      }
      thread_maxima_[thread] = local;
    }

    Maxima global;
    for (const auto &thread : thread_maxima_) {
      global.slip.include(thread.slip.value, thread.slip.index);
      global.state.include(thread.state.value, thread.state.index);
    }
    if (global.slip.value >= global.state.value) {
      const bool vector_binds =
          vector_slip_errors[global.slip.index] >= global.slip.value;
      return {global.slip.value, global.slip.index,
              vector_binds ? "slip_vector" : "V", 5};
    }
    return {global.state.value, global.state.index, "theta", 5};
  }

 private:
  struct Peak {
    double value{0.0};
    arma::uword index{0};

    // Use the smallest element index on exact ties, independent of the
    // OpenMP partition. No floating-point summation enters the reduction.
    void include(double candidate, arma::uword i) {
      if (candidate > value || (candidate == value && i < index)) {
        value = candidate;
        index = i;
      }
    }
  };
  struct Maxima {
    Peak slip;
    Peak state;
  };
  std::vector<Maxima> thread_maxima_;
};

}  // namespace EQSim::rkf45
