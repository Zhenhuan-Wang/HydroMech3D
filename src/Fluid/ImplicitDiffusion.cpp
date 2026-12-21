#include "Fluid/ImplicitDiffusion.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_set>
#include <limits>
#include <sstream>

namespace EQSim {

namespace {
constexpr double kZeroTolerance = 1.0e-12;
}

ImplicitDiffusionSolver::ImplicitDiffusionSolver()
    : neighbours_(),
      pattern_locations_(),
      edges_(),
      rhs_(),
      system_matrix_(),
      system_ready_(false),
      initial_guess_(),
      has_initial_guess_(false),
      nonsymmetric_(false) {}

ImplicitDiffusionSolver::ImplicitDiffusionSolver(const arma::imat &neigh)
    : ImplicitDiffusionSolver() {
  initialize(neigh);
}

void ImplicitDiffusionSolver::initialize(const arma::imat &neigh) {
  neighbours_ = neigh;
  arma::uword n = neighbours_.n_rows;
  if (n == 0) {
    throw std::invalid_argument("ImplicitDiffusionSolver::initialize - empty neighbour table");
  }

  std::unordered_set<std::uint64_t> unique_edges;
  edges_.clear();
  unique_edges.reserve(static_cast<std::size_t>(neigh.n_rows * neigh.n_cols));

  auto encode = [](arma::uword i, arma::uword j) -> std::uint64_t {
    return (static_cast<std::uint64_t>(i) << 32) | static_cast<std::uint64_t>(j);
  };

  for (arma::uword i = 0; i < neighbours_.n_rows; ++i) {
    for (arma::uword j = 0; j < neighbours_.n_cols; ++j) {
      int neighbour = neighbours_(i, j);
      if (neighbour < 0) {
        continue;
      }
      arma::uword jj = static_cast<arma::uword>(neighbour);
      if (jj == i) {
        continue;
      }
      arma::uword a = std::min(i, jj);
      arma::uword b = std::max(i, jj);
      std::uint64_t key = encode(a, b);
      if (unique_edges.insert(key).second) {
        edges_.emplace_back(a, b);
      }
    }
  }

  arma::uword nnz = n + 2 * static_cast<arma::uword>(edges_.size());
  pattern_locations_.set_size(2, nnz);
  arma::uword cursor = 0;
  for (arma::uword i = 0; i < n; ++i) {
    pattern_locations_(0, cursor) = i;
    pattern_locations_(1, cursor) = i;
    ++cursor;
  }
  for (const auto &edge : edges_) {
    pattern_locations_(0, cursor) = edge.first;
    pattern_locations_(1, cursor) = edge.second;
    ++cursor;
    pattern_locations_(0, cursor) = edge.second;
    pattern_locations_(1, cursor) = edge.first;
    ++cursor;
  }

  arma::vec zeros(nnz, arma::fill::zeros);
  system_matrix_ = arma::sp_mat(pattern_locations_, zeros, n, n, true, true);
  rhs_.zeros(n);
  system_ready_ = false;
  initial_guess_.set_size(0);
  has_initial_guess_ = false;
}

void ImplicitDiffusionSolver::assembleSystem(
    const arma::vec &storativity,
    const arma::vec &source,
    const arma::vec &pressure_old,
    double delta_t,
    const std::function<double(arma::uword, arma::uword)> &transmissivity,
    const DirichletBoundary &dirichlet,
    double theta) {
  if (neighbours_.n_rows == 0) {
    throw std::logic_error("ImplicitDiffusionSolver::assembleSystem - solver not initialised");
  }
  arma::uword n = neighbours_.n_rows;
  if (storativity.n_elem != n || source.n_elem != n || pressure_old.n_elem != n) {
    std::ostringstream oss;
    oss << "ImplicitDiffusionSolver::assembleSystem - vector size mismatch"
        << " (expected " << n << ", got S=" << storativity.n_elem
        << ", Q=" << source.n_elem << ", p_old=" << pressure_old.n_elem
        << ")";
    throw std::invalid_argument(oss.str());
  }
  if (delta_t <= 0.0) {
    throw std::invalid_argument("ImplicitDiffusionSolver::assembleSystem - non-positive time step");
  }

  arma::vec mass_term = storativity / delta_t;
  rhs_ = mass_term % pressure_old + source;
  initial_guess_.set_size(n);
  initial_guess_ = pressure_old;
  has_initial_guess_ = true;

  std::vector<bool> is_dirichlet(n, false);
  arma::vec dirichlet_values(n, arma::fill::zeros);
  if (!dirichlet.elements.empty()) {
    if (dirichlet.elements.n_elem != dirichlet.values.n_elem) {
      throw std::invalid_argument("ImplicitDiffusionSolver::assembleSystem - Dirichlet data size mismatch");
    }
    for (arma::uword k = 0; k < dirichlet.elements.n_elem; ++k) {
      arma::uword idx = dirichlet.elements[k];
      if (idx >= n) {
        throw std::out_of_range("ImplicitDiffusionSolver::assembleSystem - Dirichlet index out of range");
      }
      is_dirichlet[idx] = true;
      dirichlet_values[idx] = dirichlet.values[k];
      if (initial_guess_.n_elem == n) {
        initial_guess_[idx] = dirichlet_values[idx];
      }
    }
  }

  arma::vec diag = mass_term;
  arma::vec values(pattern_locations_.n_cols, arma::fill::zeros);
  // Prepare p_used for L p_old: for Dirichlet nodes, use prescribed value
  arma::vec p_used = pressure_old;
  for (arma::uword i = 0; i < n; ++i) {
    if (is_dirichlet[i]) {
      p_used[i] = dirichlet_values[i];
    }
  }
  arma::vec Lp_old(n, arma::fill::zeros);

  // Diagonal positions first
  for (arma::uword i = 0; i < n; ++i) {
    values[i] = 0.0;  // to be filled later
  }

  // Off-diagonal entries follow the order of edges_; assemble matrix
  // scaled by theta and accumulate L p_old simultaneously using the
  // directional transmissivities.
  bool detected_nonsym = false;
  for (std::size_t k = 0; k < edges_.size(); ++k) {
    arma::uword i = edges_[k].first;
    arma::uword j = edges_[k].second;
    double Tij = transmissivity ? transmissivity(i, j) : 0.0;
    double Tji = transmissivity ? transmissivity(j, i) : 0.0;
    Tij = std::max(Tij, 0.0);
    Tji = std::max(Tji, 0.0);
    if (std::abs(Tij - Tji) > 1e-15) detected_nonsym = true;

    arma::uword col_idx = n + static_cast<arma::uword>(2 * k);
    arma::uword col_idx_sym = col_idx + 1;

    // Accumulate L p_old for both rows using p_used
    // Row i contribution from j
    Lp_old[i] += Tij * (p_used[i] - p_used[j]);
    // Row j contribution from i
    Lp_old[j] += Tji * (p_used[j] - p_used[i]);

    if (!is_dirichlet[i] && !is_dirichlet[j]) {
      diag[i] += theta * Tij;
      diag[j] += theta * Tji;
      values[col_idx] = -theta * Tij;       // row i, col j
      values[col_idx_sym] = -theta * Tji;   // row j, col i
    } else if (is_dirichlet[i] && !is_dirichlet[j]) {
      // Row j sees a fixed value at i with coupling Tji (scaled by theta)
      diag[j] += theta * Tji;
      rhs_[j] += theta * Tji * dirichlet_values[i];
      values[col_idx] = 0.0;
      values[col_idx_sym] = 0.0;
    } else if (!is_dirichlet[i] && is_dirichlet[j]) {
      // Row i sees a fixed value at j with coupling Tij
      diag[i] += theta * Tij;
      rhs_[i] += theta * Tij * dirichlet_values[j];
      values[col_idx] = 0.0;
      values[col_idx_sym] = 0.0;
    } else {
      values[col_idx] = 0.0;
      values[col_idx_sym] = 0.0;
    }
  }

  for (arma::uword i = 0; i < n; ++i) {
    if (is_dirichlet[i]) {
      values[i] = 1.0;
      rhs_[i] = dirichlet_values[i];
    } else {
      // Add the explicit part of the operator to RHS: -(1-theta) * L p_old
      rhs_[i] -= (1.0 - theta) * Lp_old[i];
      values[i] = std::max(diag[i], kZeroTolerance);
    }
  }

  system_matrix_ = arma::sp_mat(pattern_locations_, values, n, n, true, true);
  system_ready_ = true;
  nonsymmetric_ = detected_nonsym;
}

arma::vec ImplicitDiffusionSolver::solve(double tol,
                                         arma::uword max_iters,
                                         bool use_spilu,
                                         double pressure_correction_tol) const {
  if (!system_ready_) {
    throw std::logic_error("ImplicitDiffusionSolver::solve - system not assembled");
  }

  const arma::sp_mat &A = system_matrix_;
  const arma::vec &b = rhs_;
  arma::vec x;

#if defined(ARMA_USE_SUPERLU)
  if (use_spilu) {
    x.set_size(b.n_elem);
    bool ok = arma::spsolve(x, A, b, "superlu");
    if (!ok) {
      throw std::runtime_error("ImplicitDiffusionSolver::solve - SuperLU failed to converge");
    }
    initial_guess_ = x;
    has_initial_guess_ = true;
    return x;
  }
#endif

  if (has_initial_guess_ && initial_guess_.n_elem == b.n_elem) {
    x = initial_guess_;
  } else {
    // Use Jacobi-preconditioned initial guess to avoid breakdown at k=0
    arma::vec diag_entries0 = arma::vec(A.diag());
    arma::vec M0_inv = 1.0 / arma::clamp(diag_entries0, kZeroTolerance, arma::datum::inf);
    x = M0_inv % b;
  }

  // ---- Choose solver: BiCGSTAB for non-symmetric, CG for SPD ----
  // M^{-1} = diag(A)^{-1}  (safe-guard with tiny floor)
  arma::vec diag_entries = arma::vec(A.diag());
  arma::vec M_inv = 1.0 / arma::clamp(diag_entries, kZeroTolerance, arma::datum::inf);
  const double diag_min =
      std::max(static_cast<double>(diag_entries.min()), kZeroTolerance);
  const double correction_tol = std::max(pressure_correction_tol, 0.0);

  auto converged = [&](const arma::vec &r, double b_norm, double &rel_out) {
    rel_out = arma::norm(r, 2) / b_norm;
    if (rel_out <= tol) {
      return true;
    }
    if (correction_tol <= 0.0) {
      return false;
    }
    const double correction_estimate = arma::norm(r, "inf") / diag_min;
    return correction_estimate <= correction_tol;
  };

  auto apply_A = [&](const arma::vec &v) -> arma::vec {
    return A * v;
  };

  auto pcg = [&](arma::vec &x_inout, double &rel_out, arma::uword &iters_out) -> bool {
    arma::vec r = b - apply_A(x_inout);
    arma::vec z = M_inv % r;
    arma::vec p = z;
    double rz_old = arma::dot(r, z);
    const double b_norm = std::max(arma::norm(b, 2), kZeroTolerance);
    double rel = arma::norm(r, 2) / b_norm;
    if (converged(r, b_norm, rel)) {
      rel_out = rel;
      iters_out = 0;
      return true;
    }

    for (arma::uword k = 0; k < max_iters; ++k) {
      arma::vec Ap = apply_A(p);
      double denom = arma::dot(p, Ap);
      if (!std::isfinite(denom) || denom <= 0.0) {
        rel_out = rel;
        iters_out = k;
        return false;
      }
      double alpha = rz_old / denom;
      x_inout += alpha * p;
      r -= alpha * Ap;

      if (converged(r, b_norm, rel)) {
        rel_out = rel;
        iters_out = k + 1;
        return true;
      }

      z = M_inv % r;
      double rz_new = arma::dot(r, z);
      if (!std::isfinite(rz_new) || rz_old == 0.0) {
        rel_out = rel;
        iters_out = k + 1;
        return false;
      }
      double beta = rz_new / rz_old;
      p = z + beta * p;
      rz_old = rz_new;
    }

    rel_out = arma::norm(r, 2) / b_norm;
    iters_out = max_iters;
    return false;
  };

  auto bicgstab = [&](arma::vec &x_inout, double &rel_out, arma::uword &iters_out) -> bool {
    const double b_norm = std::max(arma::norm(b, 2), kZeroTolerance);
    arma::vec r = b - apply_A(x_inout);
    arma::vec r_hat = r; // shadow residual (avoid exact orthogonality)
    arma::vec v = arma::zeros<arma::vec>(r.n_elem);
    arma::vec p = arma::zeros<arma::vec>(r.n_elem);
    double rho_old = 1.0, alpha = 1.0, omega = 1.0;
    double rel = arma::norm(r, 2) / b_norm;
    if (converged(r, b_norm, rel)) { rel_out = rel; iters_out = 0; return true; }
    for (arma::uword k = 0; k < max_iters; ++k) {
      double rho_new = arma::dot(r_hat, r);
      if (std::abs(rho_new) < kZeroTolerance) { rel_out = rel; iters_out = k; return false; }
      double beta = (rho_new / rho_old) * (alpha / std::max(omega, kZeroTolerance));
      p = r + beta * (p - omega * v);
      // preconditioning: z = M^{-1} p
      arma::vec z = M_inv % p;
      v = apply_A(z);
      double rhat_v = arma::dot(r_hat, v);
      if (std::abs(rhat_v) < kZeroTolerance) { rel_out = rel; iters_out = k; return false; }
      alpha = rho_new / rhat_v;
      arma::vec s = r - alpha * v;
      double s_norm = arma::norm(s, 2);
      double s_rel = s_norm / b_norm;
      if (converged(s, b_norm, s_rel)) { x_inout += alpha * z; rel_out = s_rel; iters_out = k + 1; return true; }
      // t = A M^{-1} s
      arma::vec y = M_inv % s;
      arma::vec t = apply_A(y);
      double tt = arma::dot(t, t);
      if (tt <= kZeroTolerance) { rel_out = rel; iters_out = k; return false; }
      omega = arma::dot(t, s) / tt;
      x_inout += alpha * z + omega * y;
      r = s - omega * t;
      if (converged(r, b_norm, rel)) { rel_out = rel; iters_out = k + 1; return true; }
      if (std::abs(omega) < kZeroTolerance) { rel_out = rel; iters_out = k + 1; return false; }
      rho_old = rho_new;
    }
    rel_out = arma::norm(r, 2) / b_norm;
    iters_out = max_iters;
    return false;
  };

  double final_rel = std::numeric_limits<double>::infinity();
  arma::uword final_iters = 0;
  bool ok = false;
  // Prefer BiCGSTAB first for robustness; use CG only if clearly SPD and BiCGSTAB fails
  ok = bicgstab(x, final_rel, final_iters);
  if (!ok && !nonsymmetric_) {
    double rel2 = final_rel; arma::uword it2 = final_iters;
    arma::vec x2 = x;
    bool ok2 = pcg(x2, rel2, it2);
    if (ok2) { x = std::move(x2); final_rel = rel2; final_iters = it2; ok = true; }
  }
  if (!ok) {
    // Fallback: damped Jacobi smoothing to obtain a safe approximate solution
    arma::vec xj = x;
    arma::vec r = b - A * xj;
    const double b_norm = std::max(arma::norm(b, 2), kZeroTolerance);
    double rel = arma::norm(r, 2) / b_norm;
    const double omega = 0.8; // damping
    arma::uword k;
    for (k = 0; k < std::min<arma::uword>(max_iters, 500u); ++k) {
      xj += omega * (M_inv % r);
      r = b - A * xj;
      if (converged(r, b_norm, rel)) { break; }
    }
    if (converged(r, b_norm, rel)) {
      x = xj;
      final_rel = rel; final_iters = k;
      ok = true;
    } else {
      has_initial_guess_ = false;
      double diag_max = diag_entries.max();
      const double correction_estimate = arma::norm(r, "inf") / diag_min;
      std::ostringstream oss;
      oss << "ImplicitDiffusionSolver::solve - Krylov+Jacobi failed after "
          << final_iters << " (rel=" << final_rel << ") and " << k
          << " Jacobi iters (rel=" << rel << "). diag range [" << diag_min
          << ", " << diag_max << "], rhs norm = " << arma::norm(b, 2)
          << ", pressure correction estimate = " << correction_estimate
          << " Pa";
      throw std::runtime_error(oss.str());
    }
  }

  initial_guess_ = x;
  has_initial_guess_ = true;
  return x;
}

}  // namespace EQSim
