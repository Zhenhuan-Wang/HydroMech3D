#ifndef EQSIM_IMPLICITDIFFUSION_HPP
#define EQSIM_IMPLICITDIFFUSION_HPP

#include <armadillo>
#include <functional>
#include <stdexcept>
#include <vector>

namespace EQSim {

/**
 * @brief Backward-Euler diffusion solver on the element-centered mesh.
 *
 * The solver assembles the implicit system (S/\Delta t)I + L(T) and solves
 * it with conjugate gradients via arma::spsolve.  The sparsity pattern is
 * precomputed from the neighbour list and reused between assemblies.
 */
class ImplicitDiffusionSolver {
 public:
  /// Small container describing Dirichlet boundary conditions.
  struct DirichletBoundary {
    arma::uvec elements;   //!< Global indices of constrained elements
    arma::vec values;      //!< Prescribed pressures at those elements
  };

  /// Construct an empty solver; call initialize() before assembly.
  ImplicitDiffusionSolver();

  /// Construct and initialise directly from the neighbour table.
  explicit ImplicitDiffusionSolver(const arma::imat &neigh);

  /// Initialise the sparsity pattern from the neighbour list.
  void initialize(const arma::imat &neigh);

  /**
   * @brief Assemble the linear system for the implicit step.
   *
   * @param storativity   Element storativity (S) vector.
   * @param source        Source term vector (Q).
   * @param pressure_old  Previous pressure p^n.
   * @param delta_t       Time increment \Delta t.
   * @param transmissivity Functor returning transmissivity T_{ij}.
   * @param dirichlet     Optional Dirichlet boundary data (may be empty).
   */
  void assembleSystem(
      const arma::vec &storativity,
      const arma::vec &source,
      const arma::vec &pressure_old,
      double delta_t,
      const std::function<double(arma::uword, arma::uword)> &transmissivity,
      const DirichletBoundary &dirichlet = DirichletBoundary{},
      double theta = 1.0);

  /**
   * @brief Solve the assembled system for the new pressure p^{n+1}.
   *
   * @param tol          Relative residual tolerance for the iterative solve.
   * @param max_iters    Maximum iterative-solver iterations.
   * @param use_spilu    Use the available direct sparse backend if true.
   * @param pressure_correction_tol
   *   Accept the iterate if the Jacobi correction estimate is below this
   *   pressure tolerance [Pa]. Set to 0 to disable this criterion.
   * @return arma::vec   The converged pressure.
   */
  arma::vec solve(double tol = 1.0e-10,
                  arma::uword max_iters = 2000,
                  bool use_spilu = false,
                  double pressure_correction_tol = 0.0) const;

  /// Access the system matrix assembled for the last step.
  const arma::sp_mat &systemMatrix() const { return system_matrix_; }

  /// Access the right-hand side vector assembled for the last step.
  const arma::vec &rhs() const { return rhs_; }

 private:
  arma::imat neighbours_;
  arma::umat pattern_locations_;
  std::vector<std::pair<arma::uword, arma::uword>> edges_;
  mutable arma::vec rhs_;
  mutable arma::sp_mat system_matrix_;
  mutable bool system_ready_;
  mutable arma::vec initial_guess_;
  mutable bool has_initial_guess_;
  mutable bool nonsymmetric_;
};

}  // namespace EQSim

#endif  // EQSIM_IMPLICITDIFFUSION_HPP
