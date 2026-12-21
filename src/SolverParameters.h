//
// Created by Federico Ciardo on 03.10.21. All rights reserved.
//

#ifndef INC_3DEQSIM_SRC_SOLVERPARAMETERS_H
#define INC_3DEQSIM_SRC_SOLVERPARAMETERS_H

#include <array>
#include <cstddef>
#include <string>

#include "Fluid/ElementDirichletBoundary.h"

//
// This structure collects global parameters controlling the numerical solver.
//

namespace EQSim {

enum class TectonicLoadingMode {
  ConstantLoadingRate = 0,
  LoadingVelocityVector = 1,
  RegionalStressRate = 2
};

struct SolverParameters {
  double initial_time;
  double time_Step;
  double maximum_time;
  double maximum_time_step{1.0e5}; // maximum allowed adaptive time step [s]
  // Embedded RK error tolerance (looser default for practical runs)
  double tolerance_RK = 1e-3;
  double time_step_amplification_factor;
  double time_step_reduction_factor;
  // Zero disables periodic cumulative time-marching profile reports.
  int profile_report_every_accepted_steps{100};
  int export_current_solution_every_i_time_steps_;
  int export_stress_every_i_time_steps_;
  double loading_rate; // default scalar loading slip rate [m/s]
  TectonicLoadingMode tectonic_loading_mode{
      TectonicLoadingMode::ConstantLoadingRate};
  std::array<double, 3> loading_velocity_vector{{0.0, 0.0, 0.0}}; // [m/s]
  // Regional Cauchy stress-rate tensor components in global coordinates
  // ordered as Sxx, Syy, Szz, Sxy, Sxz, Syz [Pa/s].
  std::array<double, 6> regional_stress_rate{{0.0, 0.0, 0.0,
                                              0.0, 0.0, 0.0}};
  double adaptive_dt_constant{0.5}; // default value, used to adapt the time step based on the slip rate
  // Implicit pressure accuracy controls (relaxed defaults so implicit dt is not overly
  // constrained compared to explicit-like limits)
  double pressure_rel_tol{1e-2};      // relative tolerance on pressure change per step
  double pressure_abs_tol{50.0};      // absolute tolerance [Pa]
  double pressure_min_tol{1.0};       // numerical floor for pressure-change tolerance [Pa]
  double pressure_reference_scale{1.0e6}; // pressure scale used by mixed tolerance [Pa]
  double pressure_coulomb_safety{0.0}; // fraction of Coulomb margin allowed as pressure error
  double pressure_effective_stress_safety{0.0}; // fraction of sigma_eff allowed as pressure error
  double pressure_cfl_max{200.0};     // permit much larger diffusion CFL for implicit
  double pressure_safety{0.95};       // slightly less conservative safety factor
  double pressure_cfl_quantile{0.98}; // aggregate by high quantile to avoid outliers
  double pressure_dpdt_quantile{0.98};
  int    pressure_limit_enable{0};    // disable limiter by default for faster runs
  double pressure_linear_solver_tolerance{1e-7}; // relative residual tolerance for implicit pressure solves
  double pressure_linear_solver_absolute_tolerance{1e-3}; // accepted estimated pressure correction [Pa]
  int pressure_linear_solver_max_iterations{2000};
  // (No interseismic special growth; dt growth controlled by amplification factor and maximum_time_step.)
  // Boundary condition applied to the fluid pressure field. Supported values
  // are "Dirichlet" and "Neumann". Default is Neumann to model a closed
  // hydraulic system unless an input file explicitly requests Dirichlet.
  std::string pressure_boundary_condition{"Neumann"};
  ElementDirichletBoundary pressure_dirichlet;
  // Fluid pressure time integration scheme. Supported values are "implicit"
  // and "explicit". Default is implicit.
  std::string fluid_pressure_solver{"implicit"};
  // Global operator backend. Supported values are "hmatrix",
  // "direct", and "periodic_fft_s1".
  // "hmatrix" uses H-matrix implementations for every available elastic and
  // poroelastic operator; "direct" uses dense/direct evaluation and errors if
  // a requested dense path is unavailable. The direct dense path is currently
  // implemented only for rectangular full-space meshes.
  std::string operator_backend{"hmatrix"};
  double periodic_loading_width_m{0.0};
  // Legacy alias kept synchronized with operator_backend for older call sites.
  std::string elastic_operator_backend{"hmatrix"};
  // H-matrix construction, diagnostics, and persistent factor storage.
  // An empty matrix directory disables persistence. Structure files fall back
  // to Results path/hmatrix when diagnostics are requested without storage.
  double hmatrix_aca_tolerance{1.0e-4};
  double hmatrix_admissibility{2.0};
  std::size_t hmatrix_leaf_size{64};
  bool hmatrix_export_structure{false};
  bool hmatrix_plot_structure{false};
  std::string hmatrix_matrix_directory;
  // Fault source modes used by the elastic operator. Quasi-dynamic
  // rate-and-state runs are shear-only by default; "full_mode" keeps the
  // opening source mode for inputs that need it.
  std::string problem_type{"shear_only"};
  // Enables on-fault poroelastic pressure coupling. The coupling mode below
  // determines whether the response is used as a static undrained pressure or
  // as a diffusive pressure source.
  int poroelasticity_enabled{0};
  double skempton_coefficient{0.0};
  // Poroelastic pressure coupling mode:
  // - "static_undrained": legacy behavior, add undrained pressure directly to
  //   friction.
  // - "diffusive_source": add d(p_undrained)/dt as an on-fault pressure source
  //   and use only the evolved pressure in friction.
  std::string poroelastic_pressure_coupling{"static_undrained"};
  // Legacy receiver-offset knobs kept for input compatibility. The undrained
  // poroelastic pressure used by fault friction is evaluated on fault centroids.
  double poroelastic_receiver_offset{0.0};
  double poroelastic_receiver_element_scale{0.0};
  int off_fault_poroelasticity_enabled{0};
  std::string off_fault_poroelastic_bulk_mesh_type{"layered_box"};
  std::array<double, 6> off_fault_poroelastic_padding{{0.0, 0.0, 0.0,
                                                       0.0, 0.0, 0.0}};
  std::array<int, 3> off_fault_poroelastic_cell_counts{{0, 0, 0}};
  double off_fault_poroelastic_biot_coefficient{1.0};
  double off_fault_poroelastic_skempton_coefficient{-1.0};
  double off_fault_poroelastic_regularization_length{-1.0};
  std::size_t off_fault_poroelastic_hmatrix_leaf_size{64};
  double off_fault_poroelastic_hmatrix_eta{2.0};
  double off_fault_poroelastic_hmatrix_eps_aca{1.0e-4};
  int off_fault_poroelastic_hmatrix_threads{-1};
  // Legacy parameter kept for backward compatibility. Slip direction is now
  // computed dynamically from the evolving shear traction vector.
  int slip_direction{-1};
};

}  // namespace EQSim

#endif  // INC_3DEQSIM_SRC_SOLVERPARAMETERS_H
