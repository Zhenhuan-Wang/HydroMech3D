// Created by Federico Ciardo on 30.08.21. All rights reserved.

// Inclusion from Standard library
#include <iostream>
#include <armadillo> // Include Armadillo library
#include "Fault/FrictionProperties.h"
#include "Fault/PermeabilityProperties.h"
#include "RK45.h"
#include "TimeIntegration/RKStageKinematics.h"
#include "TimeIntegration/AdaptiveStep.h"
#include "TimeIntegration/ExplicitPressure.h"
#include "TimeIntegration/RKF45.h"
#include "TimeIntegration/StepProfile.h"
#include "TimeIntegration/TectonicLoading.h"
#include "Elasticity/SolidMatrixProperties.h"
#include "Fluid/FluidStepper.h"
#include "Mesh/Utils.h"
#include "Elasticity/ElasticOperator.h"
#include "Poroelasticity/Poroelasticity.h"
#include "Output/RunOutput.h"
#include "Fluid/AnalyticalVolumePorePressure.h"
#include "Poroelasticity/OffFaultPoroelasticity.h"
#include "Parallel/MpiContext.h"
#include <chrono>
#include <limits>
#include <fstream>
#include <memory>
#include <cmath>
#include <cstdlib>
#include <array>
#include <algorithm>
#include <vector>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <functional>
#include <stdexcept>

namespace EQSim {
void RK45::Solve(bool restarting) {
    const Mesh &FaultMesh = Solution_.getMesh();
    arma::uword Nelts = FaultMesh.getNumberOfElts();
    const EQSim::SolidMatrixProperties &solid_matrix_properties =
        Solution_.getSolidMatrixProperties();
    double E  = solid_matrix_properties.getYoungModulus();
    double nu = solid_matrix_properties.getPoissonRatio();
    double mu = solid_matrix_properties.getShearModulus();
    double cs = solid_matrix_properties.getShearWaveSpeed();
    const EQSim::SolverParameters &solver_parameters =
        Solution_.getSolverParametersStructure();
    const bool shear_only_sources = solver_parameters.problem_type == "shear_only";
    const bool use_poroelasticity =
        solver_parameters.poroelasticity_enabled != 0 &&
        std::abs(solver_parameters.skempton_coefficient) > 0.0;
    const double skempton_coefficient = solver_parameters.skempton_coefficient;
    std::filesystem::path results_dir = Solution_.getResPath();
    RunOutput output(Solution_, has_observation_mesh_ ? &observation_mesh_ : nullptr);

    EQSim::ElasticOperatorConfig elastic_operator_config;
    elastic_operator_config.backend = solver_parameters.operator_backend;
    elastic_operator_config.periodic_loading_width_m = solver_parameters.periodic_loading_width_m;
    elastic_operator_config.shear_only_sources = shear_only_sources;
    elastic_operator_config.need_mean_stress = use_poroelasticity;
    elastic_operator_config.hmatrix_leaf_size =
        solver_parameters.hmatrix_leaf_size;
    elastic_operator_config.hmatrix_eta =
        solver_parameters.hmatrix_admissibility;
    elastic_operator_config.hmatrix_eps_aca =
        solver_parameters.hmatrix_aca_tolerance;
    elastic_operator_config.hmatrix_export_structure =
        solver_parameters.hmatrix_export_structure;
    elastic_operator_config.hmatrix_plot_structure =
        solver_parameters.hmatrix_plot_structure;
    elastic_operator_config.hmatrix_output_directory =
        (results_dir / "hmatrix").string();
    elastic_operator_config.hmatrix_matrix_directory =
        solver_parameters.hmatrix_matrix_directory;
    elastic_operator_config.hmatrix_file_prefix =
        Solution_.getBaseFileName();
    const std::unique_ptr<EQSim::ElasticOperator> elastic_operator =
        EQSim::MakeElasticOperator(FaultMesh, solid_matrix_properties,
                                   elastic_operator_config);
    std::cout << "Problem type: " << solver_parameters.problem_type
              << std::endl;

    EQSim::PermeabilityProperties *PermPtr = Solution_.getPermeabPtr();
    EQSim::FrictionProperties *FricPtr = Solution_.getFrictionPtr();
    const EQSim::FluidProperties &FluidProperties = Solution_.getFluidProperties();
    const EQSim::FluidFlowProperties &FluidFlowProperties =
        Solution_.getFluidFlowProperties();
    const double viscosity = FluidProperties.getFluidViscosity();
    const arma::vec &fluid_compressibility =
        FluidProperties.getFluidCompressibility();
    bool neumann_bc = (solver_parameters.pressure_boundary_condition == "Neumann");
    // The leakoff mode reuses the whole on-fault diffusion machinery and adds a
    // Robin exchange term with the analytical bulk field, so it counts as fault
    // pressure flow here.
    const bool use_bulk_leakoff = FluidFlowProperties.usesBulkLeakoff();
    const bool use_fault_pressure_flow =
        FluidFlowProperties.usesFaultDiffusion() || use_bulk_leakoff;
    const bool use_analytical_volume_pressure =
        FluidFlowProperties.usesAnalyticalVolumeDiffusion();
    bool use_implicit_pressure =
        use_fault_pressure_flow &&
        (solver_parameters.fluid_pressure_solver != "explicit");
    const bool use_poroelastic_diffusive_source =
        use_poroelasticity &&
        solver_parameters.poroelastic_pressure_coupling == "diffusive_source";
    const bool use_poroelastic_static_friction =
        use_poroelasticity && !use_poroelastic_diffusive_source;
    std::cout << "Fluid flow mode: " << FluidFlowProperties.modeName()
              << std::endl;
    if (use_bulk_leakoff) {
        if (FluidFlowProperties.hasLeakoffRate()) {
            std::cout << "Leakoff coefficient: "
                      << FluidFlowProperties.getLeakoffRate() << " 1/s"
                      << std::endl;
        } else {
            std::cout << "Leakoff exchange length: "
                      << FluidFlowProperties.getExchangeLength()
                      << " m (coefficient derived per fault element)"
                      << std::endl;
        }
    }
    if (use_fault_pressure_flow) {
        std::cout << "Fluid pressure solver: "
                  << (use_implicit_pressure ? "implicit" : "explicit")
                  << std::endl;
    }
    if (use_poroelastic_diffusive_source && !use_fault_pressure_flow) {
        throw std::runtime_error(
            "Poroelastic pressure coupling 'diffusive_source' requires on-fault pressure diffusion.");
    }
    if (use_poroelasticity) {
        std::cout << "Poroelastic pressure coupling: "
                  << (use_poroelastic_diffusive_source
                          ? "diffusive_source (d(p_undrained)/dt enters pressure equation)"
                          : "static_undrained (legacy direct-friction pressure)")
                  << std::endl;
    }
    // Get Injection properties
    const Injection &InjectionObj = Solution_.getInjectionObj();
    arma::uword srcIdx = InjectionObj.getSourceElement1();
    if (use_fault_pressure_flow && srcIdx >= Nelts) {
        throw std::out_of_range("Injection source element index is out of range for the current mesh.");
    }
    if (!use_fault_pressure_flow && srcIdx >= Nelts) {
        srcIdx = 0;
    }
    // In leakoff mode the injection schedule drives the off-fault (bulk) well,
    // so none of the on-fault source controls apply.
    const bool use_source_pressure_control =
        use_fault_pressure_flow && !use_bulk_leakoff &&
        InjectionObj.isPressureControl();
    const bool use_rate_control_max_pressure_hold =
        use_fault_pressure_flow && InjectionObj.isRateControl() &&
        InjectionObj.hasMaxPressure();
    std::unique_ptr<EQSim::AnalyticalVolumePorePressure>
        analytical_volume_pressure;
    if (use_analytical_volume_pressure || use_bulk_leakoff) {
        analytical_volume_pressure =
            std::make_unique<EQSim::AnalyticalVolumePorePressure>(
                FluidFlowProperties, FluidProperties, InjectionObj, FaultMesh);
    }
    // Get Fault properties & initial conditions from solution obj
    const FaultProperties &FaultProperties = Solution_.getFaultProperties();
    const EQSim::DilatancyProperties &dilatancy_properties =
        FaultProperties.getDilatancyProperties();
    const bool use_dilatancy = dilatancy_properties.isEnabled();
    if (use_dilatancy && !use_fault_pressure_flow) {
        throw std::runtime_error(
            "Segall-Rice dilatancy/compaction requires on-fault pressure diffusion.");
    }
    if (use_dilatancy) {
        std::cout << "Dilatancy/compaction coupling: Segall-Rice gouge "
                  << "porosity source in the surface pressure equation"
                  << std::endl;
    }
    const arma::vec &fault_porosity = FaultProperties.getFaultPorosity();
    const arma::vec &void_compressibility =
        FaultProperties.getFaultVoidCompressibility();
    if (fluid_compressibility.n_elem != Nelts ||
        fault_porosity.n_elem != Nelts ||
        void_compressibility.n_elem != Nelts) {
        throw std::runtime_error(
            "RK45::Solve - fluid compressibility, fault porosity and void "
            "compressibility must all be defined element-wise");
    }
    // Fault storativity S = phi * (c_f + c_void), element-wise and constant in
    // time, so it is assembled once here.
    arma::vec storativity_vec(Nelts, arma::fill::zeros);
    for (arma::uword I = 0; I < Nelts; ++I) {
        storativity_vec[I] =
            fault_porosity[I] *
            (fluid_compressibility[I] + void_compressibility[I]);
    }
    const arma::vec &initial_DDs = FaultProperties.getInitialDDs();
    if (initial_DDs.n_elem != 3 * Nelts) {
        throw std::runtime_error(
            "Initial DD vector size is inconsistent with the active mesh.");
    }
    std::unique_ptr<EQSim::OffFaultPoroelasticity> off_fault_poroelasticity;
    const bool off_fault_poroelasticity_enabled =
        solver_parameters.off_fault_poroelasticity_enabled != 0;
    const bool use_off_fault_poroelasticity =
        off_fault_poroelasticity_enabled &&
        solver_parameters.off_fault_poroelastic_biot_coefficient > 0.0 &&
        solver_parameters.off_fault_poroelastic_skempton_coefficient > 0.0;
    if (off_fault_poroelasticity_enabled) {
        if (FaultMesh.getElementType() != MeshElementType::Rectangle ||
            FaultMesh.usesHalfSpaceKernel()) {
            throw std::runtime_error(
                "Off-fault poroelastic body-force feedback currently requires "
                "a rectangular full-space fault mesh.");
        }
    }
    if (use_off_fault_poroelasticity) {
        EQSim::OffFaultPoroelasticOptions off_fault_options;
        off_fault_options.padding =
            solver_parameters.off_fault_poroelastic_padding;
        off_fault_options.cell_counts =
            solver_parameters.off_fault_poroelastic_cell_counts;
        off_fault_options.biot_coefficient =
            solver_parameters.off_fault_poroelastic_biot_coefficient;
        off_fault_options.skempton_coefficient =
            solver_parameters.off_fault_poroelastic_skempton_coefficient;
        off_fault_options.point_force_regularization_length =
            solver_parameters.off_fault_poroelastic_regularization_length;
        off_fault_options.shear_only_sources = shear_only_sources;
        off_fault_options.operator_backend =
            solver_parameters.operator_backend;
        off_fault_options.hmatrix_leaf_size =
            solver_parameters.off_fault_poroelastic_hmatrix_leaf_size;
        off_fault_options.hmatrix_eta =
            solver_parameters.off_fault_poroelastic_hmatrix_eta;
        off_fault_options.hmatrix_eps_aca =
            solver_parameters.off_fault_poroelastic_hmatrix_eps_aca;
        off_fault_options.hmatrix_threads =
            solver_parameters.off_fault_poroelastic_hmatrix_threads;
        off_fault_poroelasticity =
            std::make_unique<EQSim::OffFaultPoroelasticity>(
                FaultMesh, E, nu, off_fault_options);
        std::cout << "Off-fault poroelastic body-force feedback enabled: "
                  << off_fault_poroelasticity->cellCount()
                  << " bulk cells, " << off_fault_poroelasticity->faceCount()
                  << " internal pressure-jump faces, alpha="
                  << off_fault_options.biot_coefficient << ", B_bulk="
                  << off_fault_options.skempton_coefficient
                  << ", point-force regularization length="
                  << off_fault_poroelasticity->regularizationLength()
                  << " m, operator backend="
                  << off_fault_poroelasticity->operatorBackend();
        if (off_fault_poroelasticity->usingBulkPressureHMatrix()) {
            std::cout << ", bulk-pressure H-matrix avg compression ratio="
                      << off_fault_poroelasticity
                             ->bulkPressureHMatrixCompressionRatio();
        }
        if (off_fault_poroelasticity->usingPressureTractionHMatrix()) {
            std::cout << ", cell-pressure traction H-matrix avg compression ratio="
                      << off_fault_poroelasticity
                             ->pressureTractionHMatrixCompressionRatio();
        }
        std::cout << std::endl;
    }
    // Get neighbour 2D array & get the boundary elements
    const arma::imat &neigh_elts = Solution_.getNeighElts();
    if (neigh_elts.n_rows != Nelts) {
        std::cerr << "Warning: neighbour table row count (" << neigh_elts.n_rows
                  << ") differs from mesh element count (" << Nelts << ")" << std::endl;
    }
    // Get boundary elements
    const arma::ivec &boundary_elts = FaultMesh.getBoundaryElements();
    const arma::vec &initial_pressure = Solution_.getInitPressure();
    std::vector<arma::uword> pressure_dirichlet_element_vector;
    std::vector<double> pressure_dirichlet_value_vector;
    const auto upsert_pressure_dirichlet =
        [&](arma::uword element, double value) {
            for (std::size_t k = 0;
                 k < pressure_dirichlet_element_vector.size(); ++k) {
                if (pressure_dirichlet_element_vector[k] == element) {
                    pressure_dirichlet_value_vector[k] = value;
                    return;
                }
            }
            pressure_dirichlet_element_vector.push_back(element);
            pressure_dirichlet_value_vector.push_back(value);
        };
    if (!neumann_bc) {
        for (arma::uword be = 0; be < boundary_elts.n_elem; ++be) {
            const int raw_index = boundary_elts[be];
            if (raw_index >= 0 && static_cast<arma::uword>(raw_index) < Nelts) {
                const arma::uword element =
                    static_cast<arma::uword>(raw_index);
                upsert_pressure_dirichlet(element, initial_pressure[element]);
            }
        }
    }
    const auto &configured_pressure_dirichlet =
        solver_parameters.pressure_dirichlet;
    if (configured_pressure_dirichlet.elements.size() !=
        configured_pressure_dirichlet.values.size()) {
        throw std::runtime_error(
            "Pressure Dirichlet boundary element/value counts differ.");
    }
    for (std::size_t k = 0;
         k < configured_pressure_dirichlet.elements.size(); ++k) {
        const std::size_t element = configured_pressure_dirichlet.elements[k];
        if (element >= Nelts) {
            throw std::out_of_range(
                "Pressure Dirichlet boundary element is outside the fault mesh.");
        }
        upsert_pressure_dirichlet(
            static_cast<arma::uword>(element),
            configured_pressure_dirichlet.values[k]);
    }
    const arma::uvec pressure_dirichlet_elements =
        arma::conv_to<arma::uvec>::from(pressure_dirichlet_element_vector);
    const arma::vec pressure_dirichlet_values =
        arma::conv_to<arma::vec>::from(pressure_dirichlet_value_vector);
    std::vector<bool> is_pressure_dirichlet(Nelts, false);
    for (arma::uword k = 0; k < pressure_dirichlet_elements.n_elem; ++k) {
        is_pressure_dirichlet[pressure_dirichlet_elements[k]] = true;
    }
    if (!configured_pressure_dirichlet.empty()) {
        std::cout << "Explicit pressure Dirichlet constraints: "
                  << configured_pressure_dirichlet.elements.size()
                  << " fault elements" << std::endl;
    }
    // Absolute pore pressure in the bulk at the fault-element centroids
    // (background + point-source Green's function). This is what the leakoff
    // term compares the fault pressure against.
    auto bulk_pressure_at = [&](double eval_time) -> arma::vec {
        if (!analytical_volume_pressure) {
            return initial_pressure;
        }
        return arma::vec(initial_pressure +
                         analytical_volume_pressure->pressureChange(eval_time));
    };
    // Bulk permeability for the leakoff coefficient, resolved the same way the
    // analytical solution resolves it.
    double bulk_permeability_for_leakoff = FluidFlowProperties.getPermeability();
    if (bulk_permeability_for_leakoff <= 0.0 &&
        FluidFlowProperties.hasHydraulicDiffusivity() &&
        FluidFlowProperties.hasStorageCoefficient()) {
        bulk_permeability_for_leakoff =
            FluidFlowProperties.getHydraulicDiffusivity() * viscosity *
            FluidFlowProperties.getStorageCoefficient();
    }
    auto analytical_pressure_at = [&](double eval_time) -> arma::vec {
        if (!use_analytical_volume_pressure) {
            return initial_pressure;
        }
        return arma::vec(initial_pressure +
                         analytical_volume_pressure->pressureChange(eval_time));
    };
    // Sources remain pressure rates Q/(h*S). The fluid backend constructs
    // conservative shared fluxes from k*h/mu and divides by cell capacity
    // A*h*S. The legacy per-area source branch is not used.
    const bool per_area_form = false;

    arma::vec half_length_a(Nelts, arma::fill::zeros);
    arma::vec half_length_b(Nelts, arma::fill::zeros);
    arma::vec elem_area(Nelts, arma::fill::zeros);
    const arma::mat &centroids_all = FaultMesh.getCentroids();
    const arma::mat &coordinates_all = FaultMesh.getCoordinates();
    const arma::imat &connectivity_all = FaultMesh.getNodesConnettivity();
    for (arma::uword I = 0; I < Nelts; ++I) {
        EQSim::ElementData element_geometry = FaultMesh.getElementData(I);
        elem_area[I] = std::max(element_geometry.getAreaElt(), 1.0e-30);
        if (FaultMesh.getElementType() == MeshElementType::Triangle) {
            // Use an area-equivalent length scale for time-step estimates on
            // triangles.
            const double h = std::sqrt(elem_area[I]);
            half_length_a[I] = 0.5 * h;
            half_length_b[I] = 0.5 * h;
        } else {
            half_length_a[I] = std::max(element_geometry.getA(), 1.0e-30);
            half_length_b[I] = std::max(element_geometry.getB(), 1.0e-30);
        }
    }
    auto fluid_backend = make_fluid_backend_(
        {neigh_elts, coordinates_all, connectivity_all, centroids_all, elem_area});
    if (!fluid_backend) {
        throw std::runtime_error("Fluid backend factory returned no backend");
    }
    EQSim::FluidStepper fluid_stepper(*fluid_backend);
    arma::vec insitu_tractions = Solution_.getInsituTractions();
    arma::vec load_dir_cos(Nelts, arma::fill::zeros);
    arma::vec load_dir_sin(Nelts, arma::fill::zeros);
    for (arma::uword i = 0; i < Nelts; ++i) {
        double tau1 = insitu_tractions[3 * i];
        double tau2 = insitu_tractions[3 * i + 1];
        double tau_norm = std::hypot(tau1, tau2);
        if (tau_norm > 1.0e-18) {
            load_dir_cos[i] = tau1 / tau_norm;
            load_dir_sin[i] = tau2 / tau_norm;
        } else {
            load_dir_cos[i] = 1.0;
            load_dir_sin[i] = 0.0;
        }
    }
    // Initialization
    // Reuse each stage's dt-scaled increments across trials. State and
    // speed evolve in log10 coordinates, slip in m and porosity as a fraction.
    rkf45::Slopes friction_slip_slopes, friction_state_slopes;
    rkf45::Slopes friction_slip_speed_slopes, friction_porosity_slopes;
    for (std::size_t stage = 0; stage < rkf45::stage_weights.size(); ++stage) {
        friction_slip_slopes[stage].zeros(Nelts);
        friction_state_slopes[stage].zeros(Nelts);
        friction_slip_speed_slopes[stage].zeros(Nelts);
        if (use_dilatancy) friction_porosity_slopes[stage].zeros(Nelts);
    }

    auto clamp_source_pressure = [&](double pressure_value) {
        if (!InjectionObj.hasMaxPressure()) {
            return pressure_value;
        }
        return std::min(pressure_value, InjectionObj.getMaxPressure());
    };

    auto source_target_pressure = [&](double eval_time) {
        return clamp_source_pressure(InjectionObj.targetPressureAt(eval_time));
    };

    auto rate_control_hold_active = [&](double source_pressure) {
        if (!use_rate_control_max_pressure_hold) {
            return false;
        }
        const double max_pressure = InjectionObj.getMaxPressure();
        const double tolerance =
            1.0e-9 * std::max(1.0, std::abs(max_pressure));
        return source_pressure >= (max_pressure - tolerance);
    };

    auto source_pressure_is_dirichlet = [&](double source_pressure) {
        return rate_control_hold_active(source_pressure);
    };

    auto constrained_source_pressure = [&](double eval_time) {
        if (use_source_pressure_control) {
            return source_target_pressure(eval_time);
        }
        return InjectionObj.getMaxPressure();
    };

    auto calculate_stage_q_vector = [&](double eval_time,
                                        double source_pressure) {
        if (!use_fault_pressure_flow) {
            return arma::vec(Nelts, arma::fill::zeros);
        }
        if (use_bulk_leakoff) {
            // The injection schedule feeds the bulk Green's function instead;
            // the fault receives fluid only through the leakoff term.
            return arma::vec(Nelts, arma::fill::zeros);
        }
        if (source_pressure_is_dirichlet(source_pressure)) {
            return arma::vec(Nelts, arma::fill::zeros);
        }
        return InjectionObj.calculate_Q_vector(FaultMesh, FluidProperties,
                                               eval_time);
    };

    auto apply_pressure_constraints_vec = [&](arma::vec& vec, double eval_time) {
        if (!use_fault_pressure_flow) {
            return;
        }
        for (arma::uword k = 0; k < pressure_dirichlet_elements.n_elem; ++k) {
            vec[pressure_dirichlet_elements[k]] = pressure_dirichlet_values[k];
        }
        if (source_pressure_is_dirichlet(vec[srcIdx])) {
            vec[srcIdx] = constrained_source_pressure(eval_time);
        } else if (!use_source_pressure_control) {
            vec[srcIdx] = clamp_source_pressure(vec[srcIdx]);
        }
    };

    auto apply_pressure_constraints_solution = [&](double eval_time) {
        if (!use_fault_pressure_flow) {
            return;
        }
        for (arma::uword k = 0; k < pressure_dirichlet_elements.n_elem; ++k) {
            arma::uword element = pressure_dirichlet_elements[k];
            Solution_.setPressure(element, pressure_dirichlet_values[k]);
        }
        if (source_pressure_is_dirichlet(Solution_.getPressure(srcIdx))) {
            Solution_.setPressure(srcIdx, constrained_source_pressure(eval_time));
        } else if (!use_source_pressure_control) {
            Solution_.setPressure(
                srcIdx,
                clamp_source_pressure(Solution_.getPressure(srcIdx)));
        }
    };

    auto build_dirichlet_bc = [&](double eval_time,
                                  double source_pressure) {
        EQSim::FluidDirichletBoundary dirichlet_bc;
        std::vector<arma::uword> elements;
        std::vector<double> values;
        elements.reserve(pressure_dirichlet_elements.n_elem +
                         (source_pressure_is_dirichlet(source_pressure) ? 1u
                                                                       : 0u));
        values.reserve(pressure_dirichlet_elements.n_elem +
                       (source_pressure_is_dirichlet(source_pressure) ? 1u
                                                                     : 0u));
        for (arma::uword k = 0; k < pressure_dirichlet_elements.n_elem; ++k) {
            elements.push_back(pressure_dirichlet_elements[k]);
            values.push_back(pressure_dirichlet_values[k]);
        }
        if (source_pressure_is_dirichlet(source_pressure)) {
            const double target_pressure = constrained_source_pressure(eval_time);
            bool updated_existing = false;
            for (std::size_t k = 0; k < elements.size(); ++k) {
                if (elements[k] == srcIdx) {
                    values[k] = target_pressure;
                    updated_existing = true;
                    break;
                }
            }
            if (!updated_existing) {
                elements.push_back(srcIdx);
                values.push_back(target_pressure);
            }
        }
        dirichlet_bc.elements = arma::conv_to<arma::uvec>::from(elements);
        dirichlet_bc.values = arma::conv_to<arma::vec>::from(values);
        return dirichlet_bc;
    };
    ProfileClock::time_point friction_started;
    double loading_rate = solver_parameters.loading_rate;
    int friction_law_mode = FricPtr->getRateAndStateFormulationControl();
    const double pressure_linear_solver_tolerance =
        solver_parameters.pressure_linear_solver_tolerance;
    const double pressure_linear_solver_absolute_tolerance =
        solver_parameters.pressure_linear_solver_absolute_tolerance;
    const arma::uword pressure_linear_solver_max_iterations =
        static_cast<arma::uword>(
            solver_parameters.pressure_linear_solver_max_iterations);
    const bool use_classic_slip_speed_floor =
        friction_law_mode == EQSim::kClassicRateAndState;
    const double slip_speed_floor =
        use_classic_slip_speed_floor ? 1.0e-20 : 0.0;
    const double log_floor = 1.0e-300;
    const double log10_factor = std::log(10.0);
    auto safe_positive_for_log = [&](double value) {
        return std::max(value, log_floor);
    };
    auto from_log10 = [&](double value_log10) {
        return std::pow(10.0, value_log10);
    };
    auto dilatancy_porosity_rate =
        [&](arma::uword i, double slip_speed, double plastic_porosity) {
            if (!use_dilatancy) {
                return 0.0;
            }
            const double dc =
                std::max(FricPtr->get_state_evolution_distances_(i),
                         1.0e-30);
            const double reference_velocity =
                dilatancy_properties.getReferenceVelocity(i);
            const double safe_slip_speed =
                std::max(std::abs(slip_speed), log_floor);
            const double phi_ss =
                dilatancy_properties.getReferencePorosity(i) +
                dilatancy_properties.getCoefficient(i) *
                    std::log(safe_slip_speed / reference_velocity);
            double porosity_rate =
                (safe_slip_speed / dc) * (phi_ss - plastic_porosity);
            if ((plastic_porosity <= dilatancy_properties.getMinimumPorosity() &&
                 porosity_rate < 0.0) ||
                (plastic_porosity >= dilatancy_properties.getMaximumPorosity() &&
                 porosity_rate > 0.0)) {
                porosity_rate = 0.0;
            }
            return porosity_rate;
        };
    auto dilatancy_pressure_rate =
        [&](arma::uword i, double slip_speed, double plastic_porosity,
            double storage) {
            if (!use_dilatancy) {
                return 0.0;
            }
            return -dilatancy_porosity_rate(i, slip_speed, plastic_porosity) /
                   std::max(storage, 1.0e-30);
        };
    auto current_friction_coefficient =
        [&](arma::uword i, double theta, double slip_speed) {
            const double ref_slip_velocity = FricPtr->get_reference_velocities(i);
            const double a_value = FricPtr->get_a_values(i);
            const double b_value = FricPtr->get_b_values(i);
            const double dc = FricPtr->get_state_evolution_distances_(i);
            const double ref_fric_coeff =
                FricPtr->get_reference_friction_coefficients_(i);
            const double safe_slip_speed =
                std::max(slip_speed, slip_speed_floor);
            const double safe_theta = std::max(theta, log_floor);
            if (friction_law_mode == EQSim::kRegularizedRateAndState) {
                const long double state_term =
                    ref_fric_coeff +
                    (b_value * std::log((static_cast<long double>(safe_theta) *
                                         ref_slip_velocity) /
                                        dc));
                const long double log_sinh_argument =
                    std::log(std::max(static_cast<long double>(safe_slip_speed),
                                      static_cast<long double>(log_floor)) /
                             (2.0L * ref_slip_velocity)) +
                    (state_term / a_value);
                if (log_sinh_argument <= 20.0L) {
                    return static_cast<double>(
                        a_value * std::asinh(std::exp(log_sinh_argument)));
                }
            }
            return static_cast<double>(
                ref_fric_coeff +
                (a_value * std::log(std::max(safe_slip_speed, log_floor) /
                                    ref_slip_velocity)) +
                (b_value * std::log((safe_theta * ref_slip_velocity) / dc)));
        };
    const arma::vec &initial_hydraulic_aperture =
        Solution_.getFaultHydraulicAperture();
    arma::vec ElastMatTimesDDsRates;
    arma::vec pressure_diffusion;
    arma::vec previous_pressure;
    arma::vec previous_state_variables;
    arma::vec previous_plastic_fault_porosity;
    arma::vec previous_fault_hydraulic_aperture;
    const arma::vec viscosity_vec(Nelts, arma::fill::value(viscosity));
    arma::vec previous_DDs;
    arma::vec previous_DDs_Rates;
    arma::vec poroelastic_pressure_source(Nelts, arma::fill::zeros);
    arma::vec dilatancy_pressure_source(Nelts, arma::fill::zeros);
    arma::vec explicit_pressure_end;
    arma::vec new_theta_order4(Nelts, arma::fill::zeros);
    arma::vec new_theta_order5(Nelts, arma::fill::zeros);
    arma::vec new_plastic_fault_porosity_order5(Nelts, arma::fill::zeros);
    arma::vec new_slip1_order5(Nelts, arma::fill::zeros);
    arma::vec new_slip2_order5(Nelts, arma::fill::zeros);
    arma::vec new_slip_speed_order4(Nelts, arma::fill::zeros);
    arma::vec new_slip_speed_order5(Nelts, arma::fill::zeros);
    // Long-lived RK workspaces.  Keeping these allocations outside both the
    // accepted-step loop and its retry loop avoids repeatedly allocating and
    // first-touching tens of full-size vectors.
    const auto &stage_time_factors = rkf45::stage_times;
    std::array<arma::vec, 6> stage_off_fault_poroelastic_rates;
    std::array<arma::vec, 6> stage_q_vectors;
    std::array<arma::vec, 6> stage_pressures;
    // Bulk pressure at each RK stage time. The leakoff term changes the fault
    // pressure without any on-fault Q, so the friction right-hand side has to
    // receive it as an equivalent source, exactly like the dilatancy and
    // undrained-poroelastic sources.
    std::array<arma::vec, 6> stage_bulk_pressure;
    for (std::size_t stage = 0; stage < stage_pressures.size(); ++stage) {
        stage_off_fault_poroelastic_rates[stage].zeros(3 * Nelts);
        stage_q_vectors[stage].zeros(Nelts);
        if (!use_fault_pressure_flow && !use_analytical_volume_pressure) {
            stage_pressures[stage] = initial_pressure;
        } else {
            stage_pressures[stage].set_size(Nelts);
        }
    }
    rkf45::Slopes explicit_pressure_slopes;
    arma::vec stage_slip_speed(Nelts, arma::fill::none);
    arma::vec previous_log_slip_speed(Nelts, arma::fill::zeros);
    arma::vec previous_log_theta(Nelts, arma::fill::zeros);
    arma::vec stage_dds(3 * Nelts, arma::fill::zeros);
    arma::vec stage_normal_tractions(Nelts, arma::fill::zeros);
    arma::vec stage_elastic_tractions(3 * Nelts, arma::fill::zeros);
    // Reuse the fixed linear elastic operator across RK displacement stages.
    // The accepted-state product is still evaluated directly after every step.
    auto read_reuse_switch = [](const char *name, bool default_value) {
        const char *value = std::getenv(name);
        // Changing this switch changes the matvec collective sequence. Reduce
        // off/on/invalid votes before any throw so differing rank environments
        // cannot send only some ranks into an elastic-operator collective.
        std::uint64_t votes[3] = {0, 0, 0};
        if (value == nullptr) {
            votes[default_value ? 1 : 0] = 1;
        } else if (std::string(value) == "0") {
            votes[0] = 1;
        } else if (std::string(value) == "1") {
            votes[1] = 1;
        } else {
            votes[2] = 1;
        }
        parallel::MpiContext::sumInPlace(votes, 3);
        if (votes[2] != 0) {
            throw std::runtime_error(std::string(name) +
                                    " must be 0 or 1 on every MPI rank.");
        }
        if (votes[0] != 0 && votes[1] != 0) {
            throw std::runtime_error(std::string(name) +
                                    " must agree across all MPI ranks.");
        }
        return votes[1] != 0;
    };
    // This branch uses CPU execution. Enable the validated stage reuse by
    // default; the switch retains the original products for differential checks.
    const bool requested_stage_elasticity =
        read_reuse_switch("HYDROMECH_RK_ELASTIC_REUSE", true);
    const bool requested_stage_verification =
        read_reuse_switch("HYDROMECH_RK_ELASTIC_REUSE_VERIFY", false);
    if (requested_stage_verification && !requested_stage_elasticity) {
        throw std::runtime_error(
            "HYDROMECH_RK_ELASTIC_REUSE_VERIFY=1 requires "
            "HYDROMECH_RK_ELASTIC_REUSE=1.");
    }
    // Displacement stages keep opening fixed while the stress-rate products
    // include the stored opening rate. Subtracting its response could erase a
    // small shear response through cancellation. Use the original stage
    // products whenever an unmasked opening rate is nonzero, with no threshold.
    std::uint64_t has_unmasked_opening_rate = 0;
    if (!shear_only_sources) {
        const arma::vec &rates = Solution_.getDDsRates();
        for (arma::uword i = 0; i < Nelts; ++i) {
            if (rates[3 * i + 2] != 0.0) {
                has_unmasked_opening_rate = 1;
                break;
            }
        }
    }
    parallel::MpiContext::maxInPlace(&has_unmasked_opening_rate, 1);
    const bool opening_reuse_fallback =
        requested_stage_elasticity && has_unmasked_opening_rate != 0;
    const bool reuse_stage_elasticity =
        requested_stage_elasticity && !opening_reuse_fallback;
    const bool verify_stage_elasticity =
        requested_stage_verification && reuse_stage_elasticity;
    if (parallel::MpiContext::isRoot()) {
        std::cout << "RK elastic stage reuse: "
                  << (reuse_stage_elasticity ? "on" : "off")
                  << ", verification: "
                  << (verify_stage_elasticity ? "on" : "off") << std::endl;
        if (opening_reuse_fallback) {
            std::cout << "RK elastic stage reuse disabled: full-mode opening "
                         "rates are nonzero; using original stage products."
                      << std::endl;
        }
    }
    const auto &elastic_stage_weights = rkf45::stage_weights;
    RKStageKinematics slip_stages(Nelts);
    arma::vec vector_slip_errors(Nelts, arma::fill::zeros);
    std::array<arma::vec, 6> stage_elastic_rates;
    arma::vec accepted_elastic_tractions;
    arma::vec elastic_stage_reference;
    bool accepted_elastic_valid = false;
    std::size_t elastic_stage_checks = 0;
    double elastic_stage_max_abs_error = 0.0;
    double elastic_stage_max_scaled_error = 0.0;
    if (reuse_stage_elasticity) {
        accepted_elastic_tractions.zeros(3 * Nelts);
        for (auto &rate : stage_elastic_rates) {
            rate.zeros(3 * Nelts);
        }
    }
    auto cache_accepted_elastic = [&](const arma::vec &tractions) {
        if (reuse_stage_elasticity) {
            accepted_elastic_tractions = tractions;
            accepted_elastic_valid = true;
        }
    };
    arma::vec stage_poroelastic_pressure(Nelts, arma::fill::zeros);
    arma::vec stage_poroelastic_pressure_rate(Nelts, arma::fill::zeros);
    arma::vec stage_off_fault_poroelastic_tractions(3 * Nelts,
                                                    arma::fill::zeros);
    arma::vec stage_zero_off_fault_rate_for_stress_balance(
        3 * Nelts, arma::fill::zeros);
    arma::vec previous_off_fault_poroelastic_tractions(3 * Nelts,
                                                       arma::fill::zeros);
    arma::vec total_tractions(3 * Nelts, arma::fill::zeros);
    arma::vec rake_cos(Nelts, arma::fill::zeros);
    arma::vec rake_sin(Nelts, arma::fill::zeros);
    arma::vec accepted_DDs(3 * Nelts, arma::fill::zeros);
    arma::vec accepted_DDs_rates(3 * Nelts, arma::fill::zeros);
    arma::vec accepted_off_fault_poroelastic_tractions(3 * Nelts,
                                                       arma::fill::zeros);
    arma::vec accepted_total_tractions(3 * Nelts, arma::fill::zeros);
    const arma::uword friction_local_begin = static_cast<arma::uword>(
        parallel::MpiContext::localOffset(static_cast<std::size_t>(Nelts)));
    const arma::uword friction_local_end =
        friction_local_begin + static_cast<arma::uword>(
            parallel::MpiContext::localSize(static_cast<std::size_t>(Nelts)));
    // Gather only evolving fields, in the same order on each rank.
    arma::vec friction_gather_workspace;
    if (parallel::MpiContext::enabled()) {
        const std::size_t count = 3 + (use_dilatancy ? 1 : 0);
        friction_gather_workspace.set_size(count * Nelts);
    }
    auto synchronize_friction_stage = [&](std::size_t stage) {
        std::array<double*, 4> stage_vectors{
            friction_slip_slopes[stage].memptr(),
            friction_state_slopes[stage].memptr(),
            friction_slip_speed_slopes[stage].memptr()};
        std::size_t vector_count = 3;
        if (use_dilatancy) {
            stage_vectors[vector_count++] = friction_porosity_slopes[stage].memptr();
        }
        parallel::MpiContext::gatherOwnedVectorsInPlace(
            stage_vectors.data(), vector_count,
            static_cast<std::size_t>(Nelts),
            friction_gather_workspace.memptr());
        // Directions and gathered scalar slopes are replicated. Forming
        // vector slopes here needs no additional MPI collective.
        slip_stages.record(stage, friction_slip_slopes[stage],
                           rake_cos, rake_sin);
    };
    auto set_stage_slip_rates = [&](const std::array<double, 6>& weights) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (arma::uword I = 0; I < Nelts; ++I) {
            const double stage_log_slip_speed = rkf45::combine(
                previous_log_slip_speed[I], friction_slip_speed_slopes, weights, I);
            const double stage_speed = from_log10(stage_log_slip_speed);
            // Friction uses this same scalar speed [m/s] after the matvec.
            stage_slip_speed[I] = stage_speed;
            double stage_rate1 = stage_speed * rake_cos[I];
            double stage_rate2 = stage_speed * rake_sin[I];
            arma::uword element_index = I;
            Solution_.setSlipRate1(stage_rate1, element_index);
            Solution_.setSlipRate2(stage_rate2, element_index);
        }
    };
    rkf45::MechanicalErrorEstimator mechanical_error;

    double time = Solution_.getCurrentTime();
    arma::uword counter = 0;
    arma::uword last_profile_reported_step = 0;
    const double dt_cap_global = solver_parameters.maximum_time_step;
    auto log_step_rejection = [&](const char *source,
                                  double step_time,
                                  double rejected_dt,
                                  double next_dt,
                                  const std::string &detail = std::string()) {
        std::ostringstream reject_status;
        reject_status << std::scientific << std::setprecision(3)
                      << "[reject step " << counter << "][" << source << "]"
                      << " t=" << step_time << " s"
                      << " dt=" << rejected_dt << " s"
                      << " dt_next=" << next_dt << " s";
        if (!detail.empty()) {
            reject_status << " " << detail;
        }
        std::cout << reject_status.str() << std::endl;
    };
    auto log_dt_limit = [&](const char *source,
                            double step_time,
                            double current_dt,
                            double limited_dt,
                            double cfl_cap,
                            double dpdt_cap) {
        std::ostringstream limit_status;
        limit_status << std::scientific << std::setprecision(3)
                     << "[dt limit][" << source << "]"
                     << " t=" << step_time << " s"
                     << " dt=" << current_dt << " s"
                     << " dt_next=" << limited_dt << " s"
                     << " dt_cfl_q=" << cfl_cap
                     << " dt_dpdt_q=" << dpdt_cap;
        std::cout << limit_status.str() << std::endl;
    };

    arma::vec kinematic_loading_velocity(3 * Nelts, arma::fill::zeros);
    arma::vec tectonic_loading_rate(3 * Nelts, arma::fill::zeros);
    if (solver_parameters.tectonic_loading_mode ==
        EQSim::TectonicLoadingMode::ConstantLoadingRate) {
        for (arma::uword i = 0; i < Nelts; ++i) {
            kinematic_loading_velocity[3 * i] =
                solver_parameters.loading_rate * load_dir_cos[i];
            kinematic_loading_velocity[3 * i + 1] =
                solver_parameters.loading_rate * load_dir_sin[i];
        }
        tectonic_loading_rate =
            elastic_operator->multiply(kinematic_loading_velocity);
    } else if (solver_parameters.tectonic_loading_mode ==
               EQSim::TectonicLoadingMode::LoadingVelocityVector) {
        kinematic_loading_velocity = BuildLoadingVelocityVectorRate(
            FaultMesh, solver_parameters.loading_velocity_vector);
        tectonic_loading_rate =
            elastic_operator->multiply(kinematic_loading_velocity);
    } else if (solver_parameters.tectonic_loading_mode ==
               EQSim::TectonicLoadingMode::RegionalStressRate) {
        tectonic_loading_rate = BuildRegionalStressLoadingRate(
            FaultMesh, solver_parameters.regional_stress_rate);
    } else {
        throw std::runtime_error("Unsupported tectonic loading mode.");
    }
    std::cout << "Tectonic loading mode: "
              << TectonicLoadingModeName(
                     solver_parameters.tectonic_loading_mode)
              << std::endl;
    const double radiation_damping = mu / (2.0 * cs);
    StepProfile profile;
    auto timed_elastic_multiply = [&](const arma::vec& dds,
                                      arma::vec& tractions) {
        const auto started = ProfileClock::now();
        EQSim::ElasticMultiplyProfile multiply_profile;
        elastic_operator->multiplyInto(dds, tractions, &multiply_profile);
        ++profile.elastic_operator_applications;
        profile.elastic_operator_seconds += SecondsSince(started);
        profile.matvec_non_leaf_seconds +=
            multiply_profile.non_leaf_seconds;
    };
    auto mean_stress_change_matvec = [&](const arma::vec& dds_change) {
        if (!use_poroelasticity || !elastic_operator->hasMeanStress()) {
            return arma::vec(Nelts, arma::fill::zeros);
        }
        const auto started = ProfileClock::now();
        arma::vec mean_stress =
            elastic_operator->multiplyMeanStress(dds_change);
        profile.elastic_operator_seconds += SecondsSince(started);
        return mean_stress;
    };
    auto compute_undrained_poroelastic_pressure = [&](const arma::vec& dds_state) {
        if (!use_poroelasticity) {
            return arma::vec(Nelts, arma::fill::zeros);
        }
        return ComputeUndrainedPoroelasticPressureFromStressChange(
            dds_state, initial_DDs, skempton_coefficient,
            mean_stress_change_matvec);
    };
    auto compute_undrained_poroelastic_pressure_rate =
        [&](const arma::vec& dds_rates_state) {
            if (!use_poroelasticity) {
                return arma::vec(Nelts, arma::fill::zeros);
            }
            return ComputeUndrainedPoroelasticPressureRateFromSlipRate(
                dds_rates_state, skempton_coefficient,
                mean_stress_change_matvec);
        };
    auto compute_off_fault_poroelastic_tractions_from_change =
        [&](const arma::vec& dds_change) {
            if (!off_fault_poroelasticity) {
                return arma::vec(3 * Nelts, arma::fill::zeros);
            }
            const arma::vec source_dds_change =
                shear_only_sources ? MaskOpeningSourceDofs(dds_change)
                                   : dds_change;
            return off_fault_poroelasticity->computeFaultTractionsFromSlipChange(
                source_dds_change);
        };
    auto compute_off_fault_poroelastic_tractions =
        [&](const arma::vec& dds_state, double eval_time) {
            // Apply the coupled operator to slip deficit. Kinematic loading
            // is represented by back slip, so a fault creeping at Vload must
            // not accumulate an off-fault poroelastic traction.
            return compute_off_fault_poroelastic_tractions_from_change(
                dds_state - initial_DDs -
                eval_time * kinematic_loading_velocity);
        };
    auto compute_off_fault_poroelastic_traction_rate =
        [&](const arma::vec& dds_rates_state) {
            return compute_off_fault_poroelastic_tractions_from_change(
                dds_rates_state - kinematic_loading_velocity);
        };
    auto require_traction_vector_size =
        [&](const arma::vec& values, const char *label) {
            if (values.n_elem != 3 * Nelts) {
                std::ostringstream message;
                message << label << " returned " << values.n_elem
                        << " entries; expected " << 3 * Nelts
                        << " for three traction components per fault element.";
                throw std::runtime_error(message.str());
            }
        };
    auto compute_stress_rate_balance_operator =
        [&](const arma::vec& dds_rates_state,
            arma::vec& off_fault_poroelastic_rate,
            arma::vec& stress_rate_balance, std::size_t stage_index) {
            timed_elastic_multiply(dds_rates_state, stress_rate_balance);
            if (reuse_stage_elasticity) {
                // Capture the raw elastic product before subtracting the
                // affine off-fault and tectonic terms. Reuse is enabled only
                // when opening rates vanish or opening sources are masked.
                stage_elastic_rates[stage_index] = stress_rate_balance;
            }
            if (off_fault_poroelasticity) {
                off_fault_poroelastic_rate =
                    compute_off_fault_poroelastic_traction_rate(
                        dds_rates_state);
                require_traction_vector_size(off_fault_poroelastic_rate,
                                             "Off-fault poroelastic operator");
                stress_rate_balance -= off_fault_poroelastic_rate;
            }
            require_traction_vector_size(stress_rate_balance,
                                         "Elastic operator");
            require_traction_vector_size(tectonic_loading_rate,
                                         "Tectonic loading operator");
            stress_rate_balance -= tectonic_loading_rate;
            // Total traction is assembled as insitu - elastic + off-fault +
            // tectonic, so its physical time derivative is the negative of
            // this resistance-side balance vector.
        };
    auto compute_stage_tractions_from_dds =
        [&](const arma::vec& dds_state, double eval_time,
            const arma::vec& off_fault_poroelastic_tractions,
            arma::vec& normal_tractions,
            arma::vec& elastic_tractions, std::size_t stage_index,
            double stage_dt) {
        if (!reuse_stage_elasticity) {
            timed_elastic_multiply(dds_state, elastic_tractions);
        } else {
            if (!accepted_elastic_valid) {
                // The first stage at a fresh start supplies the initial anchor.
                // Restarts already seed it during their traction rebasing.
                timed_elastic_multiply(dds_state, elastic_tractions);
                cache_accepted_elastic(elastic_tractions);
            }
            if (verify_stage_elasticity) {
                timed_elastic_multiply(dds_state, elastic_stage_reference);
                ++elastic_stage_checks;
            }
            const auto &weights = elastic_stage_weights[stage_index];
            // Reconstruct all receiver components from the same vector stage
            // velocities used by friction. Linearity does not require fixed
            // rake: K*u_i = K*u_n + dt*sum_j a_ij K*v_j.
            for (arma::uword dof = 0; dof < 3 * Nelts; ++dof) {
                double elastic_value = accepted_elastic_tractions[dof];
                double scale = std::abs(elastic_value);
                for (std::size_t stage = 0; stage < weights.size(); ++stage) {
                    if (weights[stage] != 0.0) {
                        const double increment = stage_dt * weights[stage] *
                            stage_elastic_rates[stage][dof];
                        elastic_value += increment;
                        scale += std::abs(increment);
                    }
                }
                elastic_tractions[dof] = elastic_value;
                if (verify_stage_elasticity) {
                    const double exact = elastic_stage_reference[dof];
                    const double error = std::abs(elastic_value - exact);
                    scale = std::max({1.0, scale, std::abs(exact)});
                    const double scaled_error = error / scale;
                    elastic_stage_max_abs_error =
                        std::max(elastic_stage_max_abs_error, error);
                    elastic_stage_max_scaled_error =
                        std::max(elastic_stage_max_scaled_error, scaled_error);
                    if (!std::isfinite(scaled_error) ||
                        scaled_error > 5.0e-11) {
                        std::ostringstream message;
                        message << "RK elastic stage reconstruction failed: stage="
                                << stage_index << " dof=" << dof
                                << " abs_error=" << error
                                << " scaled_error=" << scaled_error;
                        throw std::runtime_error(message.str());
                    }
                }
            }
        }
        require_traction_vector_size(elastic_tractions, "Elastic operator");
        require_traction_vector_size(off_fault_poroelastic_tractions,
                                     "Off-fault poroelastic operator");
        require_traction_vector_size(tectonic_loading_rate,
                                     "Tectonic loading operator");
        for (arma::uword i = 0; i < Nelts; ++i) {
            normal_tractions[i] = insitu_tractions[3 * i + 2] -
                                  elastic_tractions[3 * i + 2] +
                                  off_fault_poroelastic_tractions[3 * i + 2] +
                                  tectonic_loading_rate[3 * i + 2] *
                                      eval_time;
        }
    };
    auto update_rake_from_stage_tractions =
        [&](const arma::vec &elastic_tractions,
            const arma::vec &off_fault_tractions, double eval_time) {
            for (arma::uword i = 0; i < Nelts; ++i) {
                const double tau1 = insitu_tractions[3 * i] -
                    elastic_tractions[3 * i] + off_fault_tractions[3 * i] +
                    tectonic_loading_rate[3 * i] * eval_time;
                const double tau2 = insitu_tractions[3 * i + 1] -
                    elastic_tractions[3 * i + 1] + off_fault_tractions[3 * i + 1] +
                    tectonic_loading_rate[3 * i + 1] * eval_time;
                SetRakeFromDrivingTraction(tau1, tau2,
                    load_dir_cos[i], load_dir_sin[i], rake_cos[i], rake_sin[i]);
            }
        };
    auto compute_total_tractions_from_state = [&](const arma::vec& dds_state,
                                                  const arma::vec& dds_rates_state,
                                                  double eval_time,
                                                  const arma::vec&
                                                      off_fault_poroelastic_tractions,
                                                  arma::vec& total_tractions,
                                                  arma::vec& elastic_tractions) {
        timed_elastic_multiply(dds_state, elastic_tractions);
        require_traction_vector_size(insitu_tractions, "In-situ traction");
        require_traction_vector_size(elastic_tractions, "Elastic operator");
        cache_accepted_elastic(elastic_tractions);
        require_traction_vector_size(off_fault_poroelastic_tractions,
                                     "Off-fault poroelastic operator");
        require_traction_vector_size(tectonic_loading_rate,
                                     "Tectonic loading operator");
        total_tractions =
            insitu_tractions - elastic_tractions +
            off_fault_poroelastic_tractions + tectonic_loading_rate * eval_time;
        for (arma::uword i = 0; i < Nelts; ++i) {
            total_tractions[3 * i] -= radiation_damping * dds_rates_state[3 * i];
            total_tractions[3 * i + 1] -=
                radiation_damping * dds_rates_state[3 * i + 1];
        }
    };
    arma::vec load_proj(Nelts, arma::fill::zeros);
    for (arma::uword i = 0; i < Nelts; ++i) {
        load_proj[i] = tectonic_loading_rate[3 * i] * load_dir_cos[i] +
                       tectonic_loading_rate[3 * i + 1] * load_dir_sin[i];
    }
    double minTx = load_proj.min();
    arma::vec constant_stress_loading(3*Nelts, arma::fill::zeros);
    bool load_constant = false;
    if (load_constant) {
        for (arma::uword i = 0; i < Nelts; ++i) {
            constant_stress_loading[3 * i] = 1.28 * minTx * load_dir_cos[i];
            constant_stress_loading[3 * i + 1] = 1.28 * minTx * load_dir_sin[i];
        }
        std::cout << "Constant stress loading rate: " << minTx << "Pa/s" <<std::endl;

    }
    if (!restarting || Solution_.getOffFaultPoroelasticTractions().is_empty()) {
        Solution_.setOffFaultPoroelasticTractions(
            compute_off_fault_poroelastic_tractions(Solution_.getDDs(), time));
    }
    if (restarting) {
        // The checkpoint tractions (Pa) are the accepted mechanical state.
        // Rebase the stress reference so subsequent stages advance from that
        // state even when the stage input changes loading or background stress.
        // Include elastic slip, accumulated loading, off-fault traction and
        // shear radiation damping exactly as in the accepted-state balance.
        // Loading directions above still come from the configured in-situ field.
        compute_total_tractions_from_state(
            Solution_.getDDs(), Solution_.getDDsRates(), time,
            Solution_.getOffFaultPoroelasticTractions(),
            total_tractions, stage_elastic_tractions);
        insitu_tractions += Solution_.getTotalTractions() - total_tractions;
    }
    std::cout << "***** Start time marching procedure *****" << std::endl;
    const auto time_marching_started = ProfileClock::now();
    while (time < solver_parameters.maximum_time) {
        const double remaining_time = solver_parameters.maximum_time - time;
        if (remaining_time <= 0.0) {
            break;
        }
        if (Solution_.getTimeStep() > remaining_time) {
            Solution_.setTimeStep(remaining_time);
        }
        ++counter;
        const auto step_wall_start = std::chrono::steady_clock::now();
        if (use_analytical_volume_pressure) {
            previous_pressure = analytical_pressure_at(time);
        } else if (!use_fault_pressure_flow) {
            previous_pressure = initial_pressure;
        } else {
            previous_pressure = Solution_.getPressure();
            apply_pressure_constraints_vec(previous_pressure, time);
        }
        Solution_.setPressure(previous_pressure);
        previous_state_variables = Solution_.getStateVariables();
        previous_plastic_fault_porosity = Solution_.getPlasticFaultPorosity();
        previous_fault_hydraulic_aperture = Solution_.getFaultHydraulicAperture();
        previous_DDs = Solution_.getDDs();
        previous_DDs_Rates = Solution_.getDDsRates();
        previous_off_fault_poroelastic_tractions =
            Solution_.getOffFaultPoroelasticTractions();
        require_traction_vector_size(previous_off_fault_poroelastic_tractions,
                                     "Stored off-fault poroelastic operator");
        poroelastic_pressure_source =
            compute_undrained_poroelastic_pressure_rate(previous_DDs_Rates);
        total_tractions = Solution_.getTotalTractions();
        arma::vec permeability_vec(Nelts, arma::fill::zeros);
        for (arma::uword I = 0; I < Nelts; ++I) {
            permeability_vec[I] = PermPtr->getPermeabilities(I);
        }
        arma::vec hydraulic_aperture_stage = previous_fault_hydraulic_aperture;
        for (arma::uword i = 0; i < Nelts; ++i) {
            const double slip_speed =
                std::hypot(previous_DDs_Rates[3 * i],
                           previous_DDs_Rates[3 * i + 1]);
            dilatancy_pressure_source[i] = dilatancy_pressure_rate(
                i, slip_speed, previous_plastic_fault_porosity[i],
                storativity_vec[i]);
        }
        // Bulk -> fault leakoff coefficient lambda_i [1/s]. Darcy flux across
        // the fault walls per unit fault area, (k_bulk/mu) * (p_b - p_f) / L,
        // divided by the fault storage S_i * h_i:
        //   lambda_i = k_bulk / (mu * L * S_i * h_i)
        // An explicit 'Leakoff coefficient' overrides the exchange-length form.
        arma::vec leakoff_rate_vec(Nelts, arma::fill::zeros);
        if (use_bulk_leakoff) {
            const bool explicit_lambda = FluidFlowProperties.hasLeakoffRate();
            const double lambda_value = FluidFlowProperties.getLeakoffRate();
            const double exchange_length =
                std::max(FluidFlowProperties.getExchangeLength(), 1.0e-30);
            for (arma::uword i = 0; i < Nelts; ++i) {
                if (explicit_lambda) {
                    leakoff_rate_vec[i] = lambda_value;
                } else {
                    const double aperture =
                        std::max(hydraulic_aperture_stage[i], 1.0e-16);
                    const double storage =
                        std::max(storativity_vec[i], 1.0e-30);
                    leakoff_rate_vec[i] =
                        bulk_permeability_for_leakoff /
                        (std::max(viscosity, 1e-30) * exchange_length *
                         storage * aperture);
                }
            }
        }
        EQSim::FaultFluidModel fluid_model(
            storativity_vec, hydraulic_aperture_stage, per_area_form);
        arma::vec diffusivity_vec(Nelts, arma::fill::zeros);
        fluid_model.updateDiffusivity(
            permeability_vec, viscosity_vec, diffusivity_vec);
        if (use_fault_pressure_flow) {
            arma::vec hydraulic_transmissivity, storage_per_area;
            fluid_model.hydraulicCoefficients(permeability_vec, viscosity_vec,
                hydraulic_transmissivity, storage_per_area);
            fluid_backend->updateHydraulicCoefficients(
                hydraulic_transmissivity, storage_per_area);
        }
        auto fault_plane_diffusion_rate =
            [&](const arma::vec &pressure_state) {
                return fluid_backend->diffusionRate(pressure_state);
            };
        auto pressure_rate_for_stage = [&](const arma::vec &pressure_stage,
                                           double eval_time) {
            if (use_analytical_volume_pressure) {
                return analytical_volume_pressure->pressureRate(eval_time);
            }
            if (!use_fault_pressure_flow) {
                return arma::vec(Nelts, arma::fill::zeros);
            }
            return fault_plane_diffusion_rate(pressure_stage);
        };
        auto source_term_to_q = [&](double source_term_value, arma::uword i) {
            return fluid_model.equivalentFlux(source_term_value, i);
        };
        auto pressure_diffusion_for_friction_stage =
            [&](const arma::vec &pressure_stage,
                const arma::vec &q_stage,
                double eval_time) {
                arma::vec pressure_diffusion =
                    pressure_rate_for_stage(pressure_stage, eval_time);
                if (!use_fault_pressure_flow) {
                    return pressure_diffusion;
                }
                if (q_stage.n_elem != Nelts) {
                    throw std::runtime_error(
                        "Pressure source vector size is inconsistent with the "
                        "active mesh.");
                }

                // A fixed-pressure constraint supplies the boundary flux
                // needed to maintain its prescribed value. The raw diffusion
                // term omits that compensating flux, so adjust the term passed
                // to friction until diffusion + Q/(h*S) gives the actual
                // zero pressure rate at constrained elements.
                auto impose_zero_pressure_rate = [&](arma::uword i) {
                    pressure_diffusion[i] =
                        fluid_model.constrainedDiffusionRate(q_stage[i], i);
                };
                for (arma::uword k = 0;
                     k < pressure_dirichlet_elements.n_elem; ++k) {
                    impose_zero_pressure_rate(pressure_dirichlet_elements[k]);
                }
                if (source_pressure_is_dirichlet(
                        pressure_stage[srcIdx])) {
                    impose_zero_pressure_rate(srcIdx);
                }
                return pressure_diffusion;
            };
        auto controlled_source_q_from_state =
            [&](double eval_time, double source_pressure,
                double diffusion_at_source, double control_dt) {
                return fluid_model.controlledSourceFlux(
                    source_target_pressure(eval_time), source_pressure,
                    diffusion_at_source, control_dt, srcIdx);
            };
        // Pre-limit the time step for implicit pressure accuracy (optional)
        // Criteria:
        // 1) Diffusion accuracy: dt <= cfl_max / (nu * (1/hx^2 + 1/hy^2))
        // 2) Pressure change per step: dt <= safety * p_tol / |dpdt|
        if (use_implicit_pressure && solver_parameters.pressure_limit_enable) {
            double dt_curr = Solution_.getTimeStep();
            std::vector<double> dt_cfl_candidates;
            dt_cfl_candidates.reserve(Nelts);
            for (arma::uword i = 0; i < Nelts; ++i) {
                double hx = 2.0 * half_length_a[i];
                double hy = 2.0 * half_length_b[i];
                double inv_h2 = 0.0;
                if (hx > 0.0) inv_h2 += 1.0 / (hx * hx);
                if (hy > 0.0) inv_h2 += 1.0 / (hy * hy);
                double nu = diffusivity_vec[i];
                if (inv_h2 > 0.0 && nu > 0.0) dt_cfl_candidates.push_back(solver_parameters.pressure_cfl_max / (nu * inv_h2));
            }
            // Estimate dp/dt from explicit RHS at previous state
            arma::vec diffusion_prev =
                fault_plane_diffusion_rate(previous_pressure);
            std::vector<double> dt_dpdt_candidates;
            dt_dpdt_candidates.reserve(Nelts);
            arma::vec Q_vector_curr = calculate_stage_q_vector(
                time, previous_pressure[srcIdx]);
            if (use_source_pressure_control) {
                Q_vector_curr[srcIdx] = controlled_source_q_from_state(
                    time, previous_pressure[srcIdx], diffusion_prev[srcIdx],
                    dt_curr);
            }
            arma::vec previous_poroelastic_pressure(Nelts, arma::fill::zeros);
            if (use_poroelastic_static_friction &&
                Solution_.getPoroelasticPressure().n_elem == Nelts) {
                previous_poroelastic_pressure = Solution_.getPoroelasticPressure();
            }
            auto pressure_change_tolerance = [&](arma::uword i) {
                const double pressure_scale = std::max(
                    {std::abs(previous_pressure[i]),
                     std::abs(previous_pressure[i] - initial_pressure[i]),
                     solver_parameters.pressure_reference_scale});
                double p_tol = solver_parameters.pressure_abs_tol +
                               solver_parameters.pressure_rel_tol *
                                   pressure_scale;
                const double effective_pressure =
                    previous_pressure[i] + previous_poroelastic_pressure[i];
                const double sigma_eff =
                    total_tractions[3 * i + 2] - effective_pressure;
                if (std::isfinite(sigma_eff) && sigma_eff > 0.0) {
                    if (solver_parameters.pressure_effective_stress_safety > 0.0) {
                        p_tol = std::min(
                            p_tol,
                            solver_parameters.pressure_effective_stress_safety *
                                sigma_eff);
                    }
                    if (solver_parameters.pressure_coulomb_safety > 0.0) {
                        const double tau_norm =
                            std::hypot(total_tractions[3 * i],
                                       total_tractions[3 * i + 1]);
                        const double slip_speed =
                            std::hypot(previous_DDs_Rates[3 * i],
                                       previous_DDs_Rates[3 * i + 1]);
                        const double friction_coeff =
                            current_friction_coefficient(
                                i, previous_state_variables[i], slip_speed);
                        if (std::isfinite(friction_coeff) &&
                            friction_coeff > 1.0e-12) {
                            const double coulomb_margin =
                                friction_coeff * sigma_eff - tau_norm;
                            if (std::isfinite(coulomb_margin) &&
                                coulomb_margin > 0.0) {
                                p_tol = std::min(
                                    p_tol,
                                    solver_parameters.pressure_coulomb_safety *
                                        coulomb_margin / friction_coeff);
                            }
                        }
                    }
                }
                if (!std::isfinite(p_tol)) {
                    p_tol = solver_parameters.pressure_abs_tol;
                }
                return std::max(p_tol, solver_parameters.pressure_min_tol);
            };
            const arma::vec bulk_pressure_for_limiter =
                use_bulk_leakoff ? bulk_pressure_at(time) : arma::vec();
            for (arma::uword i = 0; i < Nelts; ++i) {
                double source_i = Q_vector_curr[i] /
                                  (std::max(hydraulic_aperture_stage[i], 1e-16) *
                                   std::max(storativity_vec[i], 1e-30));
                double dpdt = diffusion_prev[i] + source_i +
                              poroelastic_pressure_source[i];
                dpdt += dilatancy_pressure_source[i];
                if (use_bulk_leakoff) {
                    dpdt += leakoff_rate_vec[i] *
                            (bulk_pressure_for_limiter[i] - previous_pressure[i]);
                }
                double p_tol = pressure_change_tolerance(i);
                double denom = std::max(std::abs(dpdt), 1e-20);
                double dt_i = solver_parameters.pressure_safety * (p_tol / denom);
                dt_dpdt_candidates.push_back(dt_i);
            }
            auto quantile = [](std::vector<double>& v, double q)->double{
                if (v.empty()) return std::numeric_limits<double>::infinity();
                if (q <= 0.0) return *std::min_element(v.begin(), v.end());
                if (q >= 1.0) return *std::max_element(v.begin(), v.end());
                size_t k = static_cast<size_t>(q * (v.size()-1));
                std::nth_element(v.begin(), v.begin()+k, v.end());
                return v[k];
            };
            double dt_lim1_q = quantile(dt_cfl_candidates, solver_parameters.pressure_cfl_quantile);
            double dt_lim2_q = quantile(dt_dpdt_candidates, solver_parameters.pressure_dpdt_quantile);
            double dt_cap = std::min(dt_lim1_q, dt_lim2_q);
            if (std::isfinite(dt_cap) && dt_cap > 0.0 && dt_curr > dt_cap) {
                double min_allowed = dt_curr / std::max(1.0, solver_parameters.time_step_reduction_factor);
                double limited_dt =
                    std::min(dt_cap_global, std::max(dt_cap, min_allowed));
                log_dt_limit("fluid", time, dt_curr, limited_dt, dt_lim1_q,
                             dt_lim2_q);
                Solution_.setTimeStep(limited_dt);
            }
        }
        bool step_converged = false;
        while (!step_converged) {
            const double dt = Solution_.getTimeStep();
            if (use_bulk_leakoff) {
                for (std::size_t stage = 0; stage < stage_bulk_pressure.size();
                     ++stage) {
                    stage_bulk_pressure[stage] = bulk_pressure_at(
                        time + stage_time_factors[stage] * dt);
                }
            }
            bool step_failed = false;
            const auto fluid_pressure_started = ProfileClock::now();

            if (use_analytical_volume_pressure) {
                for (std::size_t stage = 0; stage < stage_pressures.size();
                     ++stage) {
                    const double eval_time =
                        time + stage_time_factors[stage] *
                                   Solution_.getTimeStep();
                    stage_pressures[stage] = analytical_pressure_at(eval_time);
                }
            } else if (!use_fault_pressure_flow) {
                // Constant pressure and zero source vectors were initialized
                // once with the long-lived stage workspaces.
            } else if (use_implicit_pressure) {
                arma::vec pressure_seed = previous_pressure;
                for (std::size_t stage = 0; stage < stage_pressures.size(); ++stage) {
                    if (stage + 1 == stage_pressures.size()) {
                        const double eval_time = time + Solution_.getTimeStep();
                        EQSim::FluidDirichletBoundary dirichlet_bc =
                            build_dirichlet_bc(eval_time, pressure_seed[srcIdx]);
                        arma::vec base_q_vector = calculate_stage_q_vector(
                            eval_time, pressure_seed[srcIdx]);
                        if (InjectionObj.isRateControl() && !use_bulk_leakoff &&
                            !source_pressure_is_dirichlet(pressure_seed[srcIdx])) {
                            // Backward Euler integrates the source over the
                            // whole trial interval, including schedule jumps.
                            base_q_vector = InjectionObj.calculate_average_Q_vector(
                                FaultMesh, FluidProperties, time, eval_time);
                        }
                        const arma::vec bulk_pressure_end =
                            use_bulk_leakoff ? bulk_pressure_at(eval_time)
                                             : arma::vec();
                        EQSim::FluidCouplingSources sources;
                        if (use_poroelastic_diffusive_source) {
                            sources.poroelastic = &poroelastic_pressure_source;
                        }
                        if (use_dilatancy) {
                            sources.dilatancy = &dilatancy_pressure_source;
                        }
                        if (use_bulk_leakoff) {
                            sources.leakoff_rate = &leakoff_rate_vec;
                            sources.bulk_pressure = &bulk_pressure_end;
                        }
                        const bool prefer_superlu =
                            (!per_area_form &&
                             pressure_dirichlet_elements.is_empty());
                        const EQSim::FluidLinearSolveOptions solve_options{
                            pressure_linear_solver_tolerance,
                            pressure_linear_solver_max_iterations,
                            (stage > 0) || prefer_superlu,
                            pressure_linear_solver_absolute_tolerance};
                        const std::optional<double> target_pressure =
                            use_source_pressure_control
                                ? std::optional<double>(
                                      constrained_source_pressure(eval_time))
                                : std::nullopt;
                        try {
                            fluid_stepper.implicitTrial(
                                fluid_model, pressure_seed, base_q_vector, dt,
                                dirichlet_bc, solve_options, sources, srcIdx,
                                target_pressure, stage_pressures[stage],
                                stage_q_vectors[stage]);
                        } catch (const std::exception &e) {
                          const double rejected_dt = Solution_.getTimeStep();
                          const double next_dt =
                              std::min(0.5 * rejected_dt, dt_cap_global);
                          log_step_rejection(
                              "fluid", time, rejected_dt, next_dt,
                              std::string("implicit solve failed (") +
                                  e.what() + ")");
                          if (time + next_dt == time) {
                            throw std::runtime_error(
                                "RK45 time step underflow while "
                                "adapting fluid solve");
                          }
                          Solution_.setTimeStep(next_dt);
                          step_failed = true;
                          break;
                        }
                        pressure_seed = stage_pressures[stage];
                        apply_pressure_constraints_vec(
                            stage_pressures[stage],
                            time + Solution_.getTimeStep());
                    } else {
                        // Do not update pressure at intermediate RK stages to avoid
                        // over-diffusing within a single time step.
                        stage_pressures[stage] = pressure_seed;
                        apply_pressure_constraints_vec(
                            stage_pressures[stage],
                            time + stage_time_factors[stage] * Solution_.getTimeStep());
                        stage_q_vectors[stage] = calculate_stage_q_vector(
                            time + stage_time_factors[stage] *
                                Solution_.getTimeStep(),
                            stage_pressures[stage][srcIdx]);
                        if (use_source_pressure_control) {
                            arma::vec diffusion_stage =
                                fault_plane_diffusion_rate(
                                    stage_pressures[stage]);
                            stage_q_vectors[stage][srcIdx] =
                                controlled_source_q_from_state(
                                    time + stage_time_factors[stage] *
                                        Solution_.getTimeStep(),
                                    stage_pressures[stage][srcIdx],
                                    diffusion_stage[srcIdx], dt);
                        }
                    }
                }
            } else {
                auto explicit_pressure_slope = [&](const arma::vec &pressure_stage,
                                                   arma::vec &q_stage,
                                                   double eval_time,
                                                   arma::vec &slope) {
                    slope.set_size(Nelts);
                    const arma::vec bulk_pressure_stage =
                        use_bulk_leakoff ? bulk_pressure_at(eval_time)
                                         : arma::vec();
                    arma::vec diffusion_stage =
                        fault_plane_diffusion_rate(pressure_stage);
                    if (use_source_pressure_control) {
                        q_stage[srcIdx] = controlled_source_q_from_state(
                            eval_time, pressure_stage[srcIdx],
                            diffusion_stage[srcIdx], dt);
                    }
                    for (arma::uword i = 0; i < Nelts; ++i) {
                        double fluid_comp_i = fluid_compressibility[i];
                        double aperture_i = std::max(hydraulic_aperture_stage[i], 1.0e-16);
                        double void_comp_i = void_compressibility[i];
                        double porosity_i = fault_porosity[i];
                        double diffusion_i = diffusion_stage[i];
                        double q_i = q_stage[i];
                        slope[i] = dt * rhsODEs_->RhsFunc1_(
                            diffusion_i, fluid_comp_i, aperture_i,
                            void_comp_i, porosity_i, q_i);
                        if (use_poroelastic_diffusive_source) {
                            slope[i] +=
                                dt * poroelastic_pressure_source[i];
                        }
                        if (use_dilatancy) {
                            slope[i] += dt * dilatancy_pressure_source[i];
                        }
                        if (use_bulk_leakoff) {
                            slope[i] += dt * leakoff_rate_vec[i] *
                                        (bulk_pressure_stage[i] -
                                         pressure_stage[i]);
                        }
                    }
                    for (arma::uword i = 0; i < Nelts; ++i) {
                        if (is_pressure_dirichlet[i] ||
                            (i == srcIdx &&
                             source_pressure_is_dirichlet(
                                 pressure_stage[srcIdx]))) {
                            slope[i] = 0.0;
                        }
                    }
                };

                rkf45::advanceExplicitPressure(
                    previous_pressure, time, dt, srcIdx, stage_pressures,
                    stage_q_vectors, explicit_pressure_slopes, explicit_pressure_end,
                    apply_pressure_constraints_vec, calculate_stage_q_vector,
                    explicit_pressure_slope);
            }

            profile.fluid_pressure_seconds +=
                SecondsSince(fluid_pressure_started);

            if (step_failed) {
                // retry this time step with smaller dt; do not advance state
                continue;
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (arma::uword I = 0; I < Nelts; ++I) {
                const double previous_slip_speed =
                    std::max(std::hypot(previous_DDs_Rates[3 * I],
                                        previous_DDs_Rates[3 * I + 1]),
                             slip_speed_floor);
                previous_log_slip_speed[I] =
                    std::log10(safe_positive_for_log(previous_slip_speed));
                previous_log_theta[I] =
                    std::log10(safe_positive_for_log(previous_state_variables[I]));
            }
            stage_off_fault_poroelastic_tractions =
                previous_off_fault_poroelastic_tractions;
            auto reconstruct_off_fault_poroelastic_tractions =
                [&](const std::array<double, 6>& coefficients,
                    arma::vec& tractions) {
                    // Advance the linear off-fault map from its stage-rate
                    // responses instead of reapplying it to every stage state.
                    tractions = previous_off_fault_poroelastic_tractions;
                    if (!off_fault_poroelasticity) {
                        return;
                    }
                    for (std::size_t stage = 0; stage < coefficients.size();
                         ++stage) {
                        if (coefficients[stage] != 0.0) {
                            tractions += dt * coefficients[stage] *
                                         stage_off_fault_poroelastic_rates[stage];
                        }
                    }
                };
            // Match Unicycle's rate-state integration: RK equations 3 and 4
            // are advanced in log10(theta) and log10(V), while stored solution
            // variables remain theta and slip speed for output compatibility.
            auto update_stage_mechanics =
                [&](double eval_time,
                    const arma::vec& off_fault_poroelastic_tractions,
                    std::size_t stage_index) {
                // The first stage is the accepted state. Later stages only
                // need explicit DDs for a direct apply, verification or mean
                // stress. Reused elastic rates already include the stage rake.
                const bool build_dds = stage_index != 0 &&
                    (!reuse_stage_elasticity || verify_stage_elasticity ||
                     !accepted_elastic_valid || use_poroelasticity);
                if (build_dds) {
                    slip_stages.buildState(previous_DDs,
                        elastic_stage_weights[stage_index], stage_dds);
                }
                const auto &dds = build_dds ? stage_dds : previous_DDs;
                compute_stage_tractions_from_dds(
                    dds, eval_time, off_fault_poroelastic_tractions,
                    stage_normal_tractions, stage_elastic_tractions,
                    stage_index, dt);
                update_rake_from_stage_tractions(stage_elastic_tractions,
                    off_fault_poroelastic_tractions, eval_time);
                set_stage_slip_rates(elastic_stage_weights[stage_index]);
                if (use_poroelasticity) {
                    stage_poroelastic_pressure =
                        compute_undrained_poroelastic_pressure(dds);
                    stage_poroelastic_pressure_rate =
                        compute_undrained_poroelastic_pressure_rate(
                            Solution_.getDDsRates());
                }
            };
            auto effective_stage_pressure =
                [&](double pressure_value, double poroelastic_value) {
                    return pressure_value +
                           (use_poroelastic_static_friction
                                ? poroelastic_value
                                : 0.0);
                };
            auto effective_stage_friction_q =
                [&](double q_value, arma::uword element_index) {
                    double effective_q = q_value;
                    if (use_poroelasticity) {
                        // In static-undrained mode pporo is added directly to
                        // the pressure used by friction, so its rate must enter
                        // pdot. Represent that rate as an equivalent Q only
                        // for the friction RHS; the evolved pressure equation
                        // remains unchanged unless diffusive_source mode is
                        // selected.
                        effective_q += source_term_to_q(
                            stage_poroelastic_pressure_rate[element_index],
                            element_index);
                    }
                    return effective_q;
                };
            auto effective_stage_dilatancy_q =
                [&](double q_value, arma::uword element_index) {
                    if (!use_dilatancy) {
                        return q_value;
                    }
                    return q_value +
                           source_term_to_q(
                               dilatancy_pressure_source[element_index],
                               element_index);
                };
            auto effective_stage_leakoff_q =
                [&](double q_value, arma::uword element_index,
                    std::size_t stage_index) {
                    if (!use_bulk_leakoff) {
                        return q_value;
                    }
                    const double leakoff_pressure_rate =
                        leakoff_rate_vec[element_index] *
                        (stage_bulk_pressure[stage_index][element_index] -
                         stage_pressures[stage_index][element_index]);
                    return q_value +
                           source_term_to_q(leakoff_pressure_rate,
                                            element_index);
                };
            rkf45::forEachStage([&](auto stage_number) {
                constexpr std::size_t stage = decltype(stage_number)::value;
                constexpr const auto &weights = rkf45::stage_weights[stage];
                const double stage_time = time + stage_time_factors[stage] * dt;
                if constexpr (stage == 0) {
                    Solution_.setPressure(previous_pressure);
                } else {
                    apply_pressure_constraints_solution(stage_time);
                    Solution_.setPressure(previous_pressure);
                    reconstruct_off_fault_poroelastic_tractions(
                        weights, stage_off_fault_poroelastic_tractions);
                }
                update_stage_mechanics(
                    stage_time, stage_off_fault_poroelastic_tractions, stage);
                pressure_diffusion = pressure_diffusion_for_friction_stage(
                    stage_pressures[stage], stage_q_vectors[stage], stage_time);
                // Use the same stage velocity for displacement and stress-rate
                // slopes, including the first stage and after a rejected attempt.
                compute_stress_rate_balance_operator(
                    Solution_.getDDsRates(),
                    stage == 0 ? stage_zero_off_fault_rate_for_stress_balance
                               : stage_off_fault_poroelastic_rates[stage],
                    ElastMatTimesDDsRates, stage);
                friction_started = ProfileClock::now();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                for (arma::uword I = friction_local_begin;
                     I < friction_local_end; ++I) {
                    // The RHS functions take mutable references. Keep their
                    // scratch values local to this element and thread.
                    double dc_I = FricPtr->get_state_evolution_distances_(I);
                    double Q_i = effective_stage_leakoff_q(
                        effective_stage_dilatancy_q(
                            effective_stage_friction_q(stage_q_vectors[stage][I], I),
                            I),
                        I, stage);
                    double hydraulic_aperture_I = previous_fault_hydraulic_aperture[I];
                    double fluid_compressibility_I = fluid_compressibility[I];
                    double void_compressibility_I = void_compressibility[I];
                    double fault_porosity_I = fault_porosity[I];
                    double press_I = effective_stage_pressure(
                        stage_pressures[stage][I], stage_poroelastic_pressure[I]);
                    double slip_rate_I = stage_slip_speed[I];
                    double theta_I = from_log10(rkf45::combine(
                        previous_log_theta[I], friction_state_slopes, weights, I));
                    double ElastMatTimesDDsRates_I =
                        ElastMatTimesDDsRates[3 * I] * rake_cos[I] +
                        ElastMatTimesDDsRates[3 * I + 1] * rake_sin[I];
                    double sigma_n_rate_I = -ElastMatTimesDDsRates[3 * I + 2];
                    friction_slip_slopes[stage][I] = dt * slip_rate_I;
                    const double theta_rhs =
                        rhsODEs_->RhsFunc2_(theta_I, dc_I, slip_rate_I);
                    friction_state_slopes[stage][I] =
                        dt * theta_rhs / (safe_positive_for_log(theta_I) * log10_factor);

                    if (use_dilatancy) {
                        double plastic_porosity_I = previous_plastic_fault_porosity[I];
                        if constexpr (stage != 0) {
                            plastic_porosity_I = dilatancy_properties.clampPorosity(
                                rkf45::combine(plastic_porosity_I, friction_porosity_slopes,
                                               weights, I));
                        }
                        friction_porosity_slopes[stage][I] =
                            dt * dilatancy_porosity_rate(I, slip_rate_I, plastic_porosity_I);
                    }
                    double sigma_n_I = stage_normal_tractions[I];
                    double ref_fric_I =
                        FricPtr->get_reference_friction_coefficients_(I);
                    double a_I = FricPtr->get_a_values(I);
                    double b_I = FricPtr->get_b_values(I);
                    double ref_slip_rate_I = FricPtr->get_reference_velocities(I);
                    const double slip_speed_rhs = rhsODEs_->RhsFunc3_(
                        ref_slip_rate_I, a_I, b_I, theta_I, dc_I, ref_fric_I,
                        sigma_n_I, sigma_n_rate_I, press_I, slip_rate_I,
                        ElastMatTimesDDsRates_I, fluid_compressibility_I,
                        hydraulic_aperture_I, void_compressibility_I,
                        fault_porosity_I, pressure_diffusion[I], Q_i,
                        loading_rate, friction_law_mode);
                    friction_slip_speed_slopes[stage][I] =
                        dt * slip_speed_rhs /
                        (safe_positive_for_log(slip_rate_I) * log10_factor);
                }
                synchronize_friction_stage(stage);
                // The last stage's timer also covers the embedded estimates.
                if constexpr (stage + 1 < rkf45::stage_weights.size()) {
                    profile.friction_seconds += SecondsSince(friction_started);
                }
                if constexpr (stage == 0) {
                    if (has_unmasked_opening_rate == 0) {
                        stage_off_fault_poroelastic_rates[0] =
                            stage_zero_off_fault_rate_for_stress_balance;
                    } else {
                        // Full mode can retain a stored opening rate while mechanical
                        // opening stays fixed. Preserve the stage-zero off-fault
                        // source convention in that direct-product fallback.
                        arma::vec stage_zero_slip_rate(3 * Nelts, arma::fill::zeros);
                        for (arma::uword i = 0; i < Nelts; ++i) {
                            const double scalar_rate = friction_slip_slopes[0][i] / dt;
                            stage_zero_slip_rate[3 * i] = scalar_rate * rake_cos[i];
                            stage_zero_slip_rate[3 * i + 1] = scalar_rate * rake_sin[i];
                        }
                        stage_off_fault_poroelastic_rates[0] =
                            compute_off_fault_poroelastic_traction_rate(stage_zero_slip_rate);
                    }
                }
            });
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (arma::uword I = 0; I < Nelts; ++I) {
                const double ds14 = slip_stages.increment(
                    3 * I, rkf45::order4);
                const double ds24 = slip_stages.increment(
                    3 * I + 1, rkf45::order4);
                const double ds15 = slip_stages.increment(
                    3 * I, rkf45::order5);
                const double ds25 = slip_stages.increment(
                    3 * I + 1, rkf45::order5);
                new_slip1_order5[I] = previous_DDs[3 * I] + ds15;
                new_slip2_order5[I] = previous_DDs[3 * I + 1] + ds25;
                // Dc (m) resolves frictional evolution without division by
                // a vanishing component or by accumulated historical slip.
                // Compare increments to avoid cancellation after long runs.
                const double slip_scale =
                    FricPtr->get_state_evolution_distances_(I) +
                    std::max(std::hypot(ds14, ds24), std::hypot(ds15, ds25));
                vector_slip_errors[I] =
                    std::hypot(ds15 - ds14, ds25 - ds24) / slip_scale;
                const double new_log_theta_order4 = rkf45::combine(
                    previous_log_theta[I], friction_state_slopes, rkf45::order4, I);
                const double new_log_theta_order5 = rkf45::combine(
                    previous_log_theta[I], friction_state_slopes, rkf45::order5, I);
                new_theta_order4[I] = from_log10(new_log_theta_order4);
                new_theta_order5[I] = from_log10(new_log_theta_order5);
                // Porosity has no embedded error test. Only the fifth-order
                // estimate is consumed, and hydraulic aperture stays fixed.
                new_plastic_fault_porosity_order5[I] = use_dilatancy
                    ? dilatancy_properties.clampPorosity(rkf45::combine(
                          previous_plastic_fault_porosity[I], friction_porosity_slopes,
                          rkf45::order5, I))
                    : previous_plastic_fault_porosity[I];
                const double new_log_slip_speed_order4 = rkf45::combine(
                    previous_log_slip_speed[I], friction_slip_speed_slopes,
                    rkf45::order4, I);
                const double new_log_slip_speed_order5 = rkf45::combine(
                    previous_log_slip_speed[I], friction_slip_speed_slopes,
                    rkf45::order5, I);
                new_slip_speed_order4[I] = from_log10(new_log_slip_speed_order4);
                new_slip_speed_order5[I] = from_log10(new_log_slip_speed_order5);
            }
            profile.friction_seconds += SecondsSince(friction_started);
            arma::vec& final_pressure_stage =
                (use_implicit_pressure || use_analytical_volume_pressure ||
                 !use_fault_pressure_flow)
                    ? stage_pressures[5]
                    : explicit_pressure_end;
            apply_pressure_constraints_vec(final_pressure_stage,
                                           time + Solution_.getTimeStep());
            auto trial_error = mechanical_error.evaluate(
                {new_slip_speed_order4, new_slip_speed_order5,
                 previous_log_slip_speed, friction_slip_speed_slopes[0]},
                {new_theta_order4, new_theta_order5, previous_log_theta,
                 friction_state_slopes[0]},
                vector_slip_errors);
            for (arma::uword i = 0; i < Nelts; ++i) {
                if (!std::isfinite(vector_slip_errors[i]) ||
                    !std::isfinite(new_slip1_order5[i]) ||
                    !std::isfinite(new_slip2_order5[i]) ||
                    !std::isfinite(new_theta_order5[i]) ||
                    !std::isfinite(new_slip_speed_order5[i]) ||
                    !std::isfinite(new_plastic_fault_porosity_order5[i]) ||
                    new_theta_order5[i] <= 0.0 ||
                    new_slip_speed_order5[i] <= 0.0 ||
                    (use_dilatancy &&
                     (new_plastic_fault_porosity_order5[i] <= 0.0))) {
                    trial_error.magnitude = solver_parameters.tolerance_RK * 10;
                    break;
                }
            }

            const double max_error = trial_error.magnitude;
            const arma::uword binding_error_index = trial_error.element;
            const char *binding_error_name = trial_error.field;
            if (max_error < solver_parameters.tolerance_RK) {
                // For implicit mode, keep the theta-method pressure solution.
                // For explicit mode, this is the RKF45 order-5 pressure.
                Solution_.setPressure(final_pressure_stage);
                accepted_DDs = previous_DDs;
                accepted_DDs_rates = previous_DDs_Rates;
                for (arma::uword I = 0; I < Nelts; ++I) {
                    accepted_DDs[3 * I] = new_slip1_order5[I];
                    accepted_DDs[3 * I + 1] = new_slip2_order5[I];
                }
                const double accepted_dt = Solution_.getTimeStep();
                const double accepted_time = time + accepted_dt;
                if (accepted_time == time) {
                    throw std::runtime_error("RK45 time step underflow while accepting coupled solve");
                }
                Solution_.setDDs(accepted_DDs);
                Solution_.setPoroelasticPressure(
                    compute_undrained_poroelastic_pressure(accepted_DDs));
                Solution_.setStateVariables(new_theta_order5);
                Solution_.setPlasticFaultPorosity(new_plastic_fault_porosity_order5);
                Solution_.setFaultHydraulicAperture(previous_fault_hydraulic_aperture);
                // Hydraulic aperture is a fluid-flow property, not the normal
                // displacement discontinuity. Preserve accepted_DDs[3*i+2] as
                // the mechanical opening state.
                reconstruct_off_fault_poroelastic_tractions(
                    {{16. / 135., 0.0, 6656. / 12825.,
                      28561. / 56430., -9. / 50., 2. / 55.}},
                    accepted_off_fault_poroelastic_tractions);
                compute_total_tractions_from_state(
                    accepted_DDs, accepted_DDs_rates, accepted_time,
                    accepted_off_fault_poroelastic_tractions,
                    accepted_total_tractions, stage_elastic_tractions);
                // The last RKF stage is at c=1/2, not at the accepted
                // endpoint. Align the saved velocity using the endpoint
                // product already evaluated above, including on restart.
                update_rake_from_stage_tractions(stage_elastic_tractions,
                    accepted_off_fault_poroelastic_tractions, accepted_time);
                for (arma::uword i = 0; i < Nelts; ++i) {
                    for (arma::uword component = 0; component < 2; ++component) {
                        const arma::uword dof = 3 * i + component;
                        const double direction = component == 0
                            ? rake_cos[i] : rake_sin[i];
                        accepted_DDs_rates[dof] =
                            new_slip_speed_order5[i] * direction;
                        accepted_total_tractions[dof] = insitu_tractions[dof] -
                            stage_elastic_tractions[dof] +
                            accepted_off_fault_poroelastic_tractions[dof] +
                            tectonic_loading_rate[dof] * accepted_time -
                            radiation_damping * accepted_DDs_rates[dof];
                    }
                }
                Solution_.setDDsRates(accepted_DDs_rates);
                Solution_.setOffFaultPoroelasticTractions(
                    accepted_off_fault_poroelastic_tractions);
                Solution_.setTotalTractions(accepted_total_tractions);
                Solution_.setCurrentTime(accepted_time);
                const double next_dt = std::min(
                    accepted_dt *
                        trial_error.stepFactor(solver_parameters.tolerance_RK),
                    dt_cap_global);
                Solution_.setTimeStep(next_dt);
                const arma::uword vmax_idx = new_slip_speed_order5.index_max();
                const double vmax = new_slip_speed_order5[vmax_idx];
                const double theta_min = new_theta_order5.min();
                const double p_min = final_pressure_stage.min();
                const double p_max = final_pressure_stage.max();
                double poro_min = 0.0;
                double poro_max = 0.0;
                if (use_poroelasticity &&
                    Solution_.getPoroelasticPressure().n_elem == Nelts) {
                    const arma::vec poroelastic_pressure =
                        Solution_.getPoroelasticPressure();
                    poro_min = poroelastic_pressure.min();
                    poro_max = poroelastic_pressure.max();
                }
                const bool have_source_pressure =
                    use_fault_pressure_flow &&
                    srcIdx < final_pressure_stage.n_elem;
                const double p_src = have_source_pressure ? final_pressure_stage[srcIdx] : 0.0;
                const double step_wall_seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                  step_wall_start)
                        .count();
                std::ostringstream step_status;
                step_status << std::scientific << std::setprecision(3)
                            << "[step " << counter << "]"
                            << " t=" << accepted_time << " s"
                            << " dt=" << accepted_dt << " s"
                            << " vmax=" << vmax << " @elt=" << vmax_idx
                            << " theta_min=" << theta_min
                            << " rk_bind=" << binding_error_name
                            << " rk_err=" << max_error
                            << " @elt=" << binding_error_index
                            << " bind_V="
                            << new_slip_speed_order5[binding_error_index]
                            << " bind_theta="
                            << new_theta_order5[binding_error_index];
                if (have_source_pressure) {
                    step_status << " p_src=" << p_src << " Pa";
                }
                step_status << " p=[" << p_min << ", " << p_max << "] Pa";
                if (use_poroelasticity) {
                    step_status << " pporo=[" << poro_min << ", " << poro_max
                                << "] Pa";
                }
                step_status << " wall=" << step_wall_seconds << " s";
                std::cout << step_status.str() << std::endl;
                step_converged = true;
            } else {
                const double rejected_dt = Solution_.getTimeStep();
                const double rejection_factor =
                    std::min(0.9,
                             trial_error.stepFactor(solver_parameters.tolerance_RK));
                const double next_dt = std::min(
                    rejected_dt * rejection_factor, dt_cap_global);
                Solution_.setTimeStep(next_dt);
                Solution_.setPressure(previous_pressure);
                Solution_.setDDsRates(previous_DDs_Rates);
                Solution_.setStateVariables(previous_state_variables);
                Solution_.setPlasticFaultPorosity(previous_plastic_fault_porosity);
                Solution_.setFaultHydraulicAperture(previous_fault_hydraulic_aperture);
                std::ostringstream detail;
                detail << std::scientific << std::setprecision(3)
                       << "err=" << max_error
                       << " tol=" << solver_parameters.tolerance_RK
                       << " bind=" << binding_error_name
                       << " bind_elt=" << binding_error_index
                       << " bind_V="
                       << new_slip_speed_order5[binding_error_index]
                       << " bind_theta="
                       << new_theta_order5[binding_error_index];
                log_step_rejection("rk45", time, rejected_dt, next_dt,
                                   detail.str());
                if (time + next_dt == time) {
                    throw std::runtime_error("RK45 time step underflow while adapting coupled solve");
                }
                continue;
            }
        }
        output.acceptedStep(counter);
        time = Solution_.getCurrentTime();
        const int profile_interval =
            solver_parameters.profile_report_every_accepted_steps;
        if (profile_interval > 0 &&
            counter % static_cast<arma::uword>(profile_interval) == 0 &&
            parallel::MpiContext::isRoot()) {
            profile.total_seconds = SecondsSince(time_marching_started);
            profile.report(std::cout, counter);
            last_profile_reported_step = counter;
        }
    }
    profile.total_seconds = SecondsSince(time_marching_started);
    if (parallel::MpiContext::isRoot()) {
        std::cout << std::setprecision(17)
                  << "RK_ELASTIC_REUSE_REQUESTED " << requested_stage_elasticity
                  << "\nRK_ELASTIC_REUSE_OPENING_FALLBACK " << opening_reuse_fallback
                  << "\nRK_ELASTIC_REUSE " << reuse_stage_elasticity
                  << "\nRK_ELASTIC_MATVEC_CALLS "
                  << profile.elastic_operator_applications
                  << "\nRK_ELASTIC_STAGE_CHECKS " << elastic_stage_checks
                  << "\nRK_ELASTIC_STAGE_MAX_ABS_ERROR "
                  << elastic_stage_max_abs_error
                  << "\nRK_ELASTIC_STAGE_MAX_SCALED_ERROR "
                  << elastic_stage_max_scaled_error << std::endl;
    }
    if (parallel::MpiContext::isRoot() &&
        last_profile_reported_step != counter) {
        profile.report(std::cout, counter);
    }
    output.finish();
}
} // namespace EQSim
