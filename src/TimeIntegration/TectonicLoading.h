#pragma once

#include <armadillo>
#include <array>

#include "Mesh/Mesh.h"
#include "SolverParameters.h"
#include "Mesh/Utils.h"

namespace EQSim {

// Convert the imposed global velocity [m/s] to local DD rates.
inline arma::vec BuildLoadingVelocityVectorRate(
    const Mesh &fault_mesh,
    const std::array<double, 3> &global_loading_velocity) {
    const arma::uword nelts = fault_mesh.getNumberOfElts();
    arma::vec loading_dd_rate(3 * nelts, arma::fill::zeros);

    for (arma::uword i = 0; i < nelts; ++i) {
        const ElementData element_data = fault_mesh.getElementData(i);
        ProjectToLocalFrame(element_data, global_loading_velocity,
                            loading_dd_rate.memptr() + 3 * i);
    }

    return loading_dd_rate;
}

// Stress components are (xx, yy, zz, xy, xz, yz) in Pa/s. Project the
// resulting traction onto the same element axes as the velocity loading.
inline arma::vec BuildRegionalStressLoadingRate(
    const Mesh &fault_mesh,
    const std::array<double, 6> &stress_rate) {
    const arma::uword nelts = fault_mesh.getNumberOfElts();
    arma::vec loading_traction_rate(3 * nelts, arma::fill::zeros);

    for (arma::uword i = 0; i < nelts; ++i) {
        const ElementData element_data = fault_mesh.getElementData(i);
        const arma::vec n = element_data.getN();
        const arma::vec traction_global = {
            stress_rate[0] * n[0] + stress_rate[3] * n[1] +
                stress_rate[4] * n[2],
            stress_rate[3] * n[0] + stress_rate[1] * n[1] +
                stress_rate[5] * n[2],
            stress_rate[4] * n[0] + stress_rate[5] * n[1] +
                stress_rate[2] * n[2]};

        ProjectToLocalFrame(element_data, traction_global,
                            loading_traction_rate.memptr() + 3 * i);
    }

    return loading_traction_rate;
}

inline const char *TectonicLoadingModeName(TectonicLoadingMode mode) {
    switch (mode) {
    case TectonicLoadingMode::ConstantLoadingRate:
        return "constant loading rate";
    case TectonicLoadingMode::LoadingVelocityVector:
        return "loading velocity vector";
    case TectonicLoadingMode::RegionalStressRate:
        return "regional stress rate";
    }
    return "unknown";
}

}  // namespace EQSim
