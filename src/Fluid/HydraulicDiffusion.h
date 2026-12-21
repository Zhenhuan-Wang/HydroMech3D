#pragma once

#include <armadillo>

namespace EQSim {

// Generic capacity-normalised two-point operator. With cell_capacity=A*w*S
// [m^3/Pa] and conductivity=k*w/mu [m^3/(Pa s)], this returns conservative
// fluid pressure rates. With cell_capacity=A and conductivity=D it instead
// conserves area-weighted pressure (unit-storage scalar diffusion).
arma::vec CalculatePressureDiffusionConservative(const arma::imat &neigh_elts,
                                                 const arma::mat &coordinates,
                                                 const arma::imat &connectivity,
                                                 const arma::mat &centroids,
                                                 const arma::vec &cell_capacity,
                                                 const arma::vec &pressure,
                                                 const arma::vec &conductivity);

// Row coefficient G_ij/C_i, with symmetric G_ij = edge_length /
// (distance_i/conductivity_i + distance_j/conductivity_j), across a conforming
// shared edge. For intersecting faults, this models two fault-surface paths
// meeting at the junction edge, not direct diffusion through host rock.
double CalculateSharedEdgeHydraulicTransmissivity(
    const arma::mat &coordinates, const arma::imat &connectivity,
    const arma::mat &centroids, const arma::vec &cell_capacity,
    const arma::vec &conductivity, arma::uword receiver, arma::uword source);

}  // namespace EQSim
