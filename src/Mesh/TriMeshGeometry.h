#ifndef EQSIM_TRI_MESH_GEOMETRY_H
#define EQSIM_TRI_MESH_GEOMETRY_H

#include <armadillo>

namespace EQSim {
namespace TriMeshGeometry {

arma::rowvec ComputeCentroid(const arma::mat &coordinates,
                             const arma::irowvec &connectivity);

arma::irowvec BuildEdgeConnectivity(const arma::irowvec &connectivity);

}  // namespace TriMeshGeometry
}  // namespace EQSim

#endif  // EQSIM_TRI_MESH_GEOMETRY_H
