#ifndef EQSIM_RECT_MESH_GEOMETRY_H
#define EQSIM_RECT_MESH_GEOMETRY_H

#include <armadillo>

namespace EQSim {
namespace RectMeshGeometry {

arma::rowvec ComputeCentroid(const arma::mat &coordinates,
                             const arma::irowvec &connectivity);

arma::irowvec BuildEdgeConnectivity(const arma::irowvec &connectivity);

}  // namespace RectMeshGeometry
}  // namespace EQSim

#endif  // EQSIM_RECT_MESH_GEOMETRY_H
