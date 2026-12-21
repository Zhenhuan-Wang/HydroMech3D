#include "Mesh/TriMeshGeometry.h"

#include <stdexcept>

namespace EQSim {
namespace TriMeshGeometry {

arma::rowvec ComputeCentroid(const arma::mat &coordinates,
                             const arma::irowvec &connectivity) {
  if (connectivity.n_elem != 3) {
    throw std::invalid_argument(
        "TriMeshGeometry::ComputeCentroid expects 3-node connectivity");
  }

  arma::rowvec centroid(3, arma::fill::zeros);
  for (arma::uword i = 0; i < connectivity.n_elem; ++i) {
    centroid += coordinates.row(static_cast<arma::uword>(connectivity[i]));
  }
  centroid /= 3.0;
  return centroid;
}

arma::irowvec BuildEdgeConnectivity(const arma::irowvec &connectivity) {
  if (connectivity.n_elem != 3) {
    throw std::invalid_argument(
        "TriMeshGeometry::BuildEdgeConnectivity expects 3-node connectivity");
  }

  arma::irowvec edges(6, arma::fill::zeros);
  edges[0] = connectivity[0];
  edges[1] = connectivity[1];
  edges[2] = connectivity[1];
  edges[3] = connectivity[2];
  edges[4] = connectivity[2];
  edges[5] = connectivity[0];
  return edges;
}

}  // namespace TriMeshGeometry
}  // namespace EQSim
