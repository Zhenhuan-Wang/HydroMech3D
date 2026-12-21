#include "Mesh/RectMeshGeometry.h"

#include <stdexcept>

namespace EQSim {
namespace RectMeshGeometry {

arma::rowvec ComputeCentroid(const arma::mat &coordinates,
                             const arma::irowvec &connectivity) {
  if (connectivity.n_elem != 4) {
    throw std::invalid_argument(
        "RectMeshGeometry::ComputeCentroid expects 4-node connectivity");
  }

  arma::rowvec centroid(3, arma::fill::zeros);
  for (arma::uword i = 0; i < connectivity.n_elem; ++i) {
    centroid += coordinates.row(static_cast<arma::uword>(connectivity[i]));
  }
  centroid /= 4.0;
  return centroid;
}

arma::irowvec BuildEdgeConnectivity(const arma::irowvec &connectivity) {
  if (connectivity.n_elem != 4) {
    throw std::invalid_argument(
        "RectMeshGeometry::BuildEdgeConnectivity expects 4-node connectivity");
  }

  arma::irowvec edges(8, arma::fill::zeros);
  edges[0] = connectivity[0];
  edges[1] = connectivity[1];
  edges[2] = connectivity[1];
  edges[3] = connectivity[2];
  edges[4] = connectivity[2];
  edges[5] = connectivity[3];
  edges[6] = connectivity[3];
  edges[7] = connectivity[0];
  return edges;
}

}  // namespace RectMeshGeometry
}  // namespace EQSim
