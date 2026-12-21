//
// Created by Federico Ciardo on 28.07.21. All rights reserved.
//

#ifndef INC_3DEQSIM_SRC_MESH_H
#define INC_3DEQSIM_SRC_MESH_H

#include <armadillo>
#include <cassert>
#include <string>
#include <stdexcept>

#include "Mesh/ElementData.h"
#include "Mesh/RectMeshGeometry.h"
#include "Mesh/TriMeshGeometry.h"

namespace EQSim {

enum class MeshElementType {
  Unknown = 0,
  Triangle = 3,
  Rectangle = 4
};

inline const char *MeshTypeName(MeshElementType type) {
  if (type == MeshElementType::Triangle) return "triangle";
  if (type == MeshElementType::Rectangle) return "rectangle";
  return "unknown";
}

enum class ElasticKernelDomain {
  FullSpace = 0,
  HalfSpace = 1
};

class Mesh {
 private:
  arma::mat coordinates_;
  arma::imat nodes_connectivity_;
  arma::imat edges_connectivity_;
  arma::uword interpolation_order_ = 0;
  arma::mat centroids_;
  arma::ivec indexes_inner_centroids_;
  arma::ivec boundary_elements_;
  MeshElementType element_type_{MeshElementType::Unknown};
  ElasticKernelDomain elastic_kernel_domain_{ElasticKernelDomain::FullSpace};
  arma::uword nodes_per_element_{0};

 public:
  // Constructors
  Mesh() = default;

  Mesh(const arma::mat &Coordinates, const arma::imat &Connectivity,
       const arma::uword &interpolationOrder,
       MeshElementType elementType = MeshElementType::Unknown,
       ElasticKernelDomain elasticKernelDomain =
           ElasticKernelDomain::FullSpace) {
    assert(Coordinates.n_rows > 1 && Coordinates.n_cols == 3);
    assert(interpolationOrder == 0 || interpolationOrder == 4);
    assert(Connectivity.n_rows > 0);
    assert(Connectivity.n_cols == 3 || Connectivity.n_cols == 4);

    coordinates_ = Coordinates;
    nodes_connectivity_ = Connectivity;
    interpolation_order_ = interpolationOrder;
    elastic_kernel_domain_ = elasticKernelDomain;
    nodes_per_element_ = Connectivity.n_cols;

    if (elementType == MeshElementType::Unknown) {
      element_type_ = (nodes_per_element_ == 3) ? MeshElementType::Triangle
                                                 : MeshElementType::Rectangle;
    } else {
      element_type_ = elementType;
      if ((element_type_ == MeshElementType::Triangle &&
           nodes_per_element_ != 3) ||
          (element_type_ == MeshElementType::Rectangle &&
           nodes_per_element_ != 4)) {
        throw std::invalid_argument(
            "Mesh element type and connectivity width are inconsistent");
      }
    }

    arma::uword Nelts = nodes_connectivity_.n_rows;
    arma::mat Centroids(Nelts, 3, arma::fill::zeros);
    arma::imat EdgeConnectivity(Nelts, 2 * nodes_per_element_,
                                arma::fill::zeros);

    for (arma::uword I = 0; I < Nelts; ++I) {
      arma::irowvec conn = nodes_connectivity_.row(I);
      if (element_type_ == MeshElementType::Triangle) {
        Centroids.row(I) = TriMeshGeometry::ComputeCentroid(Coordinates, conn);
        EdgeConnectivity.row(I) = TriMeshGeometry::BuildEdgeConnectivity(conn);
      } else {
        Centroids.row(I) = RectMeshGeometry::ComputeCentroid(Coordinates, conn);
        EdgeConnectivity.row(I) = RectMeshGeometry::BuildEdgeConnectivity(conn);
      }
    }
    centroids_ = Centroids;
    edges_connectivity_ = EdgeConnectivity;
  }

  // Getter methods
  const arma::mat &getCoordinates() const { return coordinates_; };
  double getCoordinates(arma::uword k, arma::uword i) const {
    return coordinates_(k, i);
  };

  const arma::imat &getNodesConnettivity() const { return nodes_connectivity_; };
  arma::uword getNodesConnettivity(arma::uword k, arma::uword i) const {
    return nodes_connectivity_(k, i);
  };

  const arma::imat &getEdgesConnettivity() const { return edges_connectivity_; };
  arma::uword getEdgesConnettivity(arma::uword k, arma::uword i) const {
    return edges_connectivity_(k, i);
  };

  const arma::mat &getCentroids() const { return centroids_; };
  double getCentroids(arma::uword k, arma::uword i) const {
    return centroids_(k, i);
  };

  arma::mat getInnerCentroids(arma::imat &neigh_elts);

  const arma::ivec &getIndexesInnerCentroids() const {
    return indexes_inner_centroids_;
  };

  arma::uword getIndexesInnerCentroids(arma::uword centroid_i) const {
    return indexes_inner_centroids_[centroid_i];
  };

  arma::uword getInterpolationOrder() const { return interpolation_order_; };

  arma::uword getNumberOfElts() const { return nodes_connectivity_.n_rows; };

  arma::uword getNumberOfNodes() const { return coordinates_.n_rows; };

  arma::uword getNumberOfDofs() const { return 3 * nodes_connectivity_.n_rows; };

  arma::uword getNodesPerElement() const { return nodes_per_element_; }

  MeshElementType getElementType() const { return element_type_; }

  ElasticKernelDomain getElasticKernelDomain() const {
    return elastic_kernel_domain_;
  }

  bool usesHalfSpaceKernel() const {
    return elastic_kernel_domain_ == ElasticKernelDomain::HalfSpace;
  }

  std::string getProblemTag() const { return MeshTypeName(element_type_); }

  std::string getKernelDomainTag() const {
    return usesHalfSpaceKernel() ? "half_space" : "full_space";
  }

  EQSim::ElementData getElementData(arma::uword ne) const;

  arma::imat getNeighbourElements_NonUniformMesh();
  arma::imat getNeighbourElements_UniformMesh(EQSim::Mesh &Mesh);

  const arma::ivec &getBoundaryElements() const { return boundary_elements_; };

  // Setter methods
  void setCentroids(arma::mat &centroids) { centroids_ = centroids; };
};

}  // namespace EQSim
#endif  // INC_3DEQSIM_SRC_MESH_H
