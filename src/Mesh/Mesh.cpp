//
// Created by Federico Ciardo on 28.07.21. All rights reserved.
//

#include "Mesh/Mesh.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "Mesh/Utils.h"

namespace {

std::uint64_t EncodeEdgeKey(arma::sword n0, arma::sword n1) {
  const auto a =
      static_cast<std::uint32_t>(std::min(static_cast<std::int64_t>(n0),
                                          static_cast<std::int64_t>(n1)));
  const auto b =
      static_cast<std::uint32_t>(std::max(static_cast<std::int64_t>(n0),
                                          static_cast<std::int64_t>(n1)));
  return (static_cast<std::uint64_t>(a) << 32) | static_cast<std::uint64_t>(b);
}

}  // namespace

namespace EQSim {

EQSim::ElementData Mesh::getElementData(arma::uword ne) const {
  // ElementData currently uses a quad-like local frame definition.
  // For triangular elements, we pad the fourth node with node-0.
  if (nodes_connectivity_.n_cols != 3 && nodes_connectivity_.n_cols != 4) {
    throw std::runtime_error("Unsupported element connectivity width");
  }

  arma::mat CoorEltNe(4, 3, arma::fill::zeros);
  for (arma::uword j = 0; j < nodes_connectivity_.n_cols; ++j) {
    CoorEltNe.row(j) =
        coordinates_.row(static_cast<arma::uword>(nodes_connectivity_(ne, j)));
  }
  if (nodes_connectivity_.n_cols == 3) {
    CoorEltNe.row(3) = CoorEltNe.row(0);
  }

  arma::vec CentroidNe(3, arma::fill::zeros);
  CentroidNe[0] = centroids_(ne, 0);
  CentroidNe[1] = centroids_(ne, 1);
  CentroidNe[2] = centroids_(ne, 2);

  return EQSim::ElementData(CoorEltNe, CentroidNe);
}

arma::imat Mesh::getNeighbourElements_NonUniformMesh() {
  // Index node-to-element incidence once instead of scanning the complete
  // connectivity table for every local node. Node IDs index coordinates_.
  // The flat storage avoids a separate allocation for each node's elements.
  const arma::uword nelts = nodes_connectivity_.n_rows;
  std::vector<arma::uword> node_offsets(coordinates_.n_rows + 1, 0);
  for (const arma::sword node : nodes_connectivity_) {
    ++node_offsets[static_cast<arma::uword>(node) + 1];
  }
  for (arma::uword node = 1; node < node_offsets.size(); ++node) {
    node_offsets[node] += node_offsets[node - 1];
  }
  std::vector<arma::uword> next_node_entry = node_offsets;
  std::vector<arma::uword> incident_elements(nodes_connectivity_.n_elem);
  for (arma::uword i = 0; i < nelts; ++i) {
    for (arma::uword j = 0; j < nodes_connectivity_.n_cols; ++j) {
      const auto node = static_cast<arma::uword>(nodes_connectivity_(i, j));
      incident_elements[next_node_entry[node]++] = i;
    }
  }

  // Preserve node-sharing (including corner contacts and the element itself),
  // sorted element IDs, and -1 padding expected by the diffusion consumers.
  // Stamp each candidate with the current row to deduplicate shared nodes
  // without clearing an element-sized array for every row.
  std::vector<arma::uword> seen(nelts, nelts);
  std::vector<arma::uword> neighbour_offsets(nelts + 1, 0);
  std::vector<arma::sword> neighbours;
  neighbours.reserve(nodes_connectivity_.n_elem);
  arma::uword max_neigh = 0;
  for (arma::uword i = 0; i < nelts; ++i) {
    for (arma::uword j = 0; j < nodes_connectivity_.n_cols; ++j) {
      const auto node = static_cast<arma::uword>(nodes_connectivity_(i, j));
      for (arma::uword k = node_offsets[node]; k < node_offsets[node + 1]; ++k) {
        const arma::uword candidate = incident_elements[k];
        if (seen[candidate] != i) {
          seen[candidate] = i;
          neighbours.push_back(static_cast<arma::sword>(candidate));
        }
      }
    }
    neighbour_offsets[i + 1] = neighbours.size();
    std::sort(neighbours.begin() + neighbour_offsets[i], neighbours.end());
    max_neigh = std::max(max_neigh,
                         neighbour_offsets[i + 1] - neighbour_offsets[i]);
  }

  if (max_neigh == 0) {
    max_neigh = 1;
  }

  arma::imat neigh_elts(nelts, max_neigh, arma::fill::value(-1));
  for (arma::uword i = 0; i < nelts; ++i) {
    const arma::uword start = neighbour_offsets[i];
    for (arma::uword k = start; k < neighbour_offsets[i + 1]; ++k) {
      neigh_elts(i, k - start) = neighbours[k];
    }
  }

  // Boundary detection through edge multiplicity (edge appears once => boundary
  // edge).
  std::unordered_map<std::uint64_t, arma::uword> edge_count;
  edge_count.reserve(nelts * nodes_connectivity_.n_cols);
  for (arma::uword i = 0; i < nelts; ++i) {
    for (arma::uword k = 0; k + 1 < edges_connectivity_.n_cols; k += 2) {
      const std::uint64_t key =
          EncodeEdgeKey(edges_connectivity_(i, k), edges_connectivity_(i, k + 1));
      ++edge_count[key];
    }
  }

  arma::ivec boundary(nelts);
  arma::uword boundary_count = 0;
  for (arma::uword i = 0; i < nelts; ++i) {
    bool is_boundary = false;
    for (arma::uword k = 0; k + 1 < edges_connectivity_.n_cols; k += 2) {
      const std::uint64_t key =
          EncodeEdgeKey(edges_connectivity_(i, k), edges_connectivity_(i, k + 1));
      auto it = edge_count.find(key);
      if (it != edge_count.end() && it->second == 1) {
        is_boundary = true;
        break;
      }
    }
    if (is_boundary) {
      boundary(boundary_count++) = static_cast<arma::sword>(i);
    }
  }
  boundary.resize(boundary_count);
  boundary_elements_ = boundary;

  return neigh_elts;
}

arma::imat Mesh::getNeighbourElements_UniformMesh(EQSim::Mesh &Mesh) {
  // This path is derived for axis-aligned rectangular meshes.
  // Use the non-uniform method for triangular (or mixed) meshes.
  if (nodes_connectivity_.n_cols != 4) {
    return getNeighbourElements_NonUniformMesh();
  }

  arma::ivec boundary_elts;
  arma::ivec aux;
  arma::uword K;
  arma::uword kk = 0;
  arma::imat res(centroids_.n_rows, 9, arma::fill::value(-1));

  ElementData elm_data_0 = Mesh.getElementData(0);
  const double hx = (2. * elm_data_0.getA());

  for (arma::uword I = 0; I < centroids_.n_rows; ++I) {
    aux.resize(0);
    K = 0;

    for (arma::uword J = 0; J < centroids_.n_rows; ++J) {
      const double d = EQSim::euclideanDistance(
          centroids_(I, 0), centroids_(I, 1), centroids_(I, 2), centroids_(J, 0),
          centroids_(J, 1), centroids_(J, 2));
      if (d <= 10e-4 || std::abs(d - hx) <= 10e-4 ||
          std::abs(d - (std::sqrt(2.) * hx)) <= 10e-4) {
        aux.resize(K + 1);
        aux[K] = J;
        ++K;
      }
    }

    std::sort(aux.begin(), aux.end());
    for (arma::uword J1 = 0; J1 < aux.n_elem; ++J1) {
      res(I, J1) = aux[J1];
    }

    if (aux.n_elem == 4 || aux.n_elem == 6) {
      boundary_elts.resize(kk + 1);
      boundary_elts[kk] = I;
      ++kk;
    }
  }

  boundary_elements_ = boundary_elts;
  return res;
}

arma::mat Mesh::getInnerCentroids(arma::imat &neigh_elts) {
  arma::mat InnerCentroids;
  arma::ivec IndexesInnerCentroids;

  const arma::uword nelts = neigh_elts.n_rows;
  const arma::uword ncols = neigh_elts.n_cols;

  arma::uword max_real_neigh = 0;
  for (arma::uword I = 0; I < nelts; ++I) {
    arma::uword counter = 0;
    for (arma::uword J = 0; J < ncols; ++J) {
      if (neigh_elts(I, J) >= 0) {
        ++counter;
      }
    }
    max_real_neigh = std::max(max_real_neigh, counter);
  }

  arma::uword n = 0;
  for (arma::uword I = 0; I < nelts; ++I) {
    arma::uword counter = 0;
    for (arma::uword J = 0; J < ncols; ++J) {
      if (neigh_elts(I, J) >= 0) {
        ++counter;
      }
    }
    if (counter == max_real_neigh && max_real_neigh > 0) {
      InnerCentroids.resize(n + 1, 3);
      InnerCentroids(n, 0) = centroids_(I, 0);
      InnerCentroids(n, 1) = centroids_(I, 1);
      InnerCentroids(n, 2) = centroids_(I, 2);
      IndexesInnerCentroids.resize(n + 1);
      IndexesInnerCentroids[n] = static_cast<int>(I);
      ++n;
    }
  }

  indexes_inner_centroids_ = IndexesInnerCentroids;
  return InnerCentroids;
}

}  // namespace EQSim
