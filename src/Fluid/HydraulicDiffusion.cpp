#include "Fluid/HydraulicDiffusion.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace EQSim {

namespace {

constexpr double kHydraulicGeometryFloor = 1.0e-30;

bool FindSharedEdgeNodes(const arma::imat &connectivity, arma::uword i,
                         arma::uword j,
                         std::array<arma::uword, 2> &edge_nodes) {
  int count = 0;
  std::array<int, 2> nodes = {-1, -1};

  for (arma::uword a = 0; a < connectivity.n_cols; ++a) {
    const int ni = connectivity(i, a);
    for (arma::uword b = 0; b < connectivity.n_cols; ++b) {
      if (ni != connectivity(j, b)) {
        continue;
      }

      bool already = false;
      for (int c = 0; c < count && c < 2; ++c) {
        if (nodes[static_cast<std::size_t>(c)] == ni) {
          already = true;
          break;
        }
      }
      if (already) {
        continue;
      }

      if (count < 2) {
        nodes[static_cast<std::size_t>(count)] = ni;
      }
      ++count;
    }
  }

  if (count != 2 || nodes[0] < 0 || nodes[1] < 0) {
    return false;
  }

  edge_nodes[0] = static_cast<arma::uword>(nodes[0]);
  edge_nodes[1] = static_cast<arma::uword>(nodes[1]);
  return true;
}

double NodeDistance(const arma::mat &coordinates, arma::uword n0,
                    arma::uword n1) {
  const double dx = coordinates(n1, 0) - coordinates(n0, 0);
  const double dy = coordinates(n1, 1) - coordinates(n0, 1);
  const double dz = coordinates(n1, 2) - coordinates(n0, 2);
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

double CentroidToSegmentDistance(const arma::mat &coordinates,
                                 const arma::mat &centroids,
                                 arma::uword element, arma::uword n0,
                                 arma::uword n1) {
  const double vx = coordinates(n1, 0) - coordinates(n0, 0);
  const double vy = coordinates(n1, 1) - coordinates(n0, 1);
  const double vz = coordinates(n1, 2) - coordinates(n0, 2);
  const double segment_length_squared = vx * vx + vy * vy + vz * vz;

  if (segment_length_squared <= kHydraulicGeometryFloor) {
    const double dx = centroids(element, 0) - coordinates(n0, 0);
    const double dy = centroids(element, 1) - coordinates(n0, 1);
    const double dz = centroids(element, 2) - coordinates(n0, 2);
    return std::sqrt(dx * dx + dy * dy + dz * dz);
  }

  const double wx = centroids(element, 0) - coordinates(n0, 0);
  const double wy = centroids(element, 1) - coordinates(n0, 1);
  const double wz = centroids(element, 2) - coordinates(n0, 2);
  const double projection =
      std::max(0.0, std::min(1.0, (wx * vx + wy * vy + wz * vz) /
                                      segment_length_squared));

  const double closest_x = coordinates(n0, 0) + projection * vx;
  const double closest_y = coordinates(n0, 1) + projection * vy;
  const double closest_z = coordinates(n0, 2) + projection * vz;
  const double dx = centroids(element, 0) - closest_x;
  const double dy = centroids(element, 1) - closest_y;
  const double dz = centroids(element, 2) - closest_z;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

}  // namespace

double CalculateSharedEdgeHydraulicTransmissivity(
    const arma::mat &coordinates, const arma::imat &connectivity,
    const arma::mat &centroids, const arma::vec &cell_capacity,
    const arma::vec &conductivity, arma::uword receiver, arma::uword source) {
  const arma::uword n = conductivity.n_elem;
  if (receiver >= n || source >= n || receiver == source ||
      connectivity.n_rows <= std::max(receiver, source) ||
      centroids.n_rows <= std::max(receiver, source) ||
      cell_capacity.n_elem <= receiver) {
    return 0.0;
  }

  const double alpha_receiver = std::max(conductivity[receiver], 0.0);
  const double alpha_source = std::max(conductivity[source], 0.0);
  if (alpha_receiver <= 0.0 || alpha_source <= 0.0) {
    return 0.0;
  }

  std::array<arma::uword, 2> edge_nodes{};
  if (!FindSharedEdgeNodes(connectivity, receiver, source, edge_nodes)) {
    return 0.0;
  }
  if (edge_nodes[0] >= coordinates.n_rows ||
      edge_nodes[1] >= coordinates.n_rows) {
    return 0.0;
  }

  const double edge_length =
      NodeDistance(coordinates, edge_nodes[0], edge_nodes[1]);
  if (edge_length <= kHydraulicGeometryFloor) {
    return 0.0;
  }

  const double receiver_distance =
      std::max(CentroidToSegmentDistance(coordinates, centroids, receiver,
                                         edge_nodes[0], edge_nodes[1]),
               kHydraulicGeometryFloor);
  const double source_distance =
      std::max(CentroidToSegmentDistance(coordinates, centroids, source,
                                         edge_nodes[0], edge_nodes[1]),
               kHydraulicGeometryFloor);
  // Series resistance through the receiver half-cell and source half-cell.
  const double hydraulic_resistance =
      receiver_distance / alpha_receiver + source_distance / alpha_source;
  if (hydraulic_resistance <= kHydraulicGeometryFloor) {
    return 0.0;
  }

  const double capacity = cell_capacity[receiver];
  if (!std::isfinite(capacity) || capacity <= 0.0) {
    throw std::invalid_argument("Hydraulic cell capacity must be positive and finite");
  }
  const double conductance = edge_length / hydraulic_resistance;
  return conductance / capacity;
}

arma::vec CalculatePressureDiffusionConservative(const arma::imat &neigh_elts,
                                                 const arma::mat &coordinates,
                                                 const arma::imat &connectivity,
                                                 const arma::mat &centroids,
                                                 const arma::vec &cell_capacity,
                                                 const arma::vec &pressure,
                                                 const arma::vec &conductivity) {
  const arma::uword n = pressure.n_elem;
  if (conductivity.n_elem != n || cell_capacity.n_elem != n ||
      neigh_elts.n_rows != n) {
    throw std::invalid_argument(
        "CalculatePressureDiffusionConservative - size mismatch");
  }

  arma::vec result(n, arma::fill::zeros);
  if (centroids.n_rows != n || centroids.n_cols < 3) {
    throw std::invalid_argument(
        "CalculatePressureDiffusionConservative - invalid centroid table");
  }
  if (connectivity.n_rows != n ||
      (connectivity.n_cols != 3 && connectivity.n_cols != 4)) {
    throw std::invalid_argument(
        "CalculatePressureDiffusionConservative - invalid connectivity table");
  }

  for (arma::uword i = 0; i < n; ++i) {
    double accum = 0.0;
    const double ai = std::max(conductivity[i], 0.0);
    if (ai <= 0.0) {
      result[i] = 0.0;
      continue;
    }

    for (arma::uword col = 0; col < neigh_elts.n_cols; ++col) {
      const int j_raw = neigh_elts(i, col);
      if (j_raw < 0) {
        continue;
      }
      const arma::uword j = static_cast<arma::uword>(j_raw);
      if (j == i || j >= n) {
        continue;
      }

      const double aj = std::max(conductivity[j], 0.0);
      if (aj <= 0.0) {
        continue;
      }

      const double coeff = CalculateSharedEdgeHydraulicTransmissivity(
          coordinates, connectivity, centroids, cell_capacity, conductivity, i,
          j);
      accum += coeff * (pressure[j] - pressure[i]);
    }
    result[i] = accum;
  }

  return result;
}

}  // namespace EQSim
