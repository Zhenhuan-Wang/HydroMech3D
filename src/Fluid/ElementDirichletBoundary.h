#ifndef HYDROMECH3D_ELEMENT_DIRICHLET_BOUNDARY_H
#define HYDROMECH3D_ELEMENT_DIRICHLET_BOUNDARY_H

#include <cstddef>
#include <vector>

namespace EQSim {

// Explicit element-centred Dirichlet data. Unlisted exterior elements retain
// the solver's configured default boundary behavior, normally zero flux.
struct ElementDirichletBoundary {
  std::vector<std::size_t> elements;
  std::vector<double> values;

  bool empty() const { return elements.empty(); }
};

}  // namespace EQSim

#endif  // HYDROMECH3D_ELEMENT_DIRICHLET_BOUNDARY_H
