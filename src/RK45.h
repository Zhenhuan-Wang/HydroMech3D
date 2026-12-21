//
// Created by Federico Ciardo on 30.08.21. All rights reserved.
//

// Import from the project
#include "TimeIntegration/RightHandSidesODEs.h"
#include "Fluid/FluidBackend.h"

#ifndef INC_3DEQSIM_SRC_RK45_H
#define INC_3DEQSIM_SRC_RK45_H

namespace EQSim {
class RK45 {
 private:
  RightHandSideODEs* rhsODEs_;
  SolutionRK45 Solution_;
  Mesh observation_mesh_;
  bool has_observation_mesh_ = false;
  FluidBackendFactory make_fluid_backend_;

 public:
  RK45(RightHandSideODEs* rhsODEs, SolutionRK45 &SolutionRK45,
       const Mesh *observation_mesh = nullptr,
       FluidBackendFactory make_fluid_backend = MakeCpuFluidBackend)
      : make_fluid_backend_(std::move(make_fluid_backend)) {
    rhsODEs_ = rhsODEs;
    Solution_ = std::move(SolutionRK45);
    if (observation_mesh != nullptr) {
      observation_mesh_ = *observation_mesh;
      has_observation_mesh_ = true;
    }
  }

  void Solve(bool restarting = false);
};
}

#endif  // INC_3DEQSIM_SRC_RK45_H
