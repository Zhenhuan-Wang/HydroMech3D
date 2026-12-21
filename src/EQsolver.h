//
// Created by Federico Ciardo on 28.07.21. All rights reserved.
//

// Inclusion from the project
#include <nlohmann/json.hpp>
#include <string>
#include "Fluid/FluidBackend.h"

// Inclusion from Armadillo library
#include <armadillo>

#ifndef INC_3DEQSIM_SRC_EQSOLVER_H
#define INC_3DEQSIM_SRC_EQSOLVER_H

// Using declaration for json library to lighten the code
using json = nlohmann::json;

namespace EQSim {
void EQsolver(json &js, bool &checkRestart, const std::string &inputFileName,
              const std::string &obsMeshFileName,
              const FluidBackendFactory &make_fluid_backend = MakeCpuFluidBackend,
              bool check_input_only = false);
}

#endif  // INC_3DEQSIM_SRC_EQSOLVER_H
