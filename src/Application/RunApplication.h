#pragma once

#include "Fluid/FluidBackend.h"

namespace EQSim {

// Manage MPI lifetime, CLI parsing and error handling for the selected backend.
int RunApplication(int argc, char **argv,
                   const FluidBackendFactory &make_fluid_backend =
                       MakeCpuFluidBackend);

}  // namespace EQSim
