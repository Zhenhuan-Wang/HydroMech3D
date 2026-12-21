#include "Application/RunApplication.h"

#include <exception>
#include <iostream>
#include <string>

#include "EQsolver.h"
#include "Parallel/MpiContext.h"
#include "Application/loadProgramArguments.h"

namespace EQSim {
namespace {

// Every rank follows the same solver loop while H-matrix blocks and
// element-local friction work are distributed, so without this every rank
// would echo the same log. Point non-root ranks at a sink instead of guarding
// hundreds of call sites; the restore in the destructor keeps std::cout usable
// during teardown.
class RootOnlyStdout {
 public:
  RootOnlyStdout() {
    if (!parallel::MpiContext::isRoot()) {
      saved_ = std::cout.rdbuf(nullptr);
      suppressed_ = true;
    }
  }

  ~RootOnlyStdout() {
    if (suppressed_) {
      std::cout.rdbuf(saved_);
    }
  }

  RootOnlyStdout(const RootOnlyStdout &) = delete;
  RootOnlyStdout &operator=(const RootOnlyStdout &) = delete;

 private:
  std::streambuf *saved_{nullptr};
  bool suppressed_{false};
};

}  // namespace

int RunApplication(int argc, char **argv,
                   const FluidBackendFactory &make_fluid_backend) {
  parallel::MpiContext::initialize(&argc, &argv);
  int exit_code = 0;
  {
    RootOnlyStdout root_only_stdout;
    try {
      std::string input_file_name;
      std::string observation_mesh_file_name;
      bool check_restart = false;
      bool check_input = false;
      json input;

      if (LoadProgramArguments(argc, argv, input_file_name,
                               observation_mesh_file_name, check_restart, input, check_input)) {
        EQsolver(input, check_restart, input_file_name,
                 observation_mesh_file_name, make_fluid_backend, check_input);
        if (!check_input) std::cout << "\nSimulation completed.\n";
      }
    } catch (const std::exception &error) {
      // Report from whichever rank failed, then take the whole job down: with
      // collectives in the matvec, one rank leaving early would hang the rest.
      std::cerr << "rank " << parallel::MpiContext::rank()
                << " failed: " << error.what() << std::endl;
      exit_code = 1;
    }
  }
  if (exit_code != 0) {
    parallel::MpiContext::abort(exit_code);
  }
  parallel::MpiContext::finalize();
  return exit_code;
}

}  // namespace EQSim
