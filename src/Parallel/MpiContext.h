#pragma once

#include <cstddef>
#include <cstdint>

namespace EQSim {
namespace parallel {

// Process-wide MPI state for the replicated-state solver.
//
// The solver keeps every state vector on every rank and runs the whole time
// loop redundantly; H-matrix blocks and element-local friction work are
// distributed.  Collectives reconstruct identical state on every rank so the
// redundant adaptive time-step controllers stay in lockstep.
//
// Without MPI in the build, or before initialize(), every accessor reports a
// single rank and the collectives are no-ops, so call sites never branch.
class MpiContext {
 public:
  // Call once from main before any solver work.  Safe if MPI was already
  // initialized by an outer harness, in which case this does not take
  // ownership and finalize() leaves MPI alone.
  static void initialize(int *argc, char ***argv);
  static void finalize();

  // True only when the build has MPI and it is currently initialized.
  static bool enabled();
  static int rank();
  static int size();
  static bool isRoot() { return rank() == 0; }

  // Balanced contiguous ownership for replicated element vectors.  The first
  // count % size() ranks own one extra entry.  In a serial build the local
  // range is the whole vector.
  static std::size_t localOffset(std::size_t count);
  static std::size_t localSize(std::size_t count);

  // In-place collectives over all ranks.  No-ops unless enabled().
  static void sumInPlace(double *values, std::size_t count);
  static void sumInPlace(std::uint64_t *values, std::size_t count);
  static void maxInPlace(std::uint64_t *values, std::size_t count);

  // Gather the balanced local slice of each vector onto every rank.  The
  // caller computes only [localOffset(value_count), offset + localSize) in
  // each vector.  workspace must hold vector_count * value_count doubles and
  // may be reused between calls.  Packing all vectors gives one collective
  // per element stage instead of one collective per state variable.
  static void gatherOwnedVectorsInPlace(double *const *vectors,
                                        std::size_t vector_count,
                                        std::size_t value_count,
                                        double *workspace);
  static void barrier();

  // Tear the whole job down.  One rank returning early from a failure would
  // leave the others blocked forever in the matvec collective, so a failure
  // anywhere has to abort everywhere.  Does not return under MPI.
  static void abort(int exit_code);
};

}  // namespace parallel
}  // namespace EQSim
