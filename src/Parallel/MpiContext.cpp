#include "Parallel/MpiContext.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef HYDROMECH_USE_MPI
#include <mpi.h>
#endif

namespace EQSim {
namespace parallel {

namespace {

std::pair<std::size_t, std::size_t> balancedRange(std::size_t count,
                                                   int rank,
                                                   int rank_count) {
  const std::size_t ranks = static_cast<std::size_t>(rank_count);
  const std::size_t rank_index = static_cast<std::size_t>(rank);
  const std::size_t base = count / ranks;
  const std::size_t remainder = count % ranks;
  const std::size_t local_size = base + (rank_index < remainder ? 1 : 0);
  const std::size_t offset =
      rank_index * base + std::min(rank_index, remainder);
  return {offset, local_size};
}

#ifdef HYDROMECH_USE_MPI
bool g_initialized = false;
// Only finalize what we started; an embedding harness may own MPI already.
bool g_owns_mpi = false;
int g_rank = 0;
int g_size = 1;

// MPI counts are int, so split anything larger into chunks.
constexpr std::size_t kMaxChunk =
    static_cast<std::size_t>(std::numeric_limits<int>::max());

template <typename T>
void allreduceInPlace(T *values, std::size_t count, MPI_Datatype datatype,
                      MPI_Op op) {
  if (!g_initialized || g_size <= 1 || count == 0) {
    return;
  }
  std::size_t offset = 0;
  while (offset < count) {
    const std::size_t chunk = std::min(kMaxChunk, count - offset);
    MPI_Allreduce(MPI_IN_PLACE, values + offset, static_cast<int>(chunk),
                  datatype, op, MPI_COMM_WORLD);
    offset += chunk;
  }
}
#endif

}  // namespace

void MpiContext::initialize(int *argc, char ***argv) {
#ifdef HYDROMECH_USE_MPI
  if (g_initialized) {
    return;
  }
  int already_initialized = 0;
  MPI_Initialized(&already_initialized);
  if (!already_initialized) {
    // The solver calls MPI only from the main thread, but OpenMP regions run
    // around those calls, so ask for FUNNELED rather than SINGLE.
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(argc, argv, MPI_THREAD_FUNNELED, &provided);
    g_owns_mpi = true;
  }
  MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &g_size);
  g_initialized = true;
#else
  (void)argc;
  (void)argv;
#endif
}

void MpiContext::finalize() {
#ifdef HYDROMECH_USE_MPI
  if (!g_initialized) {
    return;
  }
  g_initialized = false;
  if (g_owns_mpi) {
    int already_finalized = 0;
    MPI_Finalized(&already_finalized);
    if (!already_finalized) {
      MPI_Finalize();
    }
    g_owns_mpi = false;
  }
  g_rank = 0;
  g_size = 1;
#endif
}

bool MpiContext::enabled() {
#ifdef HYDROMECH_USE_MPI
  return g_initialized && g_size > 1;
#else
  return false;
#endif
}

int MpiContext::rank() {
#ifdef HYDROMECH_USE_MPI
  return g_initialized ? g_rank : 0;
#else
  return 0;
#endif
}

int MpiContext::size() {
#ifdef HYDROMECH_USE_MPI
  return g_initialized ? g_size : 1;
#else
  return 1;
#endif
}

std::size_t MpiContext::localOffset(std::size_t count) {
  return balancedRange(count, rank(), size()).first;
}

std::size_t MpiContext::localSize(std::size_t count) {
  return balancedRange(count, rank(), size()).second;
}

void MpiContext::sumInPlace(double *values, std::size_t count) {
#ifdef HYDROMECH_USE_MPI
  allreduceInPlace(values, count, MPI_DOUBLE, MPI_SUM);
#else
  (void)values;
  (void)count;
#endif
}

void MpiContext::sumInPlace(std::uint64_t *values, std::size_t count) {
#ifdef HYDROMECH_USE_MPI
  allreduceInPlace(values, count, MPI_UINT64_T, MPI_SUM);
#else
  (void)values;
  (void)count;
#endif
}

void MpiContext::maxInPlace(std::uint64_t *values, std::size_t count) {
#ifdef HYDROMECH_USE_MPI
  allreduceInPlace(values, count, MPI_UINT64_T, MPI_MAX);
#else
  (void)values;
  (void)count;
#endif
}

void MpiContext::gatherOwnedVectorsInPlace(double *const *vectors,
                                           std::size_t vector_count,
                                           std::size_t value_count,
                                           double *workspace) {
#ifdef HYDROMECH_USE_MPI
  if (!enabled() || vector_count == 0 || value_count == 0) {
    return;
  }
  if (vector_count > std::numeric_limits<std::size_t>::max() / value_count) {
    throw std::overflow_error("MPI element-vector gather size overflow");
  }

  const auto local = balancedRange(value_count, g_rank, g_size);
  const std::size_t local_workspace_offset = vector_count * local.first;
  for (std::size_t vector = 0; vector < vector_count; ++vector) {
    std::memcpy(workspace + local_workspace_offset + vector * local.second,
                vectors[vector] + local.first,
                local.second * sizeof(double));
  }

  // MPI_Allgatherv uses int counts and displacements.  Chunk the rank-packed
  // workspace so very large replicated vectors remain valid.
  const std::size_t packed_count = vector_count * value_count;
  std::vector<int> receive_counts(static_cast<std::size_t>(g_size));
  std::vector<int> displacements(static_cast<std::size_t>(g_size));
  std::size_t chunk_offset = 0;
  while (chunk_offset < packed_count) {
    const std::size_t chunk_size =
        std::min(kMaxChunk, packed_count - chunk_offset);
    const std::size_t chunk_end = chunk_offset + chunk_size;
    for (int source_rank = 0; source_rank < g_size; ++source_rank) {
      const auto source = balancedRange(value_count, source_rank, g_size);
      const std::size_t source_begin = vector_count * source.first;
      const std::size_t source_end =
          source_begin + vector_count * source.second;
      const std::size_t overlap_begin =
          std::max(source_begin, chunk_offset);
      const std::size_t overlap_end = std::min(source_end, chunk_end);
      const std::size_t overlap_size =
          overlap_end > overlap_begin ? overlap_end - overlap_begin : 0;
      receive_counts[static_cast<std::size_t>(source_rank)] =
          static_cast<int>(overlap_size);
      displacements[static_cast<std::size_t>(source_rank)] =
          static_cast<int>(overlap_size == 0 ? 0
                                             : overlap_begin - chunk_offset);
    }
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, workspace + chunk_offset,
                   receive_counts.data(), displacements.data(), MPI_DOUBLE,
                   MPI_COMM_WORLD);
    chunk_offset = chunk_end;
  }

  for (int source_rank = 0; source_rank < g_size; ++source_rank) {
    const auto source = balancedRange(value_count, source_rank, g_size);
    const std::size_t source_workspace_offset = vector_count * source.first;
    for (std::size_t vector = 0; vector < vector_count; ++vector) {
      std::memcpy(vectors[vector] + source.first,
                  workspace + source_workspace_offset + vector * source.second,
                  source.second * sizeof(double));
    }
  }
#else
  (void)vectors;
  (void)vector_count;
  (void)value_count;
  (void)workspace;
#endif
}

void MpiContext::abort(int exit_code) {
#ifdef HYDROMECH_USE_MPI
  if (g_initialized) {
    MPI_Abort(MPI_COMM_WORLD, exit_code);
  }
#else
  (void)exit_code;
#endif
}

void MpiContext::barrier() {
#ifdef HYDROMECH_USE_MPI
  if (g_initialized && g_size > 1) {
    MPI_Barrier(MPI_COMM_WORLD);
  }
#endif
}

}  // namespace parallel
}  // namespace EQSim
