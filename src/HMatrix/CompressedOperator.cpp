#include "HMatrix/CompressedOperator.h"

#include "Parallel/MpiContext.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#ifdef HYDROMECH_HMATRIX_USE_CBLAS
#include <cblas.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace EQSim {
namespace hierarchical {
namespace {

using Clock = std::chrono::steady_clock;

bool finiteBox(const SupportBox& box) {
  for (std::size_t axis = 0; axis < 3; ++axis) {
    if (!std::isfinite(box.lower[axis]) ||
        !std::isfinite(box.upper[axis]) ||
        box.lower[axis] > box.upper[axis]) {
      return false;
    }
  }
  return true;
}

SupportBox emptyBox() {
  SupportBox box;
  box.lower.fill(std::numeric_limits<double>::infinity());
  box.upper.fill(-std::numeric_limits<double>::infinity());
  return box;
}

void includeBox(SupportBox& destination, const SupportBox& source) {
  for (std::size_t axis = 0; axis < 3; ++axis) {
    destination.lower[axis] =
        std::min(destination.lower[axis], source.lower[axis]);
    destination.upper[axis] =
        std::max(destination.upper[axis], source.upper[axis]);
  }
}

double boxDiameter(const SupportBox& box) {
  double squared = 0.0;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const double extent = box.upper[axis] - box.lower[axis];
    squared += extent * extent;
  }
  return std::sqrt(squared);
}

double boxDistance(const SupportBox& first, const SupportBox& second) {
  double squared = 0.0;
  for (std::size_t axis = 0; axis < 3; ++axis) {
    double gap = 0.0;
    if (first.upper[axis] < second.lower[axis]) {
      gap = second.lower[axis] - first.upper[axis];
    } else if (second.upper[axis] < first.lower[axis]) {
      gap = first.lower[axis] - second.upper[axis];
    }
    squared += gap * gap;
  }
  return std::sqrt(squared);
}

double boxCenter(const SupportBox& box, std::size_t axis) {
  return 0.5 * (box.lower[axis] + box.upper[axis]);
}

std::size_t widestAxis(const SupportBox& box) {
  std::size_t selected = 0;
  double width = box.upper[0] - box.lower[0];
  for (std::size_t axis = 1; axis < 3; ++axis) {
    const double candidate = box.upper[axis] - box.lower[axis];
    if (candidate > width) {
      width = candidate;
      selected = axis;
    }
  }
  return selected;
}

double dot(const double* first, const double* second, std::size_t size) {
  double value = 0.0;
#ifdef _OPENMP
#pragma omp simd reduction(+ : value)
#endif
  for (std::size_t i = 0; i < size; ++i) {
    value += first[i] * second[i];
  }
  return value;
}

bool fitsBlasInteger(std::size_t value) {
  return value <= static_cast<std::size_t>(std::numeric_limits<int>::max());
}

void matrixVectorMultiply(const double* matrix, std::size_t rows,
                          std::size_t columns, const double* source,
                          bool accumulate, double* result) {
#ifdef HYDROMECH_HMATRIX_USE_CBLAS
  if (fitsBlasInteger(rows) && fitsBlasInteger(columns)) {
    cblas_dgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(rows),
                static_cast<int>(columns), 1.0, matrix,
                static_cast<int>(columns), source, 1,
                accumulate ? 1.0 : 0.0, result, 1);
    return;
  }
#endif
  for (std::size_t row = 0; row < rows; ++row) {
    const double value =
        dot(matrix + row * columns, source, columns);
    result[row] = accumulate ? result[row] + value : value;
  }
}

double squaredNorm(const std::vector<double>& values) {
  return dot(values.data(), values.data(), values.size());
}

int normalizedThreadCount(int requested) {
#ifdef _OPENMP
  return requested > 0 ? requested : omp_get_max_threads();
#else
  (void)requested;
  return 1;
#endif
}

struct PartitionNode {
  std::size_t begin{0};
  std::size_t end{0};
  SupportBox box{};
  int left{-1};
  int right{-1};

  bool isLeaf() const { return left < 0; }
  std::size_t size() const { return end - begin; }
};

class SpatialPartition {
 public:
  SpatialPartition(std::vector<SupportBox> supports, std::size_t leaf_entities)
      : supports_(std::move(supports)), leaf_entities_(leaf_entities) {
    permutation_.resize(supports_.size());
    std::iota(permutation_.begin(), permutation_.end(), std::size_t{0});
    if (!permutation_.empty()) {
      root_ = build(0, permutation_.size());
    }
  }

  int root() const { return root_; }
  const PartitionNode& node(int index) const {
    return nodes_.at(static_cast<std::size_t>(index));
  }
  const std::vector<std::size_t>& permutation() const { return permutation_; }

 private:
  int build(std::size_t begin, std::size_t end) {
    PartitionNode node;
    node.begin = begin;
    node.end = end;
    node.box = emptyBox();
    for (std::size_t i = begin; i < end; ++i) {
      includeBox(node.box, supports_[permutation_[i]]);
    }

    const int index = static_cast<int>(nodes_.size());
    nodes_.push_back(node);
    if (end - begin <= leaf_entities_) {
      return index;
    }

    const std::size_t axis = widestAxis(node.box);
    const std::size_t middle = begin + (end - begin) / 2;
    std::nth_element(
        permutation_.begin() + static_cast<std::ptrdiff_t>(begin),
        permutation_.begin() + static_cast<std::ptrdiff_t>(middle),
        permutation_.begin() + static_cast<std::ptrdiff_t>(end),
        [&](std::size_t first, std::size_t second) {
          const double first_center = boxCenter(supports_[first], axis);
          const double second_center = boxCenter(supports_[second], axis);
          if (first_center != second_center) {
            return first_center < second_center;
          }
          return first < second;
        });

    const int left = build(begin, middle);
    const int right = build(middle, end);
    nodes_[static_cast<std::size_t>(index)].left = left;
    nodes_[static_cast<std::size_t>(index)].right = right;
    return index;
  }

  std::vector<SupportBox> supports_;
  std::size_t leaf_entities_{1};
  std::vector<std::size_t> permutation_;
  std::vector<PartitionNode> nodes_;
  int root_{-1};
};

enum class LeafKind { Dense, LowRankCandidate };

struct LeafDescriptor {
  std::size_t receiver_begin{0};
  std::size_t receiver_end{0};
  std::size_t source_begin{0};
  std::size_t source_end{0};
  LeafKind kind{LeafKind::Dense};
  std::size_t global_index{0};
};

// Rough cost of building and applying one terminal block, used to spread
// blocks over ranks and estimate construction progress. A dense block costs
// rows*columns; an admissible block costs about rank*(rows+columns), but its
// rank is unknown until ACA has run,
// so assume a typical rank and clamp to the dense fallback that buildLeaf
// takes when the rank grows too large.  Blocks differ by orders of magnitude,
// which is why a contiguous or round-robin split would not do.
std::uint64_t estimatedLeafCost(const LeafDescriptor& descriptor,
                                std::size_t receiver_components,
                                std::size_t source_components) {
  const std::uint64_t rows =
      static_cast<std::uint64_t>(descriptor.receiver_end -
                                 descriptor.receiver_begin) *
      receiver_components;
  const std::uint64_t columns =
      static_cast<std::uint64_t>(descriptor.source_end -
                                 descriptor.source_begin) *
      source_components;
  const std::uint64_t dense_cost = rows * columns;
  if (descriptor.kind == LeafKind::Dense) {
    return dense_cost;
  }
  constexpr std::uint64_t kTypicalRank = 32;
  return std::min(dense_cost, kTypicalRank * (rows + columns));
}

// Progress uses completed leaves, weighted by the same rough cost as rank
// distribution. ACA ranks are unknown beforehand, so this is estimated work,
// not an estimate of elapsed-time fraction. MPI metadata is captured on the
// calling thread: advance() runs on OpenMP workers and must never call MPI.
class ConstructionProgress {
 public:
  ConstructionProgress(const std::string& label, Clock::time_point started)
      : label_(label),
        enabled_(!label.empty() && parallel::MpiContext::isRoot()),
        distributed_(parallel::MpiContext::size() > 1),
        started_(started),
        last_report_(started) {
    if (enabled_) {
      std::cout << "H-matrix [" << label_
                << "]: preparing block tree" << std::endl;
    }
  }

  bool enabled() const { return enabled_; }

  void begin(const std::vector<LeafDescriptor>& descriptors,
             std::size_t receiver_components,
             std::size_t source_components) {
    if (!enabled_) {
      return;
    }
    total_blocks_ = descriptors.size();
    for (const LeafDescriptor& descriptor : descriptors) {
      total_work_ += estimatedLeafCost(descriptor, receiver_components,
                                       source_components);
    }
    report(false, "building");
  }

  void advance(std::uint64_t work) {
    // One update per leaf, not per kernel evaluation or ACA iteration. The
    // lock also prevents completed counts and log lines from racing across
    // workers. Printing is throttled even when many small blocks finish.
    std::lock_guard<std::mutex> lock(mutex_);
    ++completed_blocks_;
    completed_work_ += work;
    if (Clock::now() - last_report_ >= std::chrono::seconds(2)) {
      report(false, "building");
    }
  }

  void finalizing() {
    if (enabled_) {
      report(false, distributed_ ? "finalizing; waiting for all ranks"
                                 : "finalizing");
    }
  }

  void finish(std::size_t global_blocks) {
    if (enabled_) {
      // Called only after packing and the existing collective statistics
      // aggregation, so 100% means the whole operator has been constructed.
      completed_blocks_ = total_blocks_ = global_blocks;
      report(true, distributed_ ? "complete on all ranks" : "complete");
    }
  }

 private:
  void report(bool complete, const char* stage) {
    const auto now = Clock::now();
    const double fraction =
        total_work_ > 0.0 ? completed_work_ / total_work_ : 0.0;
    const double percent = complete ? 100.0 : std::min(99.9, 100.0 * fraction);
    std::ostringstream line;
    line << "H-matrix [" << label_ << "]: ";
    if (distributed_ && !complete) {
      line << "rank 0 local | ";
    }
    line << std::fixed << std::setprecision(1) << percent << "%";
    if (!complete) {
      line << " estimated work";
    }
    line << " | " << completed_blocks_ << "/" << total_blocks_
         << " blocks | elapsed "
         << std::chrono::duration<double>(now - started_).count()
         << " s | " << stage;
    std::cout << line.str() << std::endl;
    last_report_ = now;
  }

  std::string label_;
  bool enabled_;
  bool distributed_;
  Clock::time_point started_;
  Clock::time_point last_report_;
  std::mutex mutex_;
  std::size_t total_blocks_{0};
  std::size_t completed_blocks_{0};
  double total_work_{0.0};
  double completed_work_{0.0};
};

// Greedy longest-processing-time bin packing: hand each block, largest first,
// to the currently lightest rank.  Every rank runs this over the same
// descriptor list and keeps only its own share, so the partition needs no
// communication and is identical everywhere.
std::vector<LeafDescriptor> selectLocalDescriptors(
    const std::vector<LeafDescriptor>& descriptors,
    std::size_t receiver_components, std::size_t source_components,
    int rank_count, int rank) {
  if (rank_count <= 1) {
    return descriptors;
  }
  std::vector<std::uint64_t> cost(descriptors.size());
  for (std::size_t i = 0; i < descriptors.size(); ++i) {
    cost[i] = estimatedLeafCost(descriptors[i], receiver_components,
                                source_components);
  }
  std::vector<std::size_t> order(descriptors.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    if (cost[a] != cost[b]) {
      return cost[a] > cost[b];
    }
    // Ties broken by index so every rank agrees on the same ordering.
    return a < b;
  });

  // (load, rank) min-heap keeps the assignment O(blocks * log ranks).
  using Bin = std::pair<std::uint64_t, int>;
  std::priority_queue<Bin, std::vector<Bin>, std::greater<Bin>> bins;
  for (int r = 0; r < rank_count; ++r) {
    bins.emplace(std::uint64_t{0}, r);
  }
  std::vector<LeafDescriptor> local;
  local.reserve(descriptors.size() / static_cast<std::size_t>(rank_count) + 1);
  for (const std::size_t index : order) {
    const Bin lightest = bins.top();
    bins.pop();
    bins.emplace(lightest.first + cost[index], lightest.second);
    if (lightest.second == rank) {
      local.push_back(descriptors[index]);
    }
  }
  return local;
}

struct BuiltLeaf {
  bool low_rank{false};
  std::size_t rows{0};
  std::size_t columns{0};
  std::size_t rank{0};
  std::vector<double> dense;
  // U is rows x rank and V is rank x columns, both row-major.
  std::vector<double> u;
  std::vector<double> v;
};

std::vector<std::size_t> probeOffsets(std::size_t count) {
  std::vector<std::size_t> offsets{
      0, count / 3, (2 * count) / 3, count - 1};
  std::sort(offsets.begin(), offsets.end());
  offsets.erase(std::unique(offsets.begin(), offsets.end()), offsets.end());
  return offsets;
}

// Raw samples only: residuals must be recomputed in the original arithmetic
// order against the current factors. Pin up to four probe entities and retain
// up to two recently sampled entities, independently of the final ACA rank.
// Each direction retains at most 4 MiB of raw coefficients; samples larger
// than its budget bypass the cache. Retained scalar storage is also at most
// 6 * (receiver_components * columns + source_components * rows) per leaf.
class EntitySampleCache {
 public:
  EntitySampleCache(std::size_t entity_count, std::size_t components,
                    std::size_t sample_size)
      : components_(components), sample_size_(sample_size) {
    constexpr std::size_t kScalarBudget = 4 * 1024 * 1024 / sizeof(double);
    const std::size_t capacity =
        sample_size > kScalarBudget / components
            ? 0
            : std::min(std::size_t{6},
                       kScalarBudget / (components * sample_size));
    entries_.resize(capacity);
    const auto probes = probeOffsets(entity_count);
    pinned_entries_ = std::min(probes.size(), capacity);
    for (std::size_t i = 0; i < capacity; ++i) {
      entries_[i].components.resize(components);
      entries_[i].entity = i < pinned_entries_ ? probes[i] : entity_count;
    }
    next_recent_ = pinned_entries_;
  }

  const std::vector<double>* find(std::size_t entity,
                                 std::size_t component) const {
    for (const Entry& entry : entries_) {
      if (entry.entity == entity && !entry.components[component].empty()) {
        return &entry.components[component];
      }
    }
    return nullptr;
  }

  void storeComponent(std::size_t entity, std::size_t component,
                      const std::vector<double>& values) {
    if (Entry* entry = entryFor(entity)) {
      entry->components[component] = values;
    }
  }

  void storeEntity(std::size_t entity, const std::vector<double>& values,
                   bool component_major) {
    Entry* entry = entryFor(entity);
    if (!entry) {
      return;
    }
    for (std::size_t component = 0; component < components_; ++component) {
      std::vector<double>& sample = entry->components[component];
      sample.resize(sample_size_);
      for (std::size_t i = 0; i < sample_size_; ++i) {
        sample[i] = values[component_major ? component * sample_size_ + i
                                           : i * components_ + component];
      }
    }
  }

 private:
  struct Entry {
    std::size_t entity{0};
    std::vector<std::vector<double>> components;
  };

  Entry* entryFor(std::size_t entity) {
    for (Entry& entry : entries_) {
      if (entry.entity == entity) {
        return &entry;
      }
    }
    if (pinned_entries_ == entries_.size()) {
      return nullptr;
    }
    Entry& entry = entries_[next_recent_];
    next_recent_ = next_recent_ + 1 == entries_.size()
                       ? pinned_entries_
                       : next_recent_ + 1;
    entry.entity = entity;
    for (auto& component : entry.components) {
      component.clear();
    }
    return &entry;
  }

  std::size_t components_{0};
  std::size_t sample_size_{0};
  std::size_t pinned_entries_{0};
  std::size_t next_recent_{0};
  std::vector<Entry> entries_;
};

struct LeafSamplingWorkspace {
  LeafSamplingWorkspace(std::vector<std::size_t> receivers,
                        std::vector<std::size_t> sources,
                        std::size_t receiver_components,
                        std::size_t source_components)
      : receiver_ids(std::move(receivers)),
        source_ids(std::move(sources)),
        rows(receiver_ids.size(), receiver_components,
             source_ids.size() * source_components),
        columns(source_ids.size(), source_components,
                receiver_ids.size() * receiver_components) {}

  std::vector<std::size_t> receiver_ids;
  std::vector<std::size_t> source_ids;
  std::vector<std::size_t> single_receiver{0};
  std::vector<std::size_t> single_source{0};
  EntitySampleCache rows;
  EntitySampleCache columns;
  std::size_t probed_rank{std::numeric_limits<std::size_t>::max()};
  std::size_t probed_pivot{0};
};

struct StoredLeaf {
  std::size_t receiver_dof_begin{0};
  std::size_t source_dof_begin{0};
  std::size_t storage_chunk{0};
  std::size_t rows{0};
  std::size_t columns{0};
  std::size_t rank{0};
  std::size_t first_values{0};
  std::size_t second_values{0};
  std::size_t descriptor_index{0};

  bool lowRank() const { return rank > 0; }
};

struct UninitializedDoubleArray {
  void allocate(std::size_t requested_size) {
    // No parentheses: final coefficient storage is intentionally left
    // untouched until the bound OpenMP team establishes NUMA placement.
    values.reset(requested_size == 0 ? nullptr
                                     : new double[requested_size]);
  }

  double* data() { return values.get(); }
  const double* data() const { return values.get(); }

  std::unique_ptr<double[]> values;
};

struct StorageChunk {
  UninitializedDoubleArray dense_values;
  UninitializedDoubleArray low_rank_u;
  UninitializedDoubleArray low_rank_v;
};

struct ReusableDoubleBuffer {
  void ensureSize(std::size_t requested_size) {
    if (requested_size > capacity) {
      // Default-initializing a double array leaves it uninitialized.  Every
      // caller below overwrites its active range before reading it, avoiding
      // std::vector::resize's serial first-touch of the large partial buffer.
      values.reset(new double[requested_size]);
      capacity = requested_size;
    }
  }

  double* data() { return values.get(); }
  const double* data() const { return values.get(); }

  std::unique_ptr<double[]> values;
  std::size_t capacity{0};
};

struct MatvecWorkspace {
  ReusableDoubleBuffer permuted_source;
  ReusableDoubleBuffer partial_results;
  ReusableDoubleBuffer low_rank_scratch;
};

MatvecWorkspace& threadLocalMatvecWorkspace() {
  static thread_local MatvecWorkspace workspace;
  return workspace;
}

}  // namespace

SupportBox SupportBox::point(const std::array<double, 3>& coordinates) {
  return SupportBox{coordinates, coordinates};
}

double OperatorStatistics::storageRatio() const {
  if (dense_equivalent_scalars == 0) {
    return 0.0;
  }
  return static_cast<double>(stored_scalars) /
         static_cast<double>(dense_equivalent_scalars);
}

double OperatorStatistics::loadImbalance() const {
  if (distribution_ranks <= 1 || stored_scalars == 0) {
    return 1.0;
  }
  const double even_share = static_cast<double>(stored_scalars) /
                            static_cast<double>(distribution_ranks);
  if (even_share <= 0.0) {
    return 1.0;
  }
  return static_cast<double>(peak_local_stored_scalars) / even_share;
}

struct CompressedOperator::Impl {
  struct LoadTag {};

  std::shared_ptr<const InteractionProvider> provider;
  BuildOptions options;
  int thread_count{1};
  std::size_t receiver_components{0};
  std::size_t source_components{0};
  std::vector<std::size_t> receiver_permutation;
  std::vector<std::size_t> source_permutation;
  std::vector<LeafDescriptor> terminal_descriptors;
  std::vector<std::size_t> terminal_ranks;
  std::vector<StoredLeaf> leaves;
  std::vector<StorageChunk> storage_chunks;
  OperatorStatistics statistics;

  Impl(std::shared_ptr<const InteractionProvider> input_provider,
       BuildOptions input_options)
      : provider(std::move(input_provider)), options(input_options) {
    validateInputs();
    const auto started = Clock::now();
    ConstructionProgress progress(options.progress_label, started);

    std::vector<SupportBox> receiver_supports(provider->receiverCount());
    for (std::size_t i = 0; i < receiver_supports.size(); ++i) {
      receiver_supports[i] = provider->receiverSupport(i);
      if (!finiteBox(receiver_supports[i])) {
        throw std::invalid_argument("Invalid receiver support box.");
      }
    }
    std::vector<SupportBox> source_supports(provider->sourceCount());
    for (std::size_t i = 0; i < source_supports.size(); ++i) {
      source_supports[i] = provider->sourceSupport(i);
      if (!finiteBox(source_supports[i])) {
        throw std::invalid_argument("Invalid source support box.");
      }
    }

    SpatialPartition receivers(std::move(receiver_supports),
                               options.leaf_entities);
    SpatialPartition sources(std::move(source_supports),
                             options.leaf_entities);
    receiver_permutation = receivers.permutation();
    source_permutation = sources.permutation();

    std::vector<LeafDescriptor> descriptors;
    partitionPair(receivers, receivers.root(), sources, sources.root(),
                  descriptors);
    for (std::size_t i = 0; i < descriptors.size(); ++i) {
      descriptors[i].global_index = i;
    }
    terminal_descriptors = descriptors;

    // Distribute terminal blocks over the ranks.  Each rank builds and keeps
    // only its own share, so construction time and matrix memory both scale
    // as 1/ranks; multiplyInto then sums the partial products in one
    // Allreduce.  The cluster trees and the descriptor list are computed
    // redundantly and identically everywhere, which is what lets the
    // partition be decided without any communication.
    const int rank_count = parallel::MpiContext::size();
    const std::size_t global_terminal_blocks = descriptors.size();
    if (rank_count > 1) {
      descriptors = selectLocalDescriptors(descriptors, receiver_components,
                                           source_components, rank_count,
                                           parallel::MpiContext::rank());
    }
    progress.begin(descriptors, receiver_components, source_components);

    // Pack completed leaves in bounded batches so construction never retains
    // both a complete temporary matrix and a complete permanent matrix.  Keep
    // enough independent leaves in each batch to occupy the requested threads.
    const std::size_t build_batch_leaves = std::min<std::size_t>(
        1024, std::max<std::size_t>(
                  128, 8 * static_cast<std::size_t>(thread_count)));
    leaves.reserve(descriptors.size());
    storage_chunks.reserve(
        (descriptors.size() + build_batch_leaves - 1) / build_batch_leaves);
    for (std::size_t batch_begin = 0; batch_begin < descriptors.size();
         batch_begin += build_batch_leaves) {
      const std::size_t batch_end =
          std::min(descriptors.size(), batch_begin + build_batch_leaves);
      std::vector<BuiltLeaf> built(batch_end - batch_begin);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(thread_count)
#endif
      for (std::ptrdiff_t i = 0;
           i < static_cast<std::ptrdiff_t>(built.size()); ++i) {
        const std::size_t local_index = static_cast<std::size_t>(i);
        built[local_index] =
            buildLeaf(descriptors[batch_begin + local_index]);
        if (progress.enabled()) {
          progress.advance(estimatedLeafCost(
              descriptors[batch_begin + local_index], receiver_components,
              source_components));
        }
      }
      pack(descriptors, batch_begin, built);
    }
    statistics.distribution_ranks = rank_count;
    statistics.local_terminal_blocks = leaves.size();
    statistics.local_stored_scalars = statistics.stored_scalars;
    statistics.terminal_blocks = global_terminal_blocks;
    progress.finalizing();
    aggregateStatisticsAcrossRanks();
    aggregateTerminalRanksAcrossRanks();
    statistics.construction_seconds =
        std::chrono::duration<double>(Clock::now() - started).count();
    provider.reset();
    progress.finish(global_terminal_blocks);
  }

  Impl(BuildOptions input_options, LoadTag) : options(input_options) {
    validateBuildOptions();
  }

  void aggregateTerminalRanksAcrossRanks() {
    terminal_ranks.assign(terminal_descriptors.size(), 0);
    for (const StoredLeaf& leaf : leaves) {
      terminal_ranks.at(leaf.descriptor_index) = leaf.rank;
    }
    if (!parallel::MpiContext::enabled()) {
      return;
    }
    std::vector<std::uint64_t> ranks(terminal_ranks.begin(),
                                     terminal_ranks.end());
    parallel::MpiContext::maxInPlace(ranks.data(), ranks.size());
    for (std::size_t i = 0; i < ranks.size(); ++i) {
      terminal_ranks[i] = static_cast<std::size_t>(ranks[i]);
    }
  }

  // Turn the per-rank tallies accumulated in pack() into figures describing
  // the whole operator, so every rank reports the same matrix regardless of
  // which blocks it happens to hold.  maximum_observed_rank must be the
  // global max because it sizes the low-rank scratch buffer in multiplyInto.
  void aggregateStatisticsAcrossRanks() {
    statistics.peak_local_stored_scalars = statistics.local_stored_scalars;
    if (!parallel::MpiContext::enabled()) {
      return;
    }
    std::uint64_t sums[3] = {
        static_cast<std::uint64_t>(statistics.stored_scalars),
        static_cast<std::uint64_t>(statistics.dense_blocks),
        static_cast<std::uint64_t>(statistics.low_rank_blocks)};
    parallel::MpiContext::sumInPlace(sums, 3);
    statistics.stored_scalars = static_cast<std::size_t>(sums[0]);
    statistics.dense_blocks = static_cast<std::size_t>(sums[1]);
    statistics.low_rank_blocks = static_cast<std::size_t>(sums[2]);

    std::uint64_t maxima[2] = {
        static_cast<std::uint64_t>(statistics.maximum_observed_rank),
        static_cast<std::uint64_t>(statistics.local_stored_scalars)};
    parallel::MpiContext::maxInPlace(maxima, 2);
    statistics.maximum_observed_rank = static_cast<std::size_t>(maxima[0]);
    statistics.peak_local_stored_scalars = static_cast<std::size_t>(maxima[1]);
  }

  void validateInputs() {
    if (!provider) {
      throw std::invalid_argument(
          "CompressedOperator requires an interaction provider.");
    }
    if (provider->receiverCount() == 0 || provider->sourceCount() == 0) {
      throw std::invalid_argument(
          "CompressedOperator dimensions must be non-zero.");
    }
    receiver_components = provider->receiverComponents();
    source_components = provider->sourceComponents();
    if (receiver_components == 0 || source_components == 0) {
      throw std::invalid_argument(
          "CompressedOperator component counts must be non-zero.");
    }
    validateBuildOptions();
    statistics.rows = provider->receiverCount() * receiver_components;
    statistics.columns = provider->sourceCount() * source_components;
    statistics.dense_equivalent_scalars =
        statistics.rows * statistics.columns;
  }

  void validateBuildOptions() {
    if (options.leaf_entities == 0) {
      throw std::invalid_argument("H-matrix leaf size must be positive.");
    }
    if (!std::isfinite(options.admissibility_eta) ||
        options.admissibility_eta <= 0.0) {
      throw std::invalid_argument(
          "H-matrix admissibility eta must be finite and positive.");
    }
    if (!std::isfinite(options.relative_tolerance) ||
        options.relative_tolerance <= 0.0) {
      throw std::invalid_argument(
          "H-matrix relative tolerance must be finite and positive.");
    }
    thread_count = normalizedThreadCount(options.threads);
    if (thread_count <= 0) {
      throw std::invalid_argument("H-matrix thread count must be positive.");
    }
  }

  bool admissible(const PartitionNode& receiver,
                  const PartitionNode& source) const {
    const double diameter =
        std::max(boxDiameter(receiver.box), boxDiameter(source.box));
    const double distance = boxDistance(receiver.box, source.box);
    return diameter <= options.admissibility_eta * distance;
  }

  void partitionPair(const SpatialPartition& receivers, int receiver_index,
                     const SpatialPartition& sources, int source_index,
                     std::vector<LeafDescriptor>& descriptors) const {
    const PartitionNode& receiver = receivers.node(receiver_index);
    const PartitionNode& source = sources.node(source_index);
    if (admissible(receiver, source)) {
      descriptors.push_back(LeafDescriptor{
          receiver.begin, receiver.end, source.begin, source.end,
          LeafKind::LowRankCandidate});
      return;
    }
    if (receiver.isLeaf() && source.isLeaf()) {
      descriptors.push_back(LeafDescriptor{
          receiver.begin, receiver.end, source.begin, source.end,
          LeafKind::Dense});
      return;
    }

    const double receiver_weight =
        boxDiameter(receiver.box) *
        static_cast<double>(receiver.size() * receiver_components);
    const double source_weight =
        boxDiameter(source.box) *
        static_cast<double>(source.size() * source_components);
    if (!receiver.isLeaf() &&
        (source.isLeaf() || receiver_weight >= source_weight)) {
      partitionPair(receivers, receiver.left, sources, source_index,
                    descriptors);
      partitionPair(receivers, receiver.right, sources, source_index,
                    descriptors);
    } else {
      partitionPair(receivers, receiver_index, sources, source.left,
                    descriptors);
      partitionPair(receivers, receiver_index, sources, source.right,
                    descriptors);
    }
  }

  std::vector<std::size_t> entitySlice(
      const std::vector<std::size_t>& permutation, std::size_t begin,
      std::size_t end) const {
    return std::vector<std::size_t>(
        permutation.begin() + static_cast<std::ptrdiff_t>(begin),
        permutation.begin() + static_cast<std::ptrdiff_t>(end));
  }

  BuiltLeaf denseLeaf(const LeafDescriptor& descriptor) const {
    BuiltLeaf leaf;
    leaf.rows =
        (descriptor.receiver_end - descriptor.receiver_begin) *
        receiver_components;
    leaf.columns =
        (descriptor.source_end - descriptor.source_begin) * source_components;
    const auto receiver_ids =
        entitySlice(receiver_permutation, descriptor.receiver_begin,
                    descriptor.receiver_end);
    const auto source_ids =
        entitySlice(source_permutation, descriptor.source_begin,
                    descriptor.source_end);
    provider->fillInteractions(receiver_ids, source_ids, leaf.dense);
    if (leaf.dense.size() != leaf.rows * leaf.columns) {
      throw std::runtime_error(
          "Interaction provider returned an invalid dense block size.");
    }
    for (double value : leaf.dense) {
      if (!std::isfinite(value)) {
        throw std::runtime_error(
            "Interaction provider returned a non-finite matrix entry.");
      }
    }
    return leaf;
  }

  void sampleRow(LeafSamplingWorkspace& samples, std::size_t local_row,
                 const BuiltLeaf& factors,
                 std::vector<double>& residual) const {
    const std::size_t receiver_entity_offset =
        local_row / receiver_components;
    const std::size_t receiver_component =
        local_row % receiver_components;
    const std::size_t columns = samples.source_ids.size() * source_components;
    if (const auto* cached =
            samples.rows.find(receiver_entity_offset, receiver_component)) {
      residual = *cached;
    } else {
      samples.single_receiver[0] = samples.receiver_ids[receiver_entity_offset];
      std::vector<double> sampled;
      provider->fillInteractions(samples.single_receiver, samples.source_ids,
                                 sampled);
      if (sampled.size() != receiver_components * columns) {
        throw std::runtime_error(
            "Interaction provider returned an invalid sampled row size.");
      }
      residual.resize(columns);
      std::copy_n(
          sampled.begin() +
              static_cast<std::ptrdiff_t>(receiver_component * columns),
          columns, residual.begin());
      samples.rows.storeEntity(receiver_entity_offset, sampled, true);
    }
    for (std::size_t k = 0; k < factors.rank; ++k) {
      const double u_value =
          factors.u[local_row * factors.rank + k];
      const double* v_row = factors.v.data() + k * columns;
      for (std::size_t column = 0; column < columns; ++column) {
        residual[column] -= u_value * v_row[column];
      }
    }
  }

  void sampleColumn(LeafSamplingWorkspace& samples,
                    std::size_t local_column, const BuiltLeaf& factors,
                    std::vector<double>& residual) const {
    const std::size_t source_entity_offset =
        local_column / source_components;
    const std::size_t source_component =
        local_column % source_components;
    const std::size_t rows = samples.receiver_ids.size() * receiver_components;
    if (const auto* cached =
            samples.columns.find(source_entity_offset, source_component)) {
      residual = *cached;
    } else if (provider->tryFillInteractionColumn(
                   samples.receiver_ids, samples.source_ids[source_entity_offset],
                   source_component, residual)) {
      if (residual.size() != rows) {
        throw std::runtime_error(
            "Interaction provider returned an invalid sampled column size.");
      }
      samples.columns.storeComponent(source_entity_offset, source_component,
                                     residual);
    } else {
      samples.single_source[0] = samples.source_ids[source_entity_offset];
      std::vector<double> sampled;
      provider->fillInteractions(samples.receiver_ids, samples.single_source,
                                 sampled);
      if (sampled.size() != rows * source_components) {
        throw std::runtime_error(
            "Interaction provider returned an invalid sampled column size.");
      }
      residual.resize(rows);
      for (std::size_t row = 0; row < rows; ++row) {
        residual[row] = sampled[row * source_components + source_component];
      }
      samples.columns.storeEntity(source_entity_offset, sampled, false);
    }
    for (std::size_t k = 0; k < factors.rank; ++k) {
      const double v_value =
          factors.v[k * factors.columns + local_column];
      for (std::size_t row = 0; row < rows; ++row) {
        residual[row] -= factors.u[row * factors.rank + k] * v_value;
      }
    }
  }

  BuiltLeaf compressedLeaf(const LeafDescriptor& descriptor) const {
    BuiltLeaf factors;
    factors.rows =
        (descriptor.receiver_end - descriptor.receiver_begin) *
        receiver_components;
    factors.columns =
        (descriptor.source_end - descriptor.source_begin) * source_components;
    const std::size_t possible_rank =
        std::min(factors.rows, factors.columns);
    const std::size_t rank_limit =
        options.maximum_rank == 0
            ? possible_rank
            : std::min(possible_rank, options.maximum_rank);

    LeafSamplingWorkspace samples(
        entitySlice(receiver_permutation, descriptor.receiver_begin,
                    descriptor.receiver_end),
        entitySlice(source_permutation, descriptor.source_begin,
                    descriptor.source_end),
        receiver_components, source_components);

    std::vector<bool> used_rows(factors.rows, false);
    std::size_t pivot_row = 0;
    double approximation_norm_squared = 0.0;
    std::vector<double> row;
    std::vector<double> column;
    // The incremental ACA norm is an inexpensive estimator, not a strict
    // residual norm.  Elastic block kernels can make it optimistic, so use a
    // conservative internal target while preserving the user-facing error
    // tolerance as the acceptance scale.
    const double stopping_tolerance =
        0.1 * options.relative_tolerance;

    for (std::size_t iteration = 0; iteration < rank_limit; ++iteration) {
      bool found_row = false;
      double pivot_magnitude = 0.0;
      std::size_t pivot_column = 0;
      for (std::size_t attempt = 0; attempt < factors.rows; ++attempt) {
        if (used_rows[pivot_row]) {
          pivot_row = (pivot_row + 1) % factors.rows;
          continue;
        }
        sampleRow(samples, pivot_row, factors, row);
        const auto pivot =
            std::max_element(row.begin(), row.end(),
                             [](double first, double second) {
                               return std::abs(first) < std::abs(second);
                             });
        pivot_column =
            static_cast<std::size_t>(std::distance(row.begin(), pivot));
        pivot_magnitude = std::abs(*pivot);
        if (std::isfinite(pivot_magnitude) &&
            pivot_magnitude > std::numeric_limits<double>::min()) {
          found_row = true;
          break;
        }
        used_rows[pivot_row] = true;
        pivot_row = (pivot_row + 1) % factors.rows;
      }
      if (!found_row) {
        break;
      }

      sampleColumn(samples, pivot_column, factors, column);
      const double pivot = row[pivot_column];
      if (!std::isfinite(pivot) ||
          std::abs(pivot) <= std::numeric_limits<double>::min()) {
        break;
      }
      for (double& value : column) {
        value /= pivot;
      }
      if (!std::all_of(column.begin(), column.end(),
                       [](double value) { return std::isfinite(value); })) {
        return denseLeaf(descriptor);
      }

      const std::size_t old_rank = factors.rank;
      const std::size_t new_rank = old_rank + 1;
      std::vector<double> expanded_u(factors.rows * new_rank);
      for (std::size_t matrix_row = 0; matrix_row < factors.rows;
           ++matrix_row) {
        for (std::size_t k = 0; k < old_rank; ++k) {
          expanded_u[matrix_row * new_rank + k] =
              factors.u[matrix_row * old_rank + k];
        }
        expanded_u[matrix_row * new_rank + old_rank] = column[matrix_row];
      }
      factors.u = std::move(expanded_u);
      factors.v.insert(factors.v.end(), row.begin(), row.end());
      factors.rank = new_rank;

      double cross_term = 0.0;
      for (std::size_t k = 0; k < old_rank; ++k) {
        double u_dot = 0.0;
        for (std::size_t matrix_row = 0; matrix_row < factors.rows;
             ++matrix_row) {
          u_dot += factors.u[matrix_row * new_rank + k] *
                   column[matrix_row];
        }
        cross_term +=
            u_dot * dot(factors.v.data() + k * factors.columns, row.data(),
                        factors.columns);
      }
      const double update_norm_squared =
          squaredNorm(column) * squaredNorm(row);
      approximation_norm_squared =
          std::max(0.0, approximation_norm_squared + 2.0 * cross_term +
                            update_norm_squared);

      used_rows[pivot_row] = true;
      double next_magnitude = -1.0;
      std::size_t next_row = pivot_row;
      for (std::size_t candidate = 0; candidate < factors.rows; ++candidate) {
        if (!used_rows[candidate] &&
            std::abs(column[candidate]) > next_magnitude) {
          next_magnitude = std::abs(column[candidate]);
          next_row = candidate;
        }
      }
      pivot_row = next_row;

      if (new_rank * (factors.rows + factors.columns) >=
          factors.rows * factors.columns) {
        return denseLeaf(descriptor);
      }
      if (update_norm_squared <=
          stopping_tolerance * stopping_tolerance *
              approximation_norm_squared) {
        const std::size_t probe_pivot =
            residualProbePivot(samples, factors);
        if (probe_pivot >= factors.rows ||
            used_rows[probe_pivot]) {
          break;
        }
        pivot_row = probe_pivot;
      }
    }

    if (factors.rank == 0 ||
        factors.rank * (factors.rows + factors.columns) >=
            factors.rows * factors.columns) {
      return denseLeaf(descriptor);
    }
    if (residualProbePivot(samples, factors) < factors.rows) {
      return denseLeaf(descriptor);
    }
    factors.low_rank = true;
    return factors;
  }

  std::size_t residualProbePivot(
      LeafSamplingWorkspace& samples,
      const BuiltLeaf& factors) const {
    // The stopping check and final acceptance can probe the identical
    // factors. Reuse only that completed result; every rank update changes
    // the residual and must perform the same row and column checks again.
    if (samples.probed_rank == factors.rank) {
      return samples.probed_pivot;
    }
    const auto remember = [&](std::size_t pivot) {
      samples.probed_rank = factors.rank;
      samples.probed_pivot = pivot;
      return pivot;
    };
    const double tolerance = options.relative_tolerance;

    std::vector<double> residual;
    double worst_ratio = 0.0;
    std::size_t worst_row = factors.rows;
    const std::size_t receiver_entities = samples.receiver_ids.size();
    for (std::size_t entity : probeOffsets(receiver_entities)) {
      for (std::size_t component = 0; component < receiver_components;
           ++component) {
        const std::size_t row = entity * receiver_components + component;
        sampleRow(samples, row, factors, residual);
        double residual_max = 0.0;
        double actual_max = 0.0;
        for (std::size_t column = 0; column < factors.columns; ++column) {
          double approximation = 0.0;
          for (std::size_t k = 0; k < factors.rank; ++k) {
            approximation += factors.u[row * factors.rank + k] *
                             factors.v[k * factors.columns + column];
          }
          residual_max =
              std::max(residual_max, std::abs(residual[column]));
          actual_max = std::max(
              actual_max,
              std::abs(approximation + residual[column]));
        }
        const double ratio =
            residual_max / std::max(actual_max, 1.0e-300);
        if (!std::isfinite(ratio)) {
          return remember(row);
        }
        if (ratio > worst_ratio) {
          worst_ratio = ratio;
          worst_row = row;
        }
      }
    }

    const std::size_t source_entities = samples.source_ids.size();
    for (std::size_t entity : probeOffsets(source_entities)) {
      for (std::size_t component = 0; component < source_components;
           ++component) {
        const std::size_t column =
            entity * source_components + component;
        sampleColumn(samples, column, factors, residual);
        double residual_max = 0.0;
        double actual_max = 0.0;
        std::size_t residual_row = 0;
        for (std::size_t row = 0; row < factors.rows; ++row) {
          double approximation = 0.0;
          for (std::size_t k = 0; k < factors.rank; ++k) {
            approximation += factors.u[row * factors.rank + k] *
                             factors.v[k * factors.columns + column];
          }
          if (std::abs(residual[row]) > residual_max) {
            residual_max = std::abs(residual[row]);
            residual_row = row;
          }
          actual_max = std::max(
              actual_max,
              std::abs(approximation + residual[row]));
        }
        const double ratio =
            residual_max / std::max(actual_max, 1.0e-300);
        if (!std::isfinite(ratio)) {
          return remember(residual_row);
        }
        if (ratio > worst_ratio) {
          worst_ratio = ratio;
          worst_row = residual_row;
        }
      }
    }
    return remember(worst_ratio > tolerance ? worst_row : factors.rows);
  }

  BuiltLeaf buildLeaf(const LeafDescriptor& descriptor) const {
    if (descriptor.kind == LeafKind::Dense) {
      return denseLeaf(descriptor);
    }
    return compressedLeaf(descriptor);
  }

  void pack(const std::vector<LeafDescriptor>& descriptors,
            std::size_t descriptor_begin, std::vector<BuiltLeaf>& built,
            bool record_statistics = true) {
    std::size_t dense_scalar_count = 0;
    std::size_t low_rank_u_scalar_count = 0;
    std::size_t low_rank_v_scalar_count = 0;
    for (const BuiltLeaf& source : built) {
      dense_scalar_count += source.dense.size();
      low_rank_u_scalar_count += source.u.size();
      low_rank_v_scalar_count += source.v.size();
    }

    StorageChunk storage;
    storage.dense_values.allocate(dense_scalar_count);
    storage.low_rank_u.allocate(low_rank_u_scalar_count);
    storage.low_rank_v.allocate(low_rank_v_scalar_count);
    const std::size_t storage_chunk = storage_chunks.size();
    std::vector<StoredLeaf> stored_leaves(built.size());
    std::size_t dense_offset = 0;
    std::size_t low_rank_u_offset = 0;
    std::size_t low_rank_v_offset = 0;
    for (std::size_t i = 0; i < built.size(); ++i) {
      const BuiltLeaf& source = built[i];
      const LeafDescriptor& descriptor = descriptors[descriptor_begin + i];
      StoredLeaf& stored = stored_leaves[i];
      stored.receiver_dof_begin =
          descriptor.receiver_begin * receiver_components;
      stored.source_dof_begin = descriptor.source_begin * source_components;
      stored.storage_chunk = storage_chunk;
      stored.descriptor_index = descriptor.global_index;
      stored.rows = source.rows;
      stored.columns = source.columns;
      if (source.low_rank) {
        stored.rank = source.rank;
        stored.first_values = low_rank_u_offset;
        stored.second_values = low_rank_v_offset;
        low_rank_u_offset += source.u.size();
        low_rank_v_offset += source.v.size();
        if (record_statistics) {
          ++statistics.low_rank_blocks;
          statistics.maximum_observed_rank =
              std::max(statistics.maximum_observed_rank, source.rank);
        }
      } else {
        stored.first_values = dense_offset;
        dense_offset += source.dense.size();
        if (record_statistics) {
          ++statistics.dense_blocks;
        }
      }
    }

    const auto copy_leaf = [&](std::size_t i) {
      const BuiltLeaf& source = built[i];
      const StoredLeaf& stored = stored_leaves[i];
      if (source.low_rank) {
        std::copy(source.u.begin(), source.u.end(),
                  storage.low_rank_u.data() + stored.first_values);
        std::copy(source.v.begin(), source.v.end(),
                  storage.low_rank_v.data() + stored.second_values);
      } else {
        std::copy(source.dense.begin(), source.dense.end(),
                  storage.dense_values.data() + stored.first_values);
      }
    };

    // First-touch equal scalar ranges on the bound OpenMP team.  This spreads
    // coefficient pages across its NUMA domains instead of placing the whole
    // H-matrix on the serial packing thread's memory node.  The subsequent
    // copies overwrite every initialized value.
#ifdef _OPENMP
#pragma omp parallel num_threads(thread_count)
    {
#pragma omp for schedule(static)
      for (std::ptrdiff_t i = 0;
           i < static_cast<std::ptrdiff_t>(dense_scalar_count); ++i) {
        storage.dense_values.data()[i] = 0.0;
      }
#pragma omp for schedule(static)
      for (std::ptrdiff_t i = 0;
           i < static_cast<std::ptrdiff_t>(low_rank_u_scalar_count); ++i) {
        storage.low_rank_u.data()[i] = 0.0;
      }
#pragma omp for schedule(static)
      for (std::ptrdiff_t i = 0;
           i < static_cast<std::ptrdiff_t>(low_rank_v_scalar_count); ++i) {
        storage.low_rank_v.data()[i] = 0.0;
      }
#pragma omp for schedule(static)
      for (std::ptrdiff_t i = 0;
           i < static_cast<std::ptrdiff_t>(built.size()); ++i) {
        copy_leaf(static_cast<std::size_t>(i));
      }
    }
#else
    for (std::size_t i = 0; i < built.size(); ++i) {
      copy_leaf(i);
    }
#endif
    leaves.insert(leaves.end(), stored_leaves.begin(), stored_leaves.end());
    if (record_statistics) {
      statistics.stored_scalars += dense_scalar_count +
                                   low_rank_u_scalar_count +
                                   low_rank_v_scalar_count;
    }
    storage_chunks.push_back(std::move(storage));
  }

  void multiplyInto(const double* original_source,
                    std::size_t original_source_size, double* result,
                    std::size_t result_size,
                    MatvecWorkspace& workspace, MatvecProfile* profile,
                    bool zero_normal_source_component) const {
    if (original_source_size != statistics.columns) {
      throw std::invalid_argument(
          "CompressedOperator source vector has the wrong size.");
    }
    if (result_size != statistics.rows) {
      throw std::invalid_argument(
          "CompressedOperator result vector has the wrong size.");
    }
    if (original_source == nullptr || result == nullptr) {
      throw std::invalid_argument(
          "CompressedOperator source and result storage must be valid.");
    }
    if (zero_normal_source_component && source_components != 3) {
      throw std::invalid_argument(
          "Normal-source masking requires three source components.");
    }

    auto non_leaf_started = Clock::now();
    double non_leaf_seconds = 0.0;
    workspace.permuted_source.ensureSize(statistics.columns);
    double* source = workspace.permuted_source.data();
    const std::size_t threads = static_cast<std::size_t>(thread_count);
    const std::size_t partial_size = threads * statistics.rows;
    workspace.partial_results.ensureSize(partial_size);
    double* partial = workspace.partial_results.data();
    const std::size_t scratch_stride =
        std::max<std::size_t>(1, statistics.maximum_observed_rank);
    workspace.low_rank_scratch.ensureSize(threads * scratch_stride);
    double* scratch = workspace.low_rank_scratch.data();
#ifdef _OPENMP
#pragma omp parallel num_threads(thread_count)
    {
      const int thread = omp_get_thread_num();
      double* thread_result =
          partial +
          static_cast<std::size_t>(thread) * statistics.rows;
      double* thread_scratch =
          scratch +
          static_cast<std::size_t>(thread) * scratch_stride;
#pragma omp for schedule(static)
      for (std::ptrdiff_t internal_entity = 0;
           internal_entity <
           static_cast<std::ptrdiff_t>(source_permutation.size());
           ++internal_entity) {
        const std::size_t original_entity = source_permutation[
            static_cast<std::size_t>(internal_entity)];
        for (std::size_t component = 0; component < source_components;
             ++component) {
          source[static_cast<std::size_t>(internal_entity) *
                     source_components +
                 component] =
              zero_normal_source_component && component == 2
                  ? 0.0
                  : original_source[original_entity * source_components +
                                    component];
        }
      }
#pragma omp for schedule(static)
      for (std::ptrdiff_t index = 0;
           index < static_cast<std::ptrdiff_t>(partial_size); ++index) {
        partial[static_cast<std::size_t>(index)] = 0.0;
      }
#pragma omp single
      {
        non_leaf_seconds +=
            std::chrono::duration<double>(Clock::now() - non_leaf_started)
                .count();
      }
#pragma omp for schedule(guided, 1)
      for (std::ptrdiff_t leaf_index = 0;
           leaf_index < static_cast<std::ptrdiff_t>(leaves.size());
           ++leaf_index) {
        applyLeaf(leaves[static_cast<std::size_t>(leaf_index)], source,
                  thread_result, thread_scratch);
      }
#pragma omp single
      { non_leaf_started = Clock::now(); }
#pragma omp for schedule(static)
      for (std::ptrdiff_t row = 0;
           row < static_cast<std::ptrdiff_t>(statistics.rows); ++row) {
        const std::size_t result_row = static_cast<std::size_t>(row);
        double value = partial[result_row];
        // Preserve the old thread-buffer addition order exactly.  Parallelism
        // is only across independent result rows.
        for (std::size_t source_thread = 1; source_thread < threads;
             ++source_thread) {
          value += partial[source_thread * statistics.rows + result_row];
        }
        partial[result_row] = value;
      }
#pragma omp single
      {
        non_leaf_seconds +=
            std::chrono::duration<double>(Clock::now() - non_leaf_started)
                .count();
      }
    }
#else
    for (std::size_t internal_entity = 0;
         internal_entity < source_permutation.size(); ++internal_entity) {
      const std::size_t original_entity = source_permutation[internal_entity];
      for (std::size_t component = 0; component < source_components;
           ++component) {
        source[internal_entity * source_components + component] =
            zero_normal_source_component && component == 2
                ? 0.0
                : original_source[original_entity * source_components +
                                  component];
      }
    }
    std::fill(partial, partial + partial_size, 0.0);
    non_leaf_seconds +=
        std::chrono::duration<double>(Clock::now() - non_leaf_started).count();
    for (const StoredLeaf& leaf : leaves) {
      applyLeaf(leaf, source, partial, scratch);
    }
    non_leaf_started = Clock::now();
    // normalizedThreadCount returns one without OpenMP, so no partial-buffer
    // reduction is needed; retain the timing boundary for comparable reports.
    non_leaf_seconds +=
        std::chrono::duration<double>(Clock::now() - non_leaf_started).count();
#endif

    double* internal_result = partial;
    // Each rank has applied only the blocks it owns, so the full product is
    // the sum over ranks.  Reduce in the permuted ordering, which is common
    // to every rank, before undoing the permutation.  Allreduce (rather than
    // reduce-then-broadcast) is what keeps the replicated solver in lockstep:
    // MPI guarantees every rank receives identical bits from one call, so the
    // redundant time-step controllers cannot diverge.
    parallel::MpiContext::sumInPlace(internal_result, statistics.rows);
    non_leaf_started = Clock::now();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(thread_count)
#endif
    for (std::ptrdiff_t internal_entity = 0;
         internal_entity <
         static_cast<std::ptrdiff_t>(receiver_permutation.size());
         ++internal_entity) {
      const std::size_t original_entity =
          receiver_permutation[static_cast<std::size_t>(internal_entity)];
      for (std::size_t component = 0; component < receiver_components;
           ++component) {
        result[original_entity * receiver_components + component] =
            internal_result[static_cast<std::size_t>(internal_entity) *
                                receiver_components +
                            component];
      }
    }
    non_leaf_seconds +=
        std::chrono::duration<double>(Clock::now() - non_leaf_started).count();
    if (profile != nullptr) {
      profile->non_leaf_seconds += non_leaf_seconds;
    }
  }

  void applyLeaf(const StoredLeaf& leaf, const double* source,
                 double* result, double* scratch) const {
    const double* source_block =
        source + static_cast<std::ptrdiff_t>(leaf.source_dof_begin);
    double* result_block =
        result + static_cast<std::ptrdiff_t>(leaf.receiver_dof_begin);
    const StorageChunk& storage = storage_chunks[leaf.storage_chunk];
    if (!leaf.lowRank()) {
      const double* matrix =
          storage.dense_values.data() +
          static_cast<std::ptrdiff_t>(leaf.first_values);
      matrixVectorMultiply(matrix, leaf.rows, leaf.columns, source_block,
                           /*accumulate=*/true, result_block);
      return;
    }

    const double* u =
        storage.low_rank_u.data() +
        static_cast<std::ptrdiff_t>(leaf.first_values);
    const double* v =
        storage.low_rank_v.data() +
        static_cast<std::ptrdiff_t>(leaf.second_values);
    matrixVectorMultiply(v, leaf.rank, leaf.columns, source_block,
                         /*accumulate=*/false, scratch);
    matrixVectorMultiply(u, leaf.rows, leaf.rank, scratch,
                         /*accumulate=*/true, result_block);
  }
};

namespace {

constexpr char kStoredMatrixMagic[8] = {'H', 'M', '3', 'D', 'H', 'M', 'T',
                                         'X'};
constexpr std::uint32_t kStoredMatrixVersion = 1;
constexpr std::uint32_t kEndianMarker = 0x01020304U;
constexpr std::uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

void updateChecksum(std::uint64_t& checksum, const char* bytes,
                    std::size_t size) {
  for (std::size_t i = 0; i < size; ++i) {
    checksum ^= static_cast<unsigned char>(bytes[i]);
    checksum *= kFnvPrime;
  }
}

class BinaryWriter {
 public:
  explicit BinaryWriter(const std::filesystem::path& path)
      : output_(path, std::ios::binary | std::ios::trunc) {
    if (!output_) {
      throw std::runtime_error("Could not open H-matrix file for writing: " +
                               path.string());
    }
  }

  void write(const void* data, std::size_t size) {
    output_.write(static_cast<const char*>(data),
                  static_cast<std::streamsize>(size));
    if (!output_) {
      throw std::runtime_error("Failed while writing H-matrix data.");
    }
    updateChecksum(checksum_, static_cast<const char*>(data), size);
  }

  template <typename T>
  void scalar(const T& value) {
    write(&value, sizeof(T));
  }

  void string(const std::string& value) {
    scalar(static_cast<std::uint64_t>(value.size()));
    write(value.data(), value.size());
  }

  void finish() {
    output_.write(reinterpret_cast<const char*>(&checksum_),
                  sizeof(checksum_));
    output_.close();
    if (!output_) {
      throw std::runtime_error("Failed to finalize H-matrix data.");
    }
  }

 private:
  std::ofstream output_;
  std::uint64_t checksum_{kFnvOffset};
};

class BinaryReader {
 public:
  explicit BinaryReader(const std::filesystem::path& path)
      : input_(path, std::ios::binary) {
    if (!input_) {
      throw std::runtime_error("Could not open stored H-matrix: " +
                               path.string());
    }
  }

  void read(void* data, std::size_t size) {
    input_.read(static_cast<char*>(data), static_cast<std::streamsize>(size));
    if (!input_) {
      throw std::runtime_error("Stored H-matrix is truncated or unreadable.");
    }
    updateChecksum(checksum_, static_cast<const char*>(data), size);
  }

  template <typename T>
  T scalar() {
    T value{};
    read(&value, sizeof(T));
    return value;
  }

  std::string string(std::size_t maximum_size = 4096) {
    const std::uint64_t size = scalar<std::uint64_t>();
    if (size > maximum_size) {
      throw std::runtime_error("Stored H-matrix string is unreasonably large.");
    }
    std::string value(static_cast<std::size_t>(size), '\0');
    read(value.data(), value.size());
    return value;
  }

  void verifyChecksumAndEnd() {
    std::uint64_t stored_checksum = 0;
    input_.read(reinterpret_cast<char*>(&stored_checksum),
                sizeof(stored_checksum));
    if (!input_ || stored_checksum != checksum_) {
      throw std::runtime_error("Stored H-matrix checksum does not match.");
    }
    char trailing = 0;
    if (input_.read(&trailing, 1)) {
      throw std::runtime_error("Stored H-matrix has unexpected trailing data.");
    }
  }

 private:
  std::ifstream input_;
  std::uint64_t checksum_{kFnvOffset};
};

std::uint64_t toUint64(std::size_t value) {
  return static_cast<std::uint64_t>(value);
}

std::size_t toSize(std::uint64_t value, const char* field) {
  if (value > static_cast<std::uint64_t>(
                  std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error(std::string("Stored H-matrix ") + field +
                             " does not fit this platform.");
  }
  return static_cast<std::size_t>(value);
}

std::size_t checkedProduct(std::size_t first, std::size_t second,
                           const char* field) {
  if (first != 0 && second > std::numeric_limits<std::size_t>::max() / first) {
    throw std::runtime_error(std::string("Stored H-matrix ") + field +
                             " size overflows.");
  }
  return first * second;
}

std::size_t checkedSum(std::size_t first, std::size_t second,
                       const char* field) {
  if (second > std::numeric_limits<std::size_t>::max() - first) {
    throw std::runtime_error(std::string("Stored H-matrix ") + field +
                             " size overflows.");
  }
  return first + second;
}

void writeSize(BinaryWriter& output, std::size_t value) {
  output.scalar(toUint64(value));
}

std::size_t readSize(BinaryReader& input, const char* field) {
  return toSize(input.scalar<std::uint64_t>(), field);
}

void writeSizeVector(BinaryWriter& output,
                     const std::vector<std::size_t>& values) {
  writeSize(output, values.size());
  for (const std::size_t value : values) {
    writeSize(output, value);
  }
}

std::vector<std::size_t> readSizeVector(BinaryReader& input,
                                        const char* field) {
  const std::size_t size = readSize(input, field);
  std::vector<std::size_t> values(size);
  for (std::size_t& value : values) {
    value = readSize(input, field);
  }
  return values;
}

std::string jsonString(const std::string& value) {
  std::ostringstream escaped;
  escaped << '"';
  for (const unsigned char character : value) {
    switch (character) {
      case '"':
        escaped << "\\\"";
        break;
      case '\\':
        escaped << "\\\\";
        break;
      case '\n':
        escaped << "\\n";
        break;
      case '\r':
        escaped << "\\r";
        break;
      case '\t':
        escaped << "\\t";
        break;
      default:
        if (character < 0x20) {
          escaped << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                  << static_cast<int>(character) << std::dec;
        } else {
          escaped << static_cast<char>(character);
        }
    }
  }
  escaped << '"';
  return escaped.str();
}

void replaceFile(const std::filesystem::path& temporary,
                 const std::filesystem::path& destination) {
  std::error_code error;
  std::filesystem::rename(temporary, destination, error);
  if (!error) {
    return;
  }
  std::filesystem::remove(destination, error);
  error.clear();
  std::filesystem::rename(temporary, destination, error);
  if (error) {
    throw std::runtime_error("Could not finalize H-matrix file " +
                             destination.string() + ": " + error.message());
  }
}

}  // namespace

CompressedOperator::CompressedOperator(
    std::shared_ptr<const InteractionProvider> provider, BuildOptions options)
    : impl_(std::make_unique<Impl>(std::move(provider), options)) {}

CompressedOperator::CompressedOperator(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

CompressedOperator::~CompressedOperator() = default;
CompressedOperator::CompressedOperator(CompressedOperator&&) noexcept =
    default;
CompressedOperator& CompressedOperator::operator=(
    CompressedOperator&&) noexcept = default;

std::size_t CompressedOperator::rows() const { return impl_->statistics.rows; }

std::size_t CompressedOperator::columns() const {
  return impl_->statistics.columns;
}

std::vector<double> CompressedOperator::multiply(
    const std::vector<double>& source) const {
  std::vector<double> result(rows());
  multiplyInto(source.data(), source.size(), result.data(), result.size());
  return result;
}

void CompressedOperator::multiplyInto(const double* source,
                                      std::size_t source_size,
                                      double* result,
                                      std::size_t result_size,
                                      MatvecProfile* profile,
                                      bool zero_normal_source_component) const {
  impl_->multiplyInto(source, source_size, result, result_size,
                      threadLocalMatvecWorkspace(), profile,
                      zero_normal_source_component);
}

const OperatorStatistics& CompressedOperator::statistics() const {
  return impl_->statistics;
}

void CompressedOperator::save(const std::filesystem::path& path,
                              const std::string& signature) const {
  if (signature.empty()) {
    throw std::invalid_argument("H-matrix storage signature must not be empty.");
  }
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path());
  }
  const std::filesystem::path temporary = path.string() + ".tmp";
  BinaryWriter output(temporary);
  output.write(kStoredMatrixMagic, sizeof(kStoredMatrixMagic));
  output.scalar(kStoredMatrixVersion);
  output.scalar(kEndianMarker);
  output.string(signature);

  writeSize(output, impl_->options.leaf_entities);
  output.scalar(impl_->options.admissibility_eta);
  output.scalar(impl_->options.relative_tolerance);
  writeSize(output, impl_->options.maximum_rank);
  writeSize(output, impl_->receiver_components);
  writeSize(output, impl_->source_components);

  const OperatorStatistics& statistics = impl_->statistics;
  writeSize(output, statistics.rows);
  writeSize(output, statistics.columns);
  writeSize(output, statistics.terminal_blocks);
  writeSize(output, statistics.dense_blocks);
  writeSize(output, statistics.low_rank_blocks);
  writeSize(output, statistics.stored_scalars);
  writeSize(output, statistics.dense_equivalent_scalars);
  writeSize(output, statistics.maximum_observed_rank);
  output.scalar(statistics.construction_seconds);
  writeSize(output, statistics.peak_local_stored_scalars);
  writeSize(output, static_cast<std::size_t>(statistics.distribution_ranks));

  writeSizeVector(output, impl_->receiver_permutation);
  writeSizeVector(output, impl_->source_permutation);
  writeSize(output, impl_->terminal_descriptors.size());
  for (const LeafDescriptor& descriptor : impl_->terminal_descriptors) {
    writeSize(output, descriptor.receiver_begin);
    writeSize(output, descriptor.receiver_end);
    writeSize(output, descriptor.source_begin);
    writeSize(output, descriptor.source_end);
    output.scalar(static_cast<std::uint8_t>(descriptor.kind));
  }
  writeSizeVector(output, impl_->terminal_ranks);

  writeSize(output, impl_->leaves.size());
  for (const StoredLeaf& leaf : impl_->leaves) {
    writeSize(output, leaf.descriptor_index);
    writeSize(output, leaf.receiver_dof_begin);
    writeSize(output, leaf.source_dof_begin);
    writeSize(output, leaf.rows);
    writeSize(output, leaf.columns);
    writeSize(output, leaf.rank);
    const StorageChunk& storage = impl_->storage_chunks.at(leaf.storage_chunk);
    if (leaf.lowRank()) {
      const std::size_t u_size = checkedProduct(leaf.rows, leaf.rank, "U");
      const std::size_t v_size =
          checkedProduct(leaf.rank, leaf.columns, "V");
      output.write(storage.low_rank_u.data() + leaf.first_values,
                   u_size * sizeof(double));
      output.write(storage.low_rank_v.data() + leaf.second_values,
                   v_size * sizeof(double));
    } else {
      const std::size_t dense_size =
          checkedProduct(leaf.rows, leaf.columns, "dense block");
      output.write(storage.dense_values.data() + leaf.first_values,
                   dense_size * sizeof(double));
    }
  }
  output.finish();
  replaceFile(temporary, path);
}

CompressedOperator CompressedOperator::load(
    const std::filesystem::path& path,
    const std::string& expected_signature, BuildOptions options) {
  const auto started = Clock::now();
  BinaryReader input(path);
  char magic[sizeof(kStoredMatrixMagic)]{};
  input.read(magic, sizeof(magic));
  if (std::memcmp(magic, kStoredMatrixMagic, sizeof(magic)) != 0) {
    throw std::runtime_error("Stored H-matrix has an invalid file signature.");
  }
  if (input.scalar<std::uint32_t>() != kStoredMatrixVersion) {
    throw std::runtime_error("Stored H-matrix format version is unsupported.");
  }
  if (input.scalar<std::uint32_t>() != kEndianMarker) {
    throw std::runtime_error(
        "Stored H-matrix byte order is incompatible with this machine.");
  }
  if (input.string() != expected_signature) {
    throw std::runtime_error(
        "Stored H-matrix is incompatible with the active operator inputs.");
  }

  const std::size_t stored_leaf_size = readSize(input, "leaf size");
  const double stored_eta = input.scalar<double>();
  const double stored_tolerance = input.scalar<double>();
  const std::size_t stored_maximum_rank =
      readSize(input, "maximum rank");
  if (stored_leaf_size != options.leaf_entities ||
      stored_eta != options.admissibility_eta ||
      stored_tolerance != options.relative_tolerance ||
      stored_maximum_rank != options.maximum_rank) {
    throw std::runtime_error(
        "Stored H-matrix construction parameters do not match.");
  }

  auto impl = std::make_unique<Impl>(options, Impl::LoadTag{});
  impl->receiver_components = readSize(input, "receiver components");
  impl->source_components = readSize(input, "source components");
  if (impl->receiver_components == 0 || impl->source_components == 0) {
    throw std::runtime_error("Stored H-matrix has zero component count.");
  }

  OperatorStatistics& statistics = impl->statistics;
  statistics.rows = readSize(input, "rows");
  statistics.columns = readSize(input, "columns");
  statistics.terminal_blocks = readSize(input, "terminal blocks");
  statistics.dense_blocks = readSize(input, "dense blocks");
  statistics.low_rank_blocks = readSize(input, "low-rank blocks");
  statistics.stored_scalars = readSize(input, "stored scalars");
  statistics.dense_equivalent_scalars =
      readSize(input, "dense equivalent scalars");
  statistics.maximum_observed_rank = readSize(input, "maximum rank");
  (void)input.scalar<double>();  // Original construction time.
  statistics.peak_local_stored_scalars =
      readSize(input, "peak local stored scalars");
  statistics.distribution_ranks =
      static_cast<int>(readSize(input, "distribution ranks"));
  if (statistics.distribution_ranks != parallel::MpiContext::size()) {
    throw std::runtime_error(
        "Stored H-matrix shard count differs from the active MPI size.");
  }

  impl->receiver_permutation =
      readSizeVector(input, "receiver permutation");
  impl->source_permutation = readSizeVector(input, "source permutation");
  if (checkedProduct(impl->receiver_permutation.size(),
                     impl->receiver_components, "receiver dimensions") !=
          statistics.rows ||
      checkedProduct(impl->source_permutation.size(), impl->source_components,
                     "source dimensions") != statistics.columns) {
    throw std::runtime_error(
        "Stored H-matrix permutations do not match its dimensions.");
  }

  const std::size_t descriptor_count = readSize(input, "descriptor count");
  impl->terminal_descriptors.resize(descriptor_count);
  for (std::size_t i = 0; i < descriptor_count; ++i) {
    LeafDescriptor& descriptor = impl->terminal_descriptors[i];
    descriptor.receiver_begin = readSize(input, "receiver block begin");
    descriptor.receiver_end = readSize(input, "receiver block end");
    descriptor.source_begin = readSize(input, "source block begin");
    descriptor.source_end = readSize(input, "source block end");
    const std::uint8_t kind = input.scalar<std::uint8_t>();
    if (kind > static_cast<std::uint8_t>(LeafKind::LowRankCandidate) ||
        descriptor.receiver_begin >= descriptor.receiver_end ||
        descriptor.source_begin >= descriptor.source_end ||
        descriptor.receiver_end > impl->receiver_permutation.size() ||
        descriptor.source_end > impl->source_permutation.size()) {
      throw std::runtime_error("Stored H-matrix has an invalid block index.");
    }
    descriptor.kind = static_cast<LeafKind>(kind);
    descriptor.global_index = i;
  }
  impl->terminal_ranks = readSizeVector(input, "terminal ranks");
  if (impl->terminal_ranks.size() != descriptor_count ||
      statistics.terminal_blocks != descriptor_count) {
    throw std::runtime_error(
        "Stored H-matrix terminal-block metadata is inconsistent.");
  }
  std::size_t calculated_dense_blocks = 0;
  std::size_t calculated_low_rank_blocks = 0;
  std::size_t calculated_stored_scalars = 0;
  std::size_t calculated_maximum_rank = 0;
  for (std::size_t i = 0; i < descriptor_count; ++i) {
    const LeafDescriptor& descriptor = impl->terminal_descriptors[i];
    const std::size_t rank = impl->terminal_ranks[i];
    const std::size_t rows = checkedProduct(
        descriptor.receiver_end - descriptor.receiver_begin,
        impl->receiver_components, "block rows");
    const std::size_t columns = checkedProduct(
        descriptor.source_end - descriptor.source_begin,
        impl->source_components, "block columns");
    if (rank > std::min(rows, columns) ||
        (descriptor.kind == LeafKind::Dense && rank != 0)) {
      throw std::runtime_error(
          "Stored H-matrix has an invalid terminal-block rank.");
    }
    if (rank == 0) {
      ++calculated_dense_blocks;
      calculated_stored_scalars = checkedSum(
          calculated_stored_scalars,
          checkedProduct(rows, columns, "dense block"),
          "global stored scalars");
    } else {
      ++calculated_low_rank_blocks;
      calculated_maximum_rank = std::max(calculated_maximum_rank, rank);
      calculated_stored_scalars = checkedSum(
          calculated_stored_scalars,
          checkedProduct(rank, checkedSum(rows, columns, "low-rank block"),
                         "low-rank block"),
          "global stored scalars");
    }
  }
  if (calculated_dense_blocks != statistics.dense_blocks ||
      calculated_low_rank_blocks != statistics.low_rank_blocks ||
      calculated_stored_scalars != statistics.stored_scalars ||
      calculated_maximum_rank != statistics.maximum_observed_rank) {
    throw std::runtime_error(
        "Stored H-matrix statistics do not match its block index.");
  }

  const std::size_t local_leaf_count = readSize(input, "local leaf count");
  impl->leaves.reserve(local_leaf_count);
  std::vector<bool> local_descriptor_seen(descriptor_count, false);
  std::size_t local_stored_scalars = 0;
  const std::size_t load_batch_leaves = std::min<std::size_t>(
      1024, std::max<std::size_t>(
                128, 8 * static_cast<std::size_t>(impl->thread_count)));
  std::vector<LeafDescriptor> batch_descriptors;
  std::vector<BuiltLeaf> batch_built;
  batch_descriptors.reserve(load_batch_leaves);
  batch_built.reserve(load_batch_leaves);
  const auto flush_batch = [&]() {
    if (batch_built.empty()) {
      return;
    }
    impl->pack(batch_descriptors, 0, batch_built,
               /*record_statistics=*/false);
    batch_descriptors.clear();
    batch_built.clear();
  };
  for (std::size_t i = 0; i < local_leaf_count; ++i) {
    StoredLeaf leaf;
    leaf.descriptor_index = readSize(input, "leaf descriptor index");
    leaf.receiver_dof_begin = readSize(input, "leaf row begin");
    leaf.source_dof_begin = readSize(input, "leaf column begin");
    leaf.rows = readSize(input, "leaf rows");
    leaf.columns = readSize(input, "leaf columns");
    leaf.rank = readSize(input, "leaf rank");
    const LeafDescriptor* descriptor =
        leaf.descriptor_index < descriptor_count
            ? &impl->terminal_descriptors[leaf.descriptor_index]
            : nullptr;
    if (leaf.descriptor_index >= descriptor_count || leaf.rows == 0 ||
        leaf.columns == 0 ||
        leaf.receiver_dof_begin + leaf.rows > statistics.rows ||
        leaf.source_dof_begin + leaf.columns > statistics.columns ||
        local_descriptor_seen[leaf.descriptor_index] ||
        leaf.receiver_dof_begin !=
            checkedProduct(descriptor->receiver_begin,
                           impl->receiver_components, "leaf row begin") ||
        leaf.source_dof_begin !=
            checkedProduct(descriptor->source_begin, impl->source_components,
                           "leaf column begin") ||
        leaf.rows != checkedProduct(
                         descriptor->receiver_end - descriptor->receiver_begin,
                         impl->receiver_components, "leaf rows") ||
        leaf.columns != checkedProduct(
                            descriptor->source_end - descriptor->source_begin,
                            impl->source_components, "leaf columns") ||
        leaf.rank != impl->terminal_ranks[leaf.descriptor_index]) {
      throw std::runtime_error("Stored H-matrix contains an invalid leaf.");
    }
    local_descriptor_seen[leaf.descriptor_index] = true;
    BuiltLeaf built;
    built.rows = leaf.rows;
    built.columns = leaf.columns;
    built.rank = leaf.rank;
    if (leaf.lowRank()) {
      const std::size_t u_size = checkedProduct(leaf.rows, leaf.rank, "U");
      const std::size_t v_size =
          checkedProduct(leaf.rank, leaf.columns, "V");
      built.low_rank = true;
      built.u.resize(u_size);
      input.read(built.u.data(), u_size * sizeof(double));
      built.v.resize(v_size);
      input.read(built.v.data(), v_size * sizeof(double));
      local_stored_scalars = checkedSum(
          local_stored_scalars, checkedSum(u_size, v_size, "low-rank leaf"),
          "local stored scalars");
    } else {
      const std::size_t dense_size =
          checkedProduct(leaf.rows, leaf.columns, "dense block");
      built.dense.resize(dense_size);
      input.read(built.dense.data(), dense_size * sizeof(double));
      local_stored_scalars = checkedSum(
          local_stored_scalars, dense_size, "local stored scalars");
    }
    batch_descriptors.push_back(*descriptor);
    batch_built.push_back(std::move(built));
    if (batch_built.size() == load_batch_leaves) {
      flush_batch();
    }
  }
  flush_batch();
  input.verifyChecksumAndEnd();
  statistics.local_terminal_blocks = impl->leaves.size();
  statistics.local_stored_scalars = local_stored_scalars;
  statistics.construction_seconds =
      std::chrono::duration<double>(Clock::now() - started).count();
  statistics.loaded_from_storage = true;
  return CompressedOperator(std::move(impl));
}

void CompressedOperator::exportStructure(
    const std::filesystem::path& path,
    const std::string& operator_name) const {
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path());
  }
  const std::filesystem::path temporary = path.string() + ".tmp";
  std::ofstream output(temporary, std::ios::trunc);
  if (!output) {
    throw std::runtime_error(
        "Could not open H-matrix structure file for writing: " +
        temporary.string());
  }
  const OperatorStatistics& statistics = impl_->statistics;
  output << "{\n"
         << "  \"format\": \"HydroMech3D H-matrix structure\",\n"
         << "  \"version\": 1,\n"
         << "  \"operator\": " << jsonString(operator_name) << ",\n"
         << "  \"rows\": " << statistics.rows << ",\n"
         << "  \"columns\": " << statistics.columns << ",\n"
         << "  \"receiver entities\": "
         << impl_->receiver_permutation.size() << ",\n"
         << "  \"source entities\": " << impl_->source_permutation.size()
         << ",\n"
         << "  \"receiver components\": " << impl_->receiver_components
         << ",\n"
         << "  \"source components\": " << impl_->source_components
         << ",\n"
         << "  \"ordering\": \"spatially permuted entities with interleaved components\",\n"
         << "  \"build\": {\n"
         << "    \"ACA tolerance\": " << std::setprecision(17)
         << impl_->options.relative_tolerance << ",\n"
         << "    \"Admissibility\": " << impl_->options.admissibility_eta
         << ",\n"
         << "    \"Leaf size\": " << impl_->options.leaf_entities << "\n"
         << "  },\n"
         << "  \"statistics\": {\n"
         << "    \"terminal blocks\": " << statistics.terminal_blocks
         << ",\n"
         << "    \"dense blocks\": " << statistics.dense_blocks << ",\n"
         << "    \"low rank blocks\": " << statistics.low_rank_blocks
         << ",\n"
         << "    \"stored scalars\": " << statistics.stored_scalars
         << ",\n"
         << "    \"dense equivalent scalars\": "
         << statistics.dense_equivalent_scalars << ",\n"
         << "    \"storage ratio\": " << statistics.storageRatio() << ",\n"
         << "    \"maximum rank\": " << statistics.maximum_observed_rank
         << ",\n"
         << "    \"distribution ranks\": " << statistics.distribution_ranks
         << "\n"
         << "  },\n";

  const auto write_permutation = [&](const char* name,
                                     const std::vector<std::size_t>& values) {
    output << "  \"" << name << "\": [";
    for (std::size_t i = 0; i < values.size(); ++i) {
      output << (i == 0 ? "" : ", ") << values[i];
    }
    output << "],\n";
  };
  write_permutation("receiver permutation", impl_->receiver_permutation);
  write_permutation("source permutation", impl_->source_permutation);

  output << "  \"blocks\": [\n";
  for (std::size_t i = 0; i < impl_->terminal_descriptors.size(); ++i) {
    const LeafDescriptor& descriptor = impl_->terminal_descriptors[i];
    const std::size_t rank = impl_->terminal_ranks.at(i);
    const std::size_t rows =
        (descriptor.receiver_end - descriptor.receiver_begin) *
        impl_->receiver_components;
    const std::size_t columns =
        (descriptor.source_end - descriptor.source_begin) *
        impl_->source_components;
    const bool low_rank = rank > 0;
    const std::size_t stored_scalars =
        low_rank ? rank * (rows + columns) : rows * columns;
    output << "    {\"receiver begin\": " << descriptor.receiver_begin
           << ", \"receiver end\": " << descriptor.receiver_end
           << ", \"source begin\": " << descriptor.source_begin
           << ", \"source end\": " << descriptor.source_end
           << ", \"type\": \"" << (low_rank ? "low rank" : "dense")
           << "\", \"rank\": " << rank
           << ", \"stored scalars\": " << stored_scalars << "}"
           << (i + 1 == impl_->terminal_descriptors.size() ? "\n" : ",\n");
  }
  output << "  ]\n}\n";
  output.close();
  if (!output) {
    throw std::runtime_error("Failed to write H-matrix structure file.");
  }
  replaceFile(temporary, path);
}

}  // namespace hierarchical
}  // namespace EQSim
