#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace EQSim {
namespace hierarchical {

// Axis-aligned support of one physical entity.  Element adapters should
// include all vertices; point receivers use identical lower and upper bounds.
struct SupportBox {
  std::array<double, 3> lower{};
  std::array<double, 3> upper{};

  static SupportBox point(const std::array<double, 3>& coordinates);
};

// Physics adapters supply entity geometry and dense interaction blocks.
// Matrix entries are row-major with entity components interleaved:
//
//   row = receiver_position * receiverComponents() + receiver_component
//   col = source_position   * sourceComponents()   + source_component
class InteractionProvider {
 public:
  virtual ~InteractionProvider() = default;

  virtual std::size_t receiverCount() const = 0;
  virtual std::size_t sourceCount() const = 0;
  virtual std::size_t receiverComponents() const = 0;
  virtual std::size_t sourceComponents() const = 0;

  virtual SupportBox receiverSupport(std::size_t receiver) const = 0;
  virtual SupportBox sourceSupport(std::size_t source) const = 0;

  virtual void fillInteractions(
      const std::vector<std::size_t>& receivers,
      const std::vector<std::size_t>& sources,
      std::vector<double>& row_major_values) const = 0;

  // Optional construction shortcut for one source component. On success,
  // values contains receiver-major, component-interleaved entries for that
  // scalar column, exactly as in fillInteractions. Returning false requests
  // the full entity-block fallback; values is ignored in that case.
  virtual bool tryFillInteractionColumn(
      const std::vector<std::size_t>&, std::size_t, std::size_t,
      std::vector<double>&) const {
    return false;
  }
};

struct BuildOptions {
  std::size_t leaf_entities{64};
  double admissibility_eta{2.0};
  double relative_tolerance{1.0e-4};
  // Zero lets ACA use min(block rows, block columns).
  std::size_t maximum_rank{0};
  // Non-positive selects the OpenMP runtime maximum, or one without OpenMP.
  int threads{-1};
  // Construction log label; empty disables progress. Does not affect the
  // numerical operator or its persisted compatibility signature.
  std::string progress_label{"operator"};
};

// Block counts and sizes describe the whole operator: under MPI they are
// reduced across ranks, so every rank reports the same figures.  The local_*
// members describe only what this rank built and holds, which is what
// actually determines per-rank memory.
struct OperatorStatistics {
  std::size_t rows{0};
  std::size_t columns{0};
  std::size_t terminal_blocks{0};
  std::size_t dense_blocks{0};
  std::size_t low_rank_blocks{0};
  std::size_t stored_scalars{0};
  std::size_t dense_equivalent_scalars{0};
  std::size_t maximum_observed_rank{0};
  double construction_seconds{0.0};
  bool loaded_from_storage{false};

  std::size_t local_terminal_blocks{0};
  std::size_t local_stored_scalars{0};
  // Largest per-rank share, so imbalance is visible without extra collectives.
  std::size_t peak_local_stored_scalars{0};
  // Number of ranks the blocks were spread over; 1 without MPI.
  int distribution_ranks{1};

  double storageRatio() const;
  // Slowest rank's share divided by the even share.  1.0 is perfect balance,
  // 2.0 means one rank holds twice its share and gates every matvec.
  double loadImbalance() const;
};

// Optional wall-clock detail for the data movement around one H-matrix apply.
// non_leaf_seconds covers source permutation, partial-buffer initialization,
// deterministic thread reduction, and result permutation.  The MPI all-reduce
// is intentionally excluded.
struct MatvecProfile {
  double non_leaf_seconds{0.0};
};

// General rectangular, nonsymmetric hierarchical matrix.  The provider must
// outlive construction only; the completed operator owns all numerical data.
class CompressedOperator {
 public:
  CompressedOperator(std::shared_ptr<const InteractionProvider> provider,
                     BuildOptions options = {});
  ~CompressedOperator();

  CompressedOperator(CompressedOperator&&) noexcept;
  CompressedOperator& operator=(CompressedOperator&&) noexcept;

  CompressedOperator(const CompressedOperator&) = delete;
  CompressedOperator& operator=(const CompressedOperator&) = delete;

  std::size_t rows() const;
  std::size_t columns() const;

  std::vector<double> multiply(const std::vector<double>& source) const;
  // Writes directly into caller-owned storage and reuses thread-local
  // permutation and OpenMP work buffers across calls on the same thread.
  void multiplyInto(const double* source, std::size_t source_size,
                    double* result, std::size_t result_size,
                    MatvecProfile* profile = nullptr,
                    bool zero_normal_source_component = false) const;
  const OperatorStatistics& statistics() const;

  // Persistence stores the completed dense leaves and low-rank U/V factors,
  // not the interaction provider. The caller-supplied signature must encode
  // all geometry, kernel, material, and construction inputs that determine the
  // operator. Loading rejects a different signature or format.
  void save(const std::filesystem::path& path,
            const std::string& signature) const;
  static CompressedOperator load(const std::filesystem::path& path,
                                 const std::string& expected_signature,
                                 BuildOptions options = {});

  // Writes only permutations, terminal-block bounds, dense/low-rank kind,
  // final rank, and summary statistics. Numerical coefficients are omitted.
  void exportStructure(const std::filesystem::path& path,
                       const std::string& operator_name) const;

 private:
  struct Impl;
  explicit CompressedOperator(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace hierarchical
}  // namespace EQSim
