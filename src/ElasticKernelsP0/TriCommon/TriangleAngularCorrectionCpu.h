#pragma once

#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__SSE__)
#include <xmmintrin.h>
#endif


// CPU helpers for scalar and three-mode angular correction.
namespace EQSim::td_internal {
using std::sin;
using std::cos;
using std::tan;
struct CpuAngularTrig { double sinB, cosB, cotB; };

inline CpuAngularTrig evaluateCpuAngularTrig(double beta) {
  const double sinB = sin(beta);
  const double cosB = cos(beta);
  const double cotB = 1.0 / tan(beta);
  return {sinB, cosB, cotB};
}

inline bool canCacheCpuAngularTrig(double beta) {
  constexpr double pi = 3.141592653589793;
  constexpr double edge_epsilon = 2.2204e-16;
  // Match the finite, nonvertical edge domain. Preserve original evaluations
  // for other domains, rounding modes, and nonstandard x86 denormal controls.
  if (!(beta >= edge_epsilon && beta <= pi && pi - beta >= edge_epsilon) ||
      std::fegetround() != FE_TONEAREST)
    return false;
#if defined(__SSE__)
  // fegetround may report x87 only; reject directed MXCSR rounding too.
  if ((_mm_getcsr() & ((1u << 15) | (1u << 6) | (3u << 13))) != 0)
    return false;
#endif
#if defined(__aarch64__)
  // FZ (binary32/64), AH and FIZ can change libm intermediate evaluation.
  // FZ16 controls half precision only; FE_TONEAREST already checks RMode.
  std::uint64_t fpcr;
  __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
  if ((fpcr & 0x01000003u) != 0) return false;
#endif
  return true;
}

// The production angular wrapper calls this helper only after eligibility
// succeeds; excluded inputs use the complete legacy angular expression.
inline CpuAngularTrig cachedCpuAngularTrig(double beta) {
  if (!canCacheCpuAngularTrig(beta)) return evaluateCpuAngularTrig(beta);

  struct Entry { std::uint64_t key; CpuAngularTrig value; bool valid; };
  struct Cache { std::array<Entry, 16> entries{}; std::size_t next = 0; };
  static thread_local Cache cache;
  std::uint64_t key;
  static_assert(sizeof(key) == sizeof(beta), "binary64 key required");
  std::memcpy(&key, &beta, sizeof(key));
  for (const auto& entry : cache.entries)
    if (entry.valid && entry.key == key) return entry.value;

  const auto value = evaluateCpuAngularTrig(beta);
  if (std::isfinite(value.sinB) && std::isfinite(value.cosB) &&
      std::isfinite(value.cotB)) {
    cache.entries[cache.next] = {key, value, true};
    cache.next = (cache.next + 1) % cache.entries.size();
  }
  return value;
}

}  // namespace EQSim::td_internal
