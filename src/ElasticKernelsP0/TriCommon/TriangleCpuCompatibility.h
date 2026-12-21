#pragma once

// GCC on x86 with FMA contracts the scalar refactor differently from the
// original batched kernel near triangle edges. Retain the complete historical
// receiver batches in that configuration: splitting them into singletons also
// changes vectorization and can change the near-edge cancellation.
#if defined(__GNUC__) && !defined(__clang__) && defined(__FMA__) && \
    (defined(__x86_64__) || defined(__i386__))
#define HYDROMECH_TRIANGLE_CPU_LEGACY_FMA 1
#else
#define HYDROMECH_TRIANGLE_CPU_LEGACY_FMA 0
#endif
