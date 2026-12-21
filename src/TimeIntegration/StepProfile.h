#pragma once

#include <chrono>
#include <cstddef>
#include <iomanip>
#include <ostream>

namespace EQSim {

using ProfileClock = std::chrono::steady_clock;

inline double SecondsSince(const ProfileClock::time_point &started) {
    return std::chrono::duration<double>(ProfileClock::now() - started).count();
}

// Wall-clock split of the time-marching loop.  The regions scale very
// differently (element-local friction work is O(Nelts), the operator applies
// are O(Nelts log Nelts) and memory bound), so keeping them apart is what
// tells you whether a parallelization actually paid for itself.
struct StepProfile {
    double friction_seconds{0.0};
    double fluid_pressure_seconds{0.0};
    double elastic_operator_seconds{0.0};
    double matvec_non_leaf_seconds{0.0};
    double total_seconds{0.0};
    std::size_t elastic_operator_applications{0};

    void report(std::ostream &out, std::size_t accepted_steps) const {
        const double elastic_leaf_seconds =
            elastic_operator_seconds - matvec_non_leaf_seconds;
        const double other = total_seconds - friction_seconds -
                             fluid_pressure_seconds -
                             elastic_operator_seconds;
        auto line = [&](const char *label, double seconds) {
            out << "  " << std::left << std::setw(22) << label << std::right
                << std::fixed << std::setprecision(3) << std::setw(10)
                << seconds << " s";
            if (total_seconds > 0.0) {
                out << std::setw(8) << std::setprecision(1)
                    << (100.0 * seconds / total_seconds) << " %";
            }
            out << '\n';
        };
        out << "***** Cumulative time-marching wall-clock breakdown after "
            << accepted_steps << " accepted steps *****\n";
        line("element friction", friction_seconds);
        line("fluid pressure", fluid_pressure_seconds);
        line("elastic leaf applies", elastic_leaf_seconds);
        line("matvec setup/reduce", matvec_non_leaf_seconds);
        line("other", other);
        line("total", total_seconds);
        out << std::defaultfloat << std::flush;
    }
};

}  // namespace EQSim
