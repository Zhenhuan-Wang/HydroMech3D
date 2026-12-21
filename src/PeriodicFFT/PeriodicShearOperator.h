#pragma once

#include "Elasticity/ElasticOperator.h"

namespace EQSim {
// Projected, fixed-s1 shear resistance on a doubly periodic rectangular grid.
std::unique_ptr<ElasticOperator> MakePeriodicShearOperator(
    const Mesh&, const SolidMatrixProperties&, const ElasticOperatorConfig&);
}
