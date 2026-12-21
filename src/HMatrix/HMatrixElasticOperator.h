#pragma once

#include <memory>

namespace EQSim {

class ElasticOperator;
struct ElasticOperatorConfig;
class Mesh;
class SolidMatrixProperties;

// H-matrix traction operator for rectangular full-space and triangular meshes.
std::unique_ptr<ElasticOperator> MakeHMatrixElasticOperator(
    const Mesh& mesh, const SolidMatrixProperties& solid_properties,
    const ElasticOperatorConfig& config);

}  // namespace EQSim
