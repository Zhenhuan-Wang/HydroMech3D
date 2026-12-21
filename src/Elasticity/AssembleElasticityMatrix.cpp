//
// Created by Federico Ciardo on 11.10.22. All rights reserved.
//

// Import from the project
#include "Elasticity/AssembleElasticityMatrix.h"

#include <vector>

namespace EQSim {
namespace {

RectVector3 ToVec3(const arma::vec &value) {
  return {value[0], value[1], value[2]};
}

double Dot(const RectVector3 &first, const RectVector3 &second) {
  return first[0] * second[0] + first[1] * second[1] +
         first[2] * second[2];
}

RectVector3 Subtract(const RectVector3 &first,
                     const RectVector3 &second) {
  return {first[0] - second[0], first[1] - second[1],
          first[2] - second[2]};
}

struct RectKernelGeometry {
  RectVector3 centroid;
  RectVector3 s1;
  RectVector3 s2;
  RectVector3 normal;
  double half_length{0.0};
  double half_width{0.0};
};

}  // namespace

arma::mat AssembleElastMat(const Mesh &mesh,
                           const EQSim::SolidMatrixProperties &matrix_prop,
                           bool shear_only_sources) {
  const arma::uword element_count = mesh.getNumberOfElts();
  const arma::uword source_dofs_per_element = shear_only_sources ? 2 : 3;
  arma::mat ElastMat{mesh.getNumberOfDofs(),
                     source_dofs_per_element * element_count,
                     arma::fill::zeros};

  std::vector<RectKernelGeometry> element_geometry;
  element_geometry.reserve(element_count);
  for (arma::uword i = 0; i < element_count; ++i) {
    const ElementData element = mesh.getElementData(i);
    element_geometry.push_back(
        {ToVec3(element.getCentroidElt()), ToVec3(element.getS1()),
         ToVec3(element.getS2()), ToVec3(element.getN()),
         element.getA(), element.getB()});
  }

  for (arma::uword e = 0; e < element_count; ++e) {
    const RectKernelGeometry &source = element_geometry[e];
    for (arma::uword j = 0; j < element_count; ++j) {
      const RectKernelGeometry &receiver = element_geometry[j];
      const RectVector3 relative =
          Subtract(receiver.centroid, source.centroid);
      const RectVector3 relative_local{
          Dot(relative, source.s1), Dot(relative, source.s2),
          Dot(relative, source.normal)};
      const RectVector3 receiver_s1_local{
          Dot(receiver.s1, source.s1), Dot(receiver.s1, source.s2),
          Dot(receiver.s1, source.normal)};
      const RectVector3 receiver_s2_local{
          Dot(receiver.s2, source.s1), Dot(receiver.s2, source.s2),
          Dot(receiver.s2, source.normal)};
      const RectVector3 receiver_normal_local{
          Dot(receiver.normal, source.s1),
          Dot(receiver.normal, source.s2),
          Dot(receiver.normal, source.normal)};
      const RectTractionBlock traction =
          TractionBlockDueToDDsOnSingleEltP0(
              source.half_length, source.half_width, relative_local,
              receiver_s1_local, receiver_s2_local,
              receiver_normal_local, matrix_prop.getPoissonRatio(),
              matrix_prop.getShearModulus());
      for (arma::uword j2 = 0; j2 < source_dofs_per_element;
           ++j2) {
        for (arma::uword i2 = 0; i2 < 3; ++i2) {
          ElastMat(j * 3 + i2, e * source_dofs_per_element + j2) =
              traction[3 * i2 + j2];
        }
      }
    }
  }

  return ElastMat;
}

}  // namespace EQSim
