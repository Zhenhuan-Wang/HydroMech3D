//
// Created by Federico Ciardo on 11.08.21. All rights reserved.
//

// Inclusion from the project
#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceTractionKernelP0.h"

#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDxP0.h"
#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDyP0.h"
#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceStressKernelDzP0.h"

namespace EQSim {
namespace {

double Dot(const RectVector3 &first, const RectVector3 &second) {
  return first[0] * second[0] + first[1] * second[1] +
         first[2] * second[2];
}

}  // namespace

RectTractionBlock TractionBlockDueToDDsOnSingleEltP0(
    double a, double b, const RectVector3 &coor_centroid_elt,
    const RectVector3 &shear1_vector, const RectVector3 &shear2_vector,
    const RectVector3 &normal_vector, double poisson_ratio,
    double shear_modulus) {
  const double x1 = coor_centroid_elt[0];
  const double x2 = coor_centroid_elt[1];
  const double x3 = coor_centroid_elt[2];

  const RectStress6 stress_due_to_dx =
      StressTensorDueToDDxOnSingleEltP0Components(
          a, b, x1, x2, x3, poisson_ratio, shear_modulus);
  const RectStress6 stress_due_to_dy =
      StressTensorDueToDDyOnSingleEltP0Components(
          a, b, x1, x2, x3, poisson_ratio, shear_modulus);
  const RectStress6 stress_due_to_dz =
      StressTensorDueToDDzOnSingleEltP0Components(
          a, b, x1, x2, x3, poisson_ratio, shear_modulus);

  const RectVector3 traction_due_to_dx =
      ApplyRectStress(stress_due_to_dx, normal_vector);
  const RectVector3 traction_due_to_dy =
      ApplyRectStress(stress_due_to_dy, normal_vector);
  const RectVector3 traction_due_to_dz =
      ApplyRectStress(stress_due_to_dz, normal_vector);

  return {
      Dot(shear1_vector, traction_due_to_dx),
      Dot(shear1_vector, traction_due_to_dy),
      Dot(shear1_vector, traction_due_to_dz),
      Dot(shear2_vector, traction_due_to_dx),
      Dot(shear2_vector, traction_due_to_dy),
      Dot(shear2_vector, traction_due_to_dz),
      Dot(normal_vector, traction_due_to_dx),
      Dot(normal_vector, traction_due_to_dy),
      Dot(normal_vector, traction_due_to_dz),
  };
}

arma::mat TractionsDueToDDsOnSingleEltP0(
    double a, double b, const arma::vec &coor_centroid_elt,
    const arma::vec &shear1_vector, const arma::vec &shear2_vector,
    const arma::vec &normal_vector,
    const SolidMatrixProperties &Matrix_Prop) {
  const RectTractionBlock block = TractionBlockDueToDDsOnSingleEltP0(
      a, b,
      {coor_centroid_elt[0], coor_centroid_elt[1], coor_centroid_elt[2]},
      {shear1_vector[0], shear1_vector[1], shear1_vector[2]},
      {shear2_vector[0], shear2_vector[1], shear2_vector[2]},
      {normal_vector[0], normal_vector[1], normal_vector[2]},
      Matrix_Prop.getPoissonRatio(), Matrix_Prop.getShearModulus());
  arma::mat result(3, 3);
  for (arma::uword row = 0; row < 3; ++row) {
    for (arma::uword column = 0; column < 3; ++column) {
      result(row, column) = block[3 * row + column];
    }
  }
  return result;
}

}  // namespace EQSim
