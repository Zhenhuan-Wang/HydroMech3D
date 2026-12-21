//
// Created by Federico Ciardo on 11.08.21. All rights reserved.
//

// Inclusion from IL library
#include <armadillo>
// Inclusion from the project
#include "Elasticity/SolidMatrixProperties.h"
#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceKernelTypes.h"

#ifndef INC_3DEQSIM_SRC_FULLSPACEELASTICITY_H
#define INC_3DEQSIM_SRC_FULLSPACEELASTICITY_H

namespace EQSim {

RectTractionBlock TractionBlockDueToDDsOnSingleEltP0(
    double a, double b, const RectVector3 &coor_centroid_elt,
    const RectVector3 &shear1_vector, const RectVector3 &shear2_vector,
    const RectVector3 &normal_vector, double poisson_ratio,
    double shear_modulus);

arma::mat TractionsDueToDDsOnSingleEltP0(
    double a, double b, const arma::vec &coor_centroid_elt,
    const arma::vec &shear1_vector, const arma::vec &shear2_vector,
    const arma::vec &normal_vector,
    const SolidMatrixProperties &Matrix_Prop);

}  // namespace EQSim

#endif  // INC_3DEQSIM_SRC_FULLSPACEELASTICITY_H
