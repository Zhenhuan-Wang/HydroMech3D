//
// Created by Federico Ciardo on 11.10.22. All rights reserved.
//
#include <armadillo>
#include "Mesh/Mesh.h"
#include "ElasticKernelsP0/RectFullSpace/RectangleFullSpaceTractionKernelP0.h"
#ifndef INC_3DEQSIM_SRC_ASSEMBLEELASTICITYMATRIX_H
#define INC_3DEQSIM_SRC_ASSEMBLEELASTICITYMATRIX_H

namespace EQSim {

arma::mat AssembleElastMat(const Mesh &mesh,
                           const EQSim::SolidMatrixProperties &matrix_prop,
                           bool shear_only_sources = false);


}
#endif  // INC_3DEQSIM_SRC_ASSEMBLEELASTICITYMATRIX_H
