//
// ElementData.h — local element geometry and orthonormal basis
//

#pragma once
#include <armadillo>
#include <cmath>

#ifndef INC_3DEQSIM_SRC_ELEMENTDATA_H
#define INC_3DEQSIM_SRC_ELEMENTDATA_H

namespace EQSim {

class ElementData {
 private:
  // Geometry / local basis
  double theta_;                // angle of s1 w.r.t. global e1=(1,0,0) in [rad]
  double a_;                    // half-length along local x′ (edge 0→1)
  double b_;                    // half-length along local y′ (edge 1→2)
  double areaElt_;              // area of the quad (two-triangles formula)
  arma::vec centroid_;          // element centroid (3)
  arma::vec s1_;                // unit vector along local x′ (strike)
  arma::vec s2_;                // unit vector along local y′ (dip)
  arma::vec n_;                 // unit normal (right-handed: s1×s2)

  // Helpers
  static inline double norm3(const arma::vec& v) {
    return std::sqrt( v[0]*v[0] + v[1]*v[1] + v[2]*v[2] );
  }
  static inline arma::vec unit(const arma::vec& v) {
    double nv = norm3(v);
    return (nv > 0.0) ? (v / nv) : arma::vec({0.0,0.0,0.0});
  }

 public:
  // Constructor expects CoorElt to be 4x3 with rows 0..3 in element order:
  // 0->1 defines local x′, 1->2 defines local y′, n = x′×y′
  ElementData() = default;

  ElementData(const arma::mat& CoorElt, const arma::vec& Centroid) {
    // 1) Store centroid
    centroid_.set_size(3);
    centroid_[0] = Centroid[0];
    centroid_[1] = Centroid[1];
    centroid_[2] = Centroid[2];

    // 2) Edges defining the local frame
    arma::vec v01 = { CoorElt(1,0) - CoorElt(0,0),
                      CoorElt(1,1) - CoorElt(0,1),
                      CoorElt(1,2) - CoorElt(0,2) };

    arma::vec v12 = { CoorElt(2,0) - CoorElt(1,0),
                      CoorElt(2,1) - CoorElt(1,1),
                      CoorElt(2,2) - CoorElt(1,2) };

    // 3) Lengths (half-sizes) and orthonormal basis
    a_ = 0.5 * norm3(v01);              // half-length along x′
    b_ = 0.5 * norm3(v12);              // half-length along y′

    s1_ = unit(v01);                    // local x′
    arma::vec n_raw = arma::cross(v01, v12);
    n_  = unit(n_raw);                  // right-handed normal
    s2_ = unit( arma::cross(n_, s1_) ); // local y′ (orthonormal to s1_, in-plane)

    // 4) Area via two-triangle split: (0,1,2) + (0,2,3)
    arma::vec e01 = v01;
    arma::vec e02 = { CoorElt(2,0) - CoorElt(0,0),
                      CoorElt(2,1) - CoorElt(0,1),
                      CoorElt(2,2) - CoorElt(0,2) };
    arma::vec e03 = { CoorElt(3,0) - CoorElt(0,0),
                      CoorElt(3,1) - CoorElt(0,1),
                      CoorElt(3,2) - CoorElt(0,2) };
    double A1 = 0.5 * norm3( arma::cross(e01, e02) );
    double A2 = 0.5 * norm3( arma::cross(e02, e03) );
    areaElt_ = A1 + A2;

    // 5) Orientation angle of s1_ in global (x,y)
    theta_ = std::atan2(s1_[1], s1_[0]); // radians
  }

  // Getters (kept identical to your existing interface)
  const arma::vec& getS1() const { return s1_; }
  const arma::vec& getS2() const { return s2_; }
  double    getTheta() const { return theta_; }
  double    getAreaElt() const { return areaElt_; }
  const arma::vec& getCentroidElt() const { return centroid_; }
  double    getCentroidElt(arma::uword i) const { return centroid_[i]; }
  double    getA() const { return a_; }   // half-length along local x′
  double    getB() const { return b_; }   // half-length along local y′

  // Transform global vector components into the element-local orthonormal
  // basis (s1, s2, n). Rows are local basis vectors expressed globally.
  arma::mat getGlobalToLocalTransform() const {
    arma::mat transform(3, 3, arma::fill::zeros);
    transform.row(0) = s1_.t();
    transform.row(1) = s2_.t();
    transform.row(2) = n_.t();
    return transform;
  }

  // (Optional convenience)
  const arma::vec& getN() const { return n_; }
};

} // namespace EQSim

#endif // INC_3DEQSIM_SRC_ELEMENTDATA_H
