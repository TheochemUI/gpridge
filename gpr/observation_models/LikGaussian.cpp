/*
 * LikGaussian.cpp
 *
 *  Created on: 22 Oct 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "LikGaussian.h"

namespace gpr {

void LikGaussian::lp(const PriorParameters& prior_parameters_gaussian,
        const PriorParameters& prior_parameters_sqrtt, double &lp) {

    lp = 0.;

    // The following if statement from the Matlab code is never satisfied
//    if ~isempty(lik.p.sigma2)
//      likp=lik.p;
//      lp = likp.sigma2.fh.lp(lik.sigma2, likp.sigma2) + log(lik.sigma2);
//    end
}

void LikGaussian::lpg(const PriorParameters& prior_parameters_gaussian,
        const PriorParameters& prior_parameters_sqrtt, Field<double>& lpg) {

    lpg.clear();

    // The following if statement from the Matlab code is never satisfied
//    if ~isempty(lik.p.sigma2)
//      fprintf("inside!\n");
//      exit;
//
//      likp=lik.p;
//
//      lpgs = likp.sigma2.fh.lpg(lik.sigma2, likp.sigma2);
//      lpg = lpgs(1).*lik.sigma2 + 1;
//      if length(lpgs) > 1
//        lpg = [lpg lpgs(2:end)];
//      end
//    end
}

void LikGaussian::trcov(Coord& x, Field<double>& C) {

    Index_t n = x.getNi();

    // TODO: check!
    // According to the Matlab code a sparse matrix is created here.
    // For now, we will use dense matrix.
//    C = sparse(1:n,1:n,ones(n,1).*lik.sigma2,n,n);

    C.resize(n, n);
    for(Index_t i = 0; i < C.getNi(); ++i) {
        C(i, i) = sigma2;
    }
}

} /* namespace gpr */
