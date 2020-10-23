#ifndef GPR_GPCF_CONSTANT_H
#define GPR_GPCF_CONSTANT_H

#include <vector>
#include "../data_types/Field.h"
#include "../data_types/Coord.h"

namespace gpr {

class gpcf_constant {
public:
    /**
     * @brief  Evaluate the log prior of covariance function parameters
     *	LP = GPCF_CONSTANT_LP(GPCF) takes a covariance function
     *	structure GPCF and returns log(p(th)), where th collects the
     *	parameters. This is a mandatory subfunction used for example
     *	in energy computations.
     *	See also
     *	    GPCF_CONSTANT_PAK, GPCF_CONSTANT_UNPAK, GPCF_CONSTANT_LPG, GP_E
     *	 Evaluate the prior contribution to the error. The parameters that
     *	 are sampled are from space W = log(w) where w is all the
     *	 "real" samples. On the other hand errors are evaluated in the
     *	 W-space so we need take into account also the Jacobian of
     *	 transformation W -> w = exp(W). See Gelman et al. (2013),
     *	 Bayesian Data Analysis, third edition, p. 21.
     *
     *  (Update: For now the function is left empty due to the uncalled if condition.)
     *
     * @param lp
     */
    void gpcf_constant_lp(double& lp);

    /**
     * @brief Evaluate gradient of the log prior with respect
     *               to the parameters.
     *  Description
     *    LPG = GPCF_CONSTANT_LPG(GPCF) takes a covariance function
     *    structure GPCF and returns LPG = d log (p(th))/dth, where th
     *    is the vector of parameters. This is a mandatory subfunction
     *    used for example in gradient computations.
     *
     *  See also
     *    GPCF_CONSTANT_PAK, GPCF_CONSTANT_UNPAK, GPCF_CONSTANT_LP, GP_G
     *
     * @param lpg
     */
    void gpcf_constant_lpg(Field<double>& lpg);

    void gpcf_constant_cfg(Coord& x, Coord& x2,
            std::vector<Field<double> >& DKff);

// 	function DKff = gpcf_constant_cfg(gpcf, x, x2, mask, i1)  
// %GPCF_CONSTANT_CFG  Evaluate gradient of covariance function
// %                   with respect to the parameters
// %
// %  Description
// %    DKff = GPCF_CONSTANT_CFG(GPCF, X) takes a
// %    covariance function structure GPCF, a matrix X of input
// %    vectors and returns DKff, the gradients of covariance matrix
// %    Kff = k(X,X) with respect to th (cell array with matrix
// %    elements). This is a mandatory subfunction used in gradient 
// %    computations.
// %
// %    DKff = GPCF_CONSTANT_CFG(GPCF, X, X2) takes a
// %    covariance function structure GPCF, a matrix X of input
// %    vectors and returns DKff, the gradients of covariance matrix
// %    Kff = k(X,X2) with respect to th (cell array with matrix
// %    elements). This subfunction is needed when using sparse 
// %    approximations (e.g. FIC).
// %
// %    DKff = GPCF_CONSTANT_CFG(GPCF, X, [], MASK)
// %    takes a covariance function structure GPCF, a matrix X of
// %    input vectors and returns DKff, the diagonal of gradients of
// %    covariance matrix Kff = k(X,X2) with respect to th (cell
// %    array with matrix elements). This subfunction is needed when 
// %    using sparse approximations (e.g. FIC).
// %
// %  See also
// %    GPCF_CONSTANT_PAK, GPCF_CONSTANT_UNPAK, GPCF_CONSTANT_LP, GP_G

//   [n, m] =size(x);

//   DKff = {};

//   if nargin==5
//     % Use memory save option
//     if i1==0
//       % Return number of hyperparameters
//       if ~isempty(gpcf.p.constSigma2)
//         DKff=1;
//       else
//         DKff=0;
//       end
//       return
//     end
//   end

//   % Evaluate: DKff{1} = d Kff / d constSigma2
//   %           DKff{2} = d Kff / d coeffSigma2
//   % NOTE! Here we have already taken into account that the parameters are transformed
//   % through log() and thus dK/dlog(p) = p * dK/dp

//   % evaluate the gradient for training covariance
//   if nargin == 2 || (isempty(x2) && isempty(mask))

//     if ~isempty(gpcf.p.constSigma2)
//       DKff{1}=ones(n)*gpcf.constSigma2;
//     end

//     % Evaluate the gradient of non-symmetric covariance (e.g. K_fu)
//   elseif nargin == 3 || isempty(mask)
//     if size(x,2) ~= size(x2,2)
//       error('gpcf_constant -> _ghyper: The number of columns in x and x2 has to be the same. ')
//     end

//     if ~isempty(gpcf.p.constSigma2)
//       DKff{1}=ones([n size(x2,1)])*gpcf.constSigma2;
//     end

//     % Evaluate: DKff{1}    = d mask(Kff,I) / d constSigma2
//     %           DKff{2...} = d mask(Kff,I) / d coeffSigma2
//   elseif nargin == 4 || nargin == 5

//     if ~isempty(gpcf.p.constSigma2)
//       DKff{1}=ones(n,1)*gpcf.constSigma2; % d mask(Kff,I) / d constSigma2
//     end
//   end
//   if nargin==5
//     DKff=DKff{1};
//   end

// end

    /**
     * @brief Set the constSigma2
     *
     * @param _constSigma2
     */
    inline void set_constSigma2(const double _constSigma2) {
        constSigma2 = _constSigma2;
    }

    /**
     * @brief Set the constSigma2prior
     *
     * @param _constSigma2prior
     */
    inline void set_constSigma2prior(const double _constSigma2prior) {
        constSigma2prior = _constSigma2prior;
    }

private:
    bool initialized;
    double constSigma2;
    double constSigma2prior;
};

} /* namespace gpr */

#endif /* GPR_GPCF_CONSTANT_H */
