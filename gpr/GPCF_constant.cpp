#include "GPCF_constant.h"

namespace gpr {

void gpcf_constant::gpcf_constant_lp(double &lp) {
    Field<double> constSigma2_loc;

    // FIXME: Check if constSigma2 is actually a field later.

    constSigma2_loc.resize(1, 1);
    constSigma2_loc(0, 0) = gpcf_constant::constSigma2;
    /*
     *	TODO: This part is not here yet. Need to figure out where 	"gpp.constSigma2.fh.lp" points to in matlab
     * 		   code.
     *   if ~isempty(gpp.constSigma2)
     *     lp = gpp.constSigma2.fh.lp(gpcf.constSigma2, gpp.constSigma2) +log(gpcf.constSigma2);
     *   end
     */
    lp = 0;
}

void gpcf_constant::gpcf_constant_lpg(Field<double> &lpg) {
    lpg.resize(0, 0);
    /*
     *	TODO: This part is not here yet. Need to figure out where 	"gpp.constSigma2.fh.lpg" points to in the
     *		  matlab code.
     *  if ~isempty(gpcf.p.constSigma2)
     *    lpgs = gpp.constSigma2.fh.lpg(gpcf.constSigma2, gpp.constSigma2);
     *    lpg = [lpg lpgs(1).*gpcf.constSigma2+1 lpgs(2:end)];
     *  end
     */
}

}
