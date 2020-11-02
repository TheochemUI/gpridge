#include "GPCF_constant.h"

namespace gpr
{

  void gpcf_constant::gpcf_constant_lp(double &lp)
  {
    Field<double> constSigma2_loc;

    // FIXME: Check if constSigma2 is actually a field later.

    constSigma2_loc.resize(1, 1);
    constSigma2_loc(0, 0) = gpcf_constant::constSigma2;
    /*
   *	TODO: This part is not here yet. Need to figure out where
   *"gpp.constSigma2.fh.lp" points to in matlab code. if
   *~isempty(gpp.constSigma2) lp = gpp.constSigma2.fh.lp(gpcf.constSigma2,
   *gpp.constSigma2) +log(gpcf.constSigma2); end
   */
    lp = 0;

    if (!this->p_struct.constSigma2.isEmpty())
    {
    }
  }

  void gpcf_constant::gpcf_constant_lpg(Field<double> &lpg)
  {
    lpg.resize(0, 0);
    /*
   *	TODO: This part is not here yet. Need to figure out where
   *"gpp.constSigma2.fh.lpg" points to in the matlab code. if
   *~isempty(gpcf.p.constSigma2) lpgs = gpp.constSigma2.fh.lpg(gpcf.constSigma2,
   *gpp.constSigma2); lpg = [lpg lpgs(1).*gpcf.constSigma2+1 lpgs(2:end)]; end
   */
    if (!this->p_struct.constSigma2.isEmpty())
    {
    }
  }

  void gpcf_constant::gpcf_constant_cfg(Coord &x,
                                        Coord &x2,
                                        std::vector<Field<double>> &DKff)
  {
    Field<double> temp;

    if (x2.isEmpty())
      x2 = x;

    /*
     Evaluate: DKff{1} = d Kff / d constSigma2
               DKff{2} = d Kff / d coeffSigma2
     NOTE! Here we have already taken into account that the parameters are
     transformed through log() and thus dK/dlog(p) = p * dK/dp

          TODO: The following matlab code does not get executed for the CuH2
     case. For later implementation. if ~isempty(gpcf.p.constSigma2)
          DKff{1}=ones(n)*gpcf.constSigma2;
          end

  */
    if (!this->p_struct.constSigma2.isEmpty())
    {
      temp.resize(x.getNi(), x.getNi());
      for (Index_t i = 0; i < temp.getSize(); ++i)
      {
        temp[i] = this->constSigma2;
      }
      DKff.resize(2);
      DKff[0].resize(x.getNi(), x.getNi());
      DKff[0] = temp;
    }
  }

  void gpcf_constant::gpcf_constant_cfdg(Coord &x,
                                         Coord &x2,
                                         Coord &dims,
                                         std::vector<Field<double>> &DKff)
  {
    Field<double> temp;

    // For CuH2 case this if condition is never satisified.
    if (!this->p_struct.constSigma2.isEmpty())
    {
      DKff.resize(dims.getSize());
      temp.resize(x.getNi(), x2.getNi());

      for (Index_t i = 0; i < temp.getSize(); ++i)
        temp[i] = 0.;

      for (Index_t i = 0; i < dims.getSize(); ++i)
      {
        DKff[i].resize(temp.getNi(), temp.getNj());
        DKff[i] = temp;
      }
    }
  }

  void gpcf_constant::gpcf_constant_cfdg2(Coord &x,
                                          Coord &x2,
                                          Coord &dims1,
                                          Coord &dims2,
                                          std::vector<Field<double>> &DKff)
  {
    Field<double> temp;

    // For CuH2 case this if condition is never satisified.
    if (!this->p_struct.constSigma2.isEmpty())
    {
      DKff.resize(dims1.getSize());
      temp.resize(x.getNi(), x2.getNi());

      for (Index_t i = 0; i < temp.getSize(); ++i)
        temp[i] = 0.;

      /*
     * NOTE: In the MATLAB code DKff[i] is simply assigned to be a scalar and
     * equal to 0.
     */
      for (Index_t i = 0; i < dims1.getSize(); ++i)
      {
        DKff[i].resize(temp.getNi(), temp.getNj());
        DKff[i] = temp;
      }
    }
  }

  void gpcf_constant::gpcf_constant_ginput2(Coord &x,
                                            Coord &x2,
                                            Coord &dims,
                                            std::vector<Field<double>> &DKff)
  {
    Field<double> temp;

    DKff.resize(dims.getSize());
    temp.resize(x.getNi(), x2.getNi());

    for (Index_t i = 0; i < temp.getSize(); ++i)
      temp[i] = 0.;

    for (Index_t i = 0; i < dims.getSize(); ++i)
    {
      DKff[i].resize(temp.getNi(), temp.getNj());
      DKff[i] = temp;
    }
  }

  void gpcf_constant::gpcf_constant_ginput3(Coord &x,
                                            Coord &x2,
                                            Coord &dims1,
                                            Coord &dims2,
                                            std::vector<Field<double>> &DKff)
  {
    Field<double> temp;

    DKff.resize(dims1.getSize() * dims2.getSize());
    temp.resize(x.getNi(), x2.getNi());

    for (Index_t i = 0; i < temp.getSize(); ++i)
      temp[i] = 0.;

    for (Index_t i = 0; i < (dims1.getSize() * dims2.getSize()); ++i)
    {
      DKff[i].resize(temp.getNi(), temp.getNj());
      DKff[i] = temp;
    }
  }

  void gpcf_constant::gpcf_constant_ginput4(Coord &x,
                                            Coord &x2,
                                            Coord &dims,
                                            std::vector<Field<double>> &DKff)
  {
    Field<double> temp;

    DKff.resize(dims.getSize());
    temp.resize(x.getNi(), x2.getNi());

    for (Index_t i = 0; i < temp.getSize(); ++i)
      temp[i] = 0.;

    for (Index_t i = 0; i < dims.getSize(); ++i)
    {
      DKff[i].resize(temp.getNi(), temp.getNj());
      DKff[i] = temp;
    }
  }

  void gpcf_constant::gpcf_constant_cov(Coord &x,
                                        Coord &x2,
                                        Field<double> &C)
  {
    Field<double> temp;
    temp.resize(x.getNi(), x2.getNi());
    C.resize(x.getNi(), x2.getNi());
    
    for(Index_t i = 0; i < temp.getSize(); ++i)
      temp[i] = this->constSigma2;
    
    C = temp;
  }

  void gpcf_constant::gpcf_constant_trcov(Coord &x,
                                          Field<double> &C)
  {
    Field<double> temp;
    temp.resize(x.getNi(), x.getNi());
    C.resize(x.getNi(), x.getNi());

    for(Index_t i = 0; i < temp.getSize(); ++i)
      temp[i] = this->constSigma2;
    
    C = temp;
  }

} // namespace gpr
