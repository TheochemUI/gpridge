/*
 * Setup.cpp
 *
 *  Created on: 18 Jun 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#include "Setup.h"
#include <iostream>

namespace gpr {

Setup::Setup() {
    // TODO Auto-generated constructor stub

}

Setup::~Setup() {
    // TODO Auto-generated destructor stub
}

void Setup::CuH2(const double box[3], const double x, double &Gi, double &Ei) {

}

void Setup::ECuH2(const Field<double>& R, const Field<double>& conf,
        const double box[3], Field<double>& E, Field<double>& G) {

//    // Wrapper routine to make CuH2 call compatible with GP-MEP.
//
//    // define cell dimension (if the system is changed, these numbers will change)
////    box = [21.7139999999999986, 15.3541170000000005, 111.5155869999999965];
////    box = [15.3455999999999992 21.7020000000000017 100.0000000000000000];
//
//    // the typical convert style, as in the Morse-potential
//    Index_t N_T = conf.getSize();//size(conf,1);
//    Index_t num_im = R.getSize();//size(R,1);
//    Index_t dim = R.getSize(1);
////    E = zeros(num_im,1);
////    G = zeros(num_im,dim);
//
//    E.resize(num_im);
//    G.resize(num_im, dim);
//
//    E.setZero();
//    G.setZero();
//
//    for(Index_t n = 0; n < num_im; ++n) {
//        double Ei, Gi;
////        conf = update_conf(R(i,:),conf);
////        x = reshape(conf(:,1:3),N_T,3);
////        [Gi,Ei] = CuH2(box,x);
////        CuH2(box, x, Gi, Ei);
//        E(n) = Ei;
//
////        Gi = -Gi(conf(:,4)==0,:);
//
////        Gi = reshape(Gi',1,size(Gi,1)*3);
//
//
////        G(i,:) = Gi;
//        for(Index_t m = 0; m < G.getSize(1); ++m) {
//            G(n, m) = Gi;
//        }
//    }

}

void Setup::force_rot(const Field<double>& G01, const Field<double>& orient,
        const double dimer_sep, Field<double>& F_rot) {

    Field<double> F1(1, G01.getSize(1));
    Field<double> F2(1, G01.getSize(1));
    Field<double> F1_rot(1, G01.getSize(1));
    Field<double> F2_rot(1, G01.getSize(1));
    double tmp = 0.;

    F_rot.resize(1, G01.getSize(1));

    F1 = G01.extract(1);
    F1 *= -1.;

    F2 = G01.extract(0);
    F2 *= -2.;
    F2 += G01.extract(1);

    tmp = 0.;
    for(Index_t n = 0, end = F1.getSize(0); n < end; ++n) {
        tmp += F1(0, n) * orient(0, n);
    }
    F1_rot = F1 - orient * tmp;

    F2_rot = F2 - orient * F2.multiply1D(orient, 0);

    F_rot = (F1_rot - F2_rot) / dimer_sep;
}

void Setup::dist_max1Dlog(Field<vector3_reg>& x1, Field<vector3_reg>& x2,
                       ConfInfo &conf_info, Field<double> &dist) {

    Index_t n1 = x1.getDimensions();
    Index_t n2 = x2.getDimensions();
    Index_t N_mov = x1.getSize(0);
    Index_t N_fro = conf_info.conf_fro.getSize(0);

    dist.resize(n1, n2);
    dist.setZero();

    // Distances between moving atoms
    if (N_mov > 1) {
        for(Index_t i = 0; i < N_mov - 1; ++i) {
            for(Index_t j = i + 1; j < N_mov; ++j) {
                for(Index_t n = 0; n < n1; ++n) {
                    double r_ij_1_val = (x1(n, j) - x1(n, i)).length();
                    for(Index_t m = 0; m < n2; ++m) {
                        double r_ij_2_val = (x2(m, j) - x2(m, i)).length();
                        double tmp = fabs(log(r_ij_1_val / r_ij_2_val));
                        if (tmp > dist(n, m))
                            dist(n, m) = tmp;
                    }
                }
            }
        }
    }

    // % distances from moving atoms to active frozen atoms
    if (N_fro > 0) {
        for(Index_t j = 0; j < N_mov; ++j) {
            for(Index_t i = 0; i < N_fro; ++i) {
                for(Index_t n = 0; n < n1; ++n) {
                    double r_ij_1_val = (x1(n, j) - conf_info.conf_fro(0, i)).length();
                    for(Index_t m = 0; m < n2; ++m) {
                        double r_ij_2_val = (x2(m, j) - conf_info.conf_fro(0, i)).length();
                        double tmp = fabs(log(r_ij_1_val / r_ij_2_val));
                        if (tmp > dist(n, m))
                            dist(n, m) = tmp;
                    }
                }

            }
        }
    }

//    std::cout << "_dist: \n";
//    for(Index_t n = 0; n < n1; ++n) {
//        for(Index_t m = 0; m < n2; ++m) {
//            std::cout << _dist(n, m) << " ";
//        }
//        std::cout << "\n";
//    }

//    0.0056756 0.00802454 0.0058898 0.00487377 0.00660821 0.00784119
//    0.0056756 0.00802454 0.0058898 0.00487377 0.00660821 0.00784119

//    size(x1): 1
//    size(x1): 6
//       8.984799577839603   9.946773537381196   7.883158760864689   7.648053020353811   9.947018098632240   7.884341447664946
//
//
//    size(x2): 6
//    size(x2): 6
//       8.982373164830571   9.937230835772036   7.894416323850492   7.652483227274959   9.955905494573976   7.877879589983660
//       8.978562773030582   9.932116280672286   7.898827614144257   7.648887496635559   9.955170515128863   7.872742150466696
//       8.976993347159784   9.935874361177897   7.894533919329630   7.644176926015588   9.955573130196294   7.878193601315998
//       8.982700234844764   9.938213927286730   7.892109355815186   7.643018372071518   9.956281713287362   7.875909963059283
//       8.989491283507103   9.936555712126957   7.892532513641982   7.645972793452610   9.955825824010615   7.876166184685688
//       8.983330780846810   9.944154132051644   7.875729042237787   7.650585914617185   9.929441987442432   7.882144032513800
//
//
//    size(conf_fro): 26
//    size(conf_fro): 3
//       3.197000000000000   8.138507000000001   6.975360000000000
//      13.427400000000000   8.138507000000001   6.975360000000000
//       3.197000000000000  11.755500000000000   6.975359000000000
//      13.427400000000000  11.755500000000000   6.975359000000000
//       7.033400000000000   6.330006000000000   5.748722000000000
//       9.590999999999999   6.330006000000000   5.748722000000000
//       4.475800000000000   9.947003000000000   5.748717000000000
//      12.148600000000000   9.947003000000000   5.748717000000000
//       7.033400000000000  13.563997000000001   5.748717000000000
//       9.590999999999999  13.563997000000001   5.748717000000000
//       5.754600000000000   8.138503999999999   4.461176000000000
//       8.312200000000001   8.138503999999999   4.461176000000000
//      10.869800000000000   8.138503999999999   4.461176000000000
//       5.754600000000000  11.755500000000000   4.461172000000000
//       8.312200000000001  11.755500000000000   4.461172000000000
//      10.869800000000000  11.755500000000000   4.461172000000000
//       7.033400000000000   9.946999999999999   3.197000000000000
//       9.590999999999999   9.946999999999999   3.197000000000000
//       5.754600000000000   8.138507000000001   6.975360000000000
//       8.312200000000001   8.138507000000001   6.975360000000000
//      10.869800000000000   8.138507000000001   6.975360000000000
//       5.754600000000000  11.755500000000000   6.975359000000000
//       8.312200000000001  11.755500000000000   6.975359000000000
//      10.869800000000000  11.755500000000000   6.975359000000000
//       7.033400000000000   9.947003000000000   5.748717000000000
//       9.590999999999999   9.947003000000000   5.748717000000000
//
//
//    size(N_mov): 1
//    size(N_mov): 1
//    N_mov: 2.0000000000000000
//    size(N_fro): 1
//    size(N_fro): 1
//    N_fro: 26.0000000000000000
//    size(n1): 1
//    size(n1): 1
//    n1: 1.0000000000000000
//    size(n2): 1
//    size(n2): 1
//    n2: 6.0000000000000000
//
//    size(r_ij_1): 1
//    size(r_ij_1): 1
//    r_ij_1: 1.3367471030484366
//
//    size(r_ij_2): 6
//    size(r_ij_2): 1
//    r_ij_2: 1.3301238485419400
//    r_ij_2: 1.3301309295696546
//    r_ij_2: 1.3330621365732545
//    r_ij_2: 1.3399016227545280
//    r_ij_2: 1.3437563495864198
//    r_ij_2: 1.3328415051162925
//
//
//    Intermediate dist:
//    size(dist): 1
//    size(dist): 6
//       0.004967070581227   0.004961747010137   0.002760473490401   0.002357067728883   0.005229810472255   0.002925994444733
//
//
//    Final dist:
//    size(dist): 1
//    size(dist): 6
//       0.005675600658215   0.008024540882219   0.005889796208082   0.004873773574595   0.006608214559330   0.007841185655827
}

void Setup::rot_iter_lbfgs(const Field<double>& R, const Field<double>& orient,
        const Field<double>& G01, const double potential,
        const double dimer_sep, const double T_anglerot,
        const bool estim_Curv, Rotinfo &rotinfo, Field<double>& orient_new,
        double &Curv, Field<double>& R_obs, Field<double>& E_obs,
        Field<double>& G_obs) {

//    Field<double> F_rot;
//    Field<double> q;
//    Field<double> a_mem;
//    Field<double> s, y;
//    double scaling = 1.;
//
//    // D = size(R,2);
//    Index_t D = R.getSize(1);
//
//    // F_rot_old = rotinfo.F_rot_old;
//    // TODO: check if this copy is necessary
//    Field<double> F_rot_old = rotinfo.F_rot_old;
//
//    // deltaR_mem = rotinfo.deltaR_mem;
//    // TODO: check if this copy is necessary
//    Field<double> deltaR_mem = rotinfo.deltaR_mem;
//
//    // deltaF_mem = rotinfo.deltaF_mem;
//    // TODO: check if this copy is necessary
//    Field<double> deltaF_mem = rotinfo.deltaF_mem;
//
//    // num_lbfgsiter_rot = rotinfo.num_lbfgsiter_rot;
//    // TODO: check if this copy is necessary
//    Index_t num_lbfgsiter_rot = rotinfo.num_lbfgsiter_rot;
//
//    // m = size(deltaR_mem,1);
//    Index_t m = deltaR_mem.getSize(0);
//
//    // F_rot = force_rot(G01,orient,dimer_sep);
//    force_rot(G01, orient, dimer_sep, F_rot);
//
//    if (m > 0) {
//        // deltaF_mem = [deltaF_mem;F_rot-F_rot_old];
//        // Reduction assignment
//        deltaF_mem.resize(1, deltaF_mem.getDimensions());
//        deltaF_mem = F_rot-F_rot_old;
//    }
//
//    // q = -F_rot';
//    q = F_rot;
//    q *= 1.;
//
//    // a_mem = zeros(m,1);
//    a_mem.resize(m);
//    s.resize(deltaR_mem.getSize(0));
//    y.resize(deltaF_mem.getSize(0));
//
//    for(Index_t k = 0; k < m; ++k) {
//        // s = deltaR_mem(m-k,:)';
//        // TODO: check if 's' should be dynamically resized
//        s = deltaR_mem.extract(m-k);
//
//        // y = -deltaF_mem(m-k,:)';
//        // TODO: check if 'y' should be dynamically resized
//        y = deltaF_mem.extract(m-k);
//        y *= -1.;
//
//        // rho = 1/(y'*s);
//        double tmp = y.multiply1D(s, 0);
//        double rho = 1./tmp;
//
//        // a = rho*s'*q;
//        tmp = s.multiply1D(q, 0);
//        double a = rho * tmp;
//
//        // a_mem(m-k,1) = a;
//        a_mem(0, m-k) = a;
//
//         q = q - y * a;
//    }
//
//    if (m > 0) {
//        // s = deltaR_mem(m,:)';
//        s = deltaR_mem.extract(m);
//
//        // y = -deltaF_mem(m,:)';
//        y = deltaF_mem.extract(m);
//        y *= -1.;
//
//        // scaling = (s'*y)/(y'*y);
//        double tmp1 = s.multiply1D(y, 0);
//        double tmp2 = y.multiply1D(y, 0);
//        scaling = tmp1 / tmp2;
//    }
//    else {
//         scaling = 0.01;
//    }
//
//    //r = scaling*eye(D)*q;
//    // for k = 1:m
//        // s = deltaR_mem(k,:)';
//        // y = -deltaF_mem(k,:)';
//        // rho = 1/(y'*s);
//        // b = rho*y'*r;
//        // r = r + s*(a_mem(k,1)-b);
//    // end
//    // orient_rot = r'-(orient*r)*orient;
//    // orient_rot = orient_rot/sqrt(sum(orient_rot.^2));
//    // F_rot_oriented = (F_rot*orient_rot')*orient_rot;
//    // [orient_new,~,Curv,~,R_obs,E_obs,G_obs] = rotate_dimer(R,orient,G01,F_rot_oriented,potential,dimer_sep,T_anglerot,estim_Curv,0);
//    // if isempty(R_obs)
//        // F_rot = 0;
//        // deltaR_mem = [];
//        // deltaF_mem = [];
//    //else
//        // deltaR_mem = [deltaR_mem;orient_new-orient];
//        // if m >= num_lbfgsiter_rot
//            // deltaR_mem(1,:) = [];
//            // deltaF_mem(1,:) = [];
//        // end
//    // end
//    // rotinfo.F_rot_old = F_rot;
//    // rotinfo.deltaR_mem = deltaR_mem;
//    // rotinfo.deltaF_mem = deltaF_mem;
}

} /* namespace gpr */
