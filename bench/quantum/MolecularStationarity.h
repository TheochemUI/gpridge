// SPDX-License-Identifier: MIT
#pragma once
#include "gpr/quantum/PotentialPath.h"
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace gpr::quantum::bench {
using Vector=Eigen::VectorXd;
using Matrix=Eigen::MatrixXd;
// Rigid generators use one global molecular translation/rotation. Internal
// coordinates retain every vibrational direction, including an unstable mode.
inline Matrix molecularRigidModes(const Vector& x,const Vector& masses){
    if(x.size()!=masses.size()||x.size()%3||!x.allFinite()||!masses.allFinite()||!(masses.array()>0).all())
        throw std::invalid_argument("Finite molecular positions and positive Cartesian masses required");
    const auto atoms=x.size()/3;double total=0;Eigen::Vector3d center=Eigen::Vector3d::Zero();
    for(Eigen::Index a=0;a<atoms;++a){
        if(masses[3*a]!=masses[3*a+1]||masses[3*a]!=masses[3*a+2])throw std::invalid_argument("One isotropic mass per molecular atom required");
        total+=masses[3*a];center+=masses[3*a]*x.segment<3>(3*a);
    }
    center/=total;Matrix candidates=Matrix::Zero(x.size(),6);
    for(Eigen::Index a=0;a<atoms;++a)for(int k=0;k<3;++k){
        const double root=std::sqrt(masses[3*a]);candidates(3*a+k,k)=root;
        candidates.block<3,1>(3*a,3+k)=root*Eigen::Vector3d::Unit(k).cross(Eigen::Vector3d(x.segment<3>(3*a)-center));
    }
    Matrix rigid(x.size(),6);Eigen::Index rank=0;
    for(int k=0;k<6;++k){Vector v=candidates.col(k);const double original=v.norm();
        for(int repeat=0;repeat<2;++repeat)for(Eigen::Index j=0;j<rank;++j)v-=rigid.col(j).dot(v)*rigid.col(j);
        if(v.norm()>1e-10*std::max(1.,original))rigid.col(rank++)=v.normalized();
    }
    return rigid.leftCols(rank);
}
inline Matrix molecularInternalBasis(const Vector& x,const Vector& masses){
    const Matrix rigid=molecularRigidModes(x,masses);
    Eigen::HouseholderQR<Matrix> qr(rigid);const Matrix q=qr.householderQ()*Matrix::Identity(x.size(),x.size());
    return q.rightCols(x.size()-rigid.cols());
}
inline Matrix nativeForceHessian(const Vector& x,const PathPotential& potential,double step=1e-3){
    if(!potential.evaluate||!(step>0)||!std::isfinite(step))throw std::invalid_argument("Native gradient and positive Hessian step required");
    Matrix h(x.size(),x.size());
    for(Eigen::Index k=0;k<x.size();++k){Vector p=x,m=x;p[k]+=step;m[k]-=step;
        const auto vp=potential.evaluate(p),vm=potential.evaluate(m);
        if(vp.gradient.size()!=x.size()||vm.gradient.size()!=x.size())throw std::runtime_error("Native Hessian gradient shape differs");
        h.col(k)=(vp.gradient-vm.gradient)/(2*step);
    }
    if(!h.allFinite())throw std::runtime_error("Native Hessian contains nonfinite values");
    return Matrix(.5*(h+h.transpose()));
}
struct MolecularStationaryPoint {
    Vector x,gradient,internalEigenvalues;
    Matrix massHessian,internalModes;
    double energy{};std::size_t iterations{};
    bool converged{};std::string failure;
};
// Newton root refinement on the molecular vibrational space. Acceptance uses
// the full native Cartesian gradient, and the final inertia is measured.
inline MolecularStationaryPoint refineMolecularStationaryPoint(Vector x,const Vector& masses,
    const PathPotential& potential,double tolerance=1e-7,std::size_t maximumIterations=80){
    MassMetric metric(masses,Vector::Zero(x.size()));MolecularStationaryPoint out;
    for(std::size_t iteration=0;iteration<=maximumIterations;++iteration){
        const auto value=potential.evaluate(x);out.x=x;out.energy=value.energy;out.gradient=value.gradient;out.iterations=iteration;
        const Matrix basis=molecularInternalBasis(x,masses);
        const Matrix h=metric.hessian(nativeForceHessian(x,potential));
        Eigen::SelfAdjointEigenSolver<Matrix> eig(Matrix(basis.transpose()*h*basis));
        if(eig.info()!=Eigen::Success)throw std::runtime_error("Native stationary curvature eigensolve failed");
        out.massHessian=h;out.internalEigenvalues=eig.eigenvalues();out.internalModes=basis*eig.eigenvectors();
        if(value.gradient.norm()<=tolerance){out.converged=true;return out;}
        if(iteration==maximumIterations)break;
        Vector inv=eig.eigenvalues();for(Eigen::Index k=0;k<inv.size();++k){
            if(std::abs(inv[k])<1e-10)throw std::runtime_error("Unresolved internal stationary curvature");inv[k]=1/inv[k];
        }
        const Vector gradient=metric.gradient(value.gradient);
        Vector step=-(out.internalModes*inv.asDiagonal()*out.internalModes.transpose()*gradient).cwiseQuotient(metric.roots());
        const double largest=step.cwiseAbs().maxCoeff();if(largest>.15)step*=.15/largest;
        bool accepted=false;
        for(int trial=0;trial<24;++trial){const Vector candidate=x+step;const auto check=potential.evaluate(candidate);
            if(check.gradient.norm()<value.gradient.norm()){x=candidate;accepted=true;break;}step*=.5;
        }
        if(!accepted){out.failure="Native stationary gradient does not decrease";return out;}
    }
    out.failure="Native stationary iteration limit";return out;
}
}
