// SPDX-License-Identifier: MIT
#pragma once
#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace gpr::quantum::bench {
using PathHessianVector=Eigen::VectorXd;
using PathHessianMatrix=Eigen::MatrixXd;

struct PeriodicHessianResidualFit {
    std::vector<PathHessianMatrix> prediction;
    std::vector<std::size_t> trainingIndices;
    double lengthScale{};
    double leaveOneOutRelativeRms{};
};

inline PeriodicHessianResidualFit fitPeriodicHessianResiduals(
    const std::vector<PathHessianVector>& path,const PathHessianVector& masses,
    const std::vector<PathHessianMatrix>& nativeHessians,
    const std::vector<PathHessianMatrix>& gpHessians,std::size_t maximumTrainingSites,
    double diagonalNoise=1e-8) {
    const std::size_t n=path.size();
    const Eigen::Index d=masses.size();
    if(n<2||n!=nativeHessians.size()||n!=gpHessians.size()||d==0||
       maximumTrainingSites<2||!(diagonalNoise>0)||!std::isfinite(diagonalNoise)||
       !masses.allFinite()||(masses.array()<=0).any())
        throw std::invalid_argument("Periodic Hessian regression requires matching paths, Hessians, and positive masses");
    for(std::size_t i=0;i<n;++i)
        if(path[i].size()!=d||!path[i].allFinite()||
           nativeHessians[i].rows()!=d||nativeHessians[i].cols()!=d||!nativeHessians[i].allFinite()||
           gpHessians[i].rows()!=d||gpHessians[i].cols()!=d||!gpHessians[i].allFinite())
            throw std::invalid_argument("Periodic Hessian regression received inconsistent coordinates or matrices");

    const PathHessianVector roots=masses.array().sqrt();
    std::vector<double> arclength(n,0.0);
    for(std::size_t i=1;i<n;++i)
        arclength[i]=arclength[i-1]+(roots.array()*(path[i]-path[i-1]).array()).matrix().norm();
    const double period=arclength.back()+
        (roots.array()*(path.front()-path.back()).array()).matrix().norm();
    if(!(period>0)||!std::isfinite(period))throw std::invalid_argument("Periodic path must have positive finite mass arclength");
    std::vector<double> phase(n);
    for(std::size_t i=0;i<n;++i)phase[i]=arclength[i]/period;

    const std::size_t count=std::min(maximumTrainingSites,n);
    std::vector<std::size_t> anchors;
    anchors.reserve(count);
    for(std::size_t k=0;k<count;++k){
        const double target=double(k)/double(count);
        std::size_t best=0;double distance=std::numeric_limits<double>::infinity();
        for(std::size_t i=0;i<n;++i){
            double delta=std::abs(phase[i]-target);
            delta=std::min(delta,1.0-delta);
            if(delta<distance&&std::find(anchors.begin(),anchors.end(),i)==anchors.end()){
                best=i;distance=delta;
            }
        }
        if(!anchors.empty()&&distance>=1.0)throw std::runtime_error("Could not select distinct periodic Hessian sites");
        anchors.push_back(best);
    }

    const Eigen::Index m=static_cast<Eigen::Index>(count),outputs=d*d;
    Eigen::MatrixXd residuals(m,outputs),reference(m,outputs);
    for(Eigen::Index row=0;row<m;++row){
        const auto i=anchors[static_cast<std::size_t>(row)];
        const PathHessianMatrix residual=.5*((nativeHessians[i]-gpHessians[i])+ 
                                               (nativeHessians[i]-gpHessians[i]).transpose());
        residuals.row(row)=Eigen::Map<const Eigen::RowVectorXd>(residual.data(),outputs);
        reference.row(row)=Eigen::Map<const Eigen::RowVectorXd>(nativeHessians[i].data(),outputs);
    }
    auto kernel=[&](double a,double b,double length){
        const double sine=std::sin(std::numbers::pi*(a-b));
        return std::exp(-2.0*sine*sine/(length*length));
    };
    constexpr double candidates[]={.04,.055,.075,.10,.14,.20,.28,.40,.58};
    double bestScore=std::numeric_limits<double>::infinity(),bestLength=candidates[0];
    Eigen::MatrixXd bestAlpha;
    for(const double length:candidates){
        Eigen::MatrixXd covariance(m,m);
        for(Eigen::Index i=0;i<m;++i)for(Eigen::Index j=0;j<m;++j)
            covariance(i,j)=kernel(phase[anchors[static_cast<std::size_t>(i)]],
                                   phase[anchors[static_cast<std::size_t>(j)]],length);
        covariance.diagonal().array()+=diagonalNoise;
        Eigen::LLT<Eigen::MatrixXd> factor(covariance);
        if(factor.info()!=Eigen::Success)continue;
        const Eigen::MatrixXd alpha=factor.solve(residuals);
        const Eigen::MatrixXd inverse=factor.solve(Eigen::MatrixXd::Identity(m,m));
        if(factor.info()!=Eigen::Success||!alpha.allFinite()||!inverse.allFinite())continue;
        double score=0.;
        for(Eigen::Index i=0;i<m;++i){
            if(!(inverse(i,i)>0))throw std::runtime_error("Periodic Hessian regression covariance has a nonpositive inverse diagonal");
            score+=(alpha.row(i)/inverse(i,i)).squaredNorm();
        }
        if(score<bestScore){bestScore=score;bestLength=length;bestAlpha=alpha;}
    }
    if(bestAlpha.rows()!=m)throw std::runtime_error("No positive-definite periodic Hessian regression kernel was found");
    double referenceNorm=reference.squaredNorm();
    const double loo=std::sqrt(bestScore/std::max(referenceNorm,std::numeric_limits<double>::min()));
    PeriodicHessianResidualFit fit;fit.trainingIndices=anchors;fit.lengthScale=bestLength;fit.leaveOneOutRelativeRms=loo;
    fit.prediction.reserve(n);
    for(std::size_t i=0;i<n;++i){
        Eigen::RowVectorXd weights(m);
        for(Eigen::Index j=0;j<m;++j)
            weights[j]=kernel(phase[i],phase[anchors[static_cast<std::size_t>(j)]],bestLength);
        const Eigen::RowVectorXd correction=weights*bestAlpha;
        PathHessianMatrix matrix=gpHessians[i];
        Eigen::Map<Eigen::RowVectorXd> flattened(matrix.data(),outputs);
        flattened+=correction;
        fit.prediction.push_back(.5*(matrix+matrix.transpose()));
    }
    return fit;
}
}
