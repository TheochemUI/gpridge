// SPDX-License-Identifier: MIT
#pragma once
#include "gpr/quantum/PotentialPath.h"
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace gpr::quantum {
// A bond-centred time-reflection chart stores m nodes and reconstructs the
// full ring as [q0,...,q(m-1),q(m-1),...,q0]. It fixes the phase by reflection,
// retaining the physical unstable mode. Dense Newton supplies a molecular
// reference; no rate or fluctuation determinant is inferred from convergence.
inline PotentialPathResult optimizeReflectedPotentialPath(
    const std::vector<Eigen::VectorXd>& initial,const MassMetric& metric,
    const PathPotential& potential,const PathConstraints& gauge,
    const PotentialPathOptions& options={}){
    using V=Eigen::VectorXd;using M=Eigen::MatrixXd;
    const std::size_t m=initial.size();const Eigen::Index d=metric.dimension(),nd=m*d,k=gauge.target.size();
    if(m<2||(!potential.evaluate&&!potential.evaluateBatch)||!(options.duration>0)||!std::isfinite(options.duration)||
       !(options.forceTolerance>0)||!std::isfinite(options.forceTolerance)||
       !(options.maximumStep>0)||!std::isfinite(options.maximumStep)||!options.maximumBacktracks||
       !(options.hbar>0)||!std::isfinite(options.hbar)||!(options.hessianStep>0)||!std::isfinite(options.hessianStep)||
       !(options.linearTolerance>0)||!std::isfinite(options.linearTolerance)||
       !(options.constraintTolerance>0)||!std::isfinite(options.constraintTolerance)||!std::isfinite(options.energyShift)||
       options.retainQuadratic||options.harmonicReferenceHessian.size()||!gauge.target.allFinite()||gauge.normals.size()!=m)
        throw std::invalid_argument("Reflected primitive path, native forces and matching rigid gauge required");
    const double h=options.duration/(2*m),spring=1/(h*h);M normals(nd,k);
    V path(nd);for(std::size_t j=0;j<m;++j){
        if(initial[j].size()!=d||!initial[j].allFinite()||gauge.normals[j].rows()!=d||gauge.normals[j].cols()!=k||!gauge.normals[j].allFinite())
            throw std::invalid_argument("Finite reflected coordinates and matching gauge blocks required");
        path.segment(j*d,d)=initial[j];normals.middleRows(j*d,d)=gauge.normals[j];
    }
    if((normals.transpose()*normals-M::Identity(k,k)).norm()>1e-10*std::max<Eigen::Index>(1,k))
        throw std::invalid_argument("Orthonormal reflected gauge columns required");
    path-=normals*(normals.transpose()*path-gauge.target);
    PotentialPathResult result;
    struct State {std::vector<PotentialEvaluation> values;V gradient;double force{},action{},constraint{};};
    auto evaluate=[&](const V& q){State state;std::vector<V> points;for(std::size_t j=0;j<m;++j)points.push_back(metric.physical(q.segment(j*d,d)));
        result.evaluations+=m;
        if(potential.evaluateBatch){++result.batchEvaluations;state.values=potential.evaluateBatch(points);}
        else for(const auto& x:points)state.values.push_back(potential.evaluate(x));
        if(state.values.size()!=m)throw std::runtime_error("Reflected native batch shape differs");
        state.gradient.resize(nd);
        for(std::size_t j=0;j<m;++j){auto& value=state.values[j];
            if(!std::isfinite(value.energy)||value.gradient.size()!=d||!value.gradient.allFinite())throw std::runtime_error("Invalid reflected native return");
            value.gradient=metric.gradient(value.gradient);V g=value.gradient;
            if(j)g+=spring*(q.segment(j*d,d)-q.segment((j-1)*d,d));
            if(j+1<m)g+=spring*(q.segment(j*d,d)-q.segment((j+1)*d,d));
            state.gradient.segment(j*d,d)=g;state.force=std::max(state.force,g.norm());
            state.action+=2*h*(value.energy-options.energyShift);
            if(j)state.action+=(q.segment(j*d,d)-q.segment((j-1)*d,d)).squaredNorm()/h;
        }
        state.constraint=(normals.transpose()*q-gauge.target).norm();return state;
    };
    auto hessian=[&](const V& q){M full=M::Zero(nd+k,nd+k);
        for(std::size_t j=0;j<m;++j){const V x=metric.physical(q.segment(j*d,d));M physical;
            if(potential.searchHessian){physical=potential.searchHessian(x);++result.searchHessianEvaluations;}
            else if(potential.hessian){physical=potential.hessian(x);++result.hessianEvaluations;}
            else{physical.resize(d,d);for(Eigen::Index a=0;a<d;++a){V p=x,b=x;p[a]+=options.hessianStep;b[a]-=options.hessianStep;
                auto point=[&](const V& x){if(potential.evaluate)return potential.evaluate(x);
                    ++result.batchEvaluations;const auto values=potential.evaluateBatch({x});
                    if(values.size()!=1)throw std::runtime_error("Reflected Hessian batch shape differs");return values.front();};
                const auto vp=point(p),vb=point(b);result.evaluations+=2;
                if(vp.gradient.size()!=d||vb.gradient.size()!=d||!vp.gradient.allFinite()||!vb.gradient.allFinite())
                    throw std::runtime_error("Invalid reflected native Hessian gradient");
                physical.col(a)=(vp.gradient-vb.gradient)/(2*options.hessianStep);}++result.hessianEvaluations;}
            if(physical.rows()!=d||physical.cols()!=d||!physical.allFinite())throw std::runtime_error("Invalid reflected physical curvature");
            result.maximumHessianAsymmetry=std::max(result.maximumHessianAsymmetry,(physical-physical.transpose()).norm());
            full.block(j*d,j*d,d,d)=metric.hessian(M(.5*(physical+physical.transpose())))+
                double((j>0)+(j+1<m))*spring*M::Identity(d,d);
            if(j){full.block(j*d,(j-1)*d,d,d)=-spring*M::Identity(d,d);full.block((j-1)*d,j*d,d,d)=-spring*M::Identity(d,d);}
        }
        full.topRightCorner(nd,k)=normals;full.bottomLeftCorner(k,nd)=normals.transpose();return full;
    };
    auto state=evaluate(path);
    for(std::size_t iteration=0;iteration<=options.maximumIterations;++iteration){
        result.iterations=iteration;PathIteration history;history.iteration=iteration;history.fullForce=state.force;
        history.action=state.action;history.evaluations=result.evaluations;history.hessianEvaluations=result.hessianEvaluations;
        result.history.push_back(history);
        if(state.force<=options.forceTolerance&&state.constraint<=options.constraintTolerance){result.converged=true;break;}
        if(iteration==options.maximumIterations){result.failure="Reflected native path iteration limit";break;}
        const M matrix=hessian(path);V rhs(nd+k);rhs.head(nd)=-state.gradient;rhs.tail(k)=gauge.target-normals.transpose()*path;
        const V step=matrix.partialPivLu().solve(rhs);
        if(!step.allFinite()||(matrix*step-rhs).norm()>options.linearTolerance*std::max(1.,rhs.norm())){
            result.failure="Reflected Newton solve fails its native residual check";break;
        }
        double largest=0;for(std::size_t j=0;j<m;++j)largest=std::max(largest,step.segment(j*d,d).norm());
        double scale=largest>options.maximumStep?options.maximumStep/largest:1.;bool accepted=false;
        for(std::size_t trial=0;trial<options.maximumBacktracks;++trial,scale*=.5){V candidate=path+scale*step.head(nd);
            candidate-=normals*(normals.transpose()*candidate-gauge.target);auto next=evaluate(candidate);
            if(next.force<state.force&&next.constraint<=options.constraintTolerance){path=std::move(candidate);state=std::move(next);accepted=true;++result.acceptedSteps;break;}
        }
        if(!accepted){result.failure="Reflected native path force does not decrease";break;}
    }
    result.action=state.action;result.actionOverHbar=state.action/options.hbar;result.fullForce=state.force;
    result.constraintResidual=state.constraint;result.fullStationarityQualified=result.converged;
    result.conditionalStationarityQualified=result.converged;result.conditionalForce=state.force;
    result.normalForces=normals.transpose()*state.gradient;
    for(std::size_t j=0;j<2*m;++j){const auto index=j<m?j:2*m-1-j;
        result.path.push_back(path.segment(index*d,d));result.physicalPath.push_back(metric.physical(result.path.back()));
        result.energies.push_back(state.values[index].energy);result.fullGradient.push_back(state.gradient.segment(index*d,d));
    }
    result.conditionalGradient=result.fullGradient;return result;
}
}
