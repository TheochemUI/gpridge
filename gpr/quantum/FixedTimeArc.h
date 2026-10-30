// SPDX-License-Identifier: MIT
#pragma once
#include "ArcTailOptimizer.h"
#include "GaussianTwistedRestriction.h"

namespace gpr::quantum {
// Imaginary times define a quadrature, rather than optimization variables.
// Every arc endpoint moves; the positive harmonic bridge closes the path.
inline ArcTailNewtonStep solveFixedTimeArcNewton(
    const ArcTailEvaluation& state,const std::vector<Eigen::MatrixXd>& normals,
    const Eigen::VectorXd& correction) {
    using M=Eigen::MatrixXd;using V=Eigen::VectorXd;
    const auto n=state.gradient.size();
    if(n<2||state.fluctuationSegments.size()!=n||normals.size()!=n||
       correction.size()<1||!correction.allFinite())
        throw std::invalid_argument("Matching fixed-time arc gradients, links and constraints required");
    const auto d=state.gradient.front().size(),k=correction.size();
    M normal(n*d,k);V gradient(n*d);
    for(std::size_t j=0;j<n;++j){
        if(state.gradient[j].size()!=d||!state.gradient[j].allFinite()||
           normals[j].rows()!=d||normals[j].cols()!=k||!normals[j].allFinite())
            throw std::invalid_argument("Fixed-time arc metric or constraints differ");
        normal.middleRows(j*d,d)=normals[j];gradient.segment(j*d,d)=state.gradient[j];
    }
    if((normal.transpose()*normal-M::Identity(k,k)).norm()>1e-10)
        throw std::invalid_argument("Fixed-time arc constraints must be jointly orthonormal");
    auto apply=[&](const V& q){V out=V::Zero(n*d);
        for(std::size_t j=0;j<n;++j){const auto next=(j+1)%n;const auto& link=state.fluctuationSegments[j];
            out.segment(j*d,d)+=link.A*q.segment(j*d,d)-link.L*q.segment(next*d,d);
            out.segment(next*d,d)+=link.rightEndpoint()*q.segment(next*d,d)-link.L.transpose()*q.segment(j*d,d);
        }return out;};
    const V particular=normal*correction;
    const M sources=-gradient-apply(particular);
    const auto solved=gaussian::solveRestrictedTraceKernel(state.fluctuationSegments,
        M::Identity(d,d),normal,sources);
    const V step=particular+solved.values.col(0);
    ArcTailNewtonStep result;result.multipliers=solved.multipliers.col(0);
    result.relativeEquationResidual=(apply(step)+normal*result.multipliers+gradient).norm()/std::max(1.,gradient.norm());
    result.constraintResidual=(normal.transpose()*step-correction).norm();
    if(!step.allFinite()||result.relativeEquationResidual>1e-8||result.constraintResidual>1e-10)
        throw std::runtime_error("Fixed-time arc Newton equations are unresolved");
    for(std::size_t j=0;j<n;++j)result.displacement.push_back(step.segment(j*d,d));
    return result;
}

inline ArcTailSearchOptions fixedTimeArcOptions() {
    ArcTailSearchOptions options;options.referenceForceGradient=false;return options;
}
inline ArcTailSearchResult optimizeFixedTimeArc(
    const ArcTailAction& action,const std::vector<Eigen::VectorXd>& initial,
    double duration,const PathConstraints& constraints,const ArcTailPotential& potential,
    const ArcTailSearchOptions& options=fixedTimeArcOptions(),
    const std::function<void(const ArcTailSearchResult&)>& retain={}) {
    using V=Eigen::VectorXd;
    const auto n=initial.size();const auto k=constraints.target.size();
    if(n<2||action.arcWeights().size()+1!=n||constraints.normals.size()!=n||k<1||
       !(duration>0&&duration<action.period())||!potential.evaluate||!potential.searchHessians||
       !(options.forceTolerance>0&&options.constraintTolerance>0&&options.maximumStep>0)||
       !std::isfinite(options.forceTolerance)||!std::isfinite(options.constraintTolerance)||
       !std::isfinite(options.maximumStep)||options.maximumBacktracks<1)
        throw std::invalid_argument("Finite fixed-time arc controls and callbacks required");
    if(options.referenceForceGradient)
        throw std::invalid_argument("Fixed-time arc uses the symmetric residual action");
    const auto d=initial.front().size();Eigen::MatrixXd gram=Eigen::MatrixXd::Zero(k,k);
    if(d<1||!constraints.target.allFinite())throw std::invalid_argument("Finite fixed-time arc metric required");
    for(std::size_t j=0;j<n;++j){
        if(initial[j].size()!=d||!initial[j].allFinite()||constraints.normals[j].rows()!=d||
           constraints.normals[j].cols()!=k||!constraints.normals[j].allFinite())
            throw std::invalid_argument("Fixed-time arc node or constraint metric differs");
        gram+=constraints.normals[j].transpose()*constraints.normals[j];
    }
    if((gram-Eigen::MatrixXd::Identity(k,k)).norm()>1e-10)
        throw std::invalid_argument("Fixed-time arc constraints must be jointly orthonormal");
    auto coordinate=[&](const std::vector<V>& q){V out=V::Zero(k);
        for(std::size_t j=0;j<n;++j)out+=constraints.normals[j].transpose()*q[j];return out;};
    auto enforce=[&](std::vector<V>& q){const V delta=constraints.target-coordinate(q);
        for(std::size_t j=0;j<n;++j)q[j]+=constraints.normals[j]*delta;};
    std::size_t calls=0,batches=0,hessians=0;
    auto measure=[&](const std::vector<V>& q){ArcTailSearchResult out;
        out.path=q;out.arcDuration=duration;out.native=potential.evaluate(q);++batches;calls+=q.size();
        out.evaluation=action.evaluate(q,out.native,duration);
        V normal=V::Zero(k);
        for(std::size_t j=0;j<n;++j)normal+=constraints.normals[j].transpose()*out.evaluation.gradient[j];
        for(std::size_t j=0;j<n;++j){const double weight=.5*duration*
            ((j?action.arcWeights()[j-1]:0)+(j+1<n?action.arcWeights()[j]:0));
            out.fullForce=std::max(out.fullForce,out.evaluation.gradient[j].norm()/weight);
            out.conditionalForce=std::max(out.conditionalForce,
                (out.evaluation.gradient[j]-constraints.normals[j]*normal).norm()/weight);}
        out.energyResidual=std::abs(out.evaluation.durationGradient);
        out.constraintResidual=(coordinate(q)-constraints.target).norm();
        out.conditionalStationarityQualified=out.conditionalForce<=options.forceTolerance&&
            out.constraintResidual<=options.constraintTolerance;
        out.fullStationarityQualified=out.conditionalStationarityQualified&&out.fullForce<=options.forceTolerance;
        out.converged=options.requireFullStationarity?out.fullStationarityQualified:out.conditionalStationarityQualified;
        out.evaluations=calls;out.batchEvaluations=batches;out.searchHessianEvaluations=hessians;return out;};
    auto merit=[&](const ArcTailSearchResult& q){return std::hypot(
        (options.requireFullStationarity?q.fullForce:q.conditionalForce)/options.forceTolerance,
        q.constraintResidual/options.constraintTolerance);};
    auto points=initial;enforce(points);auto state=measure(points);if(retain)retain(state);
    for(std::size_t iteration=0;!state.converged&&iteration<options.maximumIterations;++iteration){
        const auto curvature=potential.searchHessians(state.path);hessians+=n;
        const auto quadratic=action.evaluate(state.path,state.native,duration,curvature);
        Eigen::MatrixXd normal(n*d,k);
        for(std::size_t j=0;j<n;++j)normal.middleRows(j*d,d)=constraints.normals[j];
        const auto inertia=gaussian::restrictedTraceDeterminant(quadratic.fluctuationSegments,
            Eigen::MatrixXd::Identity(d,d),normal).inertia;
        if(inertia.negative>1){
            // Contraction toward the positive reactant reference selects a
            // one-index branch before solving its nonlinear stationarity.
            double radius=0;
            for(std::size_t j=0;j<n;++j)radius=std::max(radius,
                (state.path[j]-constraints.normals[j]*constraints.target).norm());
            const double fraction=std::max(.5,1-options.maximumStep/radius);
            auto candidate=state.path;
            for(std::size_t j=0;j<n;++j){const V origin=constraints.normals[j]*constraints.target;
                candidate[j]=origin+fraction*(candidate[j]-origin);}
            enforce(candidate);auto measured=measure(candidate);
            measured.acceptedSteps=state.acceptedSteps+1;state=std::move(measured);
            if(retain)retain(state);
            continue;
        }
        ArcTailNewtonStep step;
        try{step=solveFixedTimeArcNewton(quadratic,constraints.normals,constraints.target-coordinate(state.path));}
        catch(const std::exception& error){state.failure=error.what();break;}
        double maximum=0;for(const auto& q:step.displacement)maximum=std::max(maximum,q.norm());
        double scale=maximum>options.maximumStep?options.maximumStep/maximum:1.;bool accepted=false;
        for(std::size_t trial=0;trial<options.maximumBacktracks;++trial,scale*=.5){
            auto candidate=state.path;for(std::size_t j=0;j<n;++j)candidate[j]+=scale*step.displacement[j];
            enforce(candidate);auto measured=measure(candidate);
            if(merit(measured)<merit(state)){measured.acceptedSteps=state.acceptedSteps+1;
                state=std::move(measured);accepted=true;if(retain)retain(state);break;}}
        if(!accepted){state.failure="Native fixed-time arc residual does not decrease along the search step";break;}
    }
    if(!state.converged&&state.failure.empty())state.failure="Maximum fixed-time arc iterations reached";
    state.evaluations=calls;state.batchEvaluations=batches;state.searchHessianEvaluations=hessians;return state;
}
} // namespace gpr::quantum
