// SPDX-License-Identifier: MIT
#include "ArcTailOptimizer.h"
#include <algorithm>
#include <cmath>

namespace gpr::quantum {
namespace {
using V=Eigen::VectorXd;using M=Eigen::MatrixXd;
V project(const V& value,const std::vector<M>& normals) {
  const auto d=normals.front().rows();V normal=V::Zero(normals.front().cols());
  for(std::size_t j=0;j<normals.size();++j)normal+=normals[j].transpose()*value.segment(j*d,d);
  V result=value;for(std::size_t j=0;j<normals.size();++j)result.segment(j*d,d)-=normals[j]*normal;
  return result;
}
V spatialProduct(const ArcTailEvaluation& state,const V& value) {
  const auto n=state.gradient.size(),d=static_cast<std::size_t>(state.gradient.front().size());
  V result=V::Zero(value.size());
  for(std::size_t j=0;j<n;++j){const auto k=(j+1)%n;const auto& link=state.fluctuationSegments[j];
    result.segment(j*d,d)+=link.A*value.segment(j*d,d)-link.L*value.segment(k*d,d);
    result.segment(k*d,d)+=link.rightEndpoint()*value.segment(k*d,d)-link.L.transpose()*value.segment(j*d,d);}
  return result;
}
V residualVector(const ArcTailEvaluation& state,const std::vector<M>& normals,
    const std::vector<double>& weights,double duration,const ArcTailSearchOptions& options) {
  const auto n=state.gradient.size(),d=static_cast<std::size_t>(state.gradient.front().size());
  V result(n*d+1);for(std::size_t j=0;j<n;++j)result.segment(j*d,d)=state.gradient[j];
  if(!options.requireFullStationarity)result.head(n*d)=project(result.head(n*d),normals);
  for(std::size_t j=0;j<n;++j){const double time=duration*.5*((j?weights[j-1]:0)+(j+1<n?weights[j]:0));
    result.segment(j*d,d)/=time*options.forceTolerance;}
  result[n*d]=state.durationGradient/options.energyTolerance;return result;
}
// Damped Gauss-Newton uses products with the projected residual Jacobian.
// Scaling bounds both the coordinate step and the admissible duration change.
ArcTailNewtonStep residualTrustStep(const ArcTailEvaluation& state,const std::vector<M>& normals,
    const std::vector<double>& weights,double duration,double period,const ArcTailSearchOptions& options) {
  const auto n=state.gradient.size(),d=static_cast<std::size_t>(state.gradient.front().size()),nd=n*d;
  const double dx=options.maximumStep,dt=options.maximumDurationFraction*std::min(duration,period-duration);
  V cross(nd);for(std::size_t j=0;j<n;++j)cross.segment(j*d,d)=state.durationCrossGradient[j];
  auto spatialWeight=[&](V value){for(std::size_t j=0;j<n;++j){
    const double time=duration*.5*((j?weights[j-1]:0)+(j+1<n?weights[j]:0));
    value.segment(j*d,d)/=time*options.forceTolerance;}return value;};
  auto jacobian=[&](const V& value)->V {
    const V q=dx*project(value.head(nd),normals);const double u=dt*value[nd];
    V spatial=spatialProduct(state,q)+cross*u;
    if(!options.requireFullStationarity)spatial=project(spatial,normals);
    V result(nd+1);result.head(nd)=spatialWeight(spatial);
    result[nd]=(cross.dot(q)+state.durationHessian*u)/options.energyTolerance;return result;
  };
  auto transpose=[&](const V& value)->V {
    V spatial=spatialWeight(value.head(nd));
    if(!options.requireFullStationarity)spatial=project(spatial,normals);
    const double temporal=value[nd]/options.energyTolerance;
    V result(nd+1);result.head(nd)=dx*project(spatialProduct(state,spatial)+cross*temporal,normals);
    result[nd]=dt*(cross.dot(spatial)+state.durationHessian*temporal);return result;
  };
  const V rhs=-transpose(residualVector(state,normals,weights,duration,options));
  const double initial=rhs.squaredNorm();
  auto damped=[&](double damping){V step=V::Zero(nd+1),residual=rhs,direction=rhs;double squared=initial;
    for(std::size_t iteration=0;iteration<std::min<std::size_t>(4*(nd+1),512)&&squared>initial*1e-24;++iteration){
      const V product=transpose(jacobian(direction))+damping*direction;
      const double curvature=direction.dot(product);
      if(!(curvature>0)||!std::isfinite(curvature))break;
      const double alpha=squared/curvature;step+=alpha*direction;residual-=alpha*product;
      const double next=residual.squaredNorm();direction=residual+(next/squared)*direction;squared=next;
    }return step;};
  double lower=0,upper=rhs.norm(),damping=upper;
  V step=V::Zero(nd+1);
  for(std::size_t attempt=0;attempt<48&&initial>0;++attempt){
    step=damped(damping);const double length=step.norm();
    if(length>=.5&&length<=1.)break;
    if(length>1.)lower=damping;else upper=damping;
    damping=lower>0?.5*(lower+upper):.5*upper;
  }
  if(step.norm()>1.)step/=step.norm();
  const V q=dx*project(step.head(nd),normals);ArcTailNewtonStep result;
  result.durationDisplacement=dt*step[nd];
  for(std::size_t j=0;j<n;++j)result.displacement.push_back(q.segment(j*d,d));return result;
}
}
ArcTailSearchResult optimizeArcTail(const ArcTailAction& action,
    const std::vector<V>& initial,double duration,
    const PathConstraints& constraints,const ArcTailPotential& potential,
    const ArcTailSearchOptions& options,const std::function<void(const ArcTailSearchResult&)>& retain) {
  auto require=[](bool value,const char* text){if(!value)throw std::invalid_argument(text);};
  const double period=action.period();const auto& weights=action.arcWeights();
  const auto n=initial.size();const auto k=constraints.target.size();
  require(n>=2&&weights.size()+1==n&&constraints.normals.size()==n&&k>0&&constraints.target.allFinite()&&
    bool(potential.evaluate)&&bool(potential.searchHessians),"Arc search requires nodes, weights, affine constraints and callbacks");
  const auto d=initial.front().size();require(d>0,"Arc search requires a nonempty mass metric");
  require(period>0&&duration>0&&duration<period&&std::isfinite(period)&&std::isfinite(duration)&&
    options.forceTolerance>0&&std::isfinite(options.forceTolerance)&&options.energyTolerance>0&&std::isfinite(options.energyTolerance)&&
    options.constraintTolerance>0&&std::isfinite(options.constraintTolerance)&&options.maximumStep>0&&std::isfinite(options.maximumStep)&&
    options.maximumDurationFraction>0&&options.maximumDurationFraction<1&&options.maximumBacktracks>0,
    "Positive finite arc search scales required");
  M gram=M::Zero(k,k);double sum=0;
  for(std::size_t j=0;j<n;++j){require(initial[j].size()==d&&initial[j].allFinite()&&constraints.normals[j].rows()==d&&
    constraints.normals[j].cols()==k&&constraints.normals[j].allFinite(),"Arc search metric or normal dimensions differ");
    gram+=constraints.normals[j].transpose()*constraints.normals[j];}
  for(double w:weights){require(w>0&&std::isfinite(w),"Positive finite arc time weights required");sum+=w;}
  require(std::abs(sum-1)<1e-12&&(gram-M::Identity(k,k)).norm()<1e-10,"Normalized arc weights and orthonormal constraints required");
  auto coordinate=[&](const std::vector<V>& points){V value=V::Zero(k);for(std::size_t j=0;j<n;++j)value+=constraints.normals[j].transpose()*points[j];return value;};
  auto enforce=[&](std::vector<V>& points){const V correction=constraints.target-coordinate(points);for(std::size_t j=0;j<n;++j)points[j]+=constraints.normals[j]*correction;};
  std::size_t evaluations=0,batches=0,hessians=0;
  auto measure=[&](const std::vector<V>& points,double u){
    ArcTailSearchResult result;result.path=points;result.arcDuration=u;
    result.native=potential.evaluate(points);++batches;evaluations+=points.size();
    result.evaluation=action.evaluate(points,result.native,u);
    V normal=V::Zero(k);for(std::size_t j=0;j<n;++j)normal+=constraints.normals[j].transpose()*result.evaluation.gradient[j];
    for(std::size_t j=0;j<n;++j){const double time=u*.5*((j?weights[j-1]:0)+(j+1<n?weights[j]:0));
      result.fullForce=std::max(result.fullForce,result.evaluation.gradient[j].norm()/time);
      result.conditionalForce=std::max(result.conditionalForce,(result.evaluation.gradient[j]-constraints.normals[j]*normal).norm()/time);}
    result.energyResidual=std::abs(result.evaluation.durationGradient);result.constraintResidual=(coordinate(points)-constraints.target).norm();
    result.conditionalStationarityQualified=result.conditionalForce<=options.forceTolerance&&result.energyResidual<=options.energyTolerance&&result.constraintResidual<=options.constraintTolerance;
    result.fullStationarityQualified=result.conditionalStationarityQualified&&result.fullForce<=options.forceTolerance;
    result.converged=options.requireFullStationarity?result.fullStationarityQualified:result.conditionalStationarityQualified;
    result.evaluations=evaluations;result.batchEvaluations=batches;result.searchHessianEvaluations=hessians;
    return result;
  };
  auto merit=[&](const ArcTailSearchResult& result,double referenceDuration){
    return std::hypot(residualVector(result.evaluation,constraints.normals,weights,referenceDuration,options).norm(),
      result.constraintResidual/options.constraintTolerance);};
  auto points=initial;enforce(points);auto state=measure(points,duration);if(retain)retain(state);
  for(std::size_t iteration=0;!state.converged&&iteration<options.maximumIterations;++iteration){
    const auto curvature=potential.searchHessians(state.path);hessians+=state.path.size();
    const auto quadratic=action.evaluate(state.path,state.native,state.arcDuration,curvature);
    ArcTailNewtonStep step;
    try {step=solveArcTailNewton(quadratic,constraints.normals,constraints.target-coordinate(state.path));}
    catch(const std::exception& error){state.failure=error.what();break;}
    double maximum=0;for(const auto& value:step.displacement)maximum=std::max(maximum,value.norm());
    double scale=maximum>options.maximumStep?options.maximumStep/maximum:1.;
    if(step.durationDisplacement!=0)scale=std::min(scale,options.maximumDurationFraction*
      std::min(state.arcDuration,period-state.arcDuration)/std::abs(step.durationDisplacement));
    const bool bounded=scale<1.;
    if(bounded){step=residualTrustStep(quadratic,constraints.normals,weights,state.arcDuration,period,options);scale=1.;}
    bool accepted=false;
    for(std::size_t trial=0;trial<options.maximumBacktracks;++trial,scale*=.5){
      auto candidate=state.path;for(std::size_t j=0;j<n;++j)candidate[j]+=scale*step.displacement[j];enforce(candidate);
      auto next=measure(candidate,state.arcDuration+scale*step.durationDisplacement);
      if(merit(next,state.arcDuration)<merit(state,state.arcDuration)){next.acceptedSteps=state.acceptedSteps+1;state=std::move(next);accepted=true;if(retain)retain(state);break;}
    }
    if(!accepted&&!bounded){
      step=residualTrustStep(quadratic,constraints.normals,weights,state.arcDuration,period,options);
      scale=1.;
      for(std::size_t trial=0;trial<options.maximumBacktracks;++trial,scale*=.5){
        auto candidate=state.path;for(std::size_t j=0;j<n;++j)candidate[j]+=scale*step.displacement[j];enforce(candidate);
        auto next=measure(candidate,state.arcDuration+scale*step.durationDisplacement);
        if(merit(next,state.arcDuration)<merit(state,state.arcDuration)){next.acceptedSteps=state.acceptedSteps+1;state=std::move(next);accepted=true;if(retain)retain(state);break;}
      }
    }
    if(!accepted){state.failure="Arc-tail native residual does not decrease along the joint step";break;}
  }
  if(!state.converged&&state.failure.empty())state.failure="Maximum arc-tail iterations reached";
  state.evaluations=evaluations;state.batchEvaluations=batches;state.searchHessianEvaluations=hessians;
  return state;
}
}
