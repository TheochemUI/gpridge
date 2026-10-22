// SPDX-License-Identifier: MIT
#pragma once
#include "ArcTailOptimizer.h"
#include <algorithm>
#include <cmath>

namespace gpr::quantum {
struct GPArcTailOptions {
  ArcTailSearchOptions native;
  std::size_t maximumOuterIterations{64}, innerIterations{64}, maximumAttempts{8};
  double maximumProposalDisplacement{.05};
};
struct GPArcTailResult {
  ArcTailSearchResult native;
  std::size_t outerIterations{}, refits{}, surrogateEvaluations{};
  std::size_t nativeEvaluations{}, nativeBatches{}, rejectedProposals{}, physicalHessianActions{};
};

// Both native and model paths use the same fixed thermal period and exact
// harmonic dwell. Model stationarity supplies proposals, never a rate or a
// native convergence certificate. Every returned force remains training data.
template<class Model>
GPArcTailResult optimizeGPArcTail(const ArcTailAction& action,
    const std::vector<Eigen::VectorXd>& initial, double duration,
    const PathConstraints& constraints, const ArcTailPotential& potential,
    Model& model, const GPArcTailOptions& options={},
    const std::function<void(const GPArcTailResult&)>& retain={}) {
  if(!potential.evaluate || !potential.searchHessians ||
     !(options.maximumProposalDisplacement>0) ||
     !std::isfinite(options.maximumProposalDisplacement) || options.maximumAttempts==0)
    throw std::invalid_argument("Native callbacks and a positive GP arc trust radius are required");
  GPArcTailResult result;
  std::vector<Eigen::VectorXd> observedPoints;
  std::vector<PotentialEvaluation> observedValues;
  auto observe=[&](const std::vector<Eigen::VectorXd>& q){
    auto values=potential.evaluate(q);
    if(values.size()!=q.size())throw std::runtime_error("Native GP arc batch shape differs");
    for(std::size_t j=0;j<q.size();++j)
      if(values[j].gradient.size()!=q[j].size() || !values[j].gradient.allFinite() ||
         !std::isfinite(values[j].energy))throw std::runtime_error("Native GP arc return is nonfinite");
    model.addObservations(q,values);
    observedPoints.insert(observedPoints.end(),q.begin(),q.end());
    observedValues.insert(observedValues.end(),values.begin(),values.end());
    result.nativeEvaluations+=q.size();++result.nativeBatches;
    return values;
  };
  ArcTailPotential owned{observe,potential.searchHessians,potential.physicalHessianActions};
  auto measuredOptions=options.native;measuredOptions.maximumIterations=0;
  auto measure=[&](const auto& q,double t){
    auto state=optimizeArcTail(action,q,t,constraints,owned,measuredOptions);
    result.physicalHessianActions+=state.physicalHessianActionEvaluations;
    return state;
  };
  auto merit=[&](const ArcTailSearchResult& state,double referenceDuration){
    const double force=options.native.requireFullStationarity?state.fullForce:state.conditionalForce;
    return std::hypot(std::hypot(force*state.arcDuration/(referenceDuration*options.native.forceTolerance),
      state.energyResidual/options.native.energyTolerance),
      state.constraintResidual/options.native.constraintTolerance);
  };
  result.native=measure(initial,duration);
  auto publish=[&](){
    result.native.evaluations=result.nativeEvaluations;
    result.native.batchEvaluations=result.nativeBatches;
    result.native.physicalHessianActionEvaluations=result.physicalHessianActions;
    if(retain)retain(result);
  };
  publish();
  for(std::size_t outer=0;outer<options.maximumOuterIterations&&!result.native.converged;++outer){
    result.outerIterations=outer+1;
    double radius=options.maximumProposalDisplacement;
    bool accepted=false;
    for(std::size_t attempt=0;attempt<options.maximumAttempts;++attempt){
      model.refit(observedPoints,observedValues);++result.refits;
      ArcTailPotential surrogate;
      surrogate.evaluate=[&](const auto& q){result.surrogateEvaluations+=q.size();return model.evaluate(q);};
      surrogate.searchHessians=potential.searchHessians;
      auto inner=options.native;inner.maximumIterations=options.innerIterations;
      const auto proposal=optimizeArcTail(action,result.native.path,result.native.arcDuration,
        constraints,surrogate,inner);
      double displacement=0;
      for(std::size_t j=0;j<proposal.path.size();++j)
        displacement=std::max(displacement,(proposal.path[j]-result.native.path[j]).norm());
      const double dt=proposal.arcDuration-result.native.arcDuration;
      if(displacement<=1e-14 && std::abs(dt)<=1e-14)break;
      double fraction=displacement>radius?radius/displacement:1.;
      if(dt!=0)fraction=std::min(fraction,options.native.maximumDurationFraction*
        std::min(result.native.arcDuration,action.period()-result.native.arcDuration)/std::abs(dt));
      auto candidate=result.native.path;
      for(std::size_t j=0;j<candidate.size();++j)
        candidate[j]+=fraction*(proposal.path[j]-candidate[j]);
      auto next=measure(candidate,result.native.arcDuration+fraction*dt);
      if(merit(next,result.native.arcDuration)<merit(result.native,result.native.arcDuration)){
        next.acceptedSteps=result.native.acceptedSteps+1;
        result.native=std::move(next);accepted=true;publish();break;
      }
      ++result.rejectedProposals;radius*=.5;
    }
    if(!accepted){result.native.failure="No native residual decrease from GP fixed-period proposals";publish();return result;}
  }
  if(result.native.converged)result.native.failure.clear();
  else result.native.failure="Maximum GP fixed-period arc iterations reached";
  publish();return result;
}
}
