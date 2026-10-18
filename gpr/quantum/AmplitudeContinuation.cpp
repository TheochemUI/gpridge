// SPDX-License-Identifier: MIT
#include "AmplitudeContinuation.h"
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace gpr::quantum {
AmplitudeContinuationResult continuePotentialPathAmplitude(
    const std::vector<Eigen::VectorXd>& initial, const MassMetric& metric,
    const PathPotential& potential, const AffinePathBoundary& boundary,
    const PathConstraints& constraints, const AmplitudeContinuationOptions& options)
{
    const Eigen::Index column=options.amplitudeColumn==-1
        ?constraints.target.size()-1:options.amplitudeColumn;
    if(column<0||column>=constraints.target.size()||options.maximumSamples<2||
       !(options.lowerFactor>0)||!(options.upperFactor>options.lowerFactor)||
       !std::isfinite(options.lowerFactor)||!std::isfinite(options.upperFactor)||
       !(constraints.target[column]>0)||!std::isfinite(constraints.target[column]))
        throw std::invalid_argument("Positive amplitude scale, ordered factors and at least two samples required");
    AmplitudeContinuationResult result;
    result.samples.reserve(options.maximumSamples);
    auto current=constraints;
    auto warm=initial;
    auto pathOptions=options.path;
    pathOptions.requireFullStationarity=false;
    auto sample=[&](double coordinate) {
        if(!(coordinate>0)||!std::isfinite(coordinate))
            throw std::overflow_error("Amplitude coordinate is not finite and positive");
        current.target[column]=coordinate;
        auto path=optimizePotentialPath(warm,metric,potential,boundary,current,pathOptions);
        warm=path.path;
        AmplitudeSample value;
        value.coordinate=coordinate;
        if(path.conditionalStationarityQualified&&path.normalForces.size()>column)
            value.forceOverCoordinate=path.normalForces[column]/coordinate;
        value.path=std::move(path);
        result.samples.push_back(std::move(value));
        const auto index=result.samples.size()-1;
        if(result.samples[index].path.fullGradient.size()==initial.size()&&
           (result.samples[result.selected].path.fullGradient.size()!=initial.size()||
            result.samples[index].path.fullForce<result.samples[result.selected].path.fullForce))
            result.selected=index;
        if(!result.samples[index].forceOverCoordinate||
           !std::isfinite(*result.samples[index].forceOverCoordinate))
            result.failure="Conditional amplitude path misses its stationarity criterion: "+result.samples[index].path.failure;
        return index;
    };
    const double scale=constraints.target[column];
    auto lower=sample(scale*options.lowerFactor);
    if(!result.failure.empty())return result;
    auto upper=sample(scale*options.upperFactor);
    if(!result.failure.empty())return result;
    auto force=[&](std::size_t index) {return *result.samples[index].forceOverCoordinate;};
    auto qualified=[&](std::size_t index) {
        return result.samples[index].path.fullStationarityQualified&&
               result.samples[index].path.conditionalStationarityQualified;
    };
    while(!(force(lower)<=0&&force(upper)>=0)&&result.samples.size()<options.maximumSamples) {
        if(force(upper)<0||(force(upper)==0&&force(lower)>0)) {
            lower=upper;
            upper=sample(2*result.samples[upper].coordinate);
        } else {
            upper=lower;
            lower=sample(.5*result.samples[lower].coordinate);
        }
        if(!result.failure.empty())return result;
    }
    result.bracketed=force(lower)<=0&&force(upper)>=0;
    if(!result.bracketed) {
        result.failure="Potential amplitude forces do not bracket an ascending positive root";
        return result;
    }
    for(auto index:{lower,upper})if(qualified(index)) {
        result.selected=index;result.converged=true;return result;
    }
    double leftWeight=1,rightWeight=1;
    int retainedSide=0;
    while(result.samples.size()<options.maximumSamples) {
        const double left=result.samples[lower].coordinate,right=result.samples[upper].coordinate;
        const double x0=left*left,x1=right*right;
        const double f0=leftWeight*force(lower),f1=rightWeight*force(upper);
        double x=(x0*f1-x1*f0)/(f1-f0);
        if(!std::isfinite(x)||!(x>x0&&x<x1))x=std::midpoint(x0,x1);
        double coordinate=std::sqrt(x);
        if(!(coordinate>left&&coordinate<right))coordinate=std::midpoint(left,right);
        if(!(coordinate>left&&coordinate<right)) {
            result.failure="Positive amplitude bracket reaches floating-point resolution";
            return result;
        }
        const auto index=sample(coordinate);
        if(!result.failure.empty())return result;
        if(qualified(index)) {
            result.selected=index;result.converged=true;return result;
        }
        if(force(index)<0) {
            lower=index;leftWeight=1;
            rightWeight=retainedSide==-1?.5*rightWeight:1;
            retainedSide=-1;
        } else {
            upper=index;rightWeight=1;
            leftWeight=retainedSide==1?.5*leftWeight:1;
            retainedSide=1;
        }
    }
    result.failure="Amplitude continuation does not meet full stationarity within its sample count";
    return result;
}
} // namespace gpr::quantum
