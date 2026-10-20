// SPDX-License-Identifier: MIT
#pragma once
#include "PotentialPath.h"
#include "JacobiAction.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace gpr::quantum {
// Asgeirsson, Arnaldsson and Jonsson, JCP 148, 102334 (2018), Eqs. 10-22.
// Coordinates, gradients and spring constants use the mass-weighted metric.
struct LineIntegralNEBState {
  std::vector<Eigen::VectorXd> force;
  double abbreviatedAction{}, maximumForce{}, endpointEnergyError{};
};
inline LineIntegralNEBState evaluateLineIntegralNEB(
    const std::vector<Eigen::VectorXd>& q,
    const std::vector<PotentialEvaluation>& values, double energy,
    double spring=1., double contour=10., double hbar=1.) {
  const std::size_t n=q.size();
  if(n<3 || values.size()!=n || q.front().size()<1 || !std::isfinite(energy) ||
     !(spring>0) || !(contour>0) || !(hbar>0) || !std::isfinite(spring) ||
     !std::isfinite(contour) || !std::isfinite(hbar))
    throw std::invalid_argument("Finite LI-NEB parameters and at least three matching images required");
  std::vector<double> xi(n), length(n-1);
  for(std::size_t j=0;j<n;++j) {
    if(q[j].size()!=q.front().size() || values[j].gradient.size()!=q.front().size() ||
       !q[j].allFinite() || !values[j].gradient.allFinite() || !std::isfinite(values[j].energy))
      throw std::invalid_argument("Finite matching mass-coordinate energies and gradients required");
    if(j && j+1<n) {
      if(!(values[j].energy>energy))
        throw std::domain_error("Interior LI-NEB image leaves the forbidden region");
      xi[j]=std::sqrt(2*(values[j].energy-energy))/hbar;
    }
    if(j) {
      length[j-1]=(q[j]-q[j-1]).norm();
      if(!(length[j-1]>0) || !std::isfinite(length[j-1]))
        throw std::domain_error("Distinct finite adjacent LI-NEB images required");
    }
  }
  LineIntegralNEBState out;
  out.force.resize(n);
  for(std::size_t j=0;j+1<n;++j)
    out.abbreviatedAction+=.5*hbar*(xi[j]+xi[j+1])*length[j];
  for(std::size_t j=1;j+1<n;++j) {
    const Eigen::VectorXd left=(q[j]-q[j-1])/length[j-1];
    const Eigen::VectorXd right=(q[j+1]-q[j])/length[j];
    const double lower=values[j-1].energy,current=values[j].energy,upper=values[j+1].energy;
    Eigen::VectorXd tangent;
    if(upper>current && current>lower) tangent=q[j+1]-q[j];
    else if(upper<current && current<lower) tangent=q[j]-q[j-1];
    else {
      // The improved NEB tangent weights raw chords at an extremum.
      const double largest=std::max(std::abs(upper-current),std::abs(lower-current));
      const double smallest=std::min(std::abs(upper-current),std::abs(lower-current));
      if(largest==0) tangent=q[j+1]-q[j-1];
      else if(upper>lower)
        tangent=(q[j+1]-q[j])+(smallest/largest)*(q[j]-q[j-1]);
      else
        tangent=(smallest/largest)*(q[j+1]-q[j])+(q[j]-q[j-1]);
    }
    const double tangentNorm=tangent.norm();
    if(!(tangentNorm>0) || !std::isfinite(tangentNorm))
      throw std::domain_error("A finite nonzero LI-NEB tangent is required");
    tangent/=tangentNorm;
    const Eigen::VectorXd gradient=-.5*(length[j-1]+length[j])/
        (hbar*hbar*xi[j])*values[j].gradient
        -.5*(xi[j]+xi[j-1])*left+.5*(xi[j+1]+xi[j])*right;
    out.force[j]=gradient-gradient.dot(tangent)*tangent+
        spring*(length[j]-length[j-1])*tangent;
  }
  for(const std::size_t j : {std::size_t(0), n-1}) {
    const double norm=values[j].gradient.norm();
    if(!(norm>0)) throw std::domain_error("Turning contour requires a nonzero endpoint gradient");
    const Eigen::VectorXd normal=values[j].gradient/norm;
    const Eigen::VectorXd pull=spring*(q[j==0?1:n-2]-q[j]);
    // Knarr's contour endpoint uses force/|force|, hence this minus sign
    // with the positive energy gradient drives V towards E on either side.
    out.force[j]=pull-pull.dot(normal)*normal-contour*(values[j].energy-energy)*normal;
    out.endpointEnergyError=std::max(out.endpointEnergyError,std::abs(values[j].energy-energy));
  }
  for(const auto& f:out.force) {
    if(!f.allFinite()) throw std::runtime_error("Nonfinite LI-NEB force");
    out.maximumForce=std::max(out.maximumForce,f.norm());
  }
  return out;
}

struct LineIntegralNEBOptions {
  double energy{}, hbar{1}, spring{1}, contour{10};
  double forceTolerance{1e-7}, energyTolerance{1e-9};
  double timeStep{.01}, maximumTimeStep{.1}, maximumStep{.05};
  std::size_t maximumIterations{20000};
};
struct LineIntegralNEBResult {
  std::vector<Eigen::VectorXd> path;
  std::vector<PotentialEvaluation> native;
  LineIntegralNEBState state;
  std::size_t iterations{}, evaluations{}, batchEvaluations{};
  bool converged{};
  std::string failure;
};
using LineIntegralNEBBatch=std::function<std::vector<PotentialEvaluation>(const std::vector<Eigen::VectorXd>&)>;
inline LineIntegralNEBResult optimizeLineIntegralNEB(
    const std::vector<Eigen::VectorXd>& initial, const LineIntegralNEBBatch& potential,
    const LineIntegralNEBOptions& options={},
    const std::function<void(const LineIntegralNEBResult&)>& retain={}) {
  if(!potential || initial.size()<3 || !(options.timeStep>0) ||
     !(options.maximumTimeStep>=options.timeStep) || !(options.maximumStep>0) ||
     !(options.forceTolerance>0) || !(options.energyTolerance>0) ||
     !std::isfinite(options.maximumTimeStep) || !std::isfinite(options.maximumStep) ||
     !std::isfinite(options.forceTolerance) || !std::isfinite(options.energyTolerance))
    throw std::invalid_argument("Finite positive LI-NEB search controls required");
  LineIntegralNEBResult result; result.path=initial;
  auto evaluate=[&](const auto& p) {
    ++result.batchEvaluations; result.evaluations+=p.size(); return potential(p);
  };
  auto state=[&](const auto& p,const auto& v) {
    return evaluateLineIntegralNEB(p,v,options.energy,options.spring,options.contour,options.hbar);
  };
  result.native=evaluate(result.path); result.state=state(result.path,result.native);
  std::vector<Eigen::VectorXd> velocity(initial.size(),Eigen::VectorXd::Zero(initial.front().size()));
  double dt=options.timeStep, alpha=.1;
  std::size_t positive=0;
  for(std::size_t iteration=0;iteration<=options.maximumIterations;++iteration) {
    result.iterations=iteration;
    if(retain) retain(result);
    if(result.state.maximumForce<options.forceTolerance &&
       result.state.endpointEnergyError<options.energyTolerance) {
      result.converged=true;return result;
    }
    if(iteration==options.maximumIterations) break;
    auto trial=result.path;
    std::vector<Eigen::VectorXd> step(initial.size());
    double largest=0;
    for(std::size_t j=0;j<trial.size();++j) {
      step[j]=dt*velocity[j]+.5*dt*dt*result.state.force[j];
      largest=std::max(largest,step[j].norm());
    }
    const double scale=largest>options.maximumStep?options.maximumStep/largest:1.;
    std::vector<PotentialEvaluation> next;
    LineIntegralNEBState nextState;
    bool accepted=false;
    double fraction=scale;
    for(int backtrack=0;backtrack<24;++backtrack) {
      for(std::size_t j=0;j<trial.size();++j) trial[j]=result.path[j]+fraction*step[j];
      next=evaluate(trial);
      try {nextState=state(trial,next);accepted=true;break;}
      catch(const std::domain_error&) {fraction*=.5;}
    }
    if(!accepted) {result.failure="No admissible LI-NEB step in the forbidden region";return result;}
    double power=0, vv=0, ff=0;
    for(std::size_t j=0;j<trial.size();++j) {
      velocity[j]+=.5*dt*(result.state.force[j]+nextState.force[j]);
      power+=velocity[j].dot(nextState.force[j]);
      vv+=velocity[j].squaredNorm();ff+=nextState.force[j].squaredNorm();
    }
    if(power>0 && fraction==scale) {
      ++positive;
      if(ff>0) for(std::size_t j=0;j<trial.size();++j)
        velocity[j]=(1-alpha)*velocity[j]+alpha*std::sqrt(vv/ff)*nextState.force[j];
      if(positive>5) {dt=std::min(dt*1.1,options.maximumTimeStep);alpha*=.99;}
    } else {
      positive=0;dt*=.5;alpha=.1;
      for(auto& v:velocity) v.setZero();
    }
    result.path=std::move(trial);result.native=std::move(next);result.state=std::move(nextState);
    if(!(dt>std::numeric_limits<double>::epsilon())) {
      result.failure="LI-NEB time step underflows";return result;
    }
  }
  result.failure="LI-NEB iteration limit";return result;
}

struct LineIntegralOrbit {
  double abbreviatedAction{}, period{}, temperature{}, euclideanAction{};
  std::vector<Eigen::VectorXd> ring;
};
// Linear-potential links integrate both action and imaginary time exactly.
// The two turning energies are checked, then projected to E within tolerance.
inline LineIntegralOrbit lineIntegralOrbit(const LineIntegralNEBResult& result,
    double energy, std::size_t beads, double hbar=1., double boltzmann=1., double tolerance=1e-8) {
  if(!result.converged || beads<4 || beads%2 || !(hbar>0) || !(boltzmann>0) ||
     !std::isfinite(hbar) || !std::isfinite(boltzmann) || !(tolerance>0) ||
     !std::isfinite(tolerance) || !std::isfinite(energy) ||
     result.path.size()<3 || result.native.size()!=result.path.size())
    throw std::invalid_argument("Qualified LI-NEB path, positive constants and even bead count required");
  auto values=result.native;
  for(auto j:{std::size_t(0),values.size()-1}) {
    if(std::abs(values[j].energy-energy)>tolerance)
      throw std::domain_error("LI-NEB turning energy is not qualified");
    values[j].energy=energy;
  }
  std::vector<double> cumulative{0.};
  LineIntegralOrbit out;
  for(std::size_t j=0;j+1<values.size();++j) {
    const auto link=jacobiSegment(result.path[j],result.path[j+1],values[j],values[j+1],energy);
    cumulative.push_back(cumulative.back()+link.traversalTime);
    out.abbreviatedAction+=2*link.action;
  }
  out.period=2*cumulative.back();out.temperature=hbar/(boltzmann*out.period);
  out.euclideanAction=out.abbreviatedAction+energy*out.period;
  for(std::size_t bead=0;bead<beads;++bead) {
    const double t=out.period*double(std::min(bead,beads-bead))/double(beads);
    std::size_t j=std::upper_bound(cumulative.begin(),cumulative.end(),t)-cumulative.begin()-1;
    j=std::min(j,values.size()-2);
    const double u=std::clamp((t-cumulative[j])/(cumulative[j+1]-cumulative[j]),0.,1.);
    const double a=std::sqrt(values[j].energy-energy), b=std::sqrt(values[j+1].energy-energy);
    const double fraction=u*(2*a+(b-a)*u)/(a+b);
    out.ring.push_back((1-fraction)*result.path[j]+fraction*result.path[j+1]);
  }
  return out;
}
}
