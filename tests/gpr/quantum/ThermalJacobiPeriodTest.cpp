// SPDX-License-Identifier: MIT
#include "gpr/quantum/ThermalJacobiPeriod.h"
#include <iomanip>
#include <iostream>
using namespace gpr::quantum;
using V=Eigen::VectorXd;using M=Eigen::MatrixXd;
int main(){try{
  auto check=[](bool value,const char* text){if(!value)throw std::runtime_error(text);};
  const double hbar=.06465415129579072,period5K=hbar/(8.617333262145177e-5*5.);
  const M well=M::Identity(1,1);
  std::vector<V> q{V::Constant(1,.1),V::Constant(1,.2),V::Constant(1,.4)};
  std::vector<PotentialEvaluation> values{{.005,V::Constant(1,.15)},
    {.02,V::Zero(1)},{-.01,V::Constant(1,-.15)}};
  const HarmonicTurningTail tail(well);
  auto actionAtEnergy=[&](double energy){
    const double t=tail.halfDurationForLogEnergy(q.front(),std::log(energy),hbar);
    const auto harmonic=tail.evaluate(q.front(),t,hbar);
    const auto arc=jacobiArcToTurningContour(q,values,energy);
    return std::pair{2*arc.action+harmonic.abbreviatedAction,2*(arc.traversalTime+t)};
  };
  const double energy=1e-4,step=1e-8;
  const auto center=actionAtEnergy(energy);
  const double derivative=(actionAtEnergy(energy+step).first-actionAtEnergy(energy-step).first)/(2*step);
  check(std::abs(derivative+center.second)<2e-6,"Moving-contour action violates -dW/dE=period");
  for(double period:{20.,period5K,2000.}){
    const auto matched=matchThermalJacobiPeriod(well,q,values,period,hbar);
    check(std::abs(matched.periodResidual)<1e-10*period,"Thermal period equation is not satisfied");
    check(matched.tailHalfDuration>0&&matched.oneWayArcTime>0,"Thermal arc and dwell times must be positive");
    check(matched.outerTurningPoint[0]>.2&&matched.outerTurningPoint[0]<.4,"Outer contour must lie on the measured descending chord");
    check(matched.cutMomentumResidual<1e-14,"The full cut momentum must match the harmonic tail");
    check(matched.matchingEnergyError<1e-16,"The tail must retain its native cut mismatch diagnostic");
    check(std::isfinite(matched.canonicalAction)&&std::isfinite(matched.logEnergy),"Thermal action or log energy is nonfinite");
    check(std::abs(matched.canonicalAction-matched.abbreviatedAction-period*matched.energy)<1e-15,
      "Canonical action must retain the thermal Legendre term");
    if(period==2000.)check(matched.energy==0&&matched.logEnergy<-745,"Log tail energy must survive floating-point underflow");
    if(period==period5K)std::cout<<std::setprecision(17)<<"temperature_K=5 period="<<matched.period
      <<" period_residual="<<matched.periodResidual<<" log_energy_eV="<<matched.logEnergy
      <<" action="<<matched.canonicalAction<<" spatial_nodes="<<q.size()<<" dwell_force_nodes=0\n";
  }
  bool rejected=false;
  try{(void)matchThermalJacobiPeriod(well,q,values,1.,hbar);}catch(const std::domain_error&){rejected=true;}
  check(rejected,"An unbracketed thermal branch must be refused");
  return 0;
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}}
