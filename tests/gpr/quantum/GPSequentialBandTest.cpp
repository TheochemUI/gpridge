// SPDX-License-Identifier: MIT
#include "GPSequentialBandUpdate.h"
namespace sequentialbandtest {
void run(const Vector& masses) {
    MassMetric metric(masses,geometry(1.1));
    LineIntegralGPModel model(parameters(),configuration(),metric);
    bool refused=false;
    try { model.conditionNativeBatch(std::vector<Vector>(),std::vector<PotentialEvaluation>()); }
    catch(const std::logic_error&) { refused=true; }
    require(refused,"Unfitted native conditioning was accepted");
    std::vector<Vector> training,queries;
    std::vector<PotentialEvaluation> values,native;
    for(int j=0;j<4;++j) {
        const double r=.9+.2*j;
        training.push_back(metric.weighted(geometry(r)));
        values.push_back(measured(r,metric));
    }
    for(int j=0;j<3;++j) {
        const double r=1.+.2*j;
        queries.push_back(metric.weighted(geometry(r)));
        native.push_back(measured(r,metric));
    }
    model.refit(training,values);
    for(int step=0;step<2;++step) {
        const int node=step+1;
        verifyUpdate(model,queries,native[node],node);
        require(model.fittedObservations()==5+step,"Native conditioning loses cumulative measurements");
        const auto count=model.observations();
        const std::vector<Vector> point(1,queries[node]);
        const std::vector<PotentialEvaluation> value(1,native[node]);
        require(model.conditionNativeBatch(point,value),"Repeated measurement failed");
        require(model.observations()==count,"Repeated measurement is counted twice");
    }
}
}
int main() {
    try {
        sequentialbandtest::run(Eigen::VectorXd::Ones(6));
        Eigen::VectorXd masses(6);
        masses.head(3).setConstant(4); masses.tail(3).setConstant(16);
        sequentialbandtest::run(masses);
        return 0;
    } catch(const std::exception& error) {
        std::cerr<<error.what()<<std::endl; return 1;
    }
}
