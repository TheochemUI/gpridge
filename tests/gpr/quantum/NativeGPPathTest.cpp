// SPDX-License-Identifier: MIT
#include <iostream>

#include "gpr/quantum/NativeGPPath.h"
using namespace gpr::quantum;
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
struct Model {
    std::vector<V> points;
    std::vector<PotentialEvaluation> values;
    std::size_t fits{}, anchors{};
    M h;
    void addObservations(const std::vector<V>& q,
                         const std::vector<PotentialEvaluation>& v)
    {
        points.insert(points.end(), q.begin(), q.end());
        values.insert(values.end(), v.begin(), v.end());
    }
    void refitLocal(const std::vector<V>& q,
                    const std::vector<PotentialEvaluation>&, std::size_t budget)
    {
        ++fits;
        anchors = q.size();
        if (anchors > budget) throw std::runtime_error("fit budget");
    }
    std::vector<PotentialEvaluation> evaluate(const std::vector<V>& q) const
    {
        std::vector<PotentialEvaluation> result;
        result.reserve(q.size());
        for (const auto& point: q)
            result.push_back({.5 * point.squaredNorm(), point});
        return result;
    }
    std::function<bool(const V&, V&)> prepareHessian(const V&)
    {
        return [this](const V& v, V& out) {
            out = h * v;
            return true;
        };
    }
};
struct FitCheckedModel : Model {
    bool fitted{};
    void addObservations(const std::vector<V>& q,
                         const std::vector<PotentialEvaluation>& v)
    {
        Model::addObservations(q, v);
        fitted = false;
    }
    void refitLocal(const std::vector<V>& q,
                    const std::vector<PotentialEvaluation>& v,
                    std::size_t budget)
    {
        Model::refitLocal(q, v, budget);
        fitted = true;
    }
    std::vector<PotentialEvaluation> evaluate(const std::vector<V>& q) const
    {
        if (!fitted) throw std::logic_error("Prediction requires fitting");
        return Model::evaluate(q);
    }
};
int main()
{
    try {
        int checks = 0;
        auto check = [&](bool value) {
            ++checks;
            if (!value)
                throw std::runtime_error("Native GP path check " +
                                         std::to_string(checks));
        };
        V masses(3), origin(3);
        masses << 1, 4, 9;
        origin << .2, -.3, .4;
        MassMetric metric(masses, origin);
        M physical = M::Zero(3, 3);
        physical.diagonal() << -2, 3, 5;
        physical(0, 1) = physical(1, 0) = .4;
        std::size_t nativeCalls = 0, nativeHessians = 0;
        PathPotential native;
        native.evaluate = [&](const V& x) {
            ++nativeCalls;
            return PotentialEvaluation{.5 * x.dot(physical * x),
                                       V(physical * x)};
        };
        native.hessian = [&](const V&) {
            ++nativeHessians;
            return physical;
        };
        Model model;
        model.h = metric.hessian(physical);
        NativeGPPath owner(model, metric, native, 2);
        auto path = owner.potential();
        std::vector<V> x;
        for (int j = 0; j < 5; ++j)
            x.push_back(V::Constant(3, .1 * j));
        const auto values = path.evaluateBatch(x);
        check(nativeCalls == 5 && model.points.size() == 5);
        check(model.fits == 0);
        for (std::size_t j = 0; j < x.size(); ++j) {
            check((model.points[j] - metric.weighted(x[j])).norm() < 1e-14);
            check(
                (model.values[j].gradient - metric.gradient(values[j].gradient))
                    .norm() < 1e-14);
        }
        check((path.searchHessian(x[0]) - physical).norm() < 1e-13);
        check(model.fits == 1 && model.anchors == 2 && nativeHessians == 0);
        check((path.searchHessian(x[4]) - physical).norm() < 1e-13);
        check(model.fits == 1 && owner.searchHessians() == 2);
        check((path.hessian(x[0]) - physical).norm() == 0 &&
              nativeHessians == 1);
        auto surrogate = owner.surrogatePotential();
        const auto callsBeforePrediction = nativeCalls;
        const auto prediction = surrogate.evaluateBatch(x);
        check(nativeCalls == callsBeforePrediction &&
              prediction.size() == x.size() && !surrogate.hessian);
        for (std::size_t j = 0; j < x.size(); ++j) {
            const V q = metric.weighted(x[j]);
            check(std::abs(prediction[j].energy - .5 * q.squaredNorm()) <
                  1e-14);
            check((prediction[j].gradient - metric.roots().cwiseProduct(q))
                      .norm() < 1e-14);
        }
        const auto onePrediction = surrogate.evaluate(x.front());
        check(std::abs(onePrediction.energy -
                       .5 * metric.weighted(x.front()).squaredNorm()) < 1e-14);
        check((surrogate.searchHessian(x.front()) - physical).norm() < 1e-13 &&
              nativeCalls == callsBeforePrediction && nativeHessians == 1);
        path.evaluateBatch({V::Ones(3)});
        path.searchHessian(V::Ones(3));
        check(model.points.size() == 6 && model.fits == 2 &&
              owner.fits() == 2 && nativeCalls == 6);
        Model wrong;
        wrong.h = M::Identity(3, 3);
        NativeGPPath changed(wrong, metric, native, 2);
        auto changedPath = changed.potential();
        const auto measured = changedPath.evaluate(V::Ones(3));
        check((measured.gradient - physical * V::Ones(3)).norm() == 0);
        check((changedPath.hessian(V::Ones(3)) - physical).norm() == 0);
        FitCheckedModel fitChecked;
        fitChecked.h = model.h;
        NativeGPPath lifecycle(fitChecked, metric, native, 2);
        auto observed = lifecycle.potential();
        auto predicted = lifecycle.surrogatePotential();
        check(predicted.evaluateBatch({}).empty() && fitChecked.fits == 0);
        observed.evaluate(x.front());
        const auto initialPrediction = predicted.evaluate(x.front());
        check(fitChecked.fits == 1 && fitChecked.fitted &&
              std::abs(initialPrediction.energy -
                       .5 * metric.weighted(x.front()).squaredNorm()) < 1e-14);
        observed.evaluateBatch({x.back()});
        check(!fitChecked.fitted);
        const auto refittedPrediction = predicted.evaluateBatch(x);
        check(fitChecked.fits == 2 && refittedPrediction.size() == x.size());
        predicted.evaluate(x.front());
        check(fitChecked.fits == 2 && lifecycle.fits() == 2);
        std::cout << checks
                  << " native ownership, mass metric, bounded fitting and "
                     "surrogate prediction and physical Hessian separation "
                     "checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
