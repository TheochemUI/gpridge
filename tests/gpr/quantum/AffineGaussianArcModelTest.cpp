#include <iostream>

#include "gpr/quantum/AffineGaussianArcModel.h"
using namespace gpr::quantum;
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
int main()
{
    try {
        const Eigen::Index d = 5;
        V masses(d), origin(d);
        masses << 1., 4., 14., 28., 2.;
        origin << 3., 4., 5., 6., 7.;
        const MassMetric metric(masses, origin);
        M well = M::Identity(d, d);
        well(0, 1) = well(1, 0) = .1;
        std::vector<V> points;
        std::vector<PotentialEvaluation> values;
        for (int i = 0; i < 7; ++i) {
            V point(d);
            for (Eigen::Index j = 0; j < d; ++j)
                point[j] = .3 * std::sin((i + 1.) * (j + 2.));
            const V x = metric.physical(point);
            const double phase = x.sum();
            points.push_back(point);
            values.push_back(
                {.5 * point.dot(well * point) + .02 * std::sin(phase),
                 well * point +
                     metric.gradient(V::Constant(d, .02 * std::cos(phase)))});
        }
        AffineGaussianArcOptions options;
        options.initialLength = .8;
        options.minimumLength = .8;
        options.maximumLength = .8;
        options.maximumFitEvaluations = 1;
        AffineGaussianArcModel model(metric, well, options);
        if (model.addObservations(points, values) != 7 ||
            model.addObservations(points, values) != 0 ||
            model.observations() != 7)
            throw std::runtime_error(
                "Native observation ownership is lost or duplicated");
        model.refitLocal(points, values, 7);
        if (model.fitEvaluations() != 1 || model.fittedObservations() != 7 ||
            !model.hyperparametersConverged())
            throw std::runtime_error(
                "Fixed hyperparameters do not preserve the fit budget");
        V point = V::LinSpaced(d, .03, .14),
          direction = V::LinSpaced(d, -.3, .2);
        direction.normalize();
        const auto mean = model.evaluate({point})[0];
        const auto apply = model.prepareHessian(point);
        V curvature;
        if (!apply(direction, curvature))
            throw std::runtime_error("Prepared mass-metric curvature fails");
        const double h = 1e-5;
        const auto plus = model.evaluate({point + h * direction})[0],
                   minus = model.evaluate({point - h * direction})[0];
        const double gradientError =
            std::abs((plus.energy - minus.energy) / (2 * h) -
                     mean.gradient.dot(direction));
        const double curvatureError =
            ((plus.gradient - minus.gradient) / (2 * h) - curvature).norm();
        if (gradientError > 1e-7 || curvatureError > 1e-7)
            throw std::runtime_error(
                "The GP proposal violates physical mass-metric derivatives");
        for (const auto& variance: model.posteriorPointVariance(points))
            if (variance.energy < 0 || variance.cartesianGradientTrace < 0 ||
                variance.massGradientTrace < 0)
                throw std::runtime_error(
                    "Physical proposal variance is negative");
        for (const std::size_t budget:
             {std::size_t{1}, std::size_t{2}, std::size_t{0}}) {
            auto bounded = options;
            bounded.minimumLength = .2;
            bounded.maximumLength = 2.;
            bounded.maximumFitEvaluations = budget;
            AffineGaussianArcModel fitted(metric, well, bounded);
            fitted.refitLocal(points, values, 7);
            if ((budget && fitted.fitEvaluations() > budget) ||
                (!budget && !fitted.hyperparametersConverged()))
                throw std::runtime_error(
                    "Gaussian fit iteration contract fails");
            (void)fitted.evaluate({point});
        }
        M one = M::Zero(1, 3), gradients = M::Ones(1, 3);
        V energy = V::Constant(1, .2);
        const AffineGaussianJet noiseless(one, energy, gradients, .8, 1.3, 0.,
                                          0.);
        const auto exact = noiseless.predict(V::Zero(3));
        if (exact.energyVariance != 0 ||
            exact.gradientVariance.cwiseAbs().maxCoeff() != 0)
            throw std::runtime_error(
                "Owned noiseless energy or force retains posterior variance");
        M duplicate = M::Zero(2, 3), duplicateGradients = M::Ones(2, 3);
        V duplicateEnergy = V::Constant(2, .2);
        const double noise = 1e-12, prior = 1.3,
                     priorGradient = prior / (.8 * .8);
        const AffineGaussianJet repeated(duplicate, duplicateEnergy,
                                         duplicateGradients, .8, prior, noise,
                                         noise);
        const auto repeatedPrediction = repeated.predict(V::Zero(3));
        const double expected = prior * noise / (2 * prior + noise),
                     expectedGradient =
                         priorGradient * noise / (2 * priorGradient + noise);
        if (repeatedPrediction.energyVariance < 0 ||
            repeatedPrediction.gradientVariance.minCoeff() < 0 ||
            std::abs(repeatedPrediction.energyVariance / expected - 1) > .002 ||
            (repeatedPrediction.gradientVariance.array() / expectedGradient - 1)
                    .abs()
                    .maxCoeff() > .002)
            throw std::runtime_error(
                "Repeated noisy observations do not reproduce the analytic "
                "conditional variance");
        std::cout << "mass_metric_gradient_error=" << gradientError
                  << " curvature_error=" << curvatureError
                  << " fitted_sites=" << model.fittedObservations()
                  << " exact_noiseless_variance=" << exact.energyVariance
                  << " repeated_energy_variance="
                  << repeatedPrediction.energyVariance << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
