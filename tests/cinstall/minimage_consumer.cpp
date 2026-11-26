#include <gpr/auxiliary/MinImage.h>
#include <gpr_optim/DerivativeProvider.h>
#include <minimage.h>

#include <cstdio>

int main()
{
    const char* version = minimage_version();
    if (version == nullptr || version[0] == '\0') return 1;
    const double cell[9] = {};
    gpr::geometry::PairBox box(cell);
    const Eigen::Vector3d p(0.0, 0.0, 0.0);
    const Eigen::Vector3d q(1.0, 0.0, 0.0);
    const double d2 = box.dist2(p, q);
    if (!(d2 > 0.999 && d2 < 1.001)) return 2;
    const auto provider = gpr::derivatives::makeFiniteDifferenceForceProvider(
        [](const Eigen::VectorXd& x, Eigen::VectorXd& f) {
            f = -x;
            return true;
        });
    Eigen::MatrixXd hessian;
    if (!provider.hessian(Eigen::Vector2d(1.0, 2.0), hessian)) return 3;
    std::printf("%s %g\n", version, d2);
    return 0;
}
