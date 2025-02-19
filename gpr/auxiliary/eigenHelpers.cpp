#include "eigenHelpers.hpp"

namespace aux::eigen {

Eigen::VectorXd pairwise_distances(const Eigen::MatrixXd& points)
{
    int n = points.rows();
    int num_distances = n * (n - 1) / 2;  // Number of unique distances
    Eigen::VectorXd distances(num_distances);

    int k = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            distances(k++) = (points.row(i) - points.row(j)).norm();
        }
    }
    return distances;
}

Eigen::MatrixXd obs_pairwise_distances(const gpr::Observation& image1)
{
    Eigen::MatrixXd distances(image1.R.getNumRows(), image1.R.getNumCols() / 2);
    Eigen::MatrixXd pts = image1.R.extractEigenMatrix();
    int num_points = image1.R.getNumCols() / 3;
    for (int i = 0; i < image1.R.getNumRows(); ++i) {
        Eigen::MatrixXd frame = pts.row(i).reshaped(num_points, 3);
        distances.row(i) = pairwise_distances(frame);
    }
    return distances;
}

}  // namespace aux::eigen
