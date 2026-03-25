// SPDX-License-Identifier: MIT
// Profile precision matrix (K^{-1}) block sparsity for the SexpatCF kernel
// on the CuH2 system.

#include <Eigen/Dense>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

#include "gpr/auxiliary/ProblemSetUp.h"
#include "gpr/linalg/Backend.h"
#include "gpr/ml/GaussianProcessRegression.h"
#include "managers/io/FileManager.h"
#include "structures/Structures.h"

int main()
{
    gpr::io::FileManager io_manager;

    // Load CuH2 test data (same setup as GaussianProcessRegressionTest)
    gpr::EigenMatrix x1;
    Eigen::VectorXd x1_ind;
    gpr::AtomsConfiguration conf_info;
    gpr::FieldMatrixd tmp_vec;
    gpr::EigenMatrix tmp_matrix;

    x1.resize(14, 6);
    x1_ind.resize(14);
    conf_info.atoms_froz_active.positions.resize(1, 26 * 3);
    conf_info.atoms_froz_active.type.resize(1, 26);
    conf_info.atoms_mov.type.resize(1, 2);
    conf_info.pairtype.resize(2, 2);

    tmp_vec.resize(14, 7);
    io_manager.readFromPlainFile("tests/reference/gpr/ml/InputX1.dat", tmp_vec);
    tmp_matrix = tmp_vec;
    x1 = tmp_matrix.block(0, 0, 14, 6);
    x1_ind = tmp_matrix.col(6);

    io_manager.readFromPlainFile(
        "tests/reference/gpr/ml/ConfigurationFrozen.dat",
        conf_info.atoms_froz_active.positions);

    conf_info.atoms_mov.type.setConstant(0);
    conf_info.atoms_froz_active.type.setConstant(1);
    conf_info.pairtype(0, 0) = 0;
    conf_info.pairtype(0, 1) = 1;
    conf_info.pairtype(1, 0) = 1;
    conf_info.pairtype(1, 1) = EMPTY;
    conf_info.n_pt = 2;

    // Set up GP
    gpr::GaussianProcessRegression gpr_model;
    gpr::InputParameters params;
    params.jitter_sigma2.value = 1e-6;
    params.sigma2.value = 1e-6;
    params.magnSigma2.value = 10.0;
    params.max_iter.value = 100;
    params.report_level.value = 0;
    params.optimization_alg.value = "SCG_opt";
    gpr_model.initialize(params, conf_info);

    // Set lengthscales
    gpr_model.getSexpAtCovarianceFunction().getLengthScaleRef().resize(1, 2);
    *(gpr_model.getSexpAtCovarianceFunction().getLengthScaleRef().data()) = 1.0;
    *(gpr_model.getSexpAtCovarianceFunction().getLengthScaleRef().data() + 1) = 0.5;
    gpr_model.getSexpAtCovarianceFunction().setMagnSigma2(10.0);

    // Build the training covariance matrix
    gpr::EigenMatrix K;
    gpr_model.evaluateTrainingCovarianceMatrix(x1, x1_ind, K);

    int n = K.rows();
    std::cout << "=== Precision Matrix Sparsity Profile ===" << std::endl;
    std::cout << "System: CuH2 (2 moving + 26 frozen Cu)" << std::endl;
    std::cout << "Matrix dimension: " << n << " x " << n << std::endl;
    std::cout << std::endl;

    // Cholesky decomposition
    gpr::EigenMatrix L;
    bool ok = gpr::linalg::cholesky(K, L);
    if (!ok) {
        std::cerr << "Cholesky failed!" << std::endl;
        return 1;
    }

    // Compute K^{-1}
    gpr::EigenMatrix K_inv = gpr::linalg::cholesky_inverse(L);

    // Analyze K sparsity
    std::cout << "--- Covariance Matrix K ---" << std::endl;
    double K_max = K.cwiseAbs().maxCoeff();
    for (double threshold : {1e-2, 1e-4, 1e-6, 1e-8, 1e-10}) {
        int nnz = 0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                if (std::abs(K(i, j)) > threshold * K_max) ++nnz;
        double fill = static_cast<double>(nnz) / (n * n) * 100.0;
        std::cout << "  |K_ij| > " << threshold << " * max: "
                  << std::fixed << std::setprecision(1) << fill
                  << "% fill (" << nnz << "/" << n*n << ")" << std::endl;
    }

    // Analyze K^{-1} sparsity
    std::cout << std::endl << "--- Precision Matrix K^{-1} ---" << std::endl;
    double Kinv_max = K_inv.cwiseAbs().maxCoeff();
    for (double threshold : {1e-1, 1e-2, 1e-4, 1e-6, 1e-8}) {
        int nnz = 0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                if (std::abs(K_inv(i, j)) > threshold * Kinv_max) ++nnz;
        double fill = static_cast<double>(nnz) / (n * n) * 100.0;
        std::cout << "  |K^{-1}_ij| > " << threshold << " * max: "
                  << std::fixed << std::setprecision(1) << fill
                  << "% fill (" << nnz << "/" << n*n << ")" << std::endl;
    }

    // Determine block structure from ind_Ddim
    // Count unique derivative dimensions
    std::vector<double> unique_dims;
    for (int i = 0; i < x1_ind.size(); ++i) {
        bool found = false;
        for (auto v : unique_dims)
            if (std::abs(v - x1_ind(i)) < 1e-10) { found = true; break; }
        if (!found) unique_dims.push_back(x1_ind(i));
    }
    int n_dims = static_cast<int>(unique_dims.size());
    int n_obs_per_dim = 0;
    for (int i = 0; i < x1_ind.size(); ++i)
        if (std::abs(x1_ind(i) - unique_dims[0]) < 1e-10) ++n_obs_per_dim;

    std::cout << std::endl << "--- Block Structure ---" << std::endl;
    std::cout << "Derivative dimensions: " << n_dims << std::endl;
    std::cout << "Observations per dim: " << n_obs_per_dim << std::endl;
    std::cout << "Natural block size: " << n_dims << " x " << n_dims << std::endl;

    // Block sparsity: compute Frobenius norm of each n_dims x n_dims block
    int n_blocks_per_side = n_obs_per_dim;
    int n_blocks = n_blocks_per_side * n_blocks_per_side;
    double max_block_norm = 0;
    std::vector<double> block_norms;

    for (int bi = 0; bi < n_blocks_per_side; ++bi) {
        for (int bj = 0; bj < n_blocks_per_side; ++bj) {
            double frobnorm_sq = 0;
            for (int di = 0; di < n_dims; ++di) {
                for (int dj = 0; dj < n_dims; ++dj) {
                    int row = bi + di * n_obs_per_dim;
                    int col = bj + dj * n_obs_per_dim;
                    if (row < n && col < n) {
                        double v = K_inv(row, col);
                        frobnorm_sq += v * v;
                    }
                }
            }
            double frobnorm = std::sqrt(frobnorm_sq);
            block_norms.push_back(frobnorm);
            if (frobnorm > max_block_norm) max_block_norm = frobnorm;
        }
    }

    std::cout << std::endl << "--- Block Sparsity of K^{-1} ---" << std::endl;
    for (double threshold : {1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8}) {
        int nnz_blocks = 0;
        for (auto norm : block_norms)
            if (norm > threshold * max_block_norm) ++nnz_blocks;
        double fill = static_cast<double>(nnz_blocks) / n_blocks * 100.0;
        std::cout << "  Block Frob > " << threshold << " * max: "
                  << std::fixed << std::setprecision(1) << fill
                  << "% fill (" << nnz_blocks << "/" << n_blocks << ")" << std::endl;
    }

    // Eigenvalue spectrum
    std::cout << std::endl << "--- Eigenvalue Spectrum ---" << std::endl;
    Eigen::SelfAdjointEigenSolver<gpr::EigenMatrix> es(K);
    auto evals = es.eigenvalues();
    std::cout << "  min eigenvalue: " << std::scientific << evals(0) << std::endl;
    std::cout << "  max eigenvalue: " << evals(n-1) << std::endl;
    std::cout << "  condition number: " << std::fixed << std::setprecision(1)
              << evals(n-1) / evals(0) << std::endl;
    std::cout << "  eigenvalues: " << std::scientific;
    for (int i = 0; i < std::min(n, 10); ++i)
        std::cout << evals(i) << " ";
    if (n > 10) std::cout << "...";
    std::cout << std::endl;

    return 0;
}
