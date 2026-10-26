// SPDX-License-Identifier: MIT
#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "gpr/quantum/GaussianTwistedRestriction.h"
using namespace gpr::quantum::gaussian;
int main()
{
    try {
        constexpr Eigen::Index n = 5, d = 2, total = n * d;
        const double h = .2;
        std::vector<Segment> links;
        const Matrix l = Matrix::Identity(d, d) / h;
        for (Eigen::Index j = 0; j < n; ++j) {
            Matrix left(d, d), right(d, d);
            left << 2. + .3 * j, .08 * (j + 1), .08 * (j + 1), 3. + .2 * j;
            right << 2.4 + .25 * j, -.04 * (j + 1), -.04 * (j + 1),
                3.2 + .15 * j;
            links.push_back({l + .5 * h * left, l, 2 * std::log(1 / h), h, 1,
                             l + .5 * h * right});
        }
        Matrix normals = Matrix::Zero(total, 2);
        for (Eigen::Index j = 0; j < n; ++j) {
            normals(j * d, 0) = std::sqrt(1. / n);
            normals(j * d + 1, 1) = std::sqrt(1. / n);
        }
        Matrix dense = Matrix::Zero(total, total);
        for (Eigen::Index j = 0; j < n; ++j) {
            const Eigen::Index next = (j + 1) % n;
            dense.block(j * d, j * d, d, d) += links[j].A;
            dense.block(next * d, next * d, d, d) += links[j].rightEndpoint();
            dense.block(j * d, next * d, d, d) -= links[j].L;
            dense.block(next * d, j * d, d, d) -= links[j].L.transpose();
        }
        Eigen::HouseholderQR<Matrix> qr(normals);
        const Matrix basis =
            (qr.householderQ() * Matrix::Identity(total, total))
                .rightCols(total - 2);
        const Matrix restricted = basis.transpose() * dense * basis;
        const Matrix expected =
            basis * restricted.inverse() * basis.transpose();
        const auto diagonal = restrictedTraceInverseDiagonalBlocks(
            links, normals, Matrix::Identity(d, d));
        if (diagonal.blocks.size() != static_cast<std::size_t>(n))
            throw std::runtime_error(
                "Wrong number of restricted inverse diagonal blocks");
        double error = 0, scale = 0;
        for (Eigen::Index j = 0; j < n; ++j) {
            const Matrix reference = expected.block(j * d, j * d, d, d);
            error += (diagonal.blocks[j] - reference).squaredNorm();
            scale += reference.squaredNorm();
        }
        const double relative = std::sqrt(error / scale);
        if (!(relative < 1e-11))
            throw std::runtime_error(
                "Restricted inverse diagonal blocks disagree with dense "
                "projection: " +
                std::to_string(relative));
        std::cout << "restricted_inverse_diagonal_block_relative_error="
                  << relative << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
