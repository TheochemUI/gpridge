#ifdef USE_HIGHWAY

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace gpr {
namespace hwy_kernels {

void accumulate_gradient_blocks_batched_pairtype(
    double* d1_data, double* d2_data, double* d12_data, double* d1pt_data,
    double* d2pt_data, double* d12pt_data, int64_t d_cols, int64_t n1,
    const double* invr1_arr, const double* deriv_x1_arr, const double* invr2,
    const double* deriv2, double c, int64_t n2);

}  // namespace hwy_kernels
}  // namespace gpr

namespace {

void add_reference(double* d1_data, double* d2_data, double* d12_data,
                   double* d1pt_data, double* d2pt_data, double* d12pt_data,
                   const int64_t d_cols, const int64_t n1,
                   const double* invr1_arr, const double* deriv_x1_arr,
                   const double* invr2, const double* deriv2, const double c,
                   const int64_t n2)
{
    for (int64_t n = 0; n < n1; ++n) {
        const double c1 = c * deriv_x1_arr[n];
        for (int64_t m = 0; m < n2; ++m) {
            const int64_t at = n * d_cols + m;
            const double rdiff = invr1_arr[n] - invr2[m];
            const double d1 = c1 * rdiff;
            const double d12 = c1 * deriv2[m];
            const double d2 = (c * (-rdiff)) * deriv2[m];
            if (d1_data != nullptr) d1_data[at] += d1;
            if (d2_data != nullptr) d2_data[at] += d2;
            if (d12_data != nullptr) d12_data[at] += d12;
            if (d1pt_data != nullptr) d1pt_data[at] -= d1;
            if (d2pt_data != nullptr) d2pt_data[at] -= d2;
            if (d12pt_data != nullptr) d12pt_data[at] -= d12;
        }
    }
}

std::vector<double> filled(const int64_t size, const double offset)
{
    std::vector<double> values(static_cast<size_t>(size));
    for (int64_t i = 0; i < size; ++i)
        values[static_cast<size_t>(i)] =
            offset + 0.125 * static_cast<double>(i % 11);
    return values;
}

void expect_near_vectors(const std::vector<double>& actual,
                         const std::vector<double>& expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], 1e-13) << "index " << i;
    }
}

}  // namespace

TEST(GradientHwy, BatchedPairtypeMatchesScalarReference)
{
    const int64_t n1 = 3;
    const int64_t n2 = 13;
    const int64_t d_cols = 17;
    const int64_t size = n1 * d_cols;
    const double c = -3.25;

    const std::vector<double> invr1 = {1.7, 1.1, 0.8};
    const std::vector<double> deriv_x1 = {-0.2, 0.35, 0.9};
    std::vector<double> invr2(static_cast<size_t>(n2));
    std::vector<double> deriv2(static_cast<size_t>(n2));
    for (int64_t i = 0; i < n2; ++i) {
        invr2[static_cast<size_t>(i)] = 0.4 + 0.07 * static_cast<double>(i);
        deriv2[static_cast<size_t>(i)] =
            -0.5 + 0.11 * static_cast<double>(i);
    }

    std::vector<double> d1 = filled(size, 0.1);
    std::vector<double> d2 = filled(size, 0.2);
    std::vector<double> d12 = filled(size, 0.3);
    std::vector<double> d1pt = filled(size, 0.4);
    std::vector<double> d2pt = filled(size, 0.5);
    std::vector<double> d12pt = filled(size, 0.6);
    std::vector<double> ref_d1 = d1;
    std::vector<double> ref_d2 = d2;
    std::vector<double> ref_d12 = d12;
    std::vector<double> ref_d1pt = d1pt;
    std::vector<double> ref_d2pt = d2pt;
    std::vector<double> ref_d12pt = d12pt;

    gpr::hwy_kernels::accumulate_gradient_blocks_batched_pairtype(
        d1.data(), d2.data(), d12.data(), d1pt.data(), d2pt.data(),
        d12pt.data(), d_cols, n1, invr1.data(), deriv_x1.data(), invr2.data(),
        deriv2.data(), c, n2);
    add_reference(ref_d1.data(), ref_d2.data(), ref_d12.data(),
                  ref_d1pt.data(), ref_d2pt.data(), ref_d12pt.data(), d_cols,
                  n1, invr1.data(), deriv_x1.data(), invr2.data(),
                  deriv2.data(), c, n2);

    expect_near_vectors(d1, ref_d1);
    expect_near_vectors(d2, ref_d2);
    expect_near_vectors(d12, ref_d12);
    expect_near_vectors(d1pt, ref_d1pt);
    expect_near_vectors(d2pt, ref_d2pt);
    expect_near_vectors(d12pt, ref_d12pt);
}

TEST(GradientHwy, BatchedPairtypeSupportsPartialFields)
{
    const int64_t n1 = 2;
    const int64_t n2 = 5;
    const int64_t d_cols = 8;
    const int64_t size = n1 * d_cols;
    const double c = -0.75;

    const std::vector<double> invr1 = {0.9, 1.4};
    const std::vector<double> deriv_x1 = {0.25, -0.6};
    const std::vector<double> invr2 = {0.3, 0.45, 0.9, 1.2, 1.8};
    const std::vector<double> deriv2 = {-0.4, -0.1, 0.2, 0.5, 0.7};

    std::vector<double> d1 = filled(size, 1.0);
    std::vector<double> d12pt = filled(size, 2.0);
    std::vector<double> ref_d1 = d1;
    std::vector<double> ref_d12pt = d12pt;

    gpr::hwy_kernels::accumulate_gradient_blocks_batched_pairtype(
        d1.data(), nullptr, nullptr, nullptr, nullptr, d12pt.data(), d_cols,
        n1, invr1.data(), deriv_x1.data(), invr2.data(), deriv2.data(), c, n2);
    add_reference(ref_d1.data(), nullptr, nullptr, nullptr, nullptr,
                  ref_d12pt.data(), d_cols, n1, invr1.data(), deriv_x1.data(),
                  invr2.data(), deriv2.data(), c, n2);

    expect_near_vectors(d1, ref_d1);
    expect_near_vectors(d12pt, ref_d12pt);
}

#endif  // USE_HIGHWAY
