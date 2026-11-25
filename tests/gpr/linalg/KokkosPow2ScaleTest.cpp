// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "../../../gpr/linalg/KokkosDeviceOps.h"
#include "../../../gpr/linalg/KokkosPow2Scale.h"

namespace {

namespace pow2 = gpr::linalg::detail::pow2;

template <class T>
bool same_bits(T a, T b)
{
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}

template <class T>
std::vector<T> edge_values()
{
    using L = std::numeric_limits<T>;
    std::vector<T> v = {
        T(0),         T(1),          T(3),          T(0.1),
        T(1) / T(3),  L::min(),      L::max(),      L::denorm_min(),
        L::epsilon(), L::infinity(), L::quiet_NaN()};
    v.push_back(std::nextafter(L::min(), T(0)));
    v.push_back(std::nextafter(L::min(), T(1)));
    v.push_back(std::nextafter(L::max(), T(0)));
    v.push_back(T(3) * L::denorm_min());
    v.push_back(T(5) * L::denorm_min());
    for (int e = L::min_exponent - L::digits; e < L::max_exponent; ++e) {
        const T p = std::ldexp(T(1), e);
        v.push_back(p);
        v.push_back(std::nextafter(p, T(0)));
        v.push_back(std::nextafter(p, L::infinity()));
        v.push_back(T(1.5) * p);
        v.push_back(std::nextafter(T(1.5) * p, L::infinity()));
    }
    const std::size_t count = v.size();
    for (std::size_t i = 0; i < count; ++i)
        v.push_back(-v[i]);
    return v;
}

template <class T>
std::vector<int> shifts()
{
    using L = std::numeric_limits<T>;
    const int span = L::max_exponent - L::min_exponent + 2 * L::digits;
    std::vector<int> n = {0,
                          1,
                          -1,
                          2,
                          -2,
                          std::numeric_limits<int>::max(),
                          std::numeric_limits<int>::min(),
                          std::numeric_limits<int>::max() - 1,
                          std::numeric_limits<int>::min() + 1,
                          L::digits,
                          -L::digits,
                          L::digits + 1,
                          -L::digits - 1,
                          L::max_exponent,
                          -L::max_exponent,
                          L::min_exponent,
                          1 - L::min_exponent,
                          span,
                          -span,
                          span + 1,
                          -span - 1};
    for (int k = -span - 3; k <= span + 3; k += 7)
        n.push_back(k);
    return n;
}

template <class T>
void expect_matches_std()
{
    const std::vector<T> xs = edge_values<T>();
    for (const T x: xs) {
        const int expected = std::ilogb(x);
        EXPECT_EQ(pow2::portable_ilogb(x), expected) << x;
        EXPECT_EQ(pow2::ilogb(x), expected) << x;
    }
    const std::vector<int> ns = shifts<T>();
    for (const T x: xs) {
        for (const int n: ns) {
            const T expected = std::scalbn(x, n);
            const T got = pow2::portable_scalbn(x, n);
            if (std::isnan(expected)) {
                EXPECT_TRUE(std::isnan(got)) << x << " " << n;
            } else {
                EXPECT_TRUE(same_bits(got, expected))
                    << x << " scaled by " << n << ": " << got << " vs "
                    << expected;
            }
            if (std::isnan(expected)) {
                EXPECT_TRUE(std::isnan(pow2::scalbn(x, n)));
            } else {
                EXPECT_TRUE(same_bits(pow2::scalbn(x, n), expected))
                    << x << " " << n;
            }
        }
    }
}

TEST(KokkosPow2Scale, DoubleMatchesStd)
{
    expect_matches_std<double>();
}

TEST(KokkosPow2Scale, FloatMatchesStd)
{
    expect_matches_std<float>();
}

TEST(KokkosPow2Scale, IlogbSpecialValues)
{
    EXPECT_EQ(pow2::portable_ilogb(0.0), FP_ILOGB0);
    EXPECT_EQ(pow2::portable_ilogb(-0.0), FP_ILOGB0);
    EXPECT_EQ(pow2::portable_ilogb(std::numeric_limits<double>::infinity()),
              std::numeric_limits<int>::max());
    EXPECT_EQ(pow2::portable_ilogb(-std::numeric_limits<double>::infinity()),
              std::numeric_limits<int>::max());
    EXPECT_EQ(pow2::portable_ilogb(std::numeric_limits<double>::quiet_NaN()),
              FP_ILOGBNAN);
    EXPECT_EQ(pow2::portable_ilogb(std::numeric_limits<double>::denorm_min()),
              -1074);
    EXPECT_EQ(pow2::portable_ilogb(std::numeric_limits<double>::min()), -1022);
    EXPECT_EQ(pow2::portable_ilogb(1.0), 0);
    EXPECT_EQ(pow2::portable_ilogb(0.75), -1);
    EXPECT_EQ(pow2::portable_ilogb(std::numeric_limits<double>::max()), 1023);
}

TEST(KokkosPow2Scale, ScalbnPowersOfTwoAreExact)
{
    for (int e = -1074; e <= 1023; ++e) {
        EXPECT_TRUE(
            same_bits(pow2::portable_scalbn(1.0, e), std::ldexp(1.0, e)))
            << e;
        EXPECT_EQ(pow2::portable_ilogb(pow2::portable_scalbn(1.0, e)), e);
    }
    EXPECT_EQ(pow2::portable_scalbn(1.0, 1024),
              std::numeric_limits<double>::infinity());
    EXPECT_EQ(pow2::portable_scalbn(1.0, -1075), 0.0);
    EXPECT_EQ(pow2::portable_scalbn(-1.0, -1075), -0.0);
    EXPECT_TRUE(std::signbit(pow2::portable_scalbn(-1.0, -1075)));
}

TEST(KokkosPow2Scale, ScalbnRoundsSubnormalTiesToEven)
{
    const double tiny = std::numeric_limits<double>::denorm_min();
    // Ties go to the even neighbour; just above a tie rounds up.
    EXPECT_TRUE(same_bits(pow2::portable_scalbn(0.5, -1074), 0.0));
    EXPECT_TRUE(same_bits(pow2::portable_scalbn(1.5, -1074), 2 * tiny));
    EXPECT_TRUE(same_bits(pow2::portable_scalbn(2.5, -1074), 2 * tiny));
    EXPECT_TRUE(same_bits(pow2::portable_scalbn(3.5, -1074), 4 * tiny));
    EXPECT_TRUE(
        same_bits(pow2::portable_scalbn(0.5 + 0x1p-52, -1074), 1 * tiny));
    EXPECT_TRUE(same_bits(pow2::portable_scalbn(-1.5, -1074), -2 * tiny));
    for (const double x: {0.5, 1.5, 2.5, 3.5, 0.5 + 0x1p-52, 1.0 + 0x1p-52})
        EXPECT_TRUE(
            same_bits(pow2::portable_scalbn(x, -1074), std::scalbn(x, -1074)))
            << x;
}

// A device lambda may not be declared inside a member function with private
// access, which the body of a TEST is; nvcc rejects it. The loop therefore
// lives in a free function.
void device_ilogb_scalbn(const Kokkos::View<double*>& dx,
                         const Kokkos::View<int*>& dn,
                         const Kokkos::View<int*>& dlog,
                         const Kokkos::View<double*>& dscaled)
{
    const std::size_t count = dx.extent(0);
    const std::size_t shift_count = dn.extent(0);
    Kokkos::parallel_for(
        "pow2 test", Kokkos::RangePolicy<>(0, count),
        KOKKOS_LAMBDA(const std::size_t i) {
            dlog(i) = pow2::ilogb(dx(i));
            for (std::size_t k = 0; k < shift_count; ++k)
                dscaled(i * shift_count + k) = pow2::scalbn(dx(i), dn(k));
        });
    Kokkos::fence();
}

TEST(KokkosPow2Scale, DeviceMatchesHost)
{
    gpr::linalg::detail::ensure_kokkos();
    const std::vector<double> xs = edge_values<double>();
    const std::vector<int> ns = shifts<double>();
    const std::size_t count = xs.size();
    Kokkos::View<double*, Kokkos::HostSpace> hx("pow2 test inputs", count);
    for (std::size_t i = 0; i < count; ++i)
        hx(i) = xs[i];
    Kokkos::View<double*> dx("pow2 test device inputs", count);
    Kokkos::deep_copy(dx, hx);
    Kokkos::View<int*> dlog("pow2 test device ilogb", count);
    Kokkos::View<double*> dscaled("pow2 test device scalbn", count * ns.size());
    Kokkos::View<int*, Kokkos::HostSpace> hn("pow2 test shifts", ns.size());
    for (std::size_t k = 0; k < ns.size(); ++k)
        hn(k) = ns[k];
    Kokkos::View<int*> dn("pow2 test device shifts", ns.size());
    Kokkos::deep_copy(dn, hn);
    const std::size_t shift_count = ns.size();
    device_ilogb_scalbn(dx, dn, dlog, dscaled);
    auto hlog = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, dlog);
    auto hscaled =
        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, dscaled);
    for (std::size_t i = 0; i < count; ++i) {
        EXPECT_EQ(hlog(i), std::ilogb(xs[i])) << xs[i];
        for (std::size_t k = 0; k < shift_count; ++k) {
            const double expected = std::scalbn(xs[i], ns[k]);
            if (std::isnan(expected))
                EXPECT_TRUE(std::isnan(hscaled(i * shift_count + k)));
            else
                EXPECT_TRUE(same_bits(hscaled(i * shift_count + k), expected))
                    << xs[i] << " " << ns[k];
        }
    }
}

}  // namespace
