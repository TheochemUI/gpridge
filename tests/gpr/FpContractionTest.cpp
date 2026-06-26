#include <cmath>

#include <gtest/gtest.h>

// Guards the -ffp-contract=off build pin in meson.build. GCC and Clang
// default to fusing a*b+c into a single FMA whenever the target ISA exposes
// one, and which expressions get fused depends on -march and inlining. That
// build-time choice changes rounding, and the ill-conditioned GP kernel
// solve amplifies an FMA-level difference (~1e-15) into percent-level
// posterior-variance shifts that flip borderline NEB convergence verdicts.
// This TU is compiled with gpr_optim_args, so it observes the same
// contraction setting as the numerics library.
//
// For a = 1 + 2^-30 and b = 1 - 2^-30 the exact product is 1 - 2^-60. With
// two roundings the product rounds to 1.0, so (a*b) + (-1.0) = 0.0. The
// correctly-rounded fused value is 1 - 2^-60 - 1 = -2^-60. The compiled
// expression equals 0.0 exactly when contraction is off; it equals -2^-60
// when a*b+c is fused. On a target with no FMA instruction the expression is
// always two-rounded, so the test can never fail spuriously; on an FMA-
// capable target it fails if fast contraction is reintroduced.
TEST(FpContraction, ExpressionIsNotFused) {
    // volatile reads keep the multiply-add in the generated code (no compile-
    // time folding) and, as the only a*b in the function, leave it free to
    // contract so the build's contraction setting is what decides the result.
    volatile double va = 1.0 + std::ldexp(1.0, -30);  // 1 + 2^-30, exact
    volatile double vb = 1.0 - std::ldexp(1.0, -30);  // 1 - 2^-30, exact
    volatile double vc = -1.0;
    const double a = va;
    const double b = vb;
    const double c = vc;

    const double two_rounding = 0.0;                  // a*b rounds to 1.0
    const double fused = -std::ldexp(1.0, -60);       // correctly-rounded FMA

    // The two evaluations must differ, else the guard is vacuous.
    ASSERT_NE(two_rounding, fused);

    const double expr = a * b + c;
    EXPECT_EQ(expr, two_rounding)
        << "a*b+c was fused (got " << expr << ", expected " << two_rounding
        << "); -ffp-contract=off is not in effect for this translation unit";
}
