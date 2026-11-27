// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
//
// Half-ulp gate for the three compensated predict paths.
//
// predict: PredictProduct::addProduct. Classic Sexpat alpha-K energy and
//          the force prefactor, and the cutoff alpha-K force.
// stored:  evaluateStoredProduct in ProductMode::Compensated. Cutoff
//          Sexpat energy, and each column of eigen KK'*a.
// kka:     contractPredictionMatrix. One evaluateStoredProduct per column
//          with a shared coefficient vector, the eigen KK'*a loop.
// neumaier: CompensatedSum::addProduct. Same TwoProductFMA split, then a
//          Neumaier sum. It keeps -2^-104. On ozaki-window-inexact,
//          alternating-64, and alternating-96 it leaves the certified cell.
//
// within_half_ulp is |value - scheme| <= half an ulp of scheme, with the
// gap measured in long double. Hard rows require predict, stored, and kka
// inside that bound where schemeIIProductRaw equals ExactSum::value().
// MPFR at 4096 bits, ties to even, is the same check when GPR_HAS_MPFR.
//
// overflow-cancel is a hard row. fl(2^1023*2^1023) overflows, and the exact
// sum is the binary64 value 2^-1074. predict, stored, and kka match it.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(GPR_HAS_MPFR)
#include <mpfr.h>
#endif

#include "gpr/linalg/CompensatedSum.h"
#include "gpr/linalg/ExactSum.h"
#include "gpr/linalg/OzakiSchemeII.h"

namespace gpr::linalg {
// This unit links the product kernels without the factor team. The team
// predicate declines a second fork, so the gate stays on one thread.
bool teamParallelPays(double)
{
    return false;
}
}  // namespace gpr::linalg

namespace {

using gpr::linalg::CompensatedSum;
using gpr::linalg::ExactSum;
using gpr::linalg::PredictProduct;
using gpr::linalg::ProductMode;

enum class Role { Hard, Limit };

struct Case {
    const char* id;
    const char* note;
    Role role;
    std::vector<double> left;
    std::vector<double> right;
};

std::uint64_t bitsOf(double value)
{
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

bool sameBits(double left, double right)
{
    if (std::isnan(left) && std::isnan(right)) return true;
    return bitsOf(left) == bitsOf(right);
}

// Spacing of finite |x| toward +infinity. Zero uses the minimum subnormal.
double ulpOf(double value)
{
    const double magnitude = std::fabs(value);
    if (magnitude == 0.0) return std::numeric_limits<double>::denorm_min();
    return std::nextafter(magnitude, std::numeric_limits<double>::infinity()) -
           magnitude;
}

bool withinHalfUlp(double got, double scheme)
{
    if (std::isnan(got) && std::isnan(scheme)) return true;
    if (!std::isfinite(got) || !std::isfinite(scheme)) return false;
    if (sameBits(got, scheme)) return true;
    const long double gap = std::abs(static_cast<long double>(got) -
                                     static_cast<long double>(scheme));
    const long double half = 0.5L * static_cast<long double>(ulpOf(scheme));
    return gap <= half;
}

std::string hexFloat(double value)
{
    if (std::isnan(value)) return "nan";
    std::ostringstream out;
    out << std::hexfloat << value;
    return out.str();
}

double droppedResidual(const double* left, const double* right, int length)
{
    CompensatedSum sum;
    for (int i = 0; i < length; ++i)
        sum.add(left[i] * right[i]);
    return sum.value();
}

double neumaierResidual(const double* left, const double* right, int length)
{
    CompensatedSum sum;
    for (int i = 0; i < length; ++i)
        sum.addProduct(left[i], right[i]);
    return sum.value();
}

double keptResidual(const double* left, const double* right, int length)
{
    ExactSum sum;
    for (int i = 0; i < length; ++i)
        sum.addProduct(left[i], right[i]);
    return sum.value();
}

double livePredict(const double* left, const double* right, int length)
{
    PredictProduct product(ProductMode::Compensated);
    for (int i = 0; i < length; ++i)
        product.addProduct(left[i], right[i]);
    return product.value();
}

double storedProduct(const double* left, const double* right, int length)
{
    if (length <= 0) return 0.0;
    return gpr::linalg::evaluateStoredProduct(left, right, length,
                                              ProductMode::Compensated);
}

// Eigen KK'*a shape: one column, shared coefficient vector.
double kkaProduct(const double* column, const double* coefficients, int length)
{
    if (length <= 0) return 0.0;
    double out = 0.0;
    gpr::linalg::contractPredictionMatrix(column, length, 1, coefficients, &out,
                                          ProductMode::Compensated);
    return out;
}

double exactDot(const double* left, const double* right, int length)
{
    ExactSum sum;
    for (int i = 0; i < length; ++i)
        sum.addProduct(left[i], right[i]);
    return sum.value();
}

double wideDot(const double* left, const double* right, int length)
{
    __float128 sum = 0;
    for (int i = 0; i < length; ++i)
        sum += static_cast<__float128>(left[i]) *
               static_cast<__float128>(right[i]);
    return static_cast<double>(sum);
}

#if defined(GPR_HAS_MPFR)
// Binary64 products are exact in 106 significand bits. 4096 bits also
// covers the overflow-cancellation span from 2^2046 down to 2^-1074.
double mpfrRoundedDot(const double* left, const double* right, int length)
{
    constexpr mpfr_prec_t kBits = 4096;
    mpfr_t sum;
    mpfr_t factor_a;
    mpfr_t factor_b;
    mpfr_t product;
    mpfr_init2(sum, kBits);
    mpfr_init2(factor_a, 53);
    mpfr_init2(factor_b, 53);
    mpfr_init2(product, kBits);
    mpfr_set_zero(sum, 1);
    for (int i = 0; i < length; ++i) {
        mpfr_set_d(factor_a, left[i], MPFR_RNDN);
        mpfr_set_d(factor_b, right[i], MPFR_RNDN);
        mpfr_mul(product, factor_a, factor_b, MPFR_RNDN);
        mpfr_add(sum, sum, product, MPFR_RNDN);
    }
    const double rounded = mpfr_get_d(sum, MPFR_RNDN);
    mpfr_clear(sum);
    mpfr_clear(factor_a);
    mpfr_clear(factor_b);
    mpfr_clear(product);
    return rounded;
}
#endif

double leftFold(const double* left, const double* right, int length)
{
    if (length <= 0) return 0.0;
    double native = left[0] * right[0];
    for (int i = 1; i < length; ++i)
        native += left[i] * right[i];
    return native;
}

void alternatingPi(int length, std::vector<double>& left,
                   std::vector<double>& right)
{
    const double pi = std::acos(-1.0);
    const double e = std::exp(1.0);
    left.assign(static_cast<size_t>(length), 0.0);
    right.assign(static_cast<size_t>(length), 0.0);
    const int pairs = (length - 2) / 2;
    int term = 0;
    for (int pair = 0; pair < pairs; ++pair) {
        left[static_cast<size_t>(term)] = pi * 1.0e8;
        right[static_cast<size_t>(term)] = e;
        ++term;
        left[static_cast<size_t>(term)] = -pi * 1.0e8;
        right[static_cast<size_t>(term)] = e;
        ++term;
    }
    left[static_cast<size_t>(length - 2)] = 1.0;
    right[static_cast<size_t>(length - 2)] = 1.0e-12;
    left[static_cast<size_t>(length - 1)] = 1.0;
    right[static_cast<size_t>(length - 1)] = 1.0e-12;
}

Case makeCase(const char* id, const char* note, Role role,
              std::initializer_list<double> left,
              std::initializer_list<double> right)
{
    return Case{id, note, role, {left}, {right}};
}

std::string jsonEscape(const char* text)
{
    std::string out;
    for (const char* cursor = text; *cursor != '\0'; ++cursor) {
        const char ch = *cursor;
        if (ch == '\\' || ch == '"') out.push_back('\\');
        out.push_back(ch);
    }
    return out;
}

struct Row {
    const Case* item;
    double before;
    double neumaier;
    double after;
    double live;
    double stored;
    double kka;
    double scheme;
    double exact;
    double wide;
    double naive;
    double mpfr_value;
    bool has_mpfr;
    bool certified;
    bool predict_half;
    bool stored_half;
    bool kka_half;
    bool neumaier_half;
    bool hard_ok;
};

Row evaluate(const Case& item)
{
    const int length = static_cast<int>(item.left.size());
    const double* left = item.left.data();
    const double* right = item.right.data();
    Row row{};
    row.item = &item;
    row.before = length ? droppedResidual(left, right, length) : 0.0;
    row.neumaier = length ? neumaierResidual(left, right, length) : 0.0;
    row.after = length ? keptResidual(left, right, length) : 0.0;
    row.live = length ? livePredict(left, right, length) : 0.0;
    row.stored = storedProduct(left, right, length);
    row.kka = kkaProduct(left, right, length);
    row.scheme =
        length ? gpr::linalg::schemeIIProductRaw(left, right, length) : 0.0;
    row.exact = length ? exactDot(left, right, length) : 0.0;
    row.wide = length ? wideDot(left, right, length) : 0.0;
    row.naive = leftFold(left, right, length);
#if defined(GPR_HAS_MPFR)
    row.mpfr_value = length ? mpfrRoundedDot(left, right, length) : 0.0;
    row.has_mpfr = true;
#else
    row.mpfr_value = std::numeric_limits<double>::quiet_NaN();
    row.has_mpfr = false;
#endif
    row.certified =
        sameBits(row.scheme, row.exact) && std::isfinite(row.scheme);
    row.predict_half = withinHalfUlp(row.live, row.scheme);
    row.stored_half = withinHalfUlp(row.stored, row.scheme);
    row.kka_half = withinHalfUlp(row.kka, row.scheme);
    row.neumaier_half = withinHalfUlp(row.neumaier, row.scheme);
    const bool arms_match =
        row.certified && row.predict_half && row.stored_half && row.kka_half &&
        sameBits(row.live, row.scheme) && sameBits(row.stored, row.scheme) &&
        sameBits(row.kka, row.scheme);
    bool mpfr_matches = true;
    if (row.has_mpfr && item.role == Role::Hard) {
        mpfr_matches = sameBits(row.mpfr_value, row.scheme);
    }
    row.hard_ok = item.role == Role::Limit || (arms_match && mpfr_matches);
    return row;
}

void writeJson(std::ostream& out, const std::vector<Row>& rows, bool header_bug,
               bool header_fix)
{
    out << std::setprecision(17);
    out << "{\n  \"header\": \"" << (header_fix ? "patched" : "tip")
        << "\",\n  \"header_matches_before\": "
        << (header_bug ? "true" : "false")
        << ",\n  \"header_matches_after\": " << (header_fix ? "true" : "false")
        << ",\n  \"cases\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const Row& row = rows[i];
        const Case& item = *row.item;
        out << "    {\"id\": \"" << jsonEscape(item.id) << "\", \"note\": \""
            << jsonEscape(item.note) << "\", \"role\": \""
            << (item.role == Role::Hard ? "hard" : "limit")
            << "\", \"n\": " << item.left.size() << ", \"left\": [";
        for (size_t k = 0; k < item.left.size(); ++k) {
            if (k) out << ", ";
            out << "\"" << hexFloat(item.left[k]) << "\"";
        }
        out << "], \"right\": [";
        for (size_t k = 0; k < item.right.size(); ++k) {
            if (k) out << ", ";
            out << "\"" << hexFloat(item.right[k]) << "\"";
        }
        out << "], \"before\": \"" << hexFloat(row.before)
            << "\", \"neumaier\": \"" << hexFloat(row.neumaier)
            << "\", \"after\": \"" << hexFloat(row.after)
            << "\", \"predict\": \"" << hexFloat(row.live)
            << "\", \"stored\": \"" << hexFloat(row.stored) << "\", \"kka\": \""
            << hexFloat(row.kka) << "\", \"live\": \"" << hexFloat(row.live)
            << "\", \"scheme2\": \"" << hexFloat(row.scheme)
            << "\", \"exact\": \"" << hexFloat(row.exact)
            << "\", \"float128\": \"" << hexFloat(row.wide)
            << "\", \"mpfr\": \""
            << (row.has_mpfr ? hexFloat(row.mpfr_value) : "absent")
            << "\", \"half_ulp\": \"" << hexFloat(0.5 * ulpOf(row.scheme))
            << "\", \"within_half_ulp_predict\": "
            << (row.predict_half ? "true" : "false")
            << ", \"within_half_ulp_stored\": "
            << (row.stored_half ? "true" : "false")
            << ", \"within_half_ulp_kka\": "
            << (row.kka_half ? "true" : "false")
            << ", \"within_half_ulp_neumaier\": "
            << (row.neumaier_half ? "true" : "false") << ", \"naive\": \""
            << hexFloat(row.naive)
            << "\", \"certified\": " << (row.certified ? "true" : "false")
            << ", \"hard_ok\": " << (row.hard_ok ? "true" : "false") << "}";
        if (i + 1 != rows.size()) out << ",";
        out << "\n";
    }
    out << "  ]\n}\n";
}

}  // namespace

int main(int argc, char** argv)
{
    const char* json_path = argc > 1 ? argv[1] : nullptr;
    std::vector<Case> cases;
    cases.push_back(makeCase(
        "fma-family",
        "PredictProductTest (1+2^-52)*(1-2^-52)+(-1); residual -2^-104",
        Role::Hard, {0x1.0000000000001p0, -1.0}, {0x1.ffffffffffffep-1, 1.0}));
    cases.push_back(
        makeCase("sum-2p54",
                 "PredictProductTest and Sexpat cancelled column 2^54+1-2^54",
                 Role::Hard, {0x1p54, 1.0, -0x1p54}, {1.0, 1.0, 1.0}));
    cases.push_back(
        makeCase("cancellation-dot",
                 "ozaki-gates cancellation_dot left fold of (2^53, 1, -2^53)",
                 Role::Hard, {0x1p53, 1.0, -0x1p53}, {1.0, 1.0, 1.0}));
    cases.push_back(makeCase(
        "cancel-low-term", "Ozaki validation fixture 2^120 + 2^-60 - 2^120",
        Role::Hard, {0x1p120, 0x1p-60, -0x1p120}, {1.0, 1.0, 1.0}));
    cases.push_back(makeCase(
        "ozaki-window-order",
        "OzakiSchemeIITest CancellationAcrossExponentWindows first dot",
        Role::Hard, {0x1p120, -0x1p120, 1.0, -1.0, 0x1p-60},
        {1.0, 1.0, 1.0, 1.0, 1.0}));
    cases.push_back(makeCase(
        "ozaki-window-inexact", "OzakiSchemeIITest window residual 2^-300",
        Role::Hard,
        {1.0, -1.0, 0x1.0000000000001p-119, -0x1p-119, 0x1p-223, 0x1p-300},
        {1.0, 1.0, 0x1.ffffffffffffep-1, 1.0, 1.0, 1.0}));
    cases.push_back(makeCase(
        "overflow-cancel",
        "OzakiSchemeIITest products that overflow; exact sum is 2^-1074",
        Role::Hard, {0x1p1023, -0x1p1023, 0x1p-537, 0x1p-537},
        {0x1p1023, 0x1p1023, 0x1p-538, 0x1p-538}));
    cases.push_back(makeCase(
        "chunk-boundary", "OzakiSchemeIITest length 257 cancellation of 2^54",
        Role::Hard, {}, {}));
    {
        Case& chunk = cases.back();
        chunk.left.assign(257, 0.0);
        chunk.right.assign(257, 1.0);
        chunk.left[0] = 0x1p54;
        chunk.left[128] = 1.0;
        chunk.left[256] = -0x1p54;
    }
    cases.push_back(
        makeCase("cancel-late", "ozaki-gates cancel-late (1e16, 1, -1e16)",
                 Role::Hard, {1.0e16, 1.0, -1.0e16}, {1.0, 1.0, 1.0}));
    cases.push_back(makeCase(
        "cancel-wide",
        "ozaki-gates cancel-wide outside the certificate exponent window",
        Role::Hard, {0x1p500, 1.0, -0x1p500}, {0x1p200, 1.0, 0x1p200}));
    cases.push_back(makeCase("cancel-long",
                             "ozaki-gates 4094 units between 1e16 and -1e16",
                             Role::Hard, {}, {}));
    {
        Case& long_case = cases.back();
        long_case.left.assign(4096, 1.0);
        long_case.right.assign(4096, 1.0);
        long_case.left.front() = 1.0e16;
        long_case.left.back() = -1.0e16;
    }
    cases.push_back(makeCase("integer-2", "OzakiSchemeII integer CRT dot, 26",
                             Role::Hard, {2.0, 4.0}, {3.0, 5.0}));
    cases.push_back(makeCase("unit-tiny", "OzakiSchemeII wide-range unit case",
                             Role::Hard, {1.0, 1.0e-20}, {1.0, 1.0e-20}));
    cases.push_back(makeCase("subnormal-min",
                             "smallest positive binary64 product 2^-1074",
                             Role::Hard, {0x1p-537}, {0x1p-537}));
    {
        std::vector<double> left, right;
        alternatingPi(64, left, right);
        cases.push_back(Case{"alternating-64", "OzakiSchemeIITest length 64",
                             Role::Hard, std::move(left), std::move(right)});
    }
    {
        std::vector<double> left, right;
        alternatingPi(96, left, right);
        cases.push_back(Case{"alternating-96", "OzakiSchemeIITest length 96",
                             Role::Hard, std::move(left), std::move(right)});
    }
    cases.push_back(makeCase(
        "sexpat-residual-energy",
        "Sexpat mu_E_acc.addProduct(k, scalar) on the FMA family", Role::Hard,
        {0x1.0000000000001p0, -1.0}, {0x1.ffffffffffffep-1, 1.0}));
    cases.push_back(makeCase("sexpat-residual-force",
                             "Sexpat A_p.addProduct(k, scalar*uv+c) with the "
                             "inexact pair as the two arguments",
                             Role::Hard, {0x1.0000000000001p0, 1.0},
                             {0x1.ffffffffffffep-1, -1.0}));
    cases.push_back(makeCase("sexpat-test-column",
                             "PredictProductTest sexpatCancelledMean weights, "
                             "kernels 1, products exact",
                             Role::Hard, {0x1p54, 1.0, -0x1p54},
                             {1.0, 1.0, 1.0}));
    cases.push_back(
        makeCase("sexpat-alpha-cancel",
                 "Sexpat-like O(1e5) alpha cancellation with exact products",
                 Role::Hard, {1.0, 1.0, 1.0}, {1.0e5, 1.0, -1.0e5}));
    // The force call forms the coefficient with a plain product before
    // addProduct. The residual of scalar*uv is already gone; k == 1 then
    // has a zero FMA residual. before and after agree, and both miss the
    // mathematical -2^-104.
    {
        const double scalar0 = 0x1.0000000000001p0;
        const double uv0 = 0x1.ffffffffffffep-1;
        const double coeff0 = scalar0 * uv0 + 0.0;
        const double coeff1 = -1.0 * 1.0 + 0.0;
        cases.push_back(makeCase("sexpat-force-coeff-preround",
                                 "A_p coefficient scalar*uv+c is rounded "
                                 "before addProduct; the residual inside "
                                 "scalar*uv is already gone",
                                 Role::Hard, {1.0, 1.0}, {coeff0, coeff1}));
    }
    // Two columns of KK, one shared coefficient vector. This is the eigen
    // loop in Predict.cpp.
    {
        const double coefficients[] = {0x1.ffffffffffffep-1, 1.0, 1.0, 1.0};
        const double columns[] = {
            0x1.0000000000001p0, -1.0, 0.0, 0.0, 0x1p54, 1.0, -0x1p54, 0.0,
        };
        double contracted[2] = {};
        gpr::linalg::contractPredictionMatrix(
            columns, 4, 2, coefficients, contracted,
            gpr::linalg::ProductMode::Compensated);
        const double scheme0 =
            gpr::linalg::schemeIIProductRaw(columns, coefficients, 4);
        if (!sameBits(contracted[0], kkaProduct(columns, coefficients, 4)) ||
            !sameBits(contracted[1],
                      kkaProduct(columns + 4, coefficients, 4)) ||
            !sameBits(contracted[0], storedProduct(columns, coefficients, 4)) ||
            !sameBits(scheme0, -0x1p-104)) {
            std::cerr << "kka-contract self-check failed\n";
            return 2;
        }
        cases.push_back(makeCase(
            "kka-col-fma",
            "eigen KK'*a column 0, shared a, FMA family padded to length 4",
            Role::Hard, {0x1.0000000000001p0, -1.0, 0.0, 0.0},
            {0x1.ffffffffffffep-1, 1.0, 1.0, 1.0}));
        cases.push_back(
            makeCase("kka-col-cancel",
                     "eigen KK'*a column 1, same shared a, 2^54 + 1 - 2^54",
                     Role::Hard, {0x1p54, 1.0, -0x1p54, 0.0},
                     {0x1.ffffffffffffep-1, 1.0, 1.0, 1.0}));
    }

    std::vector<Row> rows;
    rows.reserve(cases.size());
    int hard_faults = 0;
    int limit_gaps = 0;
    for (const Case& item: cases) {
        rows.push_back(evaluate(item));
        const Row& row = rows.back();
        if (item.role == Role::Hard && !row.hard_ok) ++hard_faults;
        if (item.role == Role::Limit && !sameBits(row.after, row.scheme))
            ++limit_gaps;
    }

    const Row& probe = rows.front();
    bool arms_exact = true;
    int half_misses = 0;
    for (const Row& row: rows) {
        if (row.item->role != Role::Hard) continue;
        const bool on_cell = sameBits(row.live, row.after) &&
                             sameBits(row.stored, row.after) &&
                             sameBits(row.kka, row.after);
        arms_exact = arms_exact && on_cell;
        if (!row.predict_half || !row.stored_half || !row.kka_half)
            ++half_misses;
    }
    const bool fma_shows_bug = sameBits(probe.before, 0.0) &&
                               sameBits(probe.after, -0x1p-104) &&
                               !sameBits(probe.before, probe.after);

    std::cout << std::setprecision(17);
    std::cout << "paths,predict,PredictProduct,stored,evaluateStoredProduct,"
                 "kka,contractPredictionMatrix\n";
    std::cout << "header," << (arms_exact ? "patched" : "tip-bug")
              << " within_half_ulp_arms," << (half_misses == 0 ? 1 : 0) << "\n";
    int mpfr_faults = 0;
    bool window_split = false;
    bool alternating_split = true;
    bool overflow_cell = false;
    for (const Row& row: rows) {
        const bool named =
            std::strcmp(row.item->id, "ozaki-window-inexact") == 0 ||
            std::strcmp(row.item->id, "alternating-64") == 0 ||
            std::strcmp(row.item->id, "alternating-96") == 0;
        if (named && (row.neumaier_half || !row.predict_half ||
                      !row.stored_half || !row.kka_half)) {
            ++mpfr_faults;
        }
        if (std::strcmp(row.item->id, "overflow-cancel") == 0 &&
            !(sameBits(row.live, 0x1p-1074) &&
              sameBits(row.stored, 0x1p-1074) && sameBits(row.kka, 0x1p-1074) &&
              sameBits(row.scheme, 0x1p-1074))) {
            ++mpfr_faults;
        }
        if (!row.has_mpfr) continue;
        if (row.item->role == Role::Hard &&
            (!sameBits(row.mpfr_value, row.scheme) ||
             !sameBits(row.live, row.mpfr_value) ||
             !sameBits(row.stored, row.mpfr_value) ||
             !sameBits(row.kka, row.mpfr_value))) {
            ++mpfr_faults;
        }
        if (std::strcmp(row.item->id, "ozaki-window-inexact") == 0) {
            window_split =
                sameBits(row.neumaier, 0.0) && sameBits(row.live, 0x1p-300) &&
                sameBits(row.stored, 0x1p-300) && sameBits(row.kka, 0x1p-300) &&
                sameBits(row.mpfr_value, 0x1p-300);
        }
        if (std::strcmp(row.item->id, "alternating-64") == 0 ||
            std::strcmp(row.item->id, "alternating-96") == 0) {
            alternating_split = alternating_split && !row.neumaier_half &&
                                sameBits(row.live, row.mpfr_value) &&
                                sameBits(row.stored, row.mpfr_value) &&
                                sameBits(row.kka, row.mpfr_value);
        }
        if (std::strcmp(row.item->id, "overflow-cancel") == 0) {
            overflow_cell = sameBits(row.mpfr_value, 0x1p-1074) &&
                            sameBits(row.live, 0x1p-1074) &&
                            sameBits(row.stored, 0x1p-1074) &&
                            sameBits(row.kka, 0x1p-1074);
        }
    }
    if (rows.front().has_mpfr &&
        (!window_split || !alternating_split || !overflow_cell)) {
        ++mpfr_faults;
    }

    std::cout << "case,role,n,neumaier,predict,stored,kka,scheme2,exact,"
                 "mpfr,half_predict,half_stored,half_kka,half_neumaier,"
                 "status\n";
    for (const Row& row: rows) {
        const char* status = "pass";
        if (row.item->role == Role::Hard && !row.hard_ok)
            status = "FAIL";
        else if (row.item->role == Role::Limit)
            status = "limit";
        std::cout << row.item->id << ","
                  << (row.item->role == Role::Hard ? "hard" : "limit") << ","
                  << row.item->left.size() << "," << hexFloat(row.neumaier)
                  << "," << hexFloat(row.live) << "," << hexFloat(row.stored)
                  << "," << hexFloat(row.kka) << "," << hexFloat(row.scheme)
                  << "," << hexFloat(row.exact) << ","
                  << (row.has_mpfr ? hexFloat(row.mpfr_value) : "absent") << ","
                  << (row.predict_half ? 1 : 0) << ","
                  << (row.stored_half ? 1 : 0) << "," << (row.kka_half ? 1 : 0)
                  << "," << (row.neumaier_half ? 1 : 0) << "," << status
                  << "\n";
    }
    std::cout << "summary,hard_faults," << hard_faults << ",half_misses,"
              << half_misses << ",limit_gaps," << limit_gaps << ",mpfr_faults,"
              << mpfr_faults << ",fma_bug_reproduced,"
              << (fma_shows_bug ? 1 : 0) << ",mpfr,"
              << (rows.front().has_mpfr ? 1 : 0) << "\n";

    if (json_path != nullptr) {
        std::ofstream json(json_path);
        if (!json) {
            std::cerr << "cannot write " << json_path << "\n";
            return 2;
        }
        writeJson(json, rows, !arms_exact, arms_exact);
    }

    if (!fma_shows_bug || hard_faults != 0 || mpfr_faults != 0 ||
        half_misses != 0 || !arms_exact)
        return 1;
    return 0;
}
