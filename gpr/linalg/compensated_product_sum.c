/* The predict contraction. Same recurrence as CompensatedSum::addProduct:
 * a product, its fma residual, and a Neumaier sum. `unroll` is the
 * compile-time step KernelTuner substitutes. The library source steps by one.
 */
#include <math.h>
#include <omp.h>
#include <stdlib.h>

struct Compensated {
    double sum;
    double corr;
};

static void add_term(struct Compensated *state, double value)
{
    const double next = state->sum + value;
    state->corr += fabs(state->sum) >= fabs(value)
                       ? (state->sum - next) + value
                       : (value - next) + state->sum;
    state->sum = next;
}

static void add_product(struct Compensated *state, double left, double right)
{
    const double product = left * right;
    add_term(state, product);
    add_term(state, fma(left, right, -product));
}

extern "C" float compensated_product_sum(double *out, const double *left,
                                         const double *right, int n)
{
    struct Compensated state = {0.0, 0.0};
    const double start = omp_get_wtime();
    int i = 0;
#if unroll == 8
    for (; i + 7 < n; i += 8) {
        add_product(&state, left[i], right[i]);
        add_product(&state, left[i + 1], right[i + 1]);
        add_product(&state, left[i + 2], right[i + 2]);
        add_product(&state, left[i + 3], right[i + 3]);
        add_product(&state, left[i + 4], right[i + 4]);
        add_product(&state, left[i + 5], right[i + 5]);
        add_product(&state, left[i + 6], right[i + 6]);
        add_product(&state, left[i + 7], right[i + 7]);
    }
#elif unroll == 4
    for (; i + 3 < n; i += 4) {
        add_product(&state, left[i], right[i]);
        add_product(&state, left[i + 1], right[i + 1]);
        add_product(&state, left[i + 2], right[i + 2]);
        add_product(&state, left[i + 3], right[i + 3]);
    }
#elif unroll == 2
    for (; i + 1 < n; i += 2) {
        add_product(&state, left[i], right[i]);
        add_product(&state, left[i + 1], right[i + 1]);
    }
#endif
    for (; i < n; ++i)
        add_product(&state, left[i], right[i]);
    out[0] = state.sum + state.corr;
    return (float)((omp_get_wtime() - start) * 1.0e3);
}
