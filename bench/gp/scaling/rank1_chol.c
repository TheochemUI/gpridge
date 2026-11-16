/* Time a diagonal Cholesky refresh against one unblocked factorization.
 *
 * A production append is exact only when the leading principal submatrix is
 * unchanged. The principled nugget changes every diagonal entry when the row
 * count changes, and repairing that is one rank-one update per row. Both the
 * refresh and the reference factorization are the same unblocked algorithm, so
 * the ratio is the arithmetic, not a BLAS-3 gap.
 */
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void potrf_unblocked(int n, double *A)
{
    for (int i = 0; i < n; ++i) {
        double s = A[i * n + i];
        for (int k = 0; k < i; ++k) {
            double Lik = A[i * n + k];
            s -= Lik * Lik;
        }
        double Lii = sqrt(s);
        A[i * n + i] = Lii;
        double inv = 1.0 / Lii;
        for (int j = i + 1; j < n; ++j) {
            double t = A[j * n + i];
            for (int k = 0; k < i; ++k)
                t -= A[j * n + k] * A[i * n + k];
            A[j * n + i] = t * inv;
        }
    }
}

/* L L^T <- L L^T + delta * e_i e_i^T. L is row-major lower. */
static void chol_diag_update(int n, double *L, double *v, int i, double delta)
{
    for (int r = 0; r < n; ++r)
        v[r] = 0.0;
    v[i] = sqrt(fabs(delta));
    for (int r = i; r < n; ++r) {
        double Lrr = L[r * n + r];
        double vr = v[r];
        double w = sqrt(Lrr * Lrr + vr * vr);
        double c = w > 0.0 ? Lrr / w : 1.0;
        double s = w > 0.0 ? vr / w : 0.0;
        L[r * n + r] = w;
        for (int j = r + 1; j < n; ++j) {
            double Ljr = L[j * n + r];
            L[j * n + r] = c * Ljr + s * v[j];
            v[j] = c * v[j] - s * Ljr;
        }
    }
}

int main(void)
{
    const int sizes[] = {256, 512, 1024, 1536};
    const int nsizes = 4;
    printf("n,potrf_s,diag_refresh_s,ratio\n");
    for (int s = 0; s < nsizes; ++s) {
        int n = sizes[s];
        double *A = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
        double *B = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
        double *v = (double *)malloc((size_t)n * sizeof(double));
        if (!A || !B || !v)
            return 1;
        /* A mild diagonal-dominant Gram so the factor stays real. */
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double x = (i == j) ? 0.0 : ((i * 17 + j * 31) % 100) / 1000.0;
                A[i * n + j] = x;
            }
            A[i * n + i] = (double)n;
        }
        for (int i = 0; i < n * n; ++i)
            B[i] = A[i];
        double t0 = seconds();
        potrf_unblocked(n, B);
        double t_fac = seconds() - t0;
        /* Shift every diagonal by a relative 1e-6 and repair the factor. */
        double t1 = seconds();
        for (int i = 0; i < n; ++i)
            chol_diag_update(n, B, v, i, 1e-6 * (double)n);
        double t_upd = seconds() - t1;
        printf("%d,%.6f,%.6f,%.3f\n", n, t_fac, t_upd, t_upd / t_fac);
        free(A);
        free(B);
        free(v);
    }
    return 0;
}
