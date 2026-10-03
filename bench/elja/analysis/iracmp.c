#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
void libira_match(int nat1, int* typ1, double* coords1, int* cand1, int nat2,
                  int* typ2, double* coords2, int* cand2, double km_factor,
                  double** rmat, double** tr, int** perm, double* hd,
                  int* cerr);
static int rd(const char* f, int* typ, double* c, int max)
{
    FILE* fp = fopen(f, "r");
    if (!fp) return -1;
    char line[512];
    int n = 0;
    if (!fgets(line, sizeof line, fp)) {
        fclose(fp);
        return -1;
    }
    n = atoi(line);
    if (n > max) {
        fclose(fp);
        return -1;
    }
    fgets(line, sizeof line, fp);
    for (int i = 0; i < n; i++) {
        char sym[16];
        double x, y, z;
        if (fscanf(fp, "%15s %lf %lf %lf", sym, &x, &y, &z) != 4) {
            fclose(fp);
            return -1;
        }
        int t = sym[0] == (char)72 && sym[1] == 0           ? 1
                : sym[0] == (char)67 && sym[1] == 0         ? 6
                : sym[0] == (char)78 && sym[1] == 0         ? 7
                : sym[0] == (char)79 && sym[1] == 0         ? 8
                : sym[0] == (char)70 && sym[1] == 0         ? 9
                : sym[0] == (char)80 && sym[1] == 0         ? 15
                : sym[0] == (char)83 && sym[1] == 0         ? 16
                : sym[0] == (char)67 && sym[1] == (char)108 ? 17
                                                            : 14;
        typ[i] = t;
        c[3 * i] = x;
        c[3 * i + 1] = y;
        c[3 * i + 2] = z;
    }
    fclose(fp);
    return n;
}
int main(int argc, char** argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: iracmp a.xyz b.xyz\n");
        return 2;
    }
    static int t1[256], t2[256];
    static double c1[768], c2[768];
    int n1 = rd(argv[1], t1, c1, 256), n2 = rd(argv[2], t2, c2, 256);
    if (n1 < 1 || n2 < 1 || n1 != n2) {
        printf("READ_FAIL n1=%d n2=%d\n", n1, n2);
        return 1;
    }
    int cand1[257] = {0}, cand2[257] = {0};
    cand1[0] = -1;
    cand2[0] = -1;
    static double rmat_buf[9] = {0}, tr_buf[3] = {0};
    static int perm_buf[256] = {0};
    double *rmat = rmat_buf, *tr = tr_buf, hd = 0;
    int *perm = perm_buf, cerr = 0;
    libira_match(n1, t1, c1, cand1, n2, t2, c2, cand2, 1.8, &rmat, &tr, &perm,
                 &hd, &cerr);
    if (cerr) {
        printf("IRA_ERR %d\n", cerr);
        return 1;
    }
    /* apply rotation+translation+perm to structure 2, rmsd vs 1 */
    double s = 0;
    for (int i = 0; i < n1; i++) {
        int j = perm[i];
        if (j < 0 || j >= n2) {
            printf("PERM_BAD %d\n", j);
            return 1;
        }
        double v[3];
        for (int k = 0; k < 3; k++)
            v[k] = rmat[3 * k + 0] * c2[3 * j] +
                   rmat[3 * k + 1] * c2[3 * j + 1] +
                   rmat[3 * k + 2] * c2[3 * j + 2] + tr[k];
        for (int k = 0; k < 3; k++) {
            double d = v[k] - c1[3 * i + k];
            s += d * d;
        }
    }
    printf("hausdorff=%.6f rmsd=%.6f natoms=%d\n", hd, sqrt(s / n1), n1);
    return 0;
}
