#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

/* Gaussian elimination for polynomial fit in double precision */
static void polyfit(const double *x, const double *y, int n, int deg, double *c) {
    int m = deg + 1;
    double A[20][21];
    memset(A, 0, sizeof(A));
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < m; j++) {
            double s = 0;
            for (int k = 0; k < n; k++) s += pow(x[k], i + j);
            A[i][j] = s;
        }
        double s = 0;
        for (int k = 0; k < n; k++) s += y[k] * pow(x[k], i);
        A[i][m] = s;
    }
    for (int i = 0; i < m; i++) {
        int piv = i;
        for (int r = i + 1; r < m; r++)
            if (fabs(A[r][i]) > fabs(A[piv][i])) piv = r;
        for (int j = i; j <= m; j++) { double t = A[i][j]; A[i][j] = A[piv][j]; A[piv][j] = t; }
        for (int r = 0; r < m; r++) {
            if (r == i) continue;
            double f = A[r][i] / A[i][i];
            for (int j = i; j <= m; j++) A[r][j] -= f * A[i][j];
        }
    }
    for (int i = 0; i < m; i++) c[i] = A[i][m] / A[i][i];
}

int main(void) {
    /* 1. Check vvlog10f(x) == 0x1.344136p-2f * vvlog2f(x) across ALL positive floats (2^31)! */
    const int CHUNK = 65536;
    float *bx = malloc(CHUNK * 4);
    float *b10 = malloc(CHUNK * 4);
    float *b2 = malloc(CHUNK * 4);
    const float LOG10_2 = u2f(0x3e9a209bu); /* 0x1.344136p-2 */

    /* Sample stride 64 across all positive floats first (33M floats -> ~0.3s) */
    uint64_t diffs_l10_vs_l2 = 0;
    for (uint32_t base = 0; base < 0x80000000u; base += CHUNK * 64u) {
        for (int i = 0; i < CHUNK; i++) bx[i] = u2f(base + (uint32_t)i * 64u);
        int ch = CHUNK;
        vvlog10f(b10, bx, &ch);
        vvlog2f(b2, bx, &ch);
        for (int i = 0; i < CHUNK; i++) {
            float pred = LOG10_2 * b2[i];
            if (f2u(pred) != f2u(b10[i])) {
                if (diffs_l10_vs_l2 < 5) {
                    printf("  DIFF vv10 vs LOG10_2*vv2 at x=0x%08x (%a): vv10=0x%08x pred=0x%08x vv2=0x%08x\n",
                           f2u(bx[i]), bx[i], f2u(b10[i]), f2u(pred), f2u(b2[i]));
                }
                diffs_l10_vs_l2++;
            }
        }
    }
    printf("Stride-64 check (33M positive floats): vvlog10f vs LOG10_2*vvlog2f diffs = %llu\n",
           (unsigned long long)diffs_l10_vs_l2);

    /* 2. Check vvlog2f(2^e * m) == (float)e + vvlog2f(m) */
    uint64_t diffs_e_add = 0;
    for (int e = -126; e <= 127; e++) {
        int ch = 4096;
        for (int i = 0; i < ch; i++) {
            uint32_t m_u = 0x3f3504f4u + (uint32_t)i * 2048u;
            bx[i] = ldexpf(u2f(m_u), e);
            b10[i] = u2f(m_u);
        }
        vvlog2f(b2, bx, &ch);
        float bm[4096];
        vvlog2f(bm, b10, &ch);
        for (int i = 0; i < ch; i++) {
            float pred = (float)e + bm[i];
            if (f2u(pred) != f2u(b2[i])) {
                if (diffs_e_add < 10) {
                    printf("  e-add DIFF e=%d m=0x%08x: vv2=0x%08x (e+bm)=0x%08x bm=0x%08x\n",
                           e, f2u(b10[i]), f2u(b2[i]), f2u(pred), f2u(bm[i]));
                }
                diffs_e_add++;
            }
        }
    }
    printf("e-add check across all e=-126..127 (1M samples): diffs vs (float)e + vvlog2(m) = %llu\n",
           (unsigned long long)diffs_e_add);

    /* 3. Fit vvlog2f(m) on [sqrt(2)/2, sqrt(2)] in f = m - 1 AND in t = (m-1)/(m+1) */
    const int NFIT = 2048;
    double fx[2048], fy[2048], tx[2048], ty[2048];
    for (int i = 0; i < NFIT; i++) {
        uint32_t u = 0x3f3504f4u + (uint32_t)((double)i * (0x3fb504f3u - 0x3f3504f4u) / (NFIT - 1));
        if (u == 0x3f800000u) u++;
        bx[i] = u2f(u);
    }
    int nf = NFIT;
    vvlog2f(b2, bx, &nf);
    for (int i = 0; i < NFIT; i++) {
        double m = (double)bx[i];
        double f = m - 1.0;
        double t = (m - 1.0) / (m + 1.0);
        fx[i] = f;
        fy[i] = (double)b2[i] / f;
        tx[i] = t * t;
        ty[i] = (double)b2[i] / t;
    }

    printf("\nFit vvlog2f(m) / (m-1) as polynomial in f = m - 1:\n");
    for (int deg = 6; deg <= 11; deg++) {
        double c[20];
        polyfit(fx, fy, NFIT, deg, c);
        double max_err = 0;
        for (int i = 0; i < NFIT; i++) {
            double p = 0;
            for (int k = deg; k >= 0; k--) p = p * fx[i] + c[k];
            double e = fabs(p * fx[i] - (double)b2[i]);
            if (e > max_err) max_err = e;
        }
        printf("  deg=%2d (total deg %2d): max_abs_err = %.3e\n", deg, deg + 1, max_err);
        if (deg == 8 || deg == 9 || deg == 10) {
            for (int k = 0; k <= deg; k++) {
                float cf = (float)c[k];
                printf("    c[%2d] = %+.10e  f32=%a (0x%08x)\n", k, c[k], cf, f2u(cf));
            }
        }
    }

    printf("\nFit vvlog2f(m) / t as polynomial in t^2 where t = (m-1)/(m+1):\n");
    for (int deg = 2; deg <= 5; deg++) {
        double c[20];
        polyfit(tx, ty, NFIT, deg, c);
        double max_err = 0;
        for (int i = 0; i < NFIT; i++) {
            double p = 0;
            for (int k = deg; k >= 0; k--) p = p * tx[i] + c[k];
            double t = (bx[i] - 1.0) / (bx[i] + 1.0);
            double e = fabs(p * t - (double)b2[i]);
            if (e > max_err) max_err = e;
        }
        printf("  deg=%d in t^2 (odd deg %d): max_abs_err = %.3e\n", deg, 2*deg+1, max_err);
        if (deg == 3 || deg == 4) {
            for (int k = 0; k <= deg; k++) {
                float cf = (float)c[k];
                printf("    c[%d] = %+.10e  f32=%a (0x%08x)\n", k, c[k], cf, f2u(cf));
            }
        }
    }

    free(bx); free(b10); free(b2);
    return 0;
}
