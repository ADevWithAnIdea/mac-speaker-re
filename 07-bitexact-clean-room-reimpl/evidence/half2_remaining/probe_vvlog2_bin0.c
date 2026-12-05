#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

/* Fit vvlog2f(m) around c = 1.0 (bin [0x3f780000, 0x3f880000)) */
static void polyfit(const double *x, const double *y, int n, int deg, double *c) {
    int m = deg + 1;
    double A[16][17];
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
    /* 1. Fit around c = 1.0: m in [0.97, 1.06] */
    const int N = 2048;
    float xs[2048], ys[2048];
    double rx[2048], ry[2048];
    for (int i = 0; i < N; i++) {
        uint32_t u = 0x3f780000u + (uint32_t)((double)i * (0x3f87ffffu - 0x3f780000u) / (N - 1));
        if (u == 0x3f800000u) u++;
        xs[i] = u2f(u);
    }
    int n = N;
    vvlog2f(ys, xs, &n);
    for (int i = 0; i < N; i++) {
        double r = (double)xs[i] - 1.0;
        rx[i] = r;
        ry[i] = (double)ys[i] / r;
    }
    printf("Fit vvlog2f(1+r) / r on [0.96875, 1.0625]:\n");
    for (int deg = 2; deg <= 6; deg++) {
        double c[16];
        polyfit(rx, ry, N, deg, c);
        double mx = 0;
        for (int i = 0; i < N; i++) {
            double p = 0;
            for (int k = deg; k >= 0; k--) p = p * rx[i] + c[k];
            double e = fabs(p * rx[i] - (double)ys[i]);
            if (e > mx) mx = e;
        }
        printf("  deg=%d (total %d): max_err = %.3e\n", deg, deg + 1, mx);
        if (deg == 4 || deg == 5) {
            for (int k = 0; k <= deg; k++) {
                float cf = (float)c[k];
                double exact = ((k % 2 == 0) ? 1.0 : -1.0) / ((k + 1) * log(2.0));
                printf("    c[%d] = %+.12e (exact=%+.12e, diff=%+.3e) f32=0x%08x\n",
                       k, c[k], exact, c[k] - exact, f2u(cf));
            }
        }
    }

    /* 2. Test exact f32 Horner vs Estrin for deg-4, deg-5, deg-6 around c = 1.0!
     *    Wait: also test t = (m - c) / (m + c) vs r = (m - c) / c! */
    printf("\nCheck error (vvlog2f(1+r) - exact_log2(1+r)) / r^5 on [1.01, 1.06]:\n");
    for (int i = 1; i <= 10; i++) {
        uint32_t u0 = 0x3f800000u + (uint32_t)i * 0x0000c000u;
        float bx[256], by[256];
        int nn = 256;
        for (int k = 0; k < nn; k++) bx[k] = u2f(u0 + k);
        vvlog2f(by, bx, &nn);
        double s = 0;
        for (int k = 0; k < nn; k++) s += (double)by[k] - log2((double)bx[k]);
        double avg = s / nn;
        double r = (double)u2f(u0 + 128) - 1.0;
        printf("  r=%+.5f: avg_err=%+11.4e  avg/r^4=%+.4f  avg/r^5=%+.4f  avg/r^6=%+.4f\n",
               r, avg, avg/pow(r,4), avg/pow(r,5), avg/pow(r,6));
    }

    /* 3. Test exact f32 Taylor/Horner in r = m - 1 on ALL 1,048,576 floats in [0x3f780000, 0x3f880000)! */
    const float c1 = (float)(1.0 / log(2.0));
    const float c2 = (float)(-0.5 / log(2.0));
    const float c3 = (float)(1.0 / (3.0 * log(2.0)));
    const float c4 = (float)(-0.25 / log(2.0));
    const float c5 = (float)(0.2 / log(2.0));
    const float c6 = (float)(-1.0 / (6.0 * log(2.0)));

    /* Also check in ln(1+r) * LOG2E */
    const float l2e = (float)(1.0 / log(2.0));
    const float l2e_lo = (float)(1.0 / log(2.0) - (double)l2e);

    int d_h5 = 0, d_h6 = 0, d_ln5 = 0, d_ln4 = 0, d_h4 = 0, d_odd = 0;
    const int CH = 65536;
    float *bx = malloc(CH * 4), *by = malloc(CH * 4);
    for (uint32_t base = 0x3f780000u; base < 0x3f880000u; base += CH) {
        int cnt = CH;
        for (int i = 0; i < cnt; i++) bx[i] = u2f(base + i);
        vvlog2f(by, bx, &cnt);
        for (int i = 0; i < cnt; i++) {
            float m = bx[i];
            float r = m - 1.0f;
            float r2 = r * r;

            /* Horner deg 5 in log2 */
            float p5 = fmaf(r, fmaf(r, fmaf(r, fmaf(r, c5, c4), c3), c2), c1) * r;
            if (f2u(p5) != f2u(by[i])) d_h5++;

            /* Horner deg 6 in log2 */
            float p6 = fmaf(r, fmaf(r, fmaf(r, fmaf(r, fmaf(r, c6, c5), c4), c3), c2), c1) * r;
            if (f2u(p6) != f2u(by[i])) d_h6++;

            /* Horner deg 4 in log2 */
            float p4 = fmaf(r, fmaf(r, fmaf(r, c4, c3), c2), c1) * r;
            if (f2u(p4) != f2u(by[i])) d_h4++;

            /* ln(1+r) deg 5 * LOG2E */
            float ln5 = fmaf(r2, fmaf(r, fmaf(r, fmaf(r, 0.2f, -0.25f), 1.0f/3.0f), -0.5f), r);
            float q5 = fmaf(ln5, l2e, ln5 * l2e_lo);
            if (f2u(q5) != f2u(by[i])) d_ln5++;

            /* ln(1+r) deg 4 * LOG2E */
            float ln4 = fmaf(r2, fmaf(r, fmaf(r, -0.25f, 1.0f/3.0f), -0.5f), r);
            float q4 = ln4 * l2e;
            if (f2u(q4) != f2u(by[i])) d_ln4++;

            /* odd poly in t = (m-1)/(m+1) */
            float t = (m - 1.0f) / (m + 1.0f);
            float t2 = t * t;
            float po = t * fmaf(t2, fmaf(t2, (float)(2.0/(5.0*log(2.0))), (float)(2.0/(3.0*log(2.0)))), (float)(2.0/log(2.0)));
            if (f2u(po) != f2u(by[i])) d_odd++;
        }
    }
    printf("\nOver ALL 1,048,576 floats in [0.96875, 1.0625]:\n");
    printf("  Horner deg4=%d  deg5=%d  deg6=%d  ln4*l2e=%d  ln5*l2e=%d  odd_t5=%d\n",
           d_h4, d_h5, d_h6, d_ln4, d_ln5, d_odd);

    free(bx); free(by);
    return 0;
}
