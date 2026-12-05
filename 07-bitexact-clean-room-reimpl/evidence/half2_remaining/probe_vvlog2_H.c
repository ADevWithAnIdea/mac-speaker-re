#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

static void polyfit(const double *x, const double *y, int n, int deg, double *c) {
    int m = deg + 1;
    double A[10][11];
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
    float c1 = u2f(0x3fb8aa3bu);
    float c2 = u2f(0xbf38aa2du);
    float c3 = u2f(0x3ef6398fu);
    float c4 = u2f(0xbeb92cb3u);

    const int NF = 1048576;
    float *xf = malloc(NF * 4), *yf = malloc(NF * 4);
    for (int i = 0; i < NF; i++) xf[i] = u2f(0x3f780000u + i);
    int nf = NF;
    vvlog2f(yf, xf, &nf);

    /* Find every integer ULP step transition of (yf[i] - t0[i]) / ulp(t0[i]) across bin 0! */
    double rs[256], hs[256];
    int npts = 0;

    int prev_k = 0;
    int prev_exp = 0;
    for (int i = 0; i < NF; i++) {
        float r = xf[i] - 1.0f;
        if (fabsf(r) < 0.018f) { prev_k = 0; prev_exp = 0; continue; }
        float r2 = r * r;
        float t0 = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
        uint32_t ut0 = f2u(t0), uy = f2u(yf[i]);
        int exp = (int)((ut0 >> 23) & 0xff);
        int k = (int)(uy - ut0);
        if (t0 < 0) k = -k; /* signed ulp diff (yf - t0) / ulp */
        if (exp == prev_exp && abs(k - prev_k) == 1 && prev_exp != 0) {
            /* Check if stable for +-16 floats around i */
            int ok = 1;
            for (int j = -8; j < 0; j++) {
                float rj = xf[i+j] - 1.0f;
                float t0j = rj * fmaf(rj*rj, fmaf(rj, c4, c3), fmaf(rj, c2, c1));
                int kj = (int)(f2u(yf[i+j]) - f2u(t0j));
                if (t0j < 0) kj = -kj;
                if (kj != prev_k) { ok = 0; break; }
            }
            for (int j = 0; j < 8 && ok; j++) {
                float rj = xf[i+j] - 1.0f;
                float t0j = rj * fmaf(rj*rj, fmaf(rj, c4, c3), fmaf(rj, c2, c1));
                int kj = (int)(f2u(yf[i+j]) - f2u(t0j));
                if (t0j < 0) kj = -kj;
                if (kj != k) { ok = 0; break; }
            }
            if (ok && npts < 256) {
                double ulp = ldexp(1.0, exp - 127 - 23);
                double mid_k = 0.5 * (prev_k + k);
                double h = mid_k * ulp;
                double rm = 0.5 * ((double)xf[i-1] + (double)xf[i]) - 1.0;
                rs[npts] = rm;
                hs[npts] = h;
                if (npts < 25 || npts % 4 == 0)
                    printf("  pt %2d: 0x%08x r=%+9.6f k=%+3d->%+3d H=%+12.5e H/r^5=%+9.5f\n",
                           npts, 0x3f780000u + i, rm, prev_k, k, h, h / pow(rm, 5));
                npts++;
            }
        }
        prev_k = k;
        prev_exp = exp;
    }
    printf("Total clean transition points: %d\n", npts);

    /* Fit H(r) / r^5 as a polynomial in r (deg 0, 1, 2, 3)! */
    double hdiv[256];
    for (int i = 0; i < npts; i++) hdiv[i] = hs[i] / pow(rs[i], 5);
    for (int deg = 0; deg <= 3; deg++) {
        double c[10];
        polyfit(rs, hdiv, npts, deg, c);
        double max_rel = 0, max_abs = 0;
        for (int i = 0; i < npts; i++) {
            double p = 0;
            for (int k = deg; k >= 0; k--) p = p * rs[i] + c[k];
            double err = fabs(p * pow(rs[i], 5) - hs[i]);
            if (err > max_abs) max_abs = err;
            if (err / fabs(hs[i]) > max_rel) max_rel = err / fabs(hs[i]);
        }
        printf("\nFit H(r)/r^5 deg=%d: max_abs=%.3e max_rel=%.3e\n", deg, max_abs, max_rel);
        for (int k = 0; k <= deg; k++) {
            float cf = (float)c[k];
            printf("  c[%d] = %+.10f (0x%08x)\n", k + 5, c[k], f2u(cf));
        }
    }

    /* Also check if H(r) has an r^4 component!! Fit H(r) / r^4! */
    for (int i = 0; i < npts; i++) hdiv[i] = hs[i] / pow(rs[i], 4);
    double c[10];
    polyfit(rs, hdiv, npts, 3, c);
    printf("\nFit H(r)/r^4 deg=3:\n");
    for (int k = 0; k <= 3; k++) printf("  c[%d] = %+.10f (0x%08x)\n", k + 4, c[k], f2u((float)c[k]));

    free(xf); free(yf);
    return 0;
}
