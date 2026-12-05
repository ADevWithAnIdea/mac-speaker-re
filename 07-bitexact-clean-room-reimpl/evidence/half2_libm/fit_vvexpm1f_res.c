#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void solve_linear(int n, double A[10][10], double b[10], double x[10]) {
    for (int i = 0; i < n; i++) {
        int piv = i;
        for (int j = i + 1; j < n; j++)
            if (fabs(A[j][i]) > fabs(A[piv][i])) piv = j;
        for (int k = i; k < n; k++) { double t = A[i][k]; A[i][k] = A[piv][k]; A[piv][k] = t; }
        double tb = b[i]; b[i] = b[piv]; b[piv] = tb;
        for (int j = i + 1; j < n; j++) {
            double f = A[j][i] / A[i][i];
            for (int k = i; k < n; k++) A[j][k] -= f * A[i][k];
            b[j] -= f * b[i];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (int k = i + 1; k < n; k++) s -= A[i][k] * x[k];
        x[i] = s / A[i][i];
    }
}

static inline float eval_p0(float r, const float c[6]) {
    float r2 = r * r;
    float p = fmaf(r, fmaf(r, fmaf(r, fmaf(r, fmaf(r, c[5], c[4]), c[3]), c[2]), c[1]), c[0]);
    return fmaf(r2, p, r);
}

int main(void) {
    const int CHUNK = 65536;
    float *in = malloc(CHUNK * sizeof(float));
    float *ym = malloc(CHUNK * sizeof(float));

    float c0[6] = { 0.5f, u2f(0x3e2aaaaa), u2f(0x3d2aa9c1), u2f(0x3c088911), u2f(0x3ab743fd), u2f(0x39504877) };

    // Measure exact mean(vvexpm1f(r) - eval_p0(r, c0)) on 60 positive + 60 negative bins in [0.02, 0.3465]
    double xs[120], res[120];
    int nb = 0;
    for (int sgn = -1; sgn <= 1; sgn += 2) {
        for (int i = 0; i < 60; i++) {
            double a = 0.02 + (0.3265 * i) / 60.0;
            double b = 0.02 + (0.3265 * (i + 1)) / 60.0;
            uint32_t ua = f2u((float)(sgn * a)), ub = f2u((float)(sgn * b));
            if (ua > ub) { uint32_t t = ua; ua = ub; ub = t; }
            double sx = 0, sr = 0; uint64_t cnt = 0;
            for (uint32_t u = ua; u < ub; u += CHUNK) {
                int k = (ub - u < (uint32_t)CHUNK) ? (int)(ub - u) : CHUNK;
                for (int j = 0; j < k; j++) in[j] = u2f(u + j);
                vvexpm1f(ym, in, &k);
                for (int j = 0; j < k; j++) {
                    sx += (double)in[j];
                    sr += (double)ym[j] - (double)eval_p0(in[j], c0);
                    cnt++;
                }
            }
            xs[nb] = sx / cnt;
            res[nb] = sr / cnt;
            nb++;
        }
    }

    // Fit residual to sum_{p=3}^{P} dc_p * r^p for P = 7, 8, 9!
    for (int P = 7; P <= 9; P++) {
        int dim = P - 2; // powers 3..P
        double A[10][10] = {{0}}, bv[10] = {0}, sol[10] = {0};
        for (int i = 0; i < nb; i++) {
            double r = xs[i], pk = r*r*r, v[10];
            for (int k = 0; k < dim; k++) { v[k] = pk; pk *= r; }
            for (int a = 0; a < dim; a++) {
                bv[a] += v[a] * res[i];
                for (int b = 0; b < dim; b++) A[a][b] += v[a] * v[b];
            }
        }
        solve_linear(dim, A, bv, sol);
        double rms = 0;
        for (int i = 0; i < nb; i++) {
            double r = xs[i], pk = r*r*r, pred = 0;
            for (int k = 0; k < dim; k++) { pred += sol[k] * pk; pk *= r; }
            double d = res[i] - pred;
            rms += d * d;
        }
        rms = sqrt(rms / nb);
        printf("Residual fit powers 3..%d: rms = %.3e (ulp@0.3 = %.3e)\n", P, rms, ldexp(1.0, -25));
        for (int k = 0; k < dim; k++) {
            int p = k + 3;
            double cur = (p <= 7) ? (double)c0[p - 2] : 0.0;
            double nw = cur + sol[k];
            printf("  r^%d: dc=%+.4e -> new=%.10g (0x%08x)\n", p, sol[k], nw, f2u((float)nw));
        }
    }

    // Print res(r) at 14 sample points across [-0.34, +0.34]
    printf("\nSample res(r) = mean(vvexpm1f - p0) in ULP(0.3):\n");
    for (int i = 0; i < nb; i += 8) {
        printf("  r=%+7.4f: res=%+.4e (%+.5f ULP)\n", xs[i], res[i], res[i] / ldexp(1.0, -25));
    }

    free(in); free(ym);
    return 0;
}
