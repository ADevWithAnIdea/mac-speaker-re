#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void solve_linear(int n, double A[8][8], double b[8], double x[8]) {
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

// c = {c2, c3, c4, c5, c6, c7}
static inline float eval_expm1_tree(float r, const float c[6], int tree) {
    float r2 = r * r;
    float r3 = r * r2;
    float r4 = r2 * r2;
    float p;
    switch (tree) {
        case 0: // Pure Horner: fmaf(r2, P(r), r)
            p = fmaf(r, fmaf(r, fmaf(r, fmaf(r, fmaf(r, c[5], c[4]), c[3]), c[2]), c[1]), c[0]);
            return fmaf(r2, p, r);
        case 1: // Pure Horner: fmaf(r, r * P(r), r)
            p = fmaf(r, fmaf(r, fmaf(r, fmaf(r, fmaf(r, c[5], c[4]), c[3]), c[2]), c[1]), c[0]);
            return fmaf(r, r * p, r);
        case 2: // Pure Horner starting from c2=0.5: fmaf(r3, P3(r), fmaf(r2, 0.5f, r))
            p = fmaf(r, fmaf(r, fmaf(r, fmaf(r, c[5], c[4]), c[3]), c[2]), c[1]);
            return fmaf(r3, p, fmaf(r2, c[0], r));
        case 3: // Estrin-1 on c2..c7: (c2+c3*r) + r2*(c4+c5*r) + r4*(c6+c7*r), fmaf(r2, p, r)
            p = fmaf(r4, fmaf(r, c[5], c[4]), fmaf(r2, fmaf(r, c[3], c[2]), fmaf(r, c[1], c[0])));
            return fmaf(r2, p, r);
        case 4: // Estrin-1, fmaf(r, r * p, r)
            p = fmaf(r4, fmaf(r, c[5], c[4]), fmaf(r2, fmaf(r, c[3], c[2]), fmaf(r, c[1], c[0])));
            return fmaf(r, r * p, r);
        case 5: // Estrin-2 on c2..c7: (c2+c3*r) + r2*((c4+c5*r) + r2*(c6+c7*r)), fmaf(r2, p, r)
            p = fmaf(r2, fmaf(r2, fmaf(r, c[5], c[4]), fmaf(r, c[3], c[2])), fmaf(r, c[1], c[0]));
            return fmaf(r2, p, r);
        case 6: // Estrin-2, fmaf(r, r * p, r)
            p = fmaf(r2, fmaf(r2, fmaf(r, c[5], c[4]), fmaf(r, c[3], c[2])), fmaf(r, c[1], c[0]));
            return fmaf(r, r * p, r);
        case 7: // Estrin on FULL r + c2*r2 + r3*(c3+c4*r) + r5*(c5+c6*r+c7*r2):
            // Wait: Even-odd split: r + r2*(c2 + r2*(c4 + r2*c6)) + r3*(c3 + r2*(c5 + r2*c7))
            p = fmaf(r2, fmaf(r2, fmaf(r2, c[4], c[2]), c[0]), r);
            return fmaf(r3, fmaf(r2, fmaf(r2, c[5], c[3]), c[1]), p);
        case 8: // Even-odd inside r2: fmaf(r2, (c2+r2*(c4+r2*c6)) + r*(c3+r2*(c5+r2*c7)), r)
            p = fmaf(r, fmaf(r2, fmaf(r2, c[5], c[3]), c[1]), fmaf(r2, fmaf(r2, c[4], c[2]), c[0]));
            return fmaf(r2, p, r);
        case 9: // Even-odd inside r2, fmaf(r, r*p, r)
            p = fmaf(r, fmaf(r2, fmaf(r2, c[5], c[3]), c[1]), fmaf(r2, fmaf(r2, c[4], c[2]), c[0]));
            return fmaf(r, r * p, r);
        case 10: // fmaf(r, fmaf(r, fmaf(r, ..., c2), 1.0f), 0) -> Horner all the way down: r + r*(r*...)
            return fmaf(r, fmaf(r, fmaf(r, fmaf(r, fmaf(r, fmaf(r, c[5], c[4]), c[3]), c[2]), c[1]), c[0]), r); // same as 1
        case 11: // Estrin on (r + r2*c2) + r3*(c3+r*c4) + r5*(c5+r*c6+r2*c7) -> fmaf(r, r2*P3, fmaf(r2, c2, r))
            p = fmaf(r2, fmaf(r2, c[5], fmaf(r, c[4], c[3])), fmaf(r, c[2], c[1]));
            return fmaf(r3, p, fmaf(r2, c[0], r));
        case 12: // Non-FMA Horner: r + r2*(c2 + r*(c3 + ...))
            p = c[0] + r * (c[1] + r * (c[2] + r * (c[3] + r * (c[4] + r * c[5]))));
            return r + r2 * p;
        case 13: // Non-FMA Estrin-2: r + r2*((c2+c3*r) + r2*((c4+c5*r) + r2*(c6+c7*r)))
            p = (c[0] + r * c[1]) + r2 * ((c[2] + r * c[3]) + r2 * (c[4] + r * c[5]));
            return r + r2 * p;
        case 14: // (r + c2*r2) + r2*r*(...) with fmaf(r2, c2, r) + r3*p
            p = fmaf(r, fmaf(r, fmaf(r, fmaf(r, c[5], c[4]), c[3]), c[2]), c[1]);
            return fmaf(r2, c[0], r) + r3 * p;
        case 15: // fmaf(r2, fmaf(r, fmaf(r2, fmaf(r, c[5], c[4]), fmaf(r, c[3], c[2])), fmaf(r, c[1], c[0])), r) -- wait
            // Estrin-3: c2 + r*(c3 + r*(c4 + r*c5 + r2*(c6 + r*c7)))
            p = fmaf(r, fmaf(r, fmaf(r2, fmaf(r, c[5], c[4]), fmaf(r, c[3], c[2])), c[1]), c[0]);
            return fmaf(r2, p, r);
        case 16: // Estrin-3 with fmaf(r, r*p, r)
            p = fmaf(r, fmaf(r, fmaf(r2, fmaf(r, c[5], c[4]), fmaf(r, c[3], c[2])), c[1]), c[0]);
            return fmaf(r, r * p, r);
        case 17: // Estrin starting from r: (r + c2*r2) + r2*(c3*r + c4*r2 + r2*(c5*r + c6*r2 + r2*c7*r))
            // Try: fmaf(r, c[0]*r, r) -> same as fmaf(r2, c0, r)
            // Try: fmaf(r2, fmaf(r, p3, c[0]), r) where p3 = Estrin(c3..c7)
            p = fmaf(r2, fmaf(r2, c[5], fmaf(r, c[4], c[3])), fmaf(r, c[2], c[1]));
            return fmaf(r2, fmaf(r, p, c[0]), r);
        case 18: // fmaf(r, r * fmaf(r, p3, c[0]), r)
            p = fmaf(r2, fmaf(r2, c[5], fmaf(r, c[4], c[3])), fmaf(r, c[2], c[1]));
            return fmaf(r, r * fmaf(r, p, c[0]), r);
        case 19: // fmaf(r2, c[0], fmaf(r3, p3, r))
            p = fmaf(r, fmaf(r, fmaf(r, fmaf(r, c[5], c[4]), c[3]), c[2]), c[1]);
            return fmaf(r2, c[0], fmaf(r3, p, r));
        default: return 0.0f;
    }
}

int main(void) {
    // 1. Collect 160k test points on k=0: [-0.346573591f, +0.346573591f]
    const int CHUNK = 65536;
    float *in = malloc(CHUNK * sizeof(float));
    float *ym = malloc(CHUNK * sizeof(float));

    // Exact binned means for Babai fit
    const int NB = 140;
    double xs[140], ys[140];
    int nbins = 0;
    for (int i = 0; i < NB; i++) {
        double xa = -0.346 + 0.692 * i / NB;
        double xb = -0.346 + 0.692 * (i + 1) / NB;
        if (fabs(xa) < 0.004 || fabs(xb) < 0.004) continue;
        uint32_t ua = f2u((float)xa), ub = f2u((float)xb);
        if (xa < 0) { uint32_t t = ua; ua = ub; ub = t; }
        double se = 0, sx = 0; uint64_t cnt = 0;
        for (uint32_t u = ua; u < ub; u += CHUNK) {
            int k = (ub - u < (uint32_t)CHUNK) ? (int)(ub - u) : CHUNK;
            for (int j = 0; j < k; j++) in[j] = u2f(u + j);
            vvexpm1f(ym, in, &k);
            for (int j = 0; j < k; j++) {
                se += (double)ym[j] - expm1((double)in[j]);
                sx += (double)in[j];
                cnt++;
            }
        }
        xs[nbins] = sx / cnt;
        ys[nbins] = expm1(xs[nbins]) + se / cnt;
        nbins++;
    }

    // Fit c2..c7
    double A[8][8] = {{0}}, bv[8] = {0}, cd[8] = {0};
    for (int i = 0; i < nbins; i++) {
        double u = xs[i], y = ys[i] - u;
        double pk = u * u, b[6];
        for (int k = 0; k < 6; k++) { b[k] = pk; pk *= u; }
        for (int r = 0; r < 6; r++) {
            bv[r] += b[r] * y;
            for (int col = 0; col < 6; col++) A[r][col] += b[r] * b[col];
        }
    }
    solve_linear(6, A, bv, cd);
    float cf[6];
    printf("LS coeffs (c2..c7):\n");
    for (int k = 0; k < 6; k++) {
        cf[k] = (float)cd[k];
        printf("  c[%d] (r^%d) = %.12g  (float: %.9g = 0x%08x)\n", k, k+2, cd[k], cf[k], f2u(cf[k]));
    }

    // Build 200k test set across [-0.346573591f, +0.346573591f] (positive and negative)
    uint32_t u_pos_lo = f2u(0.001f), u_pos_hi = 0x3eb17218u;
    uint32_t u_neg_lo = f2u(-0.001f), u_neg_hi = 0xbeb17218u;
    size_t cap = 250000;
    uint32_t *pts_u = malloc(cap * sizeof(uint32_t));
    uint32_t *pts_y = malloc(cap * sizeof(uint32_t));
    size_t npts = 0;
    for (int sgn = 0; sgn < 2; sgn++) {
        uint32_t a = (sgn == 0) ? u_pos_lo : u_neg_lo;
        uint32_t b = (sgn == 0) ? u_pos_hi : u_neg_hi;
        uint32_t st = (b - a) / 100000;
        for (uint32_t u = a; u <= b; u += st) {
            if (npts < cap) pts_u[npts++] = u;
        }
    }
    for (size_t i = 0; i < npts; i += CHUNK) {
        int k = (npts - i < (size_t)CHUNK) ? (int)(npts - i) : CHUNK;
        for (int j = 0; j < k; j++) in[j] = u2f(pts_u[i + j]);
        vvexpm1f(ym, in, &k);
        for (int j = 0; j < k; j++) pts_y[i + j] = f2u(ym[j]);
    }
    printf("Testing 20 evaluation trees on %zu points in k=0:\n", npts);
    int best_t = 0; uint64_t best_m = npts + 1;
    for (int t = 0; t < 20; t++) {
        uint64_t m = 0;
        for (size_t i = 0; i < npts; i++) {
            if (f2u(eval_expm1_tree(u2f(pts_u[i]), cf, t)) != pts_y[i]) m++;
        }
        printf("  tree %2d: misses = %6llu / %zu (%.4f%%)\n", t, m, npts, 100.0 * m / npts);
        if (m < best_m) { best_m = m; best_t = t; }
    }

    // Refine top tree(s) with Babai lattice search on c3..c7 (c2 = 0.5f fixed)!
    printf("\nRefining best tree %d with Babai lattice search (c2=0.5f fixed)...\n", best_t);
    // Conditional fit helper inline:
    float best_c[6];
    for (int k = 0; k < 6; k++) best_c[k] = cf[k];
    best_c[0] = 0.5f;

    // Try c3 in [-2..+2], c4 in [-3..+3], c5 in [-3..+3], c6 in [-3..+3], c7 in [-3..+3] around conditional LS!
    uint32_t u3_b = f2u(cf[1]);
    uint64_t bm = npts + 1;
    for (int d3 = -2; d3 <= 2; d3++) {
        double c3 = (double)u2f(u3_b + d3);
        // Fit c4..c7 (4x4)
        double M4[8][8] = {{0}}, B4[8] = {0}, S4[8] = {0};
        for (int i = 0; i < nbins; i++) {
            double u = xs[i], u2 = u*u, y = ys[i] - u - u2*(0.5 + u*c3);
            double v[4] = {u2*u2, u2*u2*u, u2*u2*u2, u2*u2*u2*u};
            for (int r = 0; r < 4; r++) { B4[r] += v[r]*y; for (int k = 0; k < 4; k++) M4[r][k] += v[r]*v[k]; }
        }
        solve_linear(4, M4, B4, S4);
        uint32_t u4_b = f2u((float)S4[0]);
        for (int d4 = -3; d4 <= 3; d4++) {
            double c4 = (double)u2f(u4_b + d4);
            double M3[8][8] = {{0}}, B3[8] = {0}, S3[8] = {0};
            for (int i = 0; i < nbins; i++) {
                double u = xs[i], u2 = u*u, y = ys[i] - u - u2*(0.5 + u*(c3 + u*c4));
                double v[3] = {u2*u2*u, u2*u2*u2, u2*u2*u2*u};
                for (int r = 0; r < 3; r++) { B3[r] += v[r]*y; for (int k = 0; k < 3; k++) M3[r][k] += v[r]*v[k]; }
            }
            solve_linear(3, M3, B3, S3);
            uint32_t u5_b = f2u((float)S3[0]);
            for (int d5 = -3; d5 <= 3; d5++) {
                double c5 = (double)u2f(u5_b + d5);
                double a00=0,a01=0,a11=0,b0=0,b1=0;
                for (int i = 0; i < nbins; i++) {
                    double u = xs[i], u2 = u*u, y = ys[i] - u - u2*(0.5 + u*(c3 + u*(c4 + u*c5)));
                    double v0 = u2*u2*u2, v1 = v0*u;
                    a00+=v0*v0; a01+=v0*v1; a11+=v1*v1; b0+=v0*y; b1+=v1*y;
                }
                double c6_est = (a11*b0 - a01*b1) / (a00*a11 - a01*a01);
                uint32_t u6_b = f2u((float)c6_est);
                for (int d6 = -3; d6 <= 3; d6++) {
                    double c6 = (double)u2f(u6_b + d6);
                    double num=0, den=0;
                    for (int i = 0; i < nbins; i++) {
                        double u = xs[i], u2 = u*u, y = ys[i] - u - u2*(0.5 + u*(c3 + u*(c4 + u*(c5 + u*c6))));
                        double v = u2*u2*u2*u;
                        num += v*y; den += v*v;
                    }
                    uint32_t u7_b = f2u((float)(num/den));
                    for (int d7 = -3; d7 <= 3; d7++) {
                        float tc[6] = {0.5f, (float)c3, (float)c4, (float)c5, (float)c6, u2f(u7_b + d7)};
                        uint64_t m = 0;
                        for (size_t i = 0; i < npts; i++) {
                            if (f2u(eval_expm1_tree(u2f(pts_u[i]), tc, best_t)) != pts_y[i]) {
                                m++;
                                if (m >= bm) break;
                            }
                        }
                        if (m < bm) {
                            bm = m;
                            for (int k = 0; k < 6; k++) best_c[k] = tc[k];
                            printf("  NEW BEST m=%llu: [0x%08x, 0x%08x, 0x%08x, 0x%08x, 0x%08x, 0x%08x]\n",
                                   bm, f2u(tc[0]), f2u(tc[1]), f2u(tc[2]), f2u(tc[3]), f2u(tc[4]), f2u(tc[5]));
                            if (bm == 0) goto done_k0;
                        }
                    }
                }
            }
        }
    }
done_k0:
    printf("Best tree %d misses = %llu / %zu\n", best_t, bm, npts);
    for (int k = 0; k < 6; k++) printf("  c[%d] (r^%d) = %.9g (0x%08x)\n", k, k+2, best_c[k], f2u(best_c[k]));

    free(in); free(ym); free(pts_u); free(pts_y);
    return 0;
}
