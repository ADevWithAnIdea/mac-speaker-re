#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static float *alloc64(size_t count) {
    void *p = NULL;
    size_t bytes = ((count * sizeof(float) + 63) / 64) * 64;
    if (posix_memalign(&p, 64, bytes) != 0) abort();
    memset(p, 0, bytes);
    return (float *)p;
}

static void test_fused_ab_unpack(int N) {
    int half = N / 2;
    vDSP_DFT_Setup r_fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup c_fwd = vDSP_DFT_zop_CreateSetup(NULL, half, vDSP_DFT_FORWARD);
    float *in_r = alloc64(half + 16), *in_i = alloc64(half + 16);
    float *rr = alloc64(half + 16), *ri = alloc64(half + 16);
    float *zr = alloc64(half + 16), *zi = alloc64(half + 16);

    // 1. Check (1 - s) + (1 + s) == 0x3fffffff pattern on x[0] = 1!
    in_r[0] = 1.0f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, rr, ri);
    int m_dbl = 0, m_sinf = 0, m_half = 0;
    for (int k = 1; k < half; k++) {
        double sd = sin(2.0 * M_PI * k / N);
        float a1 = (float)(1.0 - sd) + (float)(1.0 + sd);
        float s_f = (float)sd;
        float a2 = (1.0f - s_f) + (1.0f + s_f);
        float a3 = (float)(0.5 - 0.5*sd) * 2.0f + (float)(0.5 + 0.5*sd) * 2.0f;
        if (f2u(rr[k]) != f2u(a1)) m_dbl++;
        if (f2u(rr[k]) != f2u(a2)) m_sinf++;
        if (f2u(rr[k]) != f2u(a3)) m_half++;
    }
    printf("N=%4d x[0]=1 pattern match: dbl(1+-s)=%d flt(1+-s)=%d half=%d (out of %d)\n",
           N, m_dbl, m_sinf, m_half, half - 1);

    // 2. Check in_r[0]=0.3f, in_i[0]=0.7f across ALL k = 1..half-1 with A=(1-s, -c), B=(1+s, +c) FMA orders!
    in_r[0] = 0.3f; in_i[0] = 0.7f;
    vDSP_DFT_Execute(r_fwd, in_r, in_i, rr, ri);
    for (int v = 0; v < 6; v++) {
        int d = 0;
        for (int k = 1; k < half; k++) {
            double ang = 2.0 * M_PI * k / N;
            float ap = (float)(1.0 - sin(ang)); // 1 - s
            float bp = (float)(1.0 + sin(ang)); // 1 + s
            float c  = (float)cos(ang);
            float xr = 0.3f, xi = 0.7f;
            float yr = 0.3f, yi = -0.7f; // conj(Z[m]) = (0.3, -0.7)
            float or_ = 0, oi = 0;
            if (v == 0) {
                // Separate complex products then add: A*Z[k] + B*conj(Z[m])
                // A*Z = (ap*xr + c*xi) + i*(ap*xi - c*xr)
                // B*Y = (bp*yr - c*yi) + i*(bp*yi + c*yr)
                float a_r = fmaf(c, xi, ap * xr), a_i = fmaf(-c, xr, ap * xi);
                float b_r = fmaf(-c, yi, bp * yr), b_i = fmaf(c, yr, bp * yi);
                or_ = a_r + b_r; oi = a_i + b_i;
            } else if (v == 1) {
                // 4-FMA sequential: A.re*xr, -A.im*xi, B.re*yr, -B.im*yi
                or_ = ap * xr; or_ = fmaf(c, xi, or_); or_ = fmaf(bp, yr, or_); or_ = fmaf(-c, yi, or_);
                oi  = ap * xi; oi  = fmaf(-c, xr, oi); oi  = fmaf(bp, yi, oi);  oi  = fmaf(c, yr, oi);
            } else if (v == 2) {
                // Separate (ap*xr + bp*yr) + c*(xi - yi)?
                float a_r = fmaf(ap, xr, c * xi), a_i = fmaf(ap, xi, -(c * xr));
                float b_r = fmaf(bp, yr, -(c * yi)), b_i = fmaf(bp, yi, c * yr);
                or_ = a_r + b_r; oi = a_i + b_i;
            } else if (v == 3) {
                // B*Y first, then A*Z!
                or_ = bp * yr; or_ = fmaf(-c, yi, or_); or_ = fmaf(ap, xr, or_); or_ = fmaf(c, xi, or_);
                oi  = bp * yi; oi  = fmaf(c, yr, oi);   oi  = fmaf(ap, xi, oi);  oi  = fmaf(-c, xr, oi);
            } else if (v == 4) {
                // Separate non-FMA A*Z + B*Y
                float a_r = ap * xr + c * xi, a_i = ap * xi - c * xr;
                float b_r = bp * yr - c * yi, b_i = bp * yi + c * yr;
                or_ = a_r + b_r; oi = a_i + b_i;
            } else {
                // Pair real parts then imag parts: (ap*xr + bp*yr) + (c*xi - c*yi)
                or_ = fmaf(bp, yr, ap * xr); or_ = fmaf(c, xi, or_); or_ = fmaf(-c, yi, or_);
                oi  = fmaf(bp, yi, ap * xi); oi  = fmaf(-c, xr, oi); oi  = fmaf(c, yr, oi);
            }
            if (f2u(rr[k]) != f2u(or_) || f2u(ri[k]) != f2u(oi)) d++;
        }
        printf("  in=(0.3,0.7) V%d: diffs=%d/%d\n", v, d, half - 1);
    }

    // 3. Test FULL random complex input: vDSP_DFT_zop(half, 64B) + V0..V5 vs vDSP_DFT_zrop(N, 64B)!
    uint32_t rng = 0x55AA3344u + N;
    for (int i = 0; i < half; i++) {
        rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
    }
    vDSP_DFT_Execute(r_fwd, in_r, in_i, rr, ri);
    vDSP_DFT_Execute(c_fwd, in_r, in_i, zr, zi);

    for (int v = 0; v < 6; v++) {
        int d = 0, mu = 0;
        for (int k = 1; k < half; k++) {
            int m = half - k;
            double ang = 2.0 * M_PI * k / N;
            float ap = (float)(1.0 - sin(ang));
            float bp = (float)(1.0 + sin(ang));
            float c  = (float)cos(ang);
            float xr = zr[k], xi = zi[k];
            float yr = zr[m], yi = -zi[m]; // conj(Z[m])
            float or_ = 0, oi = 0;
            if (v == 0) {
                float a_r = fmaf(c, xi, ap * xr), a_i = fmaf(-c, xr, ap * xi);
                float b_r = fmaf(-c, yi, bp * yr), b_i = fmaf(c, yr, bp * yi);
                or_ = a_r + b_r; oi = a_i + b_i;
            } else if (v == 1) {
                or_ = ap * xr; or_ = fmaf(c, xi, or_); or_ = fmaf(bp, yr, or_); or_ = fmaf(-c, yi, or_);
                oi  = ap * xi; oi  = fmaf(-c, xr, oi); oi  = fmaf(bp, yi, oi);  oi  = fmaf(c, yr, oi);
            } else if (v == 2) {
                float a_r = fmaf(ap, xr, c * xi), a_i = fmaf(ap, xi, -(c * xr));
                float b_r = fmaf(bp, yr, -(c * yi)), b_i = fmaf(bp, yi, c * yr);
                or_ = a_r + b_r; oi = a_i + b_i;
            } else if (v == 3) {
                or_ = bp * yr; or_ = fmaf(-c, yi, or_); or_ = fmaf(ap, xr, or_); or_ = fmaf(c, xi, or_);
                oi  = bp * yi; oi  = fmaf(c, yr, oi);   oi  = fmaf(ap, xi, oi);  oi  = fmaf(-c, xr, oi);
            } else if (v == 4) {
                float a_r = ap * xr + c * xi, a_i = ap * xi - c * xr;
                float b_r = bp * yr - c * yi, b_i = bp * yi + c * yr;
                or_ = a_r + b_r; oi = a_i + b_i;
            } else {
                or_ = fmaf(bp, yr, ap * xr); or_ = fmaf(c, xi, or_); or_ = fmaf(-c, yi, or_);
                oi  = fmaf(bp, yi, ap * xi); oi  = fmaf(-c, xr, oi); oi  = fmaf(c, yr, oi);
            }
            int dr = abs((int)f2u(rr[k]) - (int)f2u(or_));
            int di = abs((int)f2u(ri[k]) - (int)f2u(oi));
            if (dr) d++;
            if (di) d++;
            if (dr > mu) mu = dr;
            if (di > mu) mu = di;
        }
        printf("  FULL random V%d: diffs=%d/%d max_ulp=%d\n", v, d, 2*(half-1), mu);
    }

    vDSP_DFT_DestroySetup(r_fwd); vDSP_DFT_DestroySetup(c_fwd);
    free(in_r); free(in_i); free(rr); free(ri); free(zr); free(zi);
}

int main(void) {
    test_fused_ab_unpack(640);
    test_fused_ab_unpack(1024);
    return 0;
}
