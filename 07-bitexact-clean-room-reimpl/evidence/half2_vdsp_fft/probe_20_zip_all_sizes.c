#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void fft4(const float *ir, const float *ii, int stride, float *or_, float *oi, int inv) {
    float a0r = ir[0] + ir[2*stride], a0i = ii[0] + ii[2*stride];
    float a1r = ir[0] - ir[2*stride], a1i = ii[0] - ii[2*stride];
    float b0r = ir[stride] + ir[3*stride], b0i = ii[stride] + ii[3*stride];
    float b1r = ir[stride] - ir[3*stride], b1i = ii[stride] - ii[3*stride];
    or_[0] = a0r + b0r; oi[0] = a0i + b0i;
    or_[2] = a0r - b0r; oi[2] = a0i - b0i;
    if (!inv) {
        or_[1] = a1r + b1i; oi[1] = a1i - b1r;
        or_[3] = a1r - b1i; oi[3] = a1i + b1r;
    } else {
        or_[1] = a1r - b1i; oi[1] = a1i + b1r;
        or_[3] = a1r + b1i; oi[3] = a1i - b1r;
    }
}

static void fft8(const float *ir, const float *ii, int stride, float *xr, float *xi, int inv) {
    float er[4], ei[4], or_[4], oi[4];
    fft4(ir, ii, stride * 2, er, ei, inv);
    fft4(ir + stride, ii + stride, stride * 2, or_, oi, inv);
    const float s2 = (float)M_SQRT1_2;
    xr[0] = er[0] + or_[0]; xi[0] = ei[0] + oi[0];
    xr[4] = er[0] - or_[0]; xi[4] = ei[0] - oi[0];
    if (!inv) {
        xr[2] = er[2] + oi[2]; xi[2] = ei[2] - or_[2];
        xr[6] = er[2] - oi[2]; xi[6] = ei[2] + or_[2];
        float t1r = s2 * (or_[1] + oi[1]), t1i = s2 * (oi[1] - or_[1]);
        xr[1] = er[1] + t1r; xi[1] = ei[1] + t1i;
        xr[5] = er[1] - t1r; xi[5] = ei[1] - t1i;
        float t3r = s2 * (oi[3] - or_[3]), t3i = -s2 * (or_[3] + oi[3]);
        xr[3] = er[3] + t3r; xi[3] = ei[3] + t3i;
        xr[7] = er[3] - t3r; xi[7] = ei[3] - t3i;
    } else {
        xr[2] = er[2] - oi[2]; xi[2] = ei[2] + or_[2];
        xr[6] = er[2] + oi[2]; xi[6] = ei[2] - or_[2];
        float t1r = s2 * (or_[1] - oi[1]), t1i = s2 * (oi[1] + or_[1]);
        xr[1] = er[1] + t1r; xi[1] = ei[1] + t1i;
        xr[5] = er[1] - t1r; xi[5] = ei[1] - t1i;
        float t3r = -s2 * (or_[3] + oi[3]), t3i = s2 * (or_[3] - oi[3]);
        xr[3] = er[3] + t3r; xi[3] = ei[3] + t3i;
        xr[7] = er[3] - t3r; xi[7] = ei[3] - t3i;
    }
}

// Recursive DIT Radix-4 (with base case fft4 or fft8)
static void fft_r4_stage(int M, const float *f0r, const float *f0i,
                         const float *f1r, const float *f1i,
                         const float *f2r, const float *f2i,
                         const float *f3r, const float *f3i,
                         float *xr, float *xi, int inv) {
    int q = M / 4;
    for (int k = 0; k < q; k++) {
        float a0r = f0r[k], a0i = f0i[k];
        if (k == 0) {
            float t0r = a0r + f2r[0], t0i = a0i + f2i[0];
            float t1r = a0r - f2r[0], t1i = a0i - f2i[0];
            float t2r = f1r[0] + f3r[0], t2i = f1i[0] + f3i[0];
            float t3r = f1r[0] - f3r[0], t3i = f1i[0] - f3i[0];
            xr[0]     = t0r + t2r; xi[0]     = t0i + t2i;
            xr[2*q]   = t0r - t2r; xi[2*q]   = t0i - t2i;
            if (!inv) {
                xr[q]   = t1r + t3i; xi[q]   = t1i - t3r;
                xr[3*q] = t1r - t3i; xi[3*q] = t1i + t3r;
            } else {
                xr[q]   = t1r - t3i; xi[q]   = t1i + t3r;
                xr[3*q] = t1r + t3i; xi[3*q] = t1i - t3r;
            }
            continue;
        }
        double ang1 = 2.0 * M_PI * k / M;
        double ang2 = 2.0 * ang1;
        double ang3 = 3.0 * ang1;
        float t1 = (float)tan(ang1);
        float t2 = (float)tan(ang2);
        float t3 = (float)tan(ang3);
        float c1 = (float)cos(ang1);
        float c2 = (float)cos(ang2);
        float R  = (float)(cos(ang3) / cos(ang1));
        if (inv) { t1 = -t1; t2 = -t2; t3 = -t3; }

        float u1r = fmaf(t1, f1i[k], f1r[k]), u1i = fmaf(-t1, f1r[k], f1i[k]);
        float u2r = fmaf(t2, f2i[k], f2r[k]), u2i = fmaf(-t2, f2r[k], f2i[k]);
        float u3r = fmaf(t3, f3i[k], f3r[k]), u3i = fmaf(-t3, f3r[k], f3i[k]);

        float t0r = fmaf(c2, u2r, a0r), t0i = fmaf(c2, u2i, a0i);
        float t1r = fmaf(-c2, u2r, a0r), t1i = fmaf(-c2, u2i, a0i);
        float t2r = fmaf(R, u3r, u1r), t2i = fmaf(R, u3i, u1i);
        float t3r = fmaf(-R, u3r, u1r), t3i = fmaf(-R, u3i, u1i);

        xr[k]     = fmaf(c1, t2r, t0r);  xi[k]     = fmaf(c1, t2i, t0i);
        xr[k+2*q] = fmaf(-c1, t2r, t0r); xi[k+2*q] = fmaf(-c1, t2i, t0i);
        if (!inv) {
            xr[k+q]   = fmaf(c1, t3i, t1r);  xi[k+q]   = fmaf(-c1, t3r, t1i);
            xr[k+3*q] = fmaf(-c1, t3i, t1r); xi[k+3*q] = fmaf(c1, t3r, t1i);
        } else {
            xr[k+q]   = fmaf(-c1, t3i, t1r); xi[k+q]   = fmaf(c1, t3r, t1i);
            xr[k+3*q] = fmaf(c1, t3i, t1r);  xi[k+3*q] = fmaf(-c1, t3r, t1i);
        }
    }
}

// Option A: radix-4 down to base 4 or 8
static void fft_rec_A(int M, const float *ir, const float *ii, int stride, float *xr, float *xi, int inv) {
    if (M == 4) { fft4(ir, ii, stride, xr, xi, inv); return; }
    if (M == 8) { fft8(ir, ii, stride, xr, xi, inv); return; }
    int q = M / 4;
    float f0r[32], f0i[32], f1r[32], f1i[32], f2r[32], f2i[32], f3r[32], f3i[32];
    fft_rec_A(q, ir + 0*stride, ii + 0*stride, stride * 4, f0r, f0i, inv);
    fft_rec_A(q, ir + 1*stride, ii + 1*stride, stride * 4, f1r, f1i, inv);
    fft_rec_A(q, ir + 2*stride, ii + 2*stride, stride * 4, f2r, f2i, inv);
    fft_rec_A(q, ir + 3*stride, ii + 3*stride, stride * 4, f3r, f3i, inv);
    fft_r4_stage(M, f0r, f0i, f1r, f1i, f2r, f2i, f3r, f3i, xr, xi, inv);
}

// Option B: radix-2 at top if odd log2M, then pure radix-4!
static void fft_rec_B(int M, const float *ir, const float *ii, int stride, float *xr, float *xi, int inv) {
    if (M == 4) { fft4(ir, ii, stride, xr, xi, inv); return; }
    if (M == 8) { fft8(ir, ii, stride, xr, xi, inv); return; }
    int log2m = __builtin_ctz(M);
    if (log2m & 1) {
        int h = M / 2;
        float er[64], ei[64], or_[64], oi[64];
        fft_rec_B(h, ir, ii, stride * 2, er, ei, inv);
        fft_rec_B(h, ir + stride, ii + stride, stride * 2, or_, oi, inv);
        for (int k = 0; k < h; k++) {
            if (k == 0) {
                xr[0] = er[0] + or_[0]; xi[0] = ei[0] + oi[0];
                xr[h] = er[0] - or_[0]; xi[h] = ei[0] - oi[0];
            } else {
                double ang = 2.0 * M_PI * k / M;
                float c = (float)cos(ang), t = (float)tan(ang);
                if (inv) t = -t;
                float ur = fmaf(t, oi[k], or_[k]), ui = fmaf(-t, or_[k], oi[k]);
                xr[k]   = fmaf(c, ur, er[k]);  xi[k]   = fmaf(c, ui, ei[k]);
                xr[k+h] = fmaf(-c, ur, er[k]); xi[k+h] = fmaf(-c, ui, ei[k]);
            }
        }
        return;
    }
    int q = M / 4;
    float f0r[32], f0i[32], f1r[32], f1i[32], f2r[32], f2i[32], f3r[32], f3i[32];
    fft_rec_B(q, ir + 0*stride, ii + 0*stride, stride * 4, f0r, f0i, inv);
    fft_rec_B(q, ir + 1*stride, ii + 1*stride, stride * 4, f1r, f1i, inv);
    fft_rec_B(q, ir + 2*stride, ii + 2*stride, stride * 4, f2r, f2i, inv);
    fft_rec_B(q, ir + 3*stride, ii + 3*stride, stride * 4, f3r, f3i, inv);
    fft_r4_stage(M, f0r, f0i, f1r, f1i, f2r, f2i, f3r, f3i, xr, xi, inv);
}

static void test_M(int M) {
    int log2m = __builtin_ctz(M);
    FFTSetup setup = vDSP_create_fftsetup(log2m, kFFTRadix2);
    uint32_t rng = 0x10203040u + M;
    int da_f = 0, da_i = 0, db_f = 0, db_i = 0, da_iswap = 0;

    for (int t = 0; t < 200; t++) {
        float in_r[128], in_i[128], ref_r[128], ref_i[128], xr[128], xi[128];
        for (int i = 0; i < M; i++) {
            rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
            rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        }

        // FWD
        memcpy(ref_r, in_r, M * 4); memcpy(ref_i, in_i, M * 4);
        DSPSplitComplex ref = {ref_r, ref_i};
        vDSP_fft_zip(setup, &ref, 1, log2m, kFFTDirection_Forward);

        fft_rec_A(M, in_r, in_i, 1, xr, xi, 0);
        for (int i = 0; i < M; i++) { if (f2u(xr[i])!=f2u(ref_r[i])) da_f++; if (f2u(xi[i])!=f2u(ref_i[i])) da_f++; }

        fft_rec_B(M, in_r, in_i, 1, xr, xi, 0);
        for (int i = 0; i < M; i++) { if (f2u(xr[i])!=f2u(ref_r[i])) db_f++; if (f2u(xi[i])!=f2u(ref_i[i])) db_f++; }

        // INV
        memcpy(ref_r, in_r, M * 4); memcpy(ref_i, in_i, M * 4);
        vDSP_fft_zip(setup, &ref, 1, log2m, kFFTDirection_Inverse);

        fft_rec_A(M, in_r, in_i, 1, xr, xi, 1);
        for (int i = 0; i < M; i++) { if (f2u(xr[i])!=f2u(ref_r[i])) da_i++; if (f2u(xi[i])!=f2u(ref_i[i])) da_i++; }

        // INV via swap (r, i) -> FWD -> swap back!
        fft_rec_A(M, in_i, in_r, 1, xi, xr, 0);
        for (int i = 0; i < M; i++) { if (f2u(xr[i])!=f2u(ref_r[i])) da_iswap++; if (f2u(xi[i])!=f2u(ref_i[i])) da_iswap++; }

        fft_rec_B(M, in_r, in_i, 1, xr, xi, 1);
        for (int i = 0; i < M; i++) { if (f2u(xr[i])!=f2u(ref_r[i])) db_i++; if (f2u(xi[i])!=f2u(ref_i[i])) db_i++; }
    }
    printf("M=%3d (200 trials): A_FWD=%d B_FWD=%d | A_INV=%d A_INV_swap=%d B_INV=%d\n",
           M, da_f, db_f, da_i, da_iswap, db_i);
    vDSP_destroy_fftsetup(setup);
}

int main(void) {
    int ms[] = {4, 8, 16, 32, 64, 128};
    for (int i = 0; i < 6; i++) test_M(ms[i]);
    return 0;
}
