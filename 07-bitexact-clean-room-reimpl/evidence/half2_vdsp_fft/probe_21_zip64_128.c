#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void fft4(const float *ir, const float *ii, int stride, float *or_, float *oi) {
    float a0r = ir[0] + ir[2*stride], a0i = ii[0] + ii[2*stride];
    float a1r = ir[0] - ir[2*stride], a1i = ii[0] - ii[2*stride];
    float b0r = ir[stride] + ir[3*stride], b0i = ii[stride] + ii[3*stride];
    float b1r = ir[stride] - ir[3*stride], b1i = ii[stride] - ii[3*stride];
    or_[0] = a0r + b0r; oi[0] = a0i + b0i;
    or_[2] = a0r - b0r; oi[2] = a0i - b0i;
    or_[1] = a1r + b1i; oi[1] = a1i - b1r;
    or_[3] = a1r - b1i; oi[3] = a1i + b1r;
}

static void fft8(const float *ir, const float *ii, int stride, float *xr, float *xi) {
    float er[4], ei[4], or_[4], oi[4];
    fft4(ir, ii, stride * 2, er, ei);
    fft4(ir + stride, ii + stride, stride * 2, or_, oi);
    const float s2 = (float)M_SQRT1_2;
    xr[0] = er[0] + or_[0]; xi[0] = ei[0] + oi[0];
    xr[4] = er[0] - or_[0]; xi[4] = ei[0] - oi[0];
    xr[2] = er[2] + oi[2]; xi[2] = ei[2] - or_[2];
    xr[6] = er[2] - oi[2]; xi[6] = ei[2] + or_[2];
    float t1r = s2 * (or_[1] + oi[1]), t1i = s2 * (oi[1] - or_[1]);
    xr[1] = er[1] + t1r; xi[1] = ei[1] + t1i;
    xr[5] = er[1] - t1r; xi[5] = ei[1] - t1i;
    float t3r = s2 * (oi[3] - or_[3]), t3i = -s2 * (or_[3] + oi[3]);
    xr[3] = er[3] + t3r; xi[3] = ei[3] + t3i;
    xr[7] = er[3] - t3r; xi[7] = ei[3] - t3i;
}

static void fft_r4_stage(int M, const float *f0r, const float *f0i,
                         const float *f1r, const float *f1i,
                         const float *f2r, const float *f2i,
                         const float *f3r, const float *f3i,
                         float *xr, float *xi) {
    int q = M / 4;
    for (int k = 0; k < q; k++) {
        float a0r = f0r[k], a0i = f0i[k];
        if (k == 0) {
            float t0r = a0r + f2r[0], t0i = a0i + f2i[0];
            float t1r = a0r - f2r[0], t1i = a0i - f2i[0];
            float t2r = f1r[0] + f3r[0], t2i = f1i[0] + f3i[0];
            float t3r = f1r[0] - f3r[0], t3i = f1i[0] - f3i[0];
            xr[0] = t0r+t2r; xi[0] = t0i+t2i; xr[2*q] = t0r-t2r; xi[2*q] = t0i-t2i;
            xr[q] = t1r+t3i; xi[q] = t1i-t3r; xr[3*q] = t1r-t3i; xi[3*q] = t1i+t3r;
            continue;
        }
        double ang1 = 2.0 * M_PI * k / M;
        float t1 = (float)tan(ang1), t2 = (float)tan(2*ang1), t3 = (float)tan(3*ang1);
        float c1 = (float)cos(ang1), c2 = (float)cos(2*ang1);
        float R = (float)(cos(3*ang1) / cos(ang1));
        float u1r = fmaf(t1, f1i[k], f1r[k]), u1i = fmaf(-t1, f1r[k], f1i[k]);
        float u2r = fmaf(t2, f2i[k], f2r[k]), u2i = fmaf(-t2, f2r[k], f2i[k]);
        float u3r = fmaf(t3, f3i[k], f3r[k]), u3i = fmaf(-t3, f3r[k], f3i[k]);
        float t0r = fmaf(c2, u2r, a0r), t0i = fmaf(c2, u2i, a0i);
        float t1r = fmaf(-c2, u2r, a0r), t1i = fmaf(-c2, u2i, a0i);
        float t2r = fmaf(R, u3r, u1r), t2i = fmaf(R, u3i, u1i);
        float t3r = fmaf(-R, u3r, u1r), t3i = fmaf(-R, u3i, u1i);
        xr[k] = fmaf(c1, t2r, t0r); xi[k] = fmaf(c1, t2i, t0i);
        xr[k+2*q] = fmaf(-c1, t2r, t0r); xi[k+2*q] = fmaf(-c1, t2i, t0i);
        xr[k+q] = fmaf(c1, t3i, t1r); xi[k+q] = fmaf(-c1, t3r, t1i);
        xr[k+3*q] = fmaf(-c1, t3i, t1r); xi[k+3*q] = fmaf(c1, t3r, t1i);
    }
}

static void fft_rec(int M, const float *ir, const float *ii, int stride, float *xr, float *xi) {
    if (M == 4) { fft4(ir, ii, stride, xr, xi); return; }
    if (M == 8) { fft8(ir, ii, stride, xr, xi); return; }
    int q = M / 4;
    float f0r[32], f0i[32], f1r[32], f1i[32], f2r[32], f2i[32], f3r[32], f3i[32];
    fft_rec(q, ir + 0*stride, ii + 0*stride, stride * 4, f0r, f0i);
    fft_rec(q, ir + 1*stride, ii + 1*stride, stride * 4, f1r, f1i);
    fft_rec(q, ir + 2*stride, ii + 2*stride, stride * 4, f2r, f2i);
    fft_rec(q, ir + 3*stride, ii + 3*stride, stride * 4, f3r, f3i);
    fft_r4_stage(M, f0r, f0i, f1r, f1i, f2r, f2i, f3r, f3i, xr, xi);
}

static void inspect_M(int M) {
    int log2m = __builtin_ctz(M);
    int q = M / 4;
    FFTSetup setup = vDSP_create_fftsetup(log2m, kFFTRadix2);
    int k_diffs[32] = {0};
    uint32_t rng = 0x10203040u + M;
    for (int t = 0; t < 200; t++) {
        float in_r[128], in_i[128], ref_r[128], ref_i[128], xr[128], xi[128];
        for (int i = 0; i < M; i++) {
            rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
            rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        }
        memcpy(ref_r, in_r, M * 4); memcpy(ref_i, in_i, M * 4);
        DSPSplitComplex ref = {ref_r, ref_i};
        vDSP_fft_zip(setup, &ref, 1, log2m, kFFTDirection_Forward);
        fft_rec(M, in_r, in_i, 1, xr, xi);
        for (int k = 0; k < q; k++) {
            for (int j = 0; j < 4; j++) {
                int idx = k + j * q;
                if (f2u(xr[idx]) != f2u(ref_r[idx]) || f2u(xi[idx]) != f2u(ref_i[idx])) k_diffs[k]++;
            }
        }
    }
    printf("=== M=%d per-k diffs (out of 800 complex bins per k) ===\n", M);
    for (int k = 0; k < q; k++) {
        if (k_diffs[k] > 0) printf("  k=%2d: %d diffs\n", k, k_diffs[k]);
    }
    // Now for each failing k, probe r[1]=1, r[2]=1, r[3]=1!
    for (int k = 0; k < q; k++) {
        if (k_diffs[k] == 0) continue;
        printf("  Impulse check for M=%d k=%d:\n", M, k);
        for (int src = 1; src <= 3; src++) {
            float rr[128]={0}, ii[128]={0}, xr[128], xi[128];
            rr[src] = 1.0f;
            fft_rec(M, rr, ii, 1, xr, xi);
            DSPSplitComplex ref = {rr, ii};
            vDSP_fft_zip(setup, &ref, 1, log2m, kFFTDirection_Forward);
            printf("    src=%d: ref=(%08x,%08x) ours=(%08x,%08x) diff=(%d,%d)\n",
                   src, f2u(rr[k]), f2u(ii[k]), f2u(xr[k]), f2u(xi[k]),
                   (int)f2u(rr[k])-(int)f2u(xr[k]), (int)f2u(ii[k])-(int)f2u(xi[k]));
        }
    }
    vDSP_destroy_fftsetup(setup);
}

int main(void) {
    inspect_M(64);
    inspect_M(128);
    return 0;
}
