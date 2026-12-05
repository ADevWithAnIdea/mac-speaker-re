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

static void fft_r4_stage(int M, const float *f0r, const float *f0i,
                         const float *f1r, const float *f1i,
                         const float *f2r, const float *f2i,
                         const float *f3r, const float *f3i,
                         float *xr, float *xi, int inv, int mid_mode) {
    int q = M / 4;
    const float s2 = (float)M_SQRT1_2;
    for (int k = 0; k < q; k++) {
        float a0r = f0r[k], a0i = f0i[k];
        if (k == 0) {
            float t0r = a0r + f2r[0], t0i = a0i + f2i[0];
            float t1r = a0r - f2r[0], t1i = a0i - f2i[0];
            float t2r = f1r[0] + f3r[0], t2i = f1i[0] + f3i[0];
            float t3r = f1r[0] - f3r[0], t3i = f1i[0] - f3i[0];
            xr[0] = t0r+t2r; xi[0] = t0i+t2i; xr[2*q] = t0r-t2r; xi[2*q] = t0i-t2i;
            if (!inv) {
                xr[q] = t1r+t3i; xi[q] = t1i-t3r; xr[3*q] = t1r-t3i; xi[3*q] = t1i+t3r;
            } else {
                xr[q] = t1r-t3i; xi[q] = t1i+t3r; xr[3*q] = t1r+t3i; xi[3*q] = t1i-t3r;
            }
            continue;
        }
        if (k == q / 2 && mid_mode > 0) {
            // ang1 = pi/4, ang2 = pi/2, ang3 = 3*pi/4
            // Pure -i on f2 (for FWD): u2 = (f2i, -f2r), +i for INV: u2 = (-f2i, f2r)
            float t0r = !inv ? (a0r + f2i[k]) : (a0r - f2i[k]);
            float t0i = !inv ? (a0i - f2r[k]) : (a0i + f2r[k]);
            float t1r = !inv ? (a0r - f2i[k]) : (a0r + f2i[k]);
            float t1i = !inv ? (a0i + f2r[k]) : (a0i - f2r[k]);
            // f1*W^1 + f3*W^3:
            // For FWD: W^1 = s2*(1,-1), W^3 = s2*(-1,-1)
            //   u1 = (f1r+f1i, f1i-f1r), u3 = (f3i-f3r, -(f3r+f3i)) -> wait: R = cos(3pi/4)/cos(pi/4) = -1!
            //   u3_tan = (f3r - f3i, f3i + f3r), then R*u3_tan = (-f3r+f3i, -f3i-f3r)!
            //   t2 = u1 + R*u3 = u1 - u3_tan, t3 = u1 - R*u3 = u1 + u3_tan!
            float u1r = !inv ? (f1r[k] + f1i[k]) : (f1r[k] - f1i[k]);
            float u1i = !inv ? (f1i[k] - f1r[k]) : (f1i[k] + f1r[k]);
            float u3r = !inv ? (f3r[k] - f3i[k]) : (f3r[k] + f3i[k]);
            float u3i = !inv ? (f3i[k] + f3r[k]) : (f3i[k] - f3r[k]);
            float t2r = u1r - u3r, t2i = u1i - u3i;
            float t3r = u1r + u3r, t3i = u1i + u3i;
            if (mid_mode == 1) {
                // FMA with s2 into t0/t1!
                xr[k]     = fmaf(s2, t2r, t0r);  xi[k]     = fmaf(s2, t2i, t0i);
                xr[k+2*q] = fmaf(-s2, t2r, t0r); xi[k+2*q] = fmaf(-s2, t2i, t0i);
                if (!inv) {
                    xr[k+q]   = fmaf(s2, t3i, t1r);  xi[k+q]   = fmaf(-s2, t3r, t1i);
                    xr[k+3*q] = fmaf(-s2, t3i, t1r); xi[k+3*q] = fmaf(s2, t3r, t1i);
                } else {
                    xr[k+q]   = fmaf(-s2, t3i, t1r); xi[k+q]   = fmaf(s2, t3r, t1i);
                    xr[k+3*q] = fmaf(s2, t3i, t1r);  xi[k+3*q] = fmaf(-s2, t3r, t1i);
                }
            } else if (mid_mode == 2) {
                // Separate s2*t2 + t0!
                float p2r = s2 * t2r, p2i = s2 * t2i;
                float p3r = s2 * t3r, p3i = s2 * t3i;
                xr[k] = t0r + p2r; xi[k] = t0i + p2i;
                xr[k+2*q] = t0r - p2r; xi[k+2*q] = t0i - p2i;
                if (!inv) {
                    xr[k+q] = t1r + p3i; xi[k+q] = t1i - p3r;
                    xr[k+3*q] = t1r - p3i; xi[k+3*q] = t1i + p3r;
                } else {
                    xr[k+q] = t1r - p3i; xi[k+q] = t1i + p3r;
                    xr[k+3*q] = t1r + p3i; xi[k+3*q] = t1i - p3r;
                }
            } else if (mid_mode == 3) {
                // Separate s2*u1 and s2*u3 FIRST, then add!
                float a1r = s2 * u1r, a1i = s2 * u1i;
                float a3r = -s2 * u3r, a3i = -s2 * u3i;
                float q2r = a1r + a3r, q2i = a1i + a3i;
                float q3r = a1r - a3r, q3i = a1i - a3i;
                xr[k] = t0r + q2r; xi[k] = t0i + q2i;
                xr[k+2*q] = t0r - q2r; xi[k+2*q] = t0i - q2i;
                if (!inv) {
                    xr[k+q] = t1r + q3i; xi[k+q] = t1i - q3r;
                    xr[k+3*q] = t1r - q3i; xi[k+3*q] = t1i + q3r;
                } else {
                    xr[k+q] = t1r - q3i; xi[k+q] = t1i + q3r;
                    xr[k+3*q] = t1r + q3i; xi[k+3*q] = t1i - q3r;
                }
            } else if (mid_mode == 4) {
                // Combine (f1+f3) and (f1-f3) FIRST before multiplying by s2!
                // Wait: u1r - u3r = (f1r+f1i) - (f3r-f3i) = (f1r-f3r) + (f1i+f3i)!
                //       u1i - u3i = (f1i-f1r) - (f3i+f3r) = (f1i-f3i) - (f1r+f3r)!
                float d13r = f1r[k] - f3r[k], d13i = f1i[k] - f3i[k];
                float s13r = f1r[k] + f3r[k], s13i = f1i[k] + f3i[k];
                float v2r = !inv ? (d13r + s13i) : (d13r - s13i);
                float v2i = !inv ? (d13i - s13r) : (d13i + s13r);
                float v3r = !inv ? (s13r + d13i) : (s13r - d13i);
                float v3i = !inv ? (s13i - d13r) : (s13i + d13r);
                xr[k]     = fmaf(s2, v2r, t0r);  xi[k]     = fmaf(s2, v2i, t0i);
                xr[k+2*q] = fmaf(-s2, v2r, t0r); xi[k+2*q] = fmaf(-s2, v2i, t0i);
                if (!inv) {
                    xr[k+q]   = fmaf(s2, v3i, t1r);  xi[k+q]   = fmaf(-s2, v3r, t1i);
                    xr[k+3*q] = fmaf(-s2, v3i, t1r); xi[k+3*q] = fmaf(s2, v3r, t1i);
                } else {
                    xr[k+q]   = fmaf(-s2, v3i, t1r); xi[k+q]   = fmaf(s2, v3r, t1i);
                    xr[k+3*q] = fmaf(s2, v3i, t1r);  xi[k+3*q] = fmaf(-s2, v3r, t1i);
                }
            }
            continue;
        }
        double ang1 = 2.0 * M_PI * k / M;
        float t1 = (float)tan(ang1), t2 = (float)tan(2*ang1), t3 = (float)tan(3*ang1);
        float c1 = (float)cos(ang1), c2 = (float)cos(2*ang1);
        float R = (float)(cos(3*ang1) / cos(ang1));
        if (inv) { t1 = -t1; t2 = -t2; t3 = -t3; }
        float u1r = fmaf(t1, f1i[k], f1r[k]), u1i = fmaf(-t1, f1r[k], f1i[k]);
        float u2r = fmaf(t2, f2i[k], f2r[k]), u2i = fmaf(-t2, f2r[k], f2i[k]);
        float u3r = fmaf(t3, f3i[k], f3r[k]), u3i = fmaf(-t3, f3r[k], f3i[k]);
        float t0r = fmaf(c2, u2r, a0r), t0i = fmaf(c2, u2i, a0i);
        float t1r = fmaf(-c2, u2r, a0r), t1i = fmaf(-c2, u2i, a0i);
        float t2r = fmaf(R, u3r, u1r), t2i = fmaf(R, u3i, u1i);
        float t3r = fmaf(-R, u3r, u1r), t3i = fmaf(-R, u3i, u1i);
        xr[k] = fmaf(c1, t2r, t0r); xi[k] = fmaf(c1, t2i, t0i);
        xr[k+2*q] = fmaf(-c1, t2r, t0r); xi[k+2*q] = fmaf(-c1, t2i, t0i);
        if (!inv) {
            xr[k+q] = fmaf(c1, t3i, t1r); xi[k+q] = fmaf(-c1, t3r, t1i);
            xr[k+3*q] = fmaf(-c1, t3i, t1r); xi[k+3*q] = fmaf(c1, t3r, t1i);
        } else {
            xr[k+q] = fmaf(-c1, t3i, t1r); xi[k+q] = fmaf(c1, t3r, t1i);
            xr[k+3*q] = fmaf(c1, t3i, t1r); xi[k+3*q] = fmaf(-c1, t3r, t1i);
        }
    }
}

static void fft_rec(int M, const float *ir, const float *ii, int stride, float *xr, float *xi, int inv, int inner_mid, int outer_mid) {
    if (M == 4) { fft4(ir, ii, stride, xr, xi, inv); return; }
    if (M == 8) { fft8(ir, ii, stride, xr, xi, inv); return; }
    int q = M / 4;
    float f0r[32], f0i[32], f1r[32], f1i[32], f2r[32], f2i[32], f3r[32], f3i[32];
    fft_rec(q, ir + 0*stride, ii + 0*stride, stride * 4, f0r, f0i, inv, inner_mid, inner_mid);
    fft_rec(q, ir + 1*stride, ii + 1*stride, stride * 4, f1r, f1i, inv, inner_mid, inner_mid);
    fft_rec(q, ir + 2*stride, ii + 2*stride, stride * 4, f2r, f2i, inv, inner_mid, inner_mid);
    fft_rec(q, ir + 3*stride, ii + 3*stride, stride * 4, f3r, f3i, inv, inner_mid, inner_mid);
    fft_r4_stage(M, f0r, f0i, f1r, f1i, f2r, f2i, f3r, f3i, xr, xi, inv, outer_mid);
}

static void test_modes(int M) {
    int log2m = __builtin_ctz(M);
    FFTSetup setup = vDSP_create_fftsetup(log2m, kFFTRadix2);
    printf("=== M=%d ===\n", M);
    for (int im = 0; im <= 4; im++) {
        int df = 0, di = 0;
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
            fft_rec(M, in_r, in_i, 1, xr, xi, 0, im, 0);
            for (int i = 0; i < M; i++) { if (f2u(xr[i])!=f2u(ref_r[i])) df++; if (f2u(xi[i])!=f2u(ref_i[i])) df++; }

            memcpy(ref_r, in_r, M * 4); memcpy(ref_i, in_i, M * 4);
            vDSP_fft_zip(setup, &ref, 1, log2m, kFFTDirection_Inverse);
            fft_rec(M, in_r, in_i, 1, xr, xi, 1, im, 0);
            for (int i = 0; i < M; i++) { if (f2u(xr[i])!=f2u(ref_r[i])) di++; if (f2u(xi[i])!=f2u(ref_i[i])) di++; }
        }
        printf("  inner_mid=%d (outer_mid=0): FWD=%d INV=%d\n", im, df, di);
    }
    vDSP_destroy_fftsetup(setup);
}

int main(void) {
    test_modes(64);
    test_modes(128);
    return 0;
}
