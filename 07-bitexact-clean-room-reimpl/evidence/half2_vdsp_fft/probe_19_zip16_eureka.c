#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static void fft4_fwd(const float *ir, const float *ii, int stride, float *or_, float *oi) {
    float a0r = ir[0] + ir[2*stride], a0i = ii[0] + ii[2*stride];
    float a1r = ir[0] - ir[2*stride], a1i = ii[0] - ii[2*stride];
    float b0r = ir[stride] + ir[3*stride], b0i = ii[stride] + ii[3*stride];
    float b1r = ir[stride] - ir[3*stride], b1i = ii[stride] - ii[3*stride];
    or_[0] = a0r + b0r; oi[0] = a0i + b0i;
    or_[2] = a0r - b0r; oi[2] = a0i - b0i;
    or_[1] = a1r + b1i; oi[1] = a1i - b1r;
    or_[3] = a1r - b1i; oi[3] = a1i + b1r;
}

int main(void) {
    FFTSetup setup = vDSP_create_fftsetup(4, kFFTRadix2);

    // Precompute C[m] = (float)cos(2*pi*m/16), T[m] = (float)tan(2*pi*m/16)
    // And R[k] = (float)(cos(2*pi*3*k/16) / cos(2*pi*k/16))  (also test float division C[3k]/C[k]!)
    float C[16], T[16];
    for (int m = 0; m < 16; m++) {
        double ang = 2.0 * M_PI * m / 16.0;
        C[m] = (float)cos(ang);
        T[m] = (float)tan(ang);
    }

    // 1. First test r[3]=x, im[3]=y alone at Z[1] and Z[3]!
    uint32_t rng = 0x11119999u;
    int d_r3_z1_d = 0, d_r3_z1_f = 0, d_r3_z3_d = 0, d_r3_z3_f = 0;
    float r1_d = (float)(cos(3*M_PI/8) / cos(M_PI/8)); // = tan(pi/8)
    float r1_f = C[3] / C[1];
    float r3_d = (float)(cos(9*M_PI/8) / cos(3*M_PI/8)); // = -cot(pi/8)
    float r3_f = C[9] / C[3];
    printf("r1_d=%08x r1_f=%08x | r3_d=%08x r3_f=%08x\n", f2u(r1_d), f2u(r1_f), f2u(r3_d), f2u(r3_f));

    for (int t = 0; t < 1000; t++) {
        rng = rng * 1664525u + 1013904223u; float a = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; float b = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        float rr[16]={0}, ii[16]={0}; rr[3] = a; ii[3] = b;
        DSPSplitComplex sc = {rr, ii};
        vDSP_fft_zip(setup, &sc, 1, 4, kFFTDirection_Forward);

        // k=1: u3 = (a + T[3]*b, b - T[3]*a), then * R1, then * C[1]
        float u3r = fmaf(T[3], b, a), u3i = fmaf(-T[3], a, b);
        if (f2u(rr[1]) != f2u(C[1]*(r1_d*u3r)) || f2u(ii[1]) != f2u(C[1]*(r1_d*u3i))) d_r3_z1_d++;
        if (f2u(rr[1]) != f2u(C[1]*(r1_f*u3r)) || f2u(ii[1]) != f2u(C[1]*(r1_f*u3i))) d_r3_z1_f++;

        // k=3: u3 = (a + T[9]*b, b - T[9]*a), then * R3, then * C[3]
        float v3r = fmaf(T[9], b, a), v3i = fmaf(-T[9], a, b);
        if (f2u(rr[3]) != f2u(C[3]*(r3_d*v3r)) || f2u(ii[3]) != f2u(C[3]*(r3_d*v3i))) d_r3_z3_d++;
        if (f2u(rr[3]) != f2u(C[3]*(r3_f*v3r)) || f2u(ii[3]) != f2u(C[3]*(r3_f*v3i))) d_r3_z3_f++;
    }
    printf("Isolated r[3] (1000 trials):\n");
    printf("  Z[1]: r1_d=%d r1_f=%d\n", d_r3_z1_d, d_r3_z1_f);
    printf("  Z[3]: r3_d=%d r3_f=%d\n", d_r3_z3_d, d_r3_z3_f);

    // 2. Now test FULL M=16 FWD (1000 trials) with the factored radix-4 butterfly!!
    int full_diffs_d = 0, full_diffs_f = 0;
    int bin_d[16] = {0}, bin_f[16] = {0};
    for (int trial = 0; trial < 1000; trial++) {
        float in_r[16], in_i[16], ref_r[16], ref_i[16];
        for (int i = 0; i < 16; i++) {
            rng = rng * 1664525u + 1013904223u; in_r[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
            rng = rng * 1664525u + 1013904223u; in_i[i] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        }
        memcpy(ref_r, in_r, 64); memcpy(ref_i, in_i, 64);
        DSPSplitComplex ref = {ref_r, ref_i};
        vDSP_fft_zip(setup, &ref, 1, 4, kFFTDirection_Forward);

        float f0r[4], f0i[4], f1r[4], f1i[4], f2r[4], f2i[4], f3r[4], f3i[4];
        fft4_fwd(in_r+0, in_i+0, 4, f0r, f0i);
        fft4_fwd(in_r+1, in_i+1, 4, f1r, f1i);
        fft4_fwd(in_r+2, in_i+2, 4, f2r, f2i);
        fft4_fwd(in_r+3, in_i+3, 4, f3r, f3i);

        for (int mode = 0; mode < 2; mode++) {
            float xr[16], xi[16];
            for (int k = 0; k < 4; k++) {
                float a0r = f0r[k], a0i = f0i[k];
                if (k == 0) {
                    float t0r = a0r + f2r[0], t0i = a0i + f2i[0];
                    float t1r = a0r - f2r[0], t1i = a0i - f2i[0];
                    float t2r = f1r[0] + f3r[0], t2i = f1i[0] + f3i[0];
                    float t3r = f1r[0] - f3r[0], t3i = f1i[0] - f3i[0];
                    xr[0]=t0r+t2r; xi[0]=t0i+t2i; xr[8]=t0r-t2r; xi[8]=t0i-t2i;
                    xr[4]=t1r+t3i; xi[4]=t1i-t3r; xr[12]=t1r-t3i; xi[12]=t1i+t3r;
                    continue;
                }
                int m1 = k, m2 = 2*k, m3 = 3*k;
                float u1r = fmaf(T[m1], f1i[k], f1r[k]), u1i = fmaf(-T[m1], f1r[k], f1i[k]);
                float u2r = fmaf(T[m2], f2i[k], f2r[k]), u2i = fmaf(-T[m2], f2r[k], f2i[k]);
                float u3r = fmaf(T[m3], f3i[k], f3r[k]), u3i = fmaf(-T[m3], f3r[k], f3i[k]);
                float c1 = C[m1], c2 = C[m2];
                float R = (mode == 0) ? (float)(cos(2.0*M_PI*m3/16.0) / cos(2.0*M_PI*m1/16.0)) : (C[m3] / C[m1]);
                float t0r = fmaf(c2, u2r, a0r), t0i = fmaf(c2, u2i, a0i);
                float t1r = fmaf(-c2, u2r, a0r), t1i = fmaf(-c2, u2i, a0i);
                float t2r = fmaf(R, u3r, u1r), t2i = fmaf(R, u3i, u1i);
                float t3r = fmaf(-R, u3r, u1r), t3i = fmaf(-R, u3i, u1i);
                xr[k]    = fmaf(c1, t2r, t0r); xi[k]    = fmaf(c1, t2i, t0i);
                xr[k+8]  = fmaf(-c1, t2r, t0r); xi[k+8]  = fmaf(-c1, t2i, t0i);
                xr[k+4]  = fmaf(c1, t3i, t1r); xi[k+4]  = fmaf(-c1, t3r, t1i);
                xr[k+12] = fmaf(-c1, t3i, t1r); xi[k+12] = fmaf(c1, t3r, t1i);
            }
            for (int i = 0; i < 16; i++) {
                if (f2u(xr[i]) != f2u(ref_r[i]) || f2u(xi[i]) != f2u(ref_i[i])) {
                    if (mode == 0) { full_diffs_d++; bin_d[i]++; }
                    else { full_diffs_f++; bin_f[i]++; }
                }
            }
        }
    }
    printf("\nFULL M=16 FWD (1000 trials):\n");
    printf("  mode=dbl_ratio: total=%d | per-bin:", full_diffs_d);
    for (int i = 0; i < 16; i++) printf(" %3d", bin_d[i]);
    printf("\n  mode=flt_ratio: total=%d | per-bin:", full_diffs_f);
    for (int i = 0; i < 16; i++) printf(" %3d", bin_f[i]);
    printf("\n");

    vDSP_destroy_fftsetup(setup);
    return 0;
}
