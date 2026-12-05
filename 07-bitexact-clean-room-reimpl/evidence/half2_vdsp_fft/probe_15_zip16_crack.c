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

static void cmul_tan(float a, float b, float c, float t, float *re, float *im) {
    *re = c * fmaf(t, b, a);
    *im = c * fmaf(-t, a, b);
}

int main(void) {
    FFTSetup setup = vDSP_create_fftsetup(4, kFFTRadix2);
    // Verify r[2]=0.3f -> Z[2] with c = (float)cos(M_PI/2), t = (float)tan(M_PI/2)!
    {
        float c = (float)cos(M_PI / 2.0), t = (float)tan(M_PI / 2.0);
        float re, im;
        cmul_tan(0.3f, 0.0f, c, t, &re, &im);
        printf("Check r[2]=0.3f: cmul_tan=(%08x, %08x) (expected 23a96e3c, be99999b)\n", f2u(re), f2u(im));
    }

    // Test full M=16 FWD with DIT-R4 (and DIF-R4) using tangent complex multiply!
    // Variants:
    // V0: separate c * fmaf(t, b, a), normal radix-4 adds, k=0..3 all use cmul_tan (except k=0)
    // V1: special-case W_16^2 = s2*(a+b), s2*(b-a) (and W_16^6) when |t|==1, else cmul_tan!
    // V2: FUSED FMA in radix-4: t0 = fmaf(c2, u2, a0), t1 = fmaf(-c2, u2, a0), t2 = fmaf(c3, u3, c1*u1), t3 = fmaf(-c3, u3, c1*u1)
    // V3: FUSED FMA in radix-4 with s2*(a+b) special-case!
    // V4: DIF-R4 with V1 (stage 1 does 4-pt on stride 4, applies twiddles W_16^(j*n) with cmul_tan/s2, stage 2 does 4-pt)
    // V5: FUSED FMA in radix-4: t2 = fmaf(c1, u1, c3*u3) ...
    int diffs[6] = {0};
    int bin_diffs[6][16] = {{0}};
    uint32_t rng = 0x12345678u;

    float C[16], T[16];
    for (int m = 0; m < 16; m++) {
        double ang = 2.0 * M_PI * m / 16.0;
        C[m] = (float)cos(ang);
        T[m] = (float)tan(ang);
    }
    const float S2 = (float)M_SQRT1_2;

    for (int trial = 0; trial < 500; trial++) {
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

        for (int v = 0; v < 4; v++) {
            float xr[16], xi[16];
            for (int k = 0; k < 4; k++) {
                float a0r = f0r[k], a0i = f0i[k];
                float a1r, a1i, a2r, a2i, a3r, a3i;
                float u1r, u1i, u2r, u2i, u3r, u3i;
                int m1 = k, m2 = 2*k, m3 = 3*k;
                if (k == 0) {
                    a1r = f1r[0]; a1i = f1i[0];
                    a2r = f2r[0]; a2i = f2i[0];
                    a3r = f3r[0]; a3i = f3i[0];
                    float t0r = a0r+a2r, t0i = a0i+a2i, t1r = a0r-a2r, t1i = a0i-a2i;
                    float t2r = a1r+a3r, t2i = a1i+a3i, t3r = a1r-a3r, t3i = a1i-a3i;
                    xr[0]=t0r+t2r; xi[0]=t0i+t2i; xr[8]=t0r-t2r; xi[8]=t0i-t2i;
                    xr[4]=t1r+t3i; xi[4]=t1i-t3r; xr[12]=t1r-t3i; xi[12]=t1i+t3r;
                    continue;
                }
                if (v == 0 || v == 1) {
                    if (v == 1 && m1 == 2) { a1r = S2*(f1r[k]+f1i[k]); a1i = S2*(f1i[k]-f1r[k]); }
                    else cmul_tan(f1r[k], f1i[k], C[m1], T[m1], &a1r, &a1i);

                    if (v == 1 && m2 == 2) { a2r = S2*(f2r[k]+f2i[k]); a2i = S2*(f2i[k]-f2r[k]); }
                    else if (v == 1 && m2 == 6) { a2r = S2*(f2i[k]-f2r[k]); a2i = -S2*(f2r[k]+f2i[k]); }
                    else cmul_tan(f2r[k], f2i[k], C[m2], T[m2], &a2r, &a2i);

                    if (v == 1 && m3 == 6) { a3r = S2*(f3i[k]-f3r[k]); a3i = -S2*(f3r[k]+f3i[k]); }
                    else cmul_tan(f3r[k], f3i[k], C[m3], T[m3], &a3r, &a3i);

                    float t0r = a0r+a2r, t0i = a0i+a2i, t1r = a0r-a2r, t1i = a0i-a2i;
                    float t2r = a1r+a3r, t2i = a1i+a3i, t3r = a1r-a3r, t3i = a1i-a3i;
                    xr[k]=t0r+t2r; xi[k]=t0i+t2i; xr[k+8]=t0r-t2r; xi[k+8]=t0i-t2i;
                    xr[k+4]=t1r+t3i; xi[k+4]=t1i-t3r; xr[k+12]=t1r-t3i; xi[k+12]=t1i+t3r;
                } else {
                    // Fused FMA: u = (a + t*b, b - t*a)
                    u1r = fmaf(T[m1], f1i[k], f1r[k]); u1i = fmaf(-T[m1], f1r[k], f1i[k]);
                    u2r = fmaf(T[m2], f2i[k], f2r[k]); u2i = fmaf(-T[m2], f2r[k], f2i[k]);
                    u3r = fmaf(T[m3], f3i[k], f3r[k]); u3i = fmaf(-T[m3], f3r[k], f3i[k]);
                    if (v == 3) {
                        if (m1 == 2) { u1r = f1r[k]+f1i[k]; u1i = f1i[k]-f1r[k]; }
                        if (m2 == 2) { u2r = f2r[k]+f2i[k]; u2i = f2i[k]-f2r[k]; }
                        if (m2 == 6) { u2r = f2r[k]-f2i[k]; u2i = f2i[k]+f2r[k]; } // C[6]=-S2!
                        if (m3 == 6) { u3r = f3r[k]-f3i[k]; u3i = f3i[k]+f3r[k]; }
                    }
                    float t0r = fmaf(C[m2], u2r, a0r), t0i = fmaf(C[m2], u2i, a0i);
                    float t1r = fmaf(-C[m2], u2r, a0r), t1i = fmaf(-C[m2], u2i, a0i);
                    a1r = C[m1]*u1r; a1i = C[m1]*u1i;
                    float t2r = fmaf(C[m3], u3r, a1r), t2i = fmaf(C[m3], u3i, a1i);
                    float t3r = fmaf(-C[m3], u3r, a1r), t3i = fmaf(-C[m3], u3i, a1i);
                    xr[k]=t0r+t2r; xi[k]=t0i+t2i; xr[k+8]=t0r-t2r; xi[k+8]=t0i-t2i;
                    xr[k+4]=t1r+t3i; xi[k+4]=t1i-t3r; xr[k+12]=t1r-t3i; xi[k+12]=t1i+t3r;
                }
            }
            for (int i = 0; i < 16; i++) {
                if (f2u(xr[i]) != f2u(ref_r[i]) || f2u(xi[i]) != f2u(ref_i[i])) {
                    diffs[v]++;
                    bin_diffs[v][i]++;
                }
            }
        }
    }

    for (int v = 0; v < 4; v++) {
        printf("V%d total diffs=%d | per-bin:", v, diffs[v]);
        for (int i = 0; i < 16; i++) printf(" %3d", bin_diffs[v][i]);
        printf("\n");
    }
    vDSP_destroy_fftsetup(setup);
    return 0;
}
