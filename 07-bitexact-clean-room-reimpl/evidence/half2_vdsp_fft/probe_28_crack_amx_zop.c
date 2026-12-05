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

static void crack_step1_and_full_zop(int M, int C) {
    vDSP_DFT_Setup c_fwd = vDSP_DFT_zop_CreateSetup(NULL, M, vDSP_DFT_FORWARD);
    float *in_r = alloc64(M + 16), *in_i = alloc64(M + 16);
    float *out_r = alloc64(M + 16), *out_i = alloc64(M + 16);
    const int ord16[16] = {0, 1, 15, 2, 14, 3, 13, 4, 12, 5, 11, 6, 10, 7, 9, 8};

    // Test Step 1 (c = 0 only) on 100 trials across ALL plausible accumulation orders!
    uint32_t rng = 0x11223344u + M;
    int d_mode[8] = {0};
    int d_mode_re[8] = {0}, d_mode_im[8] = {0};
    for (int t = 0; t < 50; t++) {
        memset(in_r, 0, M * 4); memset(in_i, 0, M * 4);
        for (int r = 0; r < 16; r++) {
            rng = rng * 1664525u + 1013904223u; in_r[r * C] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
            rng = rng * 1664525u + 1013904223u; in_i[r * C] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        }
        vDSP_DFT_Execute(c_fwd, in_r, in_i, out_r, out_i);

        for (int k1 = 0; k1 < 16; k1++) {
            float wr[16], wi[16];
            for (int r = 0; r < 16; r++) {
                double ang = -2.0 * M_PI * k1 * r / 16.0;
                wr[r] = (float)cos(ang); wi[r] = (float)sin(ang);
                if ((k1*r)%4==0) { int q=((k1*r)/4)&3; wr[r]=(q==0)?1:(q==2)?-1:0; wi[r]=(q==1)?-1:(q==3)?1:0; }
            }
            for (int mode = 0; mode < 8; mode++) {
                float sr = 0.0f, si = 0.0f;
                if (mode == 0) {
                    // Interleaved per r: sr(wr, -wi), si(wr, wi)
                    for (int oi = 0; oi < 16; oi++) { int r = ord16[oi];
                        sr = fmaf(wr[r], in_r[r*C], sr); sr = fmaf(-wi[r], in_i[r*C], sr);
                        si = fmaf(wr[r], in_i[r*C], si); si = fmaf( wi[r], in_r[r*C], si);
                    }
                } else if (mode == 1) {
                    // Interleaved per r: sr(wr, -wi), si(wi, wr)
                    for (int oi = 0; oi < 16; oi++) { int r = ord16[oi];
                        sr = fmaf(wr[r], in_r[r*C], sr); sr = fmaf(-wi[r], in_i[r*C], sr);
                        si = fmaf( wi[r], in_r[r*C], si); si = fmaf(wr[r], in_i[r*C], si);
                    }
                } else if (mode == 2) {
                    // Interleaved per r: sr(-wi, wr), si(wr, wi)
                    for (int oi = 0; oi < 16; oi++) { int r = ord16[oi];
                        sr = fmaf(-wi[r], in_i[r*C], sr); sr = fmaf(wr[r], in_r[r*C], sr);
                        si = fmaf(wr[r], in_i[r*C], si); si = fmaf( wi[r], in_r[r*C], si);
                    }
                } else if (mode == 3) {
                    // Pair-interleaved: r=0; then for m=1..7: (wr*xr[m], wr*xr[16-m], -wi*xi[m], -wi*xi[16-m]); then r=8!
                    sr = fmaf(wr[0], in_r[0], sr); si = fmaf(wr[0], in_i[0], si);
                    for (int m = 1; m <= 7; m++) {
                        int m2 = 16 - m;
                        sr = fmaf(wr[m], in_r[m*C], sr); sr = fmaf(wr[m2], in_r[m2*C], sr);
                        sr = fmaf(-wi[m], in_i[m*C], sr); sr = fmaf(-wi[m2], in_i[m2*C], sr);
                        si = fmaf(wr[m], in_i[m*C], si); si = fmaf(wr[m2], in_i[m2*C], si);
                        si = fmaf(wi[m], in_r[m*C], si); si = fmaf(wi[m2], in_r[m2*C], si);
                    }
                    sr = fmaf(wr[8], in_r[8*C], sr); si = fmaf(wr[8], in_i[8*C], si);
                } else if (mode == 4) {
                    // Pair-interleaved: r=0; then for m=1..7: (wr*xr[m], -wi*xi[m], wr*xr[16-m], -wi*xi[16-m]) with si flipped
                    // Wait: try r=0, r=8? No, r=8 is LAST in DC!
                    // Try pair-interleaved: for m=1..7: cos*(xr[m]+xr[16-m])? No, DC proved 1 before 15!
                    // Try: r=0; m=1..7: (wr*xr[m], wr*xr[16-m]) THEN r=8 THEN m=1..7: (-wi*xi[m], -wi*xi[16-m])!
                    // That's separate re/im (already tested V0/V5 -> 16/32 diffs).
                    // What about: for m=1..7, (-wi*xi[m], -wi*xi[16-m]) BEFORE (wr*xr[m], wr*xr[16-m])?!
                    sr = fmaf(wr[0], in_r[0], sr); si = fmaf(wr[0], in_i[0], si);
                    for (int m = 1; m <= 7; m++) {
                        int m2 = 16 - m;
                        sr = fmaf(-wi[m], in_i[m*C], sr); sr = fmaf(-wi[m2], in_i[m2*C], sr);
                        sr = fmaf(wr[m], in_r[m*C], sr); sr = fmaf(wr[m2], in_r[m2*C], sr);
                        si = fmaf(wi[m], in_r[m*C], si); si = fmaf(wi[m2], in_r[m2*C], si);
                        si = fmaf(wr[m], in_i[m*C], si); si = fmaf(wr[m2], in_i[m2*C], si);
                    }
                    sr = fmaf(wr[8], in_r[8*C], sr); si = fmaf(wr[8], in_i[8*C], si);
                } else if (mode == 5) {
                    // What about: r=0; m=1..7: (wr*xr[m], -wi*xi[16-m], wr*xr[16-m], -wi*xi[m])?
                    // Wait: CHECK Hermitian symmetry!
                    //   Re = x_r[0] + sum_{m=1..7} (c*(x_r[m]+x_r[16-m]) + s*(x_i[m]-x_i[16-m])) + (-1)^k * x_r[8]!
                    //   Wait: if you interleave (xr[m], xi[16-m])? No, test:
                    //   sr = xr[0], si = xi[0];
                    //   for m=1..7: sr = fma(c, xr[m], sr); sr = fma(s, xi[m], sr); sr = fma(c, xr[16-m], sr); sr = fma(-s, xi[16-m], sr); -> that's mode 0!
                    //   What if for k1 > 8 (conjugate half!), it swaps the order of (m, 16-m) or uses (sr, si) differently?!
                    //   Let's check mode 5: ONLY accumulate terms where k1 <= 8 vs k1 > 8: test ord16 reversed for imag!
                    for (int oi = 0; oi < 16; oi++) { int r = ord16[oi];
                        sr = fmaf(wr[r], in_r[r*C], sr);
                        si = fmaf(wr[r], in_i[r*C], si);
                    }
                    // Wait: try r=0, r=1, r=15 ... for re, and r=0, r=15, r=1 ... for im?
                    sr = 0; si = 0;
                    sr = fmaf(wr[0], in_r[0], sr); si = fmaf(wr[0], in_i[0], si);
                    for (int m = 1; m <= 7; m++) {
                        int m2 = 16 - m;
                        // c*(xr[m] + xr[m2])? No! Try: fma(c, xr[m], fma(c, xr[m2], sr))? Same as mode 3!
                        // Try: sr += wr[m]*xr[m], sr += wr[m2]*xr[m2], si += wi[m]*xr[m], si += wi[m2]*xr[m2]
                        //      sr += -wi[m]*xi[m], sr += -wi[m2]*xi[m2] -> same as mode 3!
                        // Try: what if pair sum is (xi[m] - xi[m2]) * s?! (ONLY for imag part of Re, i.e., sin term!)
                        sr = fmaf(wr[m], in_r[m*C], sr);
                        sr = fmaf(wr[m2], in_r[m2*C], sr);
                        sr = fmaf(-wi[m], in_i[m*C] - in_i[m2*C], sr);
                        si = fmaf(wr[m], in_i[m*C], si);
                        si = fmaf(wr[m2], in_i[m2*C], si);
                        si = fmaf(wi[m], in_r[m*C] - in_r[m2*C], si);
                    }
                    sr = fmaf(wr[8], in_r[8*C], sr); si = fmaf(wr[8], in_i[8*C], si);
                } else if (mode == 6) {
                    // Check if xr[m] + xr[16-m] is NOT pre-added (we know it's not from DC!),
                    // AND check if (sr, si) starts with r=0, then m=1..7: sr = fma(c, xr[m], sr), sr = fma(c, xr[16-m], sr), ...
                    // Wait: what if Step 1 uses sin/cos WITHOUT snapping 0/1?! Test mode 0 WITHOUT snapping!
                    for (int oi = 0; oi < 16; oi++) { int r = ord16[oi];
                        double ang = -2.0 * M_PI * k1 * r / 16.0;
                        float cw = (float)cos(ang), sw = (float)sin(ang);
                        sr = fmaf(cw, in_r[r*C], sr); sr = fmaf(-sw, in_i[r*C], sr);
                        si = fmaf(cw, in_i[r*C], si); si = fmaf( sw, in_r[r*C], si);
                    }
                } else {
                    // mode 7: pair-interleaved WITHOUT snapping!
                    double a0 = 0.0; (void)a0;
                    sr = fmaf(1.0f, in_r[0], sr); si = fmaf(1.0f, in_i[0], si);
                    for (int m = 1; m <= 7; m++) {
                        int m2 = 16 - m;
                        float cw = (float)cos(-2.0*M_PI*k1*m/16.0), sw = (float)sin(-2.0*M_PI*k1*m/16.0);
                        sr = fmaf(cw, in_r[m*C], sr); sr = fmaf(cw, in_r[m2*C], sr);
                        sr = fmaf(-sw, in_i[m*C], sr); sr = fmaf(sw, in_i[m2*C], sr);
                        si = fmaf(cw, in_i[m*C], si); si = fmaf(cw, in_i[m2*C], si);
                        si = fmaf(sw, in_r[m*C], si); si = fmaf(-sw, in_r[m2*C], si);
                    }
                    float c8 = (k1 & 1) ? -1.0f : 1.0f;
                    sr = fmaf(c8, in_r[8*C], sr); si = fmaf(c8, in_i[8*C], si);
                }
                if (f2u(sr) != f2u(out_r[k1])) { d_mode[mode]++; d_mode_re[mode]++; }
                if (f2u(si) != f2u(out_i[k1])) { d_mode[mode]++; d_mode_im[mode]++; }
            }
        }
    }
    printf("=== Step 1 (M=%d, 50 trials, 1600 floats) ===\n", M);
    for (int m = 0; m < 8; m++) {
        printf("  mode %d: total=%4d (re=%3d, im=%3d)\n", m, d_mode[m], d_mode_re[m], d_mode_im[m]);
    }

    // Clean per-k1 check for mode 0:
    int pk1_re[16] = {0}, pk1_im[16] = {0};
    rng = 0x11223344u + M;
    for (int t = 0; t < 50; t++) {
        memset(in_r, 0, M * 4); memset(in_i, 0, M * 4);
        for (int r = 0; r < 16; r++) {
            rng = rng * 1664525u + 1013904223u; in_r[r * C] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
            rng = rng * 1664525u + 1013904223u; in_i[r * C] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        }
        vDSP_DFT_Execute(c_fwd, in_r, in_i, out_r, out_i);
        for (int k1 = 0; k1 < 16; k1++) {
            float sr = 0.0f, si = 0.0f;
            for (int oi = 0; oi < 16; oi++) {
                int r = ord16[oi];
                double ang = -2.0 * M_PI * k1 * r / 16.0;
                float wr = (float)cos(ang), wi = (float)sin(ang);
                if ((k1*r)%4==0) { int q=((k1*r)/4)&3; wr=(q==0)?1:(q==2)?-1:0; wi=(q==1)?-1:(q==3)?1:0; }
                sr = fmaf(wr, in_r[r*C], sr); sr = fmaf(-wi, in_i[r*C], sr);
                si = fmaf(wr, in_i[r*C], si); si = fmaf(wi, in_r[r*C], si);
            }
            if (f2u(sr) != f2u(out_r[k1])) pk1_re[k1]++;
            if (f2u(si) != f2u(out_i[k1])) pk1_im[k1]++;
        }
    }
    printf("  mode 0 per-k1 RE:"); for (int k=0;k<16;k++) printf(" %2d", pk1_re[k]); printf("\n");
    printf("  mode 0 per-k1 IM:"); for (int k=0;k<16;k++) printf(" %2d", pk1_im[k]); printf("\n");

    vDSP_DFT_DestroySetup(c_fwd);
    free(in_r); free(in_i); free(out_r); free(out_i);
}

int main(void) {
    crack_step1_and_full_zop(320, 20);
    crack_step1_and_full_zop(512, 32);
    return 0;
}
