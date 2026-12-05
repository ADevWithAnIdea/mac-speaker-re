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

static void isolate_amx_stages(int M, int C) {
    vDSP_DFT_Setup c_fwd = vDSP_DFT_zop_CreateSetup(NULL, M, vDSP_DFT_FORWARD);
    float *in_r = alloc64(M + 16), *in_i = alloc64(M + 16);
    float *out_r = alloc64(M + 16), *out_i = alloc64(M + 16);
    const int ord16[16] = {0, 1, 15, 2, 14, 3, 13, 4, 12, 5, 11, 6, 10, 7, 9, 8};

    printf("\n==================== M=%d (16 x %d) ====================\n", M, C);

    // ---------------------------------------------------------
    // 1. ISOLATE STEP 1 (16-pt DFT): only in[r*C] non-zero!
    // ---------------------------------------------------------
    printf("--- 1. Step 1 (16-pt DFT, c=0 only) ---\n");
    uint32_t rng = 0x11223344u + M;
    for (int r = 0; r < 16; r++) {
        rng = rng * 1664525u + 1013904223u; in_r[r * C] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; in_i[r * C] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
    }
    vDSP_DFT_Execute(c_fwd, in_r, in_i, out_r, out_i);

    // Check which variants match out[0..15] (out[k1] for k2=0)!
    // Test:
    //   S0: separate re/im loop (all Wr*xr then all -Wi*xi) in ord16
    //   S1: interleaved (Wr*xr, -Wi*xi) in ord16
    //   S2: interleaved (-Wi*xi, Wr*xr) in ord16
    //   S3: hermitian pairs! For m=1..7: (x[m]+x[16-m])*cos, (x[m]-x[16-m])*(-i*sin)!
    //   S4: sequential 0..15 interleaved
    //   S5: separate re/im, but for imag: all Wr*xi then all Wi*xr (vs all Wi*xr then all Wr*xi!)
    for (int v = 0; v < 6; v++) {
        int d = 0;
        for (int k1 = 0; k1 < 16; k1++) {
            float sr = 0.0f, si = 0.0f;
            if (v == 0 || v == 5) {
                for (int oi = 0; oi < 16; oi++) {
                    int r = ord16[oi];
                    double ang = -2.0 * M_PI * k1 * r / 16.0;
                    float wr = (float)cos(ang), wi = (float)sin(ang);
                    if ((k1*r)%4==0) { int q=((k1*r)/4)&3; wr=(q==0)?1:(q==2)?-1:0; wi=(q==1)?-1:(q==3)?1:0; }
                    if (v == 0) { sr = fmaf(wr, in_r[r*C], sr); si = fmaf(wi, in_r[r*C], si); }
                    else        { sr = fmaf(wr, in_r[r*C], sr); si = fmaf(wr, in_i[r*C], si); }
                }
                for (int oi = 0; oi < 16; oi++) {
                    int r = ord16[oi];
                    double ang = -2.0 * M_PI * k1 * r / 16.0;
                    float wr = (float)cos(ang), wi = (float)sin(ang);
                    if ((k1*r)%4==0) { int q=((k1*r)/4)&3; wr=(q==0)?1:(q==2)?-1:0; wi=(q==1)?-1:(q==3)?1:0; }
                    if (v == 0) { sr = fmaf(-wi, in_i[r*C], sr); si = fmaf(wr, in_i[r*C], si); }
                    else        { sr = fmaf(-wi, in_i[r*C], sr); si = fmaf(wi, in_r[r*C], si); }
                }
            } else if (v == 1 || v == 2) {
                for (int oi = 0; oi < 16; oi++) {
                    int r = ord16[oi];
                    double ang = -2.0 * M_PI * k1 * r / 16.0;
                    float wr = (float)cos(ang), wi = (float)sin(ang);
                    if ((k1*r)%4==0) { int q=((k1*r)/4)&3; wr=(q==0)?1:(q==2)?-1:0; wi=(q==1)?-1:(q==3)?1:0; }
                    if (v == 1) {
                        sr = fmaf(wr, in_r[r*C], sr); sr = fmaf(-wi, in_i[r*C], sr);
                        si = fmaf(wr, in_i[r*C], si); si = fmaf(wi, in_r[r*C], si);
                    } else {
                        sr = fmaf(-wi, in_i[r*C], sr); sr = fmaf(wr, in_r[r*C], sr);
                        si = fmaf(wi, in_r[r*C], si); si = fmaf(wr, in_i[r*C], si);
                    }
                }
            } else if (v == 3) {
                // Separate cos(m)*(x[m]+x[16-m])? Wait: in ord16: 0, (1,15), (2,14), ...
                // Accumulate: sr = x[0], then for m=1..7: sr = fma(c, x[m], sr), sr = fma(c, x[16-m], sr), then x[8]
                // AND THEN imag part? Wait: what if sr does ALL real part with cos first, then ALL imag part with sin?!
                // Check: for v==3, do sr = sum cos*xr + sum sin*xi (i.e. wi = -sin -> -wi = +sin!),
                //   skipping terms where wr==0 or wi==0!
                for (int oi = 0; oi < 16; oi++) {
                    int r = ord16[oi];
                    double ang = -2.0 * M_PI * k1 * r / 16.0;
                    float wr = (float)cos(ang), wi = (float)sin(ang);
                    if ((k1*r)%4==0) { int q=((k1*r)/4)&3; wr=(q==0)?1:(q==2)?-1:0; wi=(q==1)?-1:(q==3)?1:0; }
                    if (wr != 0.0f) { sr = fmaf(wr, in_r[r*C], sr); si = fmaf(wr, in_i[r*C], si); }
                    if (wi != 0.0f) { sr = fmaf(-wi, in_i[r*C], sr); si = fmaf(wi, in_r[r*C], si); }
                }
            } else {
                // v == 4: check ord16 with (x[m]+x[16-m]) and (x[m]-x[16-m])?
                // No, test: real-only first with in_i=0! Let's check v==4 as sequential 0..15 separate re/im
                for (int r = 0; r < 16; r++) {
                    double ang = -2.0 * M_PI * k1 * r / 16.0;
                    float wr = (float)cos(ang), wi = (float)sin(ang);
                    if ((k1*r)%4==0) { int q=((k1*r)/4)&3; wr=(q==0)?1:(q==2)?-1:0; wi=(q==1)?-1:(q==3)?1:0; }
                    sr = fmaf(wr, in_r[r*C], sr); si = fmaf(wr, in_i[r*C], si);
                }
                for (int r = 0; r < 16; r++) {
                    double ang = -2.0 * M_PI * k1 * r / 16.0;
                    float wr = (float)cos(ang), wi = (float)sin(ang);
                    if ((k1*r)%4==0) { int q=((k1*r)/4)&3; wr=(q==0)?1:(q==2)?-1:0; wi=(q==1)?-1:(q==3)?1:0; }
                    sr = fmaf(-wi, in_i[r*C], sr); si = fmaf(wi, in_r[r*C], si);
                }
            }
            if (f2u(sr) != f2u(out_r[k1])) d++;
            if (f2u(si) != f2u(out_i[k1])) d++;
        }
        printf("  Step1 V%d: diffs=%d/32\n", v, d);
    }

    // Print real-only Step 1 (in_i = 0) k1 = 0..15 vs V0!
    memset(in_i, 0, M * 4);
    vDSP_DFT_Execute(c_fwd, in_r, in_i, out_r, out_i);
    int d_s1_real = 0;
    for (int k1 = 0; k1 < 16; k1++) {
        float sr = 0.0f, si = 0.0f;
        for (int oi = 0; oi < 16; oi++) {
            int r = ord16[oi];
            double ang = -2.0 * M_PI * k1 * r / 16.0;
            float wr = (float)cos(ang), wi = (float)sin(ang);
            if ((k1*r)%4==0) { int q=((k1*r)/4)&3; wr=(q==0)?1:(q==2)?-1:0; wi=(q==1)?-1:(q==3)?1:0; }
            sr = fmaf(wr, in_r[r*C], sr);
            si = fmaf(wi, in_r[r*C], si);
        }
        if (f2u(sr) != f2u(out_r[k1]) || f2u(si) != f2u(out_i[k1])) {
            d_s1_real++;
            printf("    Step1 real diff k1=%2d: ref=(%08x,%08x) ours=(%08x,%08x) diff=(%d,%d)\n",
                   k1, f2u(out_r[k1]), f2u(out_i[k1]), f2u(sr), f2u(si),
                   (int)f2u(out_r[k1])-(int)f2u(sr), (int)f2u(out_i[k1])-(int)f2u(si));
        }
    }
    printf("  Step1 REAL-ONLY (in_i=0): diffs=%d/16\n", d_s1_real);

    // ---------------------------------------------------------
    // 2. ISOLATE STEP 2 (twiddle W_M^(k1*c)): ONLY in[c] non-zero (r=0, c=1)!
    // ---------------------------------------------------------
    printf("--- 2. Step 2 (twiddle at c=1, r=0, check out[k1] at k2=0) ---\n");
    memset(in_r, 0, M * 4); memset(in_i, 0, M * 4);
    float a = 0.3f, b = 0.7f;
    in_r[1] = a; in_i[1] = b;
    vDSP_DFT_Execute(c_fwd, in_r, in_i, out_r, out_i);
    int d_tw_nf = 0, d_tw_f1 = 0, d_tw_f2 = 0, d_tw_tan = 0;
    for (int k1 = 1; k1 < 16; k1++) {
        double ang = -2.0 * M_PI * k1 * 1 / M;
        float wc = (float)cos(ang), ws = (float)sin(ang); // exp(-i*theta) = wc + i*ws
        float t = (float)tan(-ang);
        if (f2u(out_r[k1]) != f2u(wc*a - ws*b) || f2u(out_i[k1]) != f2u(wc*b + ws*a)) d_tw_nf++;
        if (f2u(out_r[k1]) != f2u(fmaf(wc, a, -(ws*b))) || f2u(out_i[k1]) != f2u(fmaf(wc, b, ws*a))) d_tw_f1++;
        if (f2u(out_r[k1]) != f2u(fmaf(-ws, b, wc*a)) || f2u(out_i[k1]) != f2u(fmaf(ws, a, wc*b))) d_tw_f2++;
        if (f2u(out_r[k1]) != f2u(wc*fmaf(t, b, a)) || f2u(out_i[k1]) != f2u(wc*fmaf(-t, a, b))) d_tw_tan++;
    }
    printf("  Step2 twiddle (k1=1..15): nf=%d fma1=%d fma2=%d tan=%d\n", d_tw_nf, d_tw_f1, d_tw_f2, d_tw_tan);

    // ---------------------------------------------------------
    // 3. ISOLATE STEP 3 (C-pt DFT): only in[0..C-1] non-zero, check out[k2*16 + 0]!
    // ---------------------------------------------------------
    printf("--- 3. Step 3 (%d-pt DFT, r=0 only, check k1=0 bins out[k2*16]) ---\n", C);
    memset(in_r, 0, M * 4); memset(in_i, 0, M * 4);
    for (int c = 0; c < C; c++) {
        rng = rng * 1664525u + 1013904223u; in_r[c] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
        rng = rng * 1664525u + 1013904223u; in_i[c] = (float)(int32_t)rng * (1.0f / 2147483648.0f);
    }
    vDSP_DFT_Execute(c_fwd, in_r, in_i, out_r, out_i);
    for (int v = 0; v < 4; v++) {
        int d = 0;
        for (int k2 = 0; k2 < C; k2++) {
            float sr = 0.0f, si = 0.0f;
            if (v == 0) { // separate re/im, seq 0..C-1
                for (int c = 0; c < C; c++) {
                    double ang = -2.0*M_PI*k2*c/C;
                    sr = fmaf((float)cos(ang), in_r[c], sr);
                    si = fmaf((float)sin(ang), in_r[c], si);
                }
                for (int c = 0; c < C; c++) {
                    double ang = -2.0*M_PI*k2*c/C;
                    sr = fmaf(-(float)sin(ang), in_i[c], sr);
                    si = fmaf((float)cos(ang), in_i[c], si);
                }
            } else if (v == 1) { // interleaved (wr*xr, -wi*xi) seq 0..C-1
                for (int c = 0; c < C; c++) {
                    double ang = -2.0*M_PI*k2*c/C;
                    float wr = (float)cos(ang), wi = (float)sin(ang);
                    sr = fmaf(wr, in_r[c], sr); sr = fmaf(-wi, in_i[c], sr);
                    si = fmaf(wr, in_i[c], si); si = fmaf(wi, in_r[c], si);
                }
            } else if (v == 2) { // separate: wr*xr then -wi*xi; wr*xi then wi*xr
                for (int c = 0; c < C; c++) {
                    double ang = -2.0*M_PI*k2*c/C;
                    float wr = (float)cos(ang);
                    sr = fmaf(wr, in_r[c], sr); si = fmaf(wr, in_i[c], si);
                }
                for (int c = 0; c < C; c++) {
                    double ang = -2.0*M_PI*k2*c/C;
                    float wi = (float)sin(ang);
                    sr = fmaf(-wi, in_i[c], sr); si = fmaf(wi, in_r[c], si);
                }
            } else { // interleaved (wi first, then wr)
                for (int c = 0; c < C; c++) {
                    double ang = -2.0*M_PI*k2*c/C;
                    float wr = (float)cos(ang), wi = (float)sin(ang);
                    sr = fmaf(-wi, in_i[c], sr); sr = fmaf(wr, in_r[c], sr);
                    si = fmaf(wi, in_r[c], si); si = fmaf(wr, in_i[c], si);
                }
            }
            if (f2u(sr) != f2u(out_r[k2*16])) d++;
            if (f2u(si) != f2u(out_i[k2*16])) d++;
        }
        printf("  Step3 V%d: diffs=%d/%d\n", v, d, 2*C);
    }

    // Check Step 3 REAL-ONLY (in_i=0) bin by bin!
    memset(in_i, 0, M * 4);
    vDSP_DFT_Execute(c_fwd, in_r, in_i, out_r, out_i);
    int d_s3_real = 0;
    for (int k2 = 0; k2 < C; k2++) {
        float sr = 0.0f, si = 0.0f;
        for (int c = 0; c < C; c++) {
            double ang = -2.0*M_PI*k2*c/C;
            sr = fmaf((float)cos(ang), in_r[c], sr);
            si = fmaf((float)sin(ang), in_r[c], si);
        }
        if (f2u(sr) != f2u(out_r[k2*16]) || f2u(si) != f2u(out_i[k2*16])) {
            d_s3_real++;
            if (d_s3_real <= 6)
                printf("    Step3 real diff k2=%2d: ref=(%08x,%08x) ours=(%08x,%08x) diff=(%d,%d)\n",
                       k2, f2u(out_r[k2*16]), f2u(out_i[k2*16]), f2u(sr), f2u(si),
                       (int)f2u(out_r[k2*16])-(int)f2u(sr), (int)f2u(out_i[k2*16])-(int)f2u(si));
        }
    }
    printf("  Step3 REAL-ONLY (in_i=0): diffs=%d/%d\n", d_s3_real, C);

    vDSP_DFT_DestroySetup(c_fwd);
    free(in_r); free(in_i); free(out_r); free(out_i);
}

int main(void) {
    isolate_amx_stages(320, 20);
    isolate_amx_stages(512, 32);
    return 0;
}
