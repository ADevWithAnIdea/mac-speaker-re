#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <arm_neon.h>
#pragma STDC FP_CONTRACT OFF

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    float b0 = from_bits(0x3f7d9dd7), b1 = from_bits(0xbff9c4c0), b2 = from_bits(0x3f7715b1);
    float a1 = from_bits(0xbff9ce5d), a2 = from_bits(0x3f74a04d);
    double hd[8], C1d[8], C2d[8], z1d = 0, z2d = 0;
    for (int i = 0; i < 8; i++) {
        double xi = (i == 0) ? 1.0 : 0.0;
        double out = (double)b0 * xi + z1d;
        z1d = (double)b1 * xi - (double)a1 * out + z2d;
        z2d = (double)b2 * xi - (double)a2 * out;
        hd[i] = out;
    }
    C1d[0] = 1; C1d[1] = -(double)a1; C2d[0] = 0; C2d[1] = 1;
    for (int i = 2; i < 8; i++) {
        C1d[i] = -(double)a1 * C1d[i-1] - (double)a2 * C1d[i-2];
        C2d[i] = -(double)a1 * C2d[i-1] - (double)a2 * C2d[i-2];
    }
    float H[8], C1[8], C2[8];
    for (int i = 0; i < 8; i++) { H[i] = (float)hd[i]; C1[i] = (float)C1d[i]; C2[i] = (float)C2d[i]; }

    // Check what happens with C1, C2 order on 220160 and 610080 and with NEON vfmaq_n_f32!
    float z1 = from_bits(0x00000003), z2 = from_bits(0x80000004);
    float a_c1c2 = fmaf(C2[3], z2, fmaf(C1[3], z1, 0.0f));
    float a_c2c1 = fmaf(C1[3], z1, fmaf(C2[3], z2, 0.0f));
    float a_nofma = (C1[3]*z1) + (C2[3]*z2);
    float a_add0 = a_c1c2 + 0.0f;
    printf("610080 k=3: c1->c2=%08x c2->c1=%08x nofma=%08x c1->c2+0=%08x\n",
           bits(a_c1c2), bits(a_c2c1), bits(a_nofma), bits(a_add0));

    // Check full system_sounds with variants of lo:
    // var 0: current (x0,x1,x2,x3,c1,c2)
    // var 1: (x0,x1,x2,x3,c2,c1)
    // var 2: lo = fma(0, 0, ...) i.e. lo + 0.0f?
    // var 3: lo = (x0,x1,x2,x3,c1) + (c2*z2) (NO FMA between c1 and c2!)
    // var 4: lo = (x0,x1,x2,x3) + fma(c2, z2, c1*z1)
    // var 5: lo = (x0,x1,x2,x3) + fma(c1, z1, c2*z2)
    // var 6: lo = (x0,x1,x2,x3,c1,c2) with FTZ? Wait no, subnormals matched!
    // var 7: check lo = c1*z1 -> x0 -> x1 -> x2 -> x3 -> c2*z2?
    // var 8: check lo = x0 -> c1 -> x1 -> x2 -> x3 -> c2?
    // var 9: check lo = x0 -> x1 -> x2 -> c1 -> c2 -> x3!
    // var 10: check lo = (x0,x1,c1) + (x2,x3,c2)
    // var 11: check lo = (x0,x1,x2,x3,c1,c2) with 4-wide tail properly included!
    FILE *fi = fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/00_in.f32", "rb");
    fseek(fi, 0, SEEK_END); size_t bi = ftell(fi); fseek(fi, 0, SEEK_SET);
    size_t nf = bi / (2 * sizeof(float));
    float *in2 = malloc(bi); fread(in2, 1, bi, fi); fclose(fi);
    FILE *fr = fopen("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/half1_poc/lsm_poff.f32", "rb");
    float *ref4 = malloc(nf * 4 * sizeof(float)); fread(ref4, sizeof(float), nf * 4, fr); fclose(fr);

    float *xL = calloc(nf, sizeof(float));
    for (size_t i = 352; i < nf; i++) xL[i] = in2[(i - 352) * 2 + 0];

    const char *vnames[] = {
        "v0: x0,1,2,3,c1,c2",
        "v1: x0,1,2,3,c2,c1",
        "v2: x0,1,2,3,c1,c2 + 0",
        "v3: (x0,1,2,3,c1) + c2*z2",
        "v4: (x0,1,2,3) + fma(c2,z2,c1*z1)",
        "v5: (x0,1,2,3) + fma(c1,z1,c2*z2)",
        "v6: (x0,1,2,3,c1,c2) but 0*x skipped? no",
        "v7: (x0,1,2,3,c2) + c1*z1",
        "v8: fma(0,x4, fma(c2,z2, ...))",
    };

    for (int var = 0; var < 9; var++) {
        if (var == 6) continue;
        float z1 = 0, z2 = 0;
        size_t diffs = 0, nzdiffs = 0;
        long first = -1;
        for (size_t pos = 0; pos < nf; pos += 512) {
            size_t n = (pos + 512 <= nf) ? 512 : (nf - pos);
            size_t i = 0;
            while (i + 8 <= n) {
                const float *xb = xL + pos + i;
                float yb[8];
                for (int k = 0; k < 4; k++) {
                    float acc = H[k] * xb[0];
                    for (int j = 1; j <= k; j++) acc = fmaf(H[k-j], xb[j], acc);
                    if (var == 0) {
                        acc = fmaf(C1[k], z1, acc);
                        acc = fmaf(C2[k], z2, acc);
                    } else if (var == 1) {
                        acc = fmaf(C2[k], z2, acc);
                        acc = fmaf(C1[k], z1, acc);
                    } else if (var == 2) {
                        acc = fmaf(C1[k], z1, acc);
                        acc = fmaf(C2[k], z2, acc);
                        acc = acc + 0.0f;
                    } else if (var == 3) {
                        acc = fmaf(C1[k], z1, acc);
                        acc = acc + C2[k] * z2;
                    } else if (var == 4) {
                        acc = acc + fmaf(C2[k], z2, C1[k] * z1);
                    } else if (var == 5) {
                        acc = acc + fmaf(C1[k], z1, C2[k] * z2);
                    } else if (var == 7) {
                        acc = fmaf(C2[k], z2, acc);
                        acc = acc + C1[k] * z1;
                    } else if (var == 8) {
                        acc = fmaf(C1[k], z1, acc);
                        acc = fmaf(C2[k], z2, acc);
                        acc = fmaf(0.0f, xb[4], acc);
                    }
                    yb[k] = acc;
                }
                for (int k = 4; k < 8; k++) {
                    float A = H[k] * xb[0];
                    A = fmaf(H[k-1], xb[1], A);
                    A = fmaf(H[k-2], xb[2], A);
                    A = fmaf(H[k-3], xb[3], A);
                    A = fmaf(C1[k], z1, A);
                    float B = H[k-4] * xb[4];
                    B = fmaf(C2[k], z2, B);
                    if (k >= 5) B = fmaf(H[k-5], xb[5], B);
                    if (k >= 6) B = fmaf(H[k-6], xb[6], B);
                    if (k >= 7) B = fmaf(H[k-7], xb[7], B);
                    yb[k] = A + B;
                }
                for (int k = 0; k < 8; k++) {
                    float r = ref4[(pos + i + k) * 4 + 0];
                    if (bits(yb[k]) != bits(r)) {
                        if (first < 0) first = (long)(pos + i + k);
                        diffs++;
                        if (!(yb[k] == 0.0f && r == 0.0f)) nzdiffs++;
                    }
                }
                z1 = fmaf(-a1, yb[7], fmaf(-a2, yb[6], fmaf(b1, xb[7], b2 * xb[6])));
                z2 = fmaf(-a2, yb[7], b2 * xb[7]);
                i += 8;
            }
            while (i + 4 <= n) {
                const float *xb = xL + pos + i;
                float yb[4];
                for (int k = 0; k < 4; k++) {
                    float acc = H[k] * xb[0];
                    for (int j = 1; j <= k; j++) acc = fmaf(H[k-j], xb[j], acc);
                    acc = fmaf(C1[k], z1, acc);
                    acc = fmaf(C2[k], z2, acc);
                    yb[k] = acc;
                    float r = ref4[(pos + i + k) * 4 + 0];
                    if (bits(yb[k]) != bits(r)) { diffs++; if (!(yb[k]==0 && r==0)) nzdiffs++; }
                }
                z1 = fmaf(-a1, yb[3], fmaf(-a2, yb[2], fmaf(b1, xb[3], b2 * xb[2])));
                z2 = fmaf(-a2, yb[3], b2 * xb[3]);
                i += 4;
            }
            while (i < n) {
                float xi = xL[pos + i];
                float out = fmaf(b0, xi, z1);
                z1 = fmaf(-a1, out, fmaf(b1, xi, z2));
                z2 = fmaf(b2, xi, -a2 * out);
                float r = ref4[(pos + i) * 4 + 0];
                if (bits(out) != bits(r)) { diffs++; if (!(out==0 && r==0)) nzdiffs++; }
                i++;
            }
        }
        printf("%-36s: diffs=%6zu (nz=%6zu) first=%ld\n", vnames[var], diffs, nzdiffs, first);
    }
    free(in2); free(ref4); free(xL);
    return 0;
}
