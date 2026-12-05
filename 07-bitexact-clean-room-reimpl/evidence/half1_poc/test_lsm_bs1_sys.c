#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#pragma STDC FP_CONTRACT OFF

static uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float from_bits(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

int main(void) {
    FILE *fi = fopen("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v075_Poff/00_in.f32", "rb");
    float in2[4096*2]; fread(in2, sizeof(float), 4096*2, fi); fclose(fi);
    float x[4096] = {0};
    for (int i = 352; i < 4096; i++) x[i] = in2[(i-352)*2];

    FILE *fr = fopen("lsm_sys_bs1.f32", "rb");
    float ref[4096]; fread(ref, sizeof(float), 4096, fr); fclose(fr);

    float b0 = from_bits(0x3f7d9dd7);
    float b1 = from_bits(0xbff9c4c0);
    float b2 = from_bits(0x3f7715b1);
    float a1 = from_bits(0xbff9ce5d);
    float a2 = from_bits(0x3f74a04d);

    // Test 6 exact scalar TDF-II variants on real audio!
    for (int v = 0; v < 6; v++) {
        float z1 = 0, z2 = 0;
        int diffs = 0, first = -1;
        for (int i = 0; i < 4096; i++) {
            float xi = x[i], out;
            if (v == 0) {
                out = fmaf(b0, xi, z1);
                z1 = fmaf(-a1, out, fmaf(b1, xi, z2));
                z2 = fmaf(b2, xi, -a2 * out);
            } else if (v == 1) {
                out = fmaf(b0, xi, z1);
                z1 = fmaf(-a1, out, fmaf(b1, xi, z2));
                z2 = b2 * xi - a2 * out;
            } else if (v == 2) {
                out = fmaf(b0, xi, z1);
                z1 = fmaf(-a1, out, b1 * xi + z2);
                z2 = fmaf(b2, xi, -a2 * out);
            } else if (v == 3) {
                out = fmaf(b0, xi, z1);
                z1 = fmaf(b1, xi, fmaf(-a1, out, z2));
                z2 = fmaf(b2, xi, -a2 * out);
            } else if (v == 4) {
                out = b0 * xi + z1;
                z1 = fmaf(-a1, out, fmaf(b1, xi, z2));
                z2 = fmaf(b2, xi, -a2 * out);
            } else {
                out = fmaf(b0, xi, z1);
                z1 = fmaf(-a1, out, fmaf(b1, xi, z2));
                z2 = fmaf(-a2, out, b2 * xi);
            }
            if (bits(out) != bits(ref[i])) { if (first < 0) first = i; diffs++; }
        }
        printf("v=%d: diffs=%4d/4096 first=%d\n", v, diffs, first);
    }

    // Now check bs4 impulse h[0..15] step-by-step!
    FILE *f4 = fopen("lsm_imp_bs4.f32", "rb");
    float h4[672]; fread(h4, sizeof(float), 672, f4); fclose(f4);
    FILE *f8 = fopen("lsm_imp_bs8.f32", "rb");
    float h8[672]; fread(h8, sizeof(float), 672, f8); fclose(f8);

    printf("\nChecking bs4 impulse h4[3] = %08x vs fma(-a1, h4[2], -a2*h4[1]) = %08x\n",
           bits(h4[3]), bits(fmaf(-a1, h4[2], -a2*h4[1])));
    printf("Checking bs4 1-step recurrence fma(-a1, h4[n-1], -a2*h4[n-2]) for n=3..24:\n");
    for (int n = 3; n < 24; n++) {
        float p = fmaf(-a1, h4[n-1], -a2*h4[n-2]);
        printf("n=%2d (lane %d): h4=%08x  recur=%08x (%+d ULP) | h8=%08x (h8-h4=%+d)\n",
               n, n%4, bits(h4[n]), bits(p), (int)(bits(p)-bits(h4[n])),
               bits(h8[n]), (int)(bits(h8[n])-bits(h4[n])));
    }
    return 0;
}
