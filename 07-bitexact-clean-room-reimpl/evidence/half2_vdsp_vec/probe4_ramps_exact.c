#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static void probe_alignment_driver(void) {
    printf("=== WHICH POINTER DRIVES ALIGNMENT? ===\n");
    float *b0 = aligned_alloc(64, 512 * sizeof(float));
    float *b1 = aligned_alloc(64, 512 * sizeof(float));
    float *b2 = aligned_alloc(64, 512 * sizeof(float));
    float *b3 = aligned_alloc(64, 512 * sizeof(float));
    for (int i = 0; i < 512; i++) { b0[i] = 1.0f; b1[i] = 1.0f; b2[i] = 0.0f; b3[i] = 0.0f; }

    float S = 0.3712345f, B = 0.00123456789f;
    float ref[128], tmp[128];

    // vrampmul2
    {
        float s = S;
        vDSP_vrampmul2(b0, b1, 1, &s, &B, ref, tmp, 1, 128);
        const char *names[4] = {"in0", "in1", "out0", "out1"};
        for (int which = 0; which < 4; which++) {
            int o[4] = {0, 0, 0, 0};
            o[which] = 1; // offset by 4 bytes
            float s2 = S;
            vDSP_vrampmul2(b0 + o[0], b1 + o[1], 1, &s2, &B, b2 + o[2], b3 + o[3], 1, 128);
            int d = 0;
            for (int i = 0; i < 128; i++) if (f2u(b2[o[2] + i]) != f2u(ref[i])) d++;
            printf("  vrampmul2 offset %s by +1 float: diffs=%d start_diff=%d\n", names[which], d, f2u(s2) != f2u(s));
        }
        // Check if out0 mod 64 matters beyond mod 16
        for (int off = 0; off < 16; off += 4) {
            float s2 = S;
            vDSP_vrampmul2(b0, b1, 1, &s2, &B, b2 + off, b3, 1, 128);
            int d = 0;
            for (int i = 0; i < 128; i++) if (f2u(b2[off + i]) != f2u(ref[i])) d++;
            printf("  vrampmul2 out0 off=%2d: diffs=%d\n", off, d);
        }
    }

    // vrampmuladd2
    {
        memset(ref, 0, sizeof(ref)); memset(tmp, 0, sizeof(tmp));
        float s = S;
        vDSP_vrampmuladd2(b0, b1, 1, &s, &B, ref, tmp, 1, 128);
        const char *names[4] = {"in0", "in1", "out0", "out1"};
        for (int which = 0; which < 4; which++) {
            int o[4] = {0, 0, 0, 0};
            o[which] = 1;
            memset(b2, 0, 512*4); memset(b3, 0, 512*4);
            float s2 = S;
            vDSP_vrampmuladd2(b0 + o[0], b1 + o[1], 1, &s2, &B, b2 + o[2], b3 + o[3], 1, 128);
            int d = 0;
            for (int i = 0; i < 128; i++) if (f2u(b2[o[2] + i]) != f2u(ref[i])) d++;
            printf("  vrampmuladd2 offset %s by +1 float: diffs=%d start_diff=%d\n", names[which], d, f2u(s2) != f2u(s));
        }
    }

    // vgen
    {
        float S0 = 1.0f, E0 = 0.501187265f;
        vDSP_vgen(&S0, &E0, ref, 1, 128);
        for (int off = 0; off < 16; off++) {
            vDSP_vgen(&S0, &E0, b2 + off, 1, 128);
            int d = 0;
            for (int i = 0; i < 128; i++) if (f2u(b2[off + i]) != f2u(ref[i])) d++;
            if (d) printf("  vgen out off=%2d: diffs=%d\n", off, d);
        }
        printf("  vgen alignment check done (only non-zero printed)\n");
    }

    free(b0); free(b1); free(b2); free(b3);
}

static void probe_aligned_patterns(void) {
    printf("\n=== ALIGNED (64B) RAMP STRUCTURE ===\n");
    float *ones = aligned_alloc(64, 1024 * sizeof(float));
    float *out0 = aligned_alloc(64, 1024 * sizeof(float));
    float *out1 = aligned_alloc(64, 1024 * sizeof(float));
    for (int i = 0; i < 1024; i++) ones[i] = 1.0f;

    // 1. vrampmul2 aligned: probe N=1..72 with step=2^-25, 2^-26, 2^-27, 2^-28, 2^-29
    printf("\n-- vrampmul2 (64B aligned) --\n");
    for (int shift = 24; shift <= 29; shift++) {
        int firstN = -1;
        for (int N = 1; N <= 80; N++) {
            float S = 1.0f, B = ldexpf(1.0f, -shift), s = S;
            vDSP_vrampmul2(ones, ones, 1, &s, &B, out0, out1, 1, (vDSP_Length)N);
            if (f2u(out0[N - 1]) != 0x3f800000u) { firstN = N; break; }
        }
        printf("  shift=2^-%d: first N with out[N-1]>1.0 is %d\n", shift, firstN);
    }
    // Print detailed ULP jumps for N=32, 33, 64, 65 with shift=2^-25 and 2^-28
    int ns1[] = {8, 16, 31, 32, 33, 36, 64, 65};
    for (int i = 0; i < 8; i++) {
        int N = ns1[i];
        float S = 1.0f, B = ldexpf(1.0f, -25), s = S;
        vDSP_vrampmul2(ones, ones, 1, &s, &B, out0, out1, 1, (vDSP_Length)N);
        printf("  vrampmul2 N=%2d 2^-25 (*S=%+2d): ", N, (int)(f2u(s)-0x3f800000u));
        for (int j = 0; j < (N < 40 ? N : 40); j++) {
            printf("%d", (int)(f2u(out0[j])-0x3f800000u));
            if ((j & 3) == 3) printf(" ");
        }
        printf("\n");
    }
    for (int i = 0; i < 8; i++) {
        int N = ns1[i];
        float S = 1.0f, B = ldexpf(1.0f, -28), s = S;
        vDSP_vrampmul2(ones, ones, 1, &s, &B, out0, out1, 1, (vDSP_Length)N);
        printf("  vrampmul2 N=%2d 2^-28 (*S=%+2d): ", N, (int)(f2u(s)-0x3f800000u));
        for (int j = 0; j < (N < 40 ? N : 40); j++) {
            printf("%d", (int)(f2u(out0[j])-0x3f800000u));
            if ((j & 3) == 3) printf(" ");
        }
        printf("\n");
    }

    // 2. vrampmuladd2 aligned
    printf("\n-- vrampmuladd2 (64B aligned) --\n");
    for (int shift = 24; shift <= 29; shift++) {
        int firstN = -1;
        for (int N = 1; N <= 80; N++) {
            float S = 1.0f, B = ldexpf(1.0f, -shift), s = S;
            memset(out0, 0, N*4); memset(out1, 0, N*4);
            vDSP_vrampmuladd2(ones, ones, 1, &s, &B, out0, out1, 1, (vDSP_Length)N);
            if (f2u(out0[N - 1]) != 0x3f800000u) { firstN = N; break; }
        }
        printf("  shift=2^-%d: first N with out[N-1]>1.0 is %d\n", shift, firstN);
    }
    int ns2[] = {8, 15, 16, 17, 20, 32, 33};
    for (int i = 0; i < 7; i++) {
        int N = ns2[i];
        float S = 1.0f, B = ldexpf(1.0f, -27), s = S;
        memset(out0, 0, N*4); memset(out1, 0, N*4);
        vDSP_vrampmuladd2(ones, ones, 1, &s, &B, out0, out1, 1, (vDSP_Length)N);
        printf("  vrampmuladd2 N=%2d 2^-27 (*S=%+2d): ", N, (int)(f2u(s)-0x3f800000u));
        for (int j = 0; j < N; j++) {
            printf("%d", (int)(f2u(out0[j])-0x3f800000u));
            if ((j & 3) == 3) printf(" ");
        }
        printf("\n");
    }

    // 3. vDSP_vgen aligned! Let's inspect how vgen computes step and populates lanes!
    // Choose S = 1.0f and E = 1.0f + k * 2^-23 so (E - S) is EXACT!
    // Wait: if N = 17, N-1 = 16 (power of 2!), then step = (E - S) / 16 is EXACT!
    // Choose E - S = 4 * 2^-23 -> step = 2^-25 (0.25 ULP)!
    // For N = 33 (N-1 = 32), E - S = 2^-23 -> step = 2^-28!
    // For N = 65 (N-1 = 64), E - S = 2^-23 -> step = 2^-29!
    // For N = 129 (N-1 = 128), E - S = 2^-23 -> step = 2^-30!
    printf("\n-- vDSP_vgen (64B aligned, exact power-of-2 step) --\n");
    int vgen_ns[] = {5, 9, 17, 33, 65, 129};
    for (int ni = 0; ni < 6; ni++) {
        int N = vgen_ns[ni];
        for (int mult = 1; mult <= 16; mult *= 2) {
            float S = 1.0f;
            float E = 1.0f + ldexpf((float)mult, -23);
            float step = (E - S) / (float)(N - 1);
            int step_exp;
            frexpf(step, &step_exp); // step = 0.5 * 2^step_exp = 2^(step_exp - 1)
            if (step_exp - 1 < -30 || step_exp - 1 > -24) continue;
            vDSP_vgen(&S, &E, out0, 1, (vDSP_Length)N);
            printf("  vgen N=%3d step=2^%d: ", N, step_exp - 1);
            for (int j = 0; j < (N < 40 ? N : 40); j++) {
                printf("%d", (int)(f2u(out0[j]) - 0x3f800000u));
                if ((j & 3) == 3) printf(" ");
            }
            printf(" ... last=%d\n", (int)(f2u(out0[N - 1]) - 0x3f800000u));
        }
    }

    free(ones); free(out0); free(out1);
}

int main(void) {
    probe_alignment_driver();
    probe_aligned_patterns();
    return 0;
}
