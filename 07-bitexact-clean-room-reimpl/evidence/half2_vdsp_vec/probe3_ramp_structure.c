#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static void probe_step_widths(const char *name, int kind) {
    // kind: 0 = vgen, 1 = vrampmul2, 2 = vrampmuladd2
    printf("\n================ %s ================\n", name);
    float ones[1024], out0[1024], out1[1024];
    for (int i = 0; i < 1024; i++) ones[i] = 1.0f;

    // Sweep N = 1..128 with step = 2^-25, 2^-26, 2^-27, 2^-28, 2^-29, 2^-30
    // For each N, find the largest shift k (step = 2^-(24+k)) that STILL changes out[N-1] from 1.0f!
    // Actually, for fixed N = 128, 64, 32, 16, 8, 4, print ULP deltas (f2u(out[i]) - 0x3f800000)
    int test_ns[] = {4, 8, 16, 32, 64, 128, 256, 512};
    for (int ni = 0; ni < 8; ni++) {
        int N = test_ns[ni];
        printf("N=%3d: ", N);
        for (int shift = 24; shift <= 32; shift++) {
            float S = 1.0f;
            float B = ldexpf(1.0f, -shift);
            float s_io = S;
            if (kind == 0) {
                float E = 1.0f + (float)(N - 1) * B;
                // Wait: for vgen, E - S might round to 0 if (N-1)*B < 2^-24, so only test when E > S!
                vDSP_vgen(&S, &E, out0, 1, (vDSP_Length)N);
            } else if (kind == 1) {
                vDSP_vrampmul2(ones, ones, 1, &s_io, &B, out0, out1, 1, (vDSP_Length)N);
            } else {
                memset(out0, 0, sizeof(out0));
                memset(out1, 0, sizeof(out1));
                vDSP_vrampmuladd2(ones, ones, 1, &s_io, &B, out0, out1, 1, (vDSP_Length)N);
            }
            int32_t last_ulp = (int32_t)(f2u(out0[N - 1]) - 0x3f800000u);
            printf("2^-%d:%+d ", shift, last_ulp);
        }
        printf("\n");
    }

    // For N=64 and N=128, print the exact jump pattern at the highest shift that moves
    for (int N = 16; N <= 128; N *= 2) {
        for (int shift = 25; shift <= 29; shift++) {
            float S = 1.0f;
            float B = ldexpf(1.0f, -shift);
            float s_io = S;
            if (kind == 0) {
                float E = 1.0f + (float)(N - 1) * B;
                if (E == S) continue;
                vDSP_vgen(&S, &E, out0, 1, (vDSP_Length)N);
            } else if (kind == 1) {
                vDSP_vrampmul2(ones, ones, 1, &s_io, &B, out0, out1, 1, (vDSP_Length)N);
            } else {
                memset(out0, 0, sizeof(out0));
                memset(out1, 0, sizeof(out1));
                vDSP_vrampmuladd2(ones, ones, 1, &s_io, &B, out0, out1, 1, (vDSP_Length)N);
            }
            int32_t last_ulp = (int32_t)(f2u(out0[N - 1]) - 0x3f800000u);
            if (last_ulp > 0 && last_ulp <= 32) {
                printf("  Detail N=%d shift=2^-%d (*Start_ulp=%+d): ",
                       N, shift, (kind == 0) ? 0 : (int32_t)(f2u(s_io) - 0x3f800000u));
                for (int i = 0; i < (N < 40 ? N : 40); i++) {
                    printf("%d", (int)(f2u(out0[i]) - 0x3f800000u));
                    if ((i & 3) == 3) printf(" ");
                }
                printf("\n");
            }
        }
    }

    // Check alignment sensitivity & exact threshold N where behavior switches!
    if (kind > 0) {
        printf("  Scanning N=1..100 for threshold with step=2^-26 (0.125 ULP) and 2^-27 (0.0625 ULP) and 2^-28:\n");
        for (int shift = 25; shift <= 29; shift++) {
            int first_move = -1;
            for (int N = 1; N <= 100; N++) {
                float S = 1.0f, B = ldexpf(1.0f, -shift), s_io = S;
                if (kind == 1) {
                    vDSP_vrampmul2(ones, ones, 1, &s_io, &B, out0, out1, 1, (vDSP_Length)N);
                } else {
                    memset(out0, 0, sizeof(out0));
                    memset(out1, 0, sizeof(out1));
                    vDSP_vrampmuladd2(ones, ones, 1, &s_io, &B, out0, out1, 1, (vDSP_Length)N);
                }
                if (f2u(out0[N - 1]) != 0x3f800000u) {
                    first_move = N;
                    break;
                }
            }
            printf("    shift=2^-%d: first N where out[N-1] > 1.0 is N=%d\n", shift, first_move);
        }
        // Check alignment dependence at N=64, 128!
        printf("  Checking alignment sensitivity at N=64 and N=128:\n");
        float *abuf = aligned_alloc(64, 1024 * sizeof(float));
        float *obuf0 = aligned_alloc(64, 1024 * sizeof(float));
        float *obuf1 = aligned_alloc(64, 1024 * sizeof(float));
        for (int i = 0; i < 1024; i++) abuf[i] = 1.0f;
        float S = 0.3712345f, B = 0.00123456789f;
        for (int N = 64; N <= 128; N *= 2) {
            float ref[128], ref_s = S;
            if (kind == 1) {
                vDSP_vrampmul2(abuf, abuf, 1, &ref_s, &B, ref, obuf1, 1, (vDSP_Length)N);
            } else {
                memset(ref, 0, sizeof(ref)); memset(obuf1, 0, 128*4);
                vDSP_vrampmuladd2(abuf, abuf, 1, &ref_s, &B, ref, obuf1, 1, (vDSP_Length)N);
            }
            for (int off = 0; off < 16; off++) {
                float s_io = S;
                if (kind == 1) {
                    vDSP_vrampmul2(abuf + off, abuf + off, 1, &s_io, &B, obuf0 + off, obuf1 + off, 1, (vDSP_Length)N);
                } else {
                    memset(obuf0 + off, 0, N * 4); memset(obuf1 + off, 0, N * 4);
                    vDSP_vrampmuladd2(abuf + off, abuf + off, 1, &s_io, &B, obuf0 + off, obuf1 + off, 1, (vDSP_Length)N);
                }
                int diffs = 0;
                for (int i = 0; i < N; i++) if (f2u(obuf0[off + i]) != f2u(ref[i])) diffs++;
                if (diffs || f2u(s_io) != f2u(ref_s)) {
                    printf("    N=%d off=%2d: diffs=%d start_diff=%d\n", N, off, diffs, f2u(s_io) != f2u(ref_s));
                }
            }
        }
        free(abuf); free(obuf0); free(obuf1);
    }
}

int main(void) {
    probe_step_widths("vDSP_vgen", 0);
    probe_step_widths("vDSP_vrampmul2", 1);
    probe_step_widths("vDSP_vrampmuladd2", 2);
    return 0;
}
