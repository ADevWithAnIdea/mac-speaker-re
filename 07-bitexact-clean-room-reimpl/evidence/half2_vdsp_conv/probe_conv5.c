#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static uint32_t rng_state = 0xCAFEBABEu;
static float randf(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return ((float)(int32_t)rng_state) * (1.0f / 2147483648.0f);
}

// Hypothesis for 16-output block of vDSP_conv (IF=+1), P >= 4
static void conv_block16(const float *A, const float *F, float *C, size_t P) {
    for (int lane = 0; lane < 16; lane++) {
        int is_mid = (lane >= 4 && lane < 8);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        const float *a = A + lane;
        size_t k = 0;
        if (P >= 8) {
            if (!is_mid) {
                s0 = a[0] * F[0];
                s1 = a[1] * F[1];
                s2 = a[2] * F[2];
                s0 = fmaf(a[3], F[3], s0);
                s1 = fmaf(a[4], F[4], s1);
                s2 = fmaf(a[5], F[5], s2);
                s0 = fmaf(a[6], F[6], s0);
                s1 = fmaf(a[7], F[7], s1);
            } else {
                s0 = a[0] * F[0];
                s1 = a[1] * F[1];
                s2 = a[2] * F[2];
                s0 = fmaf(a[4], F[4], s0);
                s1 = fmaf(a[5], F[5], s1);
                s2 = fmaf(a[6], F[6], s2);
                s0 = fmaf(a[7], F[7], s0);
                s1 = fmaf(a[3], F[3], s1);
            }
            k = 8;
            while (k + 8 <= P) {
                if (!is_mid) {
                    s2 = fmaf(a[k + 0], F[k + 0], s2);
                    s0 = fmaf(a[k + 1], F[k + 1], s0);
                    s1 = fmaf(a[k + 2], F[k + 2], s1);
                    s2 = fmaf(a[k + 3], F[k + 3], s2);
                    s0 = fmaf(a[k + 4], F[k + 4], s0);
                    s1 = fmaf(a[k + 5], F[k + 5], s1);
                    s2 = fmaf(a[k + 6], F[k + 6], s2);
                    s0 = fmaf(a[k + 7], F[k + 7], s0);
                } else {
                    s2 = fmaf(a[k + 0], F[k + 0], s2);
                    s0 = fmaf(a[k + 1], F[k + 1], s0);
                    s1 = fmaf(a[k + 2], F[k + 2], s1);
                    s2 = fmaf(a[k + 4], F[k + 4], s2);
                    s0 = fmaf(a[k + 5], F[k + 5], s0);
                    s1 = fmaf(a[k + 6], F[k + 6], s1);
                    s2 = fmaf(a[k + 7], F[k + 7], s2);
                    s0 = fmaf(a[k + 3], F[k + 3], s0);
                }
                k += 8;
            }
        }
        if (k + 4 <= P) {
            s1 = fmaf(a[k + 0], F[k + 0], s1);
            s2 = fmaf(a[k + 1], F[k + 1], s2);
            s1 = fmaf(a[k + 2], F[k + 2], s1);
            s0 = fmaf(a[k + 3], F[k + 3], s0);
            k += 4;
        }
        while (k < P) {
            s0 = fmaf(a[k], F[k], s0);
            k++;
        }
        C[lane] = (s1 + s2) + s0;
    }
}

int main(void) {
    float *A = aligned_alloc(64, 16384 * sizeof(float));
    float *F = aligned_alloc(64, 4096 * sizeof(float));
    float *Cref = aligned_alloc(64, 16384 * sizeof(float));
    float *Cgot = aligned_alloc(64, 16384 * sizeof(float));

    for (int i = 0; i < 8192; i++) A[i] = randf();
    for (int i = 0; i < 2048; i++) F[i] = randf();

    printf("=== 1. Test conv_block16 hypothesis for N=16, 64, 512, 1024 and P=4..256 ===\n");
    int testNs[] = {16, 64, 512, 1024};
    for (int ni = 0; ni < 4; ni++) {
        int N = testNs[ni];
        int first_fail_P = -1;
        int fail_count = 0;
        for (int P = 4; P <= 256; P++) {
            vDSP_conv(A, 1, F, 1, Cref, 1, N, P);
            for (int n = 0; n < N; n += 16) {
                conv_block16(A + n, F, Cgot + n, P);
            }
            int diffs = 0;
            for (int n = 0; n < N; n++) {
                if (f2u(Cref[n]) != f2u(Cgot[n])) diffs++;
            }
            if (diffs > 0) {
                if (first_fail_P < 0) first_fail_P = P;
                fail_count++;
                if (fail_count <= 10) {
                    printf("  N=%4d P=%3d: diffs=%d/%d\n", N, P, diffs, N);
                }
            }
        }
        printf("N=%4d summary (P=4..256): failed Ps=%d, first_fail_P=%d\n", N, fail_count, first_fail_P);
    }

    printf("\n=== 2. Check N=1..15 vs vDSP_dotpr for P=1..128 (IF=+1) ===\n");
    for (int P = 1; P <= 64; P++) {
        int badNs = 0;
        int firstBadN = -1;
        for (int N = 1; N <= 15; N++) {
            vDSP_conv(A, 1, F, 1, Cref, 1, N, P);
            int ok = 1;
            for (int n = 0; n < N; n++) {
                float d = 0.0f;
                vDSP_dotpr(A + n, 1, F, 1, &d, P);
                if (f2u(Cref[n]) != f2u(d)) { ok = 0; break; }
            }
            if (!ok) {
                badNs++;
                if (firstBadN < 0) firstBadN = N;
            }
        }
        if (badNs > 0) {
            printf("  P=%2d: N=1..15 diffs vs dotpr = %d/15 (first N=%d)\n", P, badNs, firstBadN);
        }
    }

    printf("\n=== 3. Check tail N=17..31 (last N%%16 outputs) vs vDSP_dotpr for P=1..64 ===\n");
    int tail_diffs_total = 0;
    for (int P = 1; P <= 64; P++) {
        int p_diffs = 0;
        for (int N = 17; N <= 31; N++) {
            vDSP_conv(A, 1, F, 1, Cref, 1, N, P);
            for (int n = 16; n < N; n++) {
                float d = 0.0f;
                vDSP_dotpr(A + n, 1, F, 1, &d, P);
                if (f2u(Cref[n]) != f2u(d)) { p_diffs++; tail_diffs_total++; }
            }
        }
        if (p_diffs > 0) printf("  P=%2d: tail diffs vs dotpr = %d\n", P, p_diffs);
    }
    printf("Total tail (N=17..31) diffs vs dotpr: %d\n", tail_diffs_total);

    free(A); free(F); free(Cref); free(Cgot);
    return 0;
}
