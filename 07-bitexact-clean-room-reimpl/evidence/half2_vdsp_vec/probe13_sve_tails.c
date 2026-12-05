#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void probe_sve_swallow_tail(int N, vDSP_Stride st) {
    float *buf = aligned_alloc(64, (size_t)(N * st + 64) * sizeof(float));
    const float M = 67108864.0f; // 2^26
    printf("=== N=%d st=%ld ===\n", N, (long)st);
    // For each tail index t in [start..N-1], find which index a < t makes (a, t) swallow ZERO other indices
    // OR find which indices are swallowed when (0:+M, t:-M)
    int start = (N > 32) ? (N - 20) : 0;
    if (st != 1) start = 0;
    for (int t = start; t < N; t++) {
        // Test (0:+M, t:-M, c:1.0) -> count how many c > t get swallowed, and print which c > t get swallowed
        printf("  (0,%2d) swallows c>%2d: {", t, t);
        int cnt = 0;
        for (int c = t + 1; c < N; c++) {
            memset(buf, 0, (size_t)(N * st) * 4);
            buf[0] = M; buf[t * st] = -M; buf[c * st] = 1.0f;
            float out = 0;
            vDSP_sve(buf, st, &out, (vDSP_Length)N);
            if (out == 0.0f) {
                if (cnt < 12) printf("%d ", c);
                cnt++;
            }
        }
        printf("} (tot=%d)\n", cnt);
    }
    free(buf);
}

static void probe_exact_multiples(void) {
    float *buf = aligned_alloc(64, 4096 * sizeof(float));
    const float M = 67108864.0f;

    // Check N = 48: where do indices 32..47 go?
    // Put +M at index i (in 0..31) and -M at index t (in 32..47), see which (i, t) swallows minimal set!
    printf("\n=== N=48: for each t in 32..47, which a in 0..31 has minimal swallowed count? ===\n");
    for (int t = 32; t < 48; t++) {
        int best_sw = 999, best_a = -1;
        for (int a = 0; a < 32; a++) {
            int sw = 0;
            for (int c = 0; c < 48; c++) {
                if (c == a || c == t) continue;
                memset(buf, 0, 48 * 4);
                buf[a] = M; buf[t] = -M; buf[c] = 1.0f;
                float out = 0;
                vDSP_sve(buf, 1, &out, 48);
                if (out == 0.0f) sw++;
            }
            if (sw < best_sw) { best_sw = sw; best_a = a; }
        }
        // Print all a with best_sw
        printf("  t=%2d: min_sw=%2d at a=", t, best_sw);
        for (int a = 0; a < 32; a++) {
            int sw = 0;
            for (int c = 0; c < 48; c++) {
                if (c == a || c == t) continue;
                memset(buf, 0, 48 * 4);
                buf[a] = M; buf[t] = -M; buf[c] = 1.0f;
                float out = 0;
                vDSP_sve(buf, 1, &out, 48);
                if (out == 0.0f) sw++;
            }
            if (sw == best_sw) printf("%d ", a);
        }
        printf("\n");
    }

    // Check N = 64, 80, 96, 112, 128, 144, 160: exact lane assignment of multiples of 16!
    printf("\n=== Multiples of 16 for N=64, 80, 96, 112, 128, 160 ===\n");
    int ns[] = {64, 80, 96, 112, 128, 160};
    for (int ni = 0; ni < 6; ni++) {
        int N = ns[ni];
        printf("  N=%3d:\n", N);
        for (int d = 16; d < N; d += 16) {
            printf("    (0,%3d) swallows (mult 16): ", d);
            for (int k = 16; k < N; k += 16) {
                if (k == d) continue;
                memset(buf, 0, (size_t)N * 4);
                buf[0] = M; buf[d] = -M; buf[k] = 1.0f;
                float out = 0;
                vDSP_sve(buf, 1, &out, (vDSP_Length)N);
                if (out == 0.0f) printf("%d ", k);
            }
            printf("\n");
        }
    }

    // Check N = 73: where does 64..72 go? Check (a, t) for t = 64..72 vs 0..15
    printf("\n=== N=73: (0, t) for t=64..72 swallows which c in 64..72? ===\n");
    for (int t = 64; t < 73; t++) {
        printf("  (0,%2d) swallows in 64..72: {", t);
        for (int c = 64; c < 73; c++) {
            if (c == t) continue;
            memset(buf, 0, 73 * 4);
            buf[0] = M; buf[t] = -M; buf[c] = 1.0f;
            float out = 0;
            vDSP_sve(buf, 1, &out, 73);
            if (out == 0.0f) printf("%d ", c);
        }
        printf("}\n");
    }
    // Check if (64, 68) or (64, 72) is an immediate pair at N=73!
    printf("  N=73 immediate pairs in 64..72: ");
    for (int a = 64; a < 73; a++) {
        for (int b = a + 1; b < 73; b++) {
            int sw = 0;
            for (int c = 0; c < 73; c++) {
                if (c == a || c == b) continue;
                memset(buf, 0, 73 * 4);
                buf[a] = M; buf[b] = -M; buf[c] = 1.0f;
                float out = 0;
                vDSP_sve(buf, 1, &out, 73);
                if (out == 0.0f) { sw = 1; break; }
            }
            if (!sw) printf("(%d,%d) ", a, b);
        }
    }
    printf("\n");

    free(buf);
}

int main(void) {
    probe_exact_multiples();
    probe_sve_swallow_tail(10, 2);
    probe_sve_swallow_tail(15, 2);
    return 0;
}
