#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

int main(void) {
    float *buf = aligned_alloc(64, 2048 * sizeof(float));

    // 1. Float32 vs Float64 accumulator test
    printf("=== 1. Precision test (N=1..128) ===\n");
    const float M = 16777216.0f; // 2^24, 1 ULP = 2.0f, M + 1.0f == M
    for (int N = 2; N <= 128; N = (N < 16 ? N + 1 : N * 2)) {
        memset(buf, 0, N * 4);
        buf[0] = M;
        buf[N - 1] = 1.0f;
        // Also put 1.0f at 1,2,3... wait just test M + 1.0f + 1.0f
        float out = 0;
        if (N >= 3) {
            buf[0] = M; buf[1] = 1.0f; buf[2] = 1.0f; buf[N - 1] = (N == 3 ? 1.0f : 0.0f);
            vDSP_sve(buf, 1, &out, (vDSP_Length)N);
            printf("  N=%3d [M,1,1,0..]: out=%.1f (M=%.1f, M+2=%.1f)\n", N, out, M, M + 2.0f);
        }
    }

    // 2. Alignment sensitivity test (N=48, 95, 128, 512)
    printf("\n=== 2. Alignment sensitivity ===\n");
    uint64_t rng = 0x123456789abcdef0ULL;
    for (int i = 0; i < 2048; i++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        uint32_t u = (uint32_t)(rng >> 32);
        float f;
        u = (u & 0x807fffffu) | ((120u + ((u >> 23) & 15u)) << 23);
        memcpy(&f, &u, 4);
        buf[i] = f;
    }
    int test_ns[] = {8, 16, 32, 48, 64, 95, 128, 512, 1024};
    for (int ni = 0; ni < 9; ni++) {
        int N = test_ns[ni];
        float ref = 0;
        vDSP_sve(buf, 1, &ref, (vDSP_Length)N);
        int any = 0;
        for (int off = 1; off < 16; off++) {
            float *tmp = aligned_alloc(64, 2048 * sizeof(float));
            memcpy(tmp + off, buf, N * 4);
            float got = 0;
            vDSP_sve(tmp + off, 1, &got, (vDSP_Length)N);
            if (f2u(got) != f2u(ref)) {
                if (!any) printf("  N=%4d ALIGNMENT SENSITIVE! ref=%08x | ", N, f2u(ref));
                printf("off=%d:%08x ", off, f2u(got));
                any = 1;
            }
            free(tmp);
        }
        if (any) printf("\n");
        else printf("  N=%4d alignment-independent (all off 0..15 match %08x)\n", N, f2u(ref));
    }

    // 3. Cancellation probe for lane periodicity!
    // Put x[0] = +M, x[d] = -M, x[64] = 1.0f (and also x[64+r] for r=0..31)
    // Better: for N = 128 (and N = 64, 48, 32, 16, 8), place x[0] = +M, x[i] = -M, x[k] = 1.0f.
    // To find which indices share lane 0:
    // Put x[0] = +M, x[k] = 1.0f, x[127] = -M? Wait: if k is in lane 0, M swallows 1.0 BEFORE horizontal sum!
    // What if x[N-1] is NOT in lane 0, so lane 0 still holds +M during horizontal reduction? Then M could swallow 1.0 during horizontal reduction too!
    // So instead: put x[0] = +M, x[d] = -M, and sweep k = d+1 .. N-1 with x[k] = 1.0f!
    // If d IS in lane 0 (same accumulator as 0), then M and -M cancel AT index d! So ALL k > d survive (count == N - 1 - d)!
    // If d is NOT in lane 0, then M stays in lane 0, so any k in lane 0 gets swallowed!
    printf("\n=== 3. Lane periodicity via (0:+M, d:-M, k:1.0) ===\n");
    int probe_ns[] = {8, 12, 16, 20, 24, 32, 48, 64, 95, 128, 256, 512};
    for (int ni = 0; ni < 12; ni++) {
        int N = probe_ns[ni];
        printf("  N=%3d: d values where ALL k>d survive (same lane as 0): ", N);
        int printed = 0;
        for (int d = 1; d < N && d <= 64; d++) {
            int all_survive = 1;
            for (int k = d + 1; k < N && k <= d + 64; k++) {
                memset(buf, 0, N * 4);
                buf[0] = M;
                buf[d] = -M;
                buf[k] = 1.0f;
                float out = 0;
                vDSP_sve(buf, 1, &out, (vDSP_Length)N);
                if (out == 0.0f) { all_survive = 0; break; }
            }
            if (all_survive && d < N - 1) {
                printf("%d ", d);
                if (++printed >= 10) break;
            }
        }
        printf("\n");
    }

    // 4. Direct pair-cancellation matrix for small N (N=4, 8, 16, 32, 48, 64)
    // Put x[i] = +M, x[j] = -M, and x[k] = 1.0f (for fixed i, j, see which k get swallowed!)
    // Actually for N=32 and N=64, put x[0] = +M, x[32] = 0, etc.
    // Let's inspect the horizontal reduction order for N = 4, 8, 16, 32, 64!
    // For N lanes (each with 1 element, e.g. indices 0..L-1), place +M at lane a, -M at lane b, 1.0f at lane c.
    // If result == 1.0f, (a, b) met BEFORE c! If result == 0.0f, c met a or b before a and b met!
    printf("\n=== 4. Exact reduction tree for N=4, 8, 16, 32 ===\n");
    int tree_ns[] = {4, 8, 16, 32};
    for (int ti = 0; ti < 4; ti++) {
        int N = tree_ns[ti];
        printf("  N=%2d: for each (a,b) with +M at a, -M at b, count of c where 1.0 survives:\n", N);
        // Print which pairs (a, b) let ALL other c survive (= immediate siblings in the reduction tree!)
        printf("    Immediate sibling pairs (all other c survive): ");
        for (int a = 0; a < N; a++) {
            for (int b = a + 1; b < N; b++) {
                int all_ok = 1;
                for (int c = 0; c < N; c++) {
                    if (c == a || c == b) continue;
                    memset(buf, 0, N * 4);
                    buf[a] = M; buf[b] = -M; buf[c] = 1.0f;
                    float out = 0;
                    vDSP_sve(buf, 1, &out, (vDSP_Length)N);
                    if (out == 0.0f) { all_ok = 0; break; }
                }
                if (all_ok) printf("(%d,%d) ", a, b);
            }
        }
        printf("\n");
    }

    free(buf);
    return 0;
}
