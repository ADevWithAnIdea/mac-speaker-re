#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

int main(void) {
    float *buf = aligned_alloc(64, 4096 * sizeof(float));
    const float M = 16777216.0f;

    // 1. For N = 128, check d = 16, 32, 48, 64, 80, 96, 112: which k > d get swallowed?
    printf("=== 1. N=128 (0:+M, d:-M, k:1.0) swallowed k ===\n");
    for (int d = 16; d < 128; d += 16) {
        printf("  d=%3d swallowed k: ", d);
        int cnt = 0;
        for (int k = 0; k < 128; k++) {
            if (k == 0 || k == d) continue;
            memset(buf, 0, 128 * 4);
            buf[0] = M; buf[d] = -M; buf[k] = 1.0f;
            float out = 0;
            vDSP_sve(buf, 1, &out, 128);
            if (out == 0.0f) {
                if (cnt < 20) printf("%d ", k);
                cnt++;
            }
        }
        printf("(total=%d)\n", cnt);
    }

    // 2. For N = 256, check d = 16, 32, 48, 64, 80, 96, 112, 128, 192
    printf("\n=== 2. N=256 (0:+M, d:-M, k:1.0) swallowed k count ===\n");
    for (int d = 16; d < 256; d += 16) {
        int cnt_gt = 0, first_gt = -1;
        for (int k = d + 1; k < 256; k++) {
            memset(buf, 0, 256 * 4);
            buf[0] = M; buf[d] = -M; buf[k] = 1.0f;
            float out = 0;
            vDSP_sve(buf, 1, &out, 256);
            if (out == 0.0f) {
                if (first_gt < 0) first_gt = k;
                cnt_gt++;
            }
        }
        printf("  d=%3d: swallowed(k>d)=%3d (first=%d)\n", d, cnt_gt, first_gt);
    }

    // 3. Exact reduction order for small N = 3..16!
    printf("\n=== 3. Exact tree for N = 3..16 (swallowed c for each (a,b)) ===\n");
    for (int N = 3; N <= 10; N++) {
        printf("  N=%2d immediate pairs: ", N);
        for (int a = 0; a < N; a++) {
            for (int b = a + 1; b < N; b++) {
                int sw = 0;
                for (int c = 0; c < N; c++) {
                    if (c == a || c == b) continue;
                    memset(buf, 0, N * 4);
                    buf[a] = M; buf[b] = -M; buf[c] = 1.0f;
                    float out = 0;
                    vDSP_sve(buf, 1, &out, (vDSP_Length)N);
                    if (out == 0.0f) sw++;
                }
                if (sw == 0) printf("(%d,%d) ", a, b);
            }
        }
        printf("\n");
    }

    // 4. For N = 4, 8, 16, 32, check the SECOND level of the tree!
    // For N = 4: we know (0,1) and (2,3) are pairs. Test (0,2), (0,3), (1,2), (1,3).
    printf("\n=== 4. Full pair table for N=4 and N=8 ===\n");
    for (int N = 4; N <= 8; N += 4) {
        printf("  N=%d:\n", N);
        for (int a = 0; a < N; a++) {
            for (int b = a + 1; b < N; b++) {
                int mask = 0;
                for (int c = 0; c < N; c++) {
                    if (c == a || c == b) continue;
                    memset(buf, 0, N * 4);
                    buf[a] = M; buf[b] = -M; buf[c] = 1.0f;
                    float out = 0;
                    vDSP_sve(buf, 1, &out, (vDSP_Length)N);
                    if (out == 0.0f) mask |= (1 << c);
                }
                if (N == 4 || (a < 4 && b < 4)) {
                    printf("    (%d,%d) swallows: {", a, b);
                    for (int c = 0; c < N; c++) if (mask & (1 << c)) printf("%d ", c);
                    printf("}\n");
                }
            }
        }
    }

    // 5. Check N = 1..64: for each N, what is the exact set of elements in the SAME lane as 0,
    //    and how does (a,b) behave for N = 48, 64, 95, 128, 512, 1024?
    printf("\n=== 5. Check N = 32, 48, 64, 128, 256, 512, 1024: put +M at 0, -M at b, 1.0 at c ===\n");
    // Specifically, test which pairs (0, b) have ZERO swallowed c across ALL c != 0, b!
    int big_ns[] = {16, 24, 32, 40, 48, 56, 64, 80, 95, 96, 128, 160, 192, 256, 512, 1024};
    for (int ni = 0; ni < 16; ni++) {
        int N = big_ns[ni];
        printf("  N=%4d: b where (0,b) swallows ZERO c: ", N);
        for (int b = 1; b < N; b++) {
            int sw = 0;
            // Sample c sparsely first, then full if passes
            for (int c = 1; c < N; c++) {
                if (c == b) continue;
                memset(buf, 0, N * 4);
                buf[0] = M; buf[b] = -M; buf[c] = 1.0f;
                float out = 0;
                vDSP_sve(buf, 1, &out, (vDSP_Length)N);
                if (out == 0.0f) { sw = 1; break; }
            }
            if (!sw) printf("%d ", b);
        }
        printf("\n");
    }

    // 6. Check stride = 2 for N = 4, 8, 16, 32, 64
    printf("\n=== 6. Stride=2 immediate partner of 0 ===\n");
    int st_ns[] = {4, 8, 16, 32, 64};
    for (int ni = 0; ni < 5; ni++) {
        int N = st_ns[ni];
        printf("  st=2 N=%2d: b where (0,b) swallows ZERO c: ", N);
        for (int b = 1; b < N; b++) {
            int sw = 0;
            for (int c = 1; c < N; c++) {
                if (c == b) continue;
                memset(buf, 0, N * 2 * 4);
                buf[0] = M; buf[b * 2] = -M; buf[c * 2] = 1.0f;
                float out = 0;
                vDSP_sve(buf, 2, &out, (vDSP_Length)N);
                if (out == 0.0f) { sw = 1; break; }
            }
            if (!sw) printf("%d ", b);
        }
        printf("\n");
    }

    (void)f2u;
    free(buf);
    return 0;
}
