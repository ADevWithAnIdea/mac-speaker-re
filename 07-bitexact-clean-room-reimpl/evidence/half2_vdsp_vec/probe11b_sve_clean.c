#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    float *buf = aligned_alloc(64, 4096 * sizeof(float));
    const float M = 67108864.0f; // 2^26: ULP below is 4.0, ULP above is 8.0, so (+M)+1==+M AND (-M)+1==-M!

    printf("Check: (M+1)==M: %d, (-M+1)==-M: %d\n", (M + 1.0f) == M, (-M + 1.0f) == -M);

    // 1. Exact tree for N = 3..16
    printf("\n=== 1. Immediate sibling pairs for N = 3..16 ===\n");
    for (int N = 3; N <= 16; N++) {
        printf("  N=%2d: ", N);
        for (int a = 0; a < N; a++) {
            for (int b = a + 1; b < N; b++) {
                int sw = 0;
                for (int c = 0; c < N; c++) {
                    if (c == a || c == b) continue;
                    memset(buf, 0, N * 4);
                    buf[a] = M; buf[b] = -M; buf[c] = 1.0f;
                    float out = 0;
                    vDSP_sve(buf, 1, &out, (vDSP_Length)N);
                    if (out == 0.0f) { sw = 1; break; }
                }
                if (!sw) printf("(%d,%d) ", a, b);
            }
        }
        printf("\n");
    }

    // 2. Full pair table for N = 4, 5, 6, 7, 8
    printf("\n=== 2. Full swallowed sets for N = 4, 5, 6, 7, 8 ===\n");
    for (int N = 4; N <= 8; N++) {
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
                if (N <= 6 || (a < 4 && b < 4)) {
                    printf("    (%d,%d) swallows: {", a, b);
                    for (int c = 0; c < N; c++) if (mask & (1 << c)) printf("%d ", c);
                    printf("}\n");
                }
            }
        }
    }

    // 3. N = 128 and N = 256: (0:+M, d:-M, k:1.0) swallowed k for multiples of 16
    printf("\n=== 3. N=128 (0:+M, d:-M, k:1.0) swallowed k (multiples of 16) ===\n");
    for (int d = 16; d < 128; d += 16) {
        printf("  d=%3d swallowed: ", d);
        for (int k = 0; k < 128; k += 16) {
            if (k == 0 || k == d) continue;
            memset(buf, 0, 128 * 4);
            buf[0] = M; buf[d] = -M; buf[k] = 1.0f;
            float out = 0;
            vDSP_sve(buf, 1, &out, 128);
            if (out == 0.0f) printf("%d ", k);
        }
        printf("\n");
    }

    printf("\n=== 4. N=256 (0:+M, d:-M, k:1.0) swallowed k (multiples of 16) ===\n");
    for (int d = 16; d < 256; d += 16) {
        printf("  d=%3d swallowed: ", d);
        for (int k = 0; k < 256; k += 16) {
            if (k == 0 || k == d) continue;
            memset(buf, 0, 256 * 4);
            buf[0] = M; buf[d] = -M; buf[k] = 1.0f;
            float out = 0;
            vDSP_sve(buf, 1, &out, 256);
            if (out == 0.0f) printf("%d ", k);
        }
        printf("\n");
    }

    // 5. Check N = 17..64: how are the chunks reduced for N = 16, 20, 24, 32, 48, 64, 95?
    printf("\n=== 5. Check N = 16, 24, 32, 48, 64, 95: immediate partner(s) of 0 ===\n");
    int ns[] = {12, 16, 17, 20, 24, 28, 31, 32, 33, 40, 48, 56, 63, 64, 65, 80, 95, 96, 128};
    for (int ni = 0; ni < 19; ni++) {
        int N = ns[ni];
        printf("  N=%3d: ", N);
        for (int b = 1; b < N; b++) {
            int sw = 0;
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

    // 6. Check horizontal reduction of 4 lanes (N=4), 8 lanes (N=16 -> 0,4), 16 lanes (N=32 -> 0,4,8,12)
    printf("\n=== 6. Horizontal reduction among 4-float chunks at N=16 and N=32 ===\n");
    // At N=16, chunks are 0..3 (lane 0..3) and 4..7 (lane 4..7), folded with 8..11 and 12..15.
    // Test (0, 4) vs (0, 1) at N=16:
    {
        int idxs[4] = {0, 1, 2, 3};
        printf("  N=16 among {0,1,2,3,4,5,6,7} (swallowed among {0..7}):\n");
        for (int a = 0; a < 8; a++) {
            for (int b = a + 1; b < 8; b++) {
                int sw = 0;
                for (int c = 0; c < 8; c++) {
                    if (c == a || c == b) continue;
                    memset(buf, 0, 16 * 4);
                    buf[a] = M; buf[b] = -M; buf[c] = 1.0f;
                    float out = 0;
                    vDSP_sve(buf, 1, &out, 16);
                    if (out == 0.0f) { sw = 1; break; }
                }
                if (!sw) printf("    (%d,%d) immediate among 0..7\n", a, b);
            }
        }
        (void)idxs;
    }
    {
        printf("  N=32 among {0,4,8,12} (4 vector accumulators):\n");
        int vidx[4] = {0, 4, 8, 12};
        for (int ia = 0; ia < 4; ia++) {
            for (int ib = ia + 1; ib < 4; ib++) {
                int a = vidx[ia], b = vidx[ib];
                printf("    (%2d,%2d) swallows from {0,4,8,12}: {", a, b);
                for (int ic = 0; ic < 4; ic++) {
                    if (ic == ia || ic == ib) continue;
                    int c = vidx[ic];
                    memset(buf, 0, 32 * 4);
                    buf[a] = M; buf[b] = -M; buf[c] = 1.0f;
                    float out = 0;
                    vDSP_sve(buf, 1, &out, 32);
                    if (out == 0.0f) printf("%d ", c);
                }
                printf("}\n");
            }
        }
    }

    free(buf);
    return 0;
}
