#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static float dotpr_call(const float *A, const float *B, vDSP_Length N) {
    float out = 123.0f;
    vDSP_dotpr(A, 1, B, 1, &out, N);
    return out;
}

int main(void) {
    float *Abuf = aligned_alloc(64, 16384 * sizeof(float));
    float *Bbuf = aligned_alloc(64, 16384 * sizeof(float));

    printf("=== 1. Alignment invariance test ===\n");
    srand(12345);
    for (int i = 0; i < 4096; i++) {
        Abuf[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
        Bbuf[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
    }
    int align_diffs = 0;
    float *a_tmp = aligned_alloc(64, 4096 * sizeof(float));
    float *b_tmp = aligned_alloc(64, 4096 * sizeof(float));
    for (int N = 1; N <= 256; N++) {
        float ref = dotpr_call(Abuf, Bbuf, N);
        for (int offA = 0; offA < 16; offA++) {
            for (int offB = 0; offB < 16; offB++) {
                memcpy(a_tmp + offA, Abuf, N * sizeof(float));
                memcpy(b_tmp + offB, Bbuf, N * sizeof(float));
                float got = dotpr_call(a_tmp + offA, b_tmp + offB, N);
                if (f2u(got) != f2u(ref)) {
                    if (align_diffs < 20) {
                        printf("ALIGN DIFF at N=%d offA=%d offB=%d: ref=%08x got=%08x\n",
                               N, offA, offB, f2u(ref), f2u(got));
                    }
                    align_diffs++;
                }
            }
        }
    }
    printf("Total alignment diffs (N=1..256, all 16x16 offsets): %d\n", align_diffs);

    printf("\n=== 2. Check lane width transitions for N=1..512 ===\n");
    float p = 1.0f + ldexpf(1.0f, -23);
    float q = 1.0f + ldexpf(1.0f, -22);
    int prev_j = -999;
    for (int N = 1; N <= 512; N++) {
        int first_j = -1;
        for (int j = 1; j < N && j < 130; j++) {
            memset(Abuf, 0, N * sizeof(float));
            memset(Bbuf, 0, N * sizeof(float));
            Abuf[0] = -1.0f; Bbuf[0] = q;
            Abuf[j] = p;     Bbuf[j] = p;
            if (dotpr_call(Abuf, Bbuf, N) != 0.0f) {
                first_j = j;
                break;
            }
        }
        if (first_j != prev_j) {
            printf("N=%3d: first j for i=0 is %d\n", N, first_j);
            prev_j = first_j;
        }
    }

    printf("\n=== 3. Check 32->16->8->4->2->1 cascade for N=32+16=48, N=32+8=40, N=32+4=36, N=32+2=34, N=32+1=33 ===\n");
    int testNs[] = {33, 34, 36, 40, 48, 63};
    for (int t = 0; t < 6; t++) {
        int N = testNs[t];
        printf("N=%d:\n", N);
        for (int j = 32; j < N; j++) {
            printf("  tail j=%2d receives from i in [0..31]:", j);
            for (int i = 0; i < 32; i++) {
                memset(Abuf, 0, N * sizeof(float));
                memset(Bbuf, 0, N * sizeof(float));
                Abuf[i] = -1.0f; Bbuf[i] = q;
                Abuf[j] = p;     Bbuf[j] = p;
                if (dotpr_call(Abuf, Bbuf, N) != 0.0f) printf(" %d", i);
            }
            printf("\n");
        }
    }

    printf("\n=== 4. Exact reduction tree for N=4, 8, 32 via cancellation (+M, -M, s) ===\n");
    // For N=4: check all 3 pairs (a, b) with c = remaining, to see which pair sums first!
    float M = 16777216.0f; // 2^24
    float s = 0.25f;
    for (int N_idx = 0; N_idx < 3; N_idx++) {
        int N = (N_idx == 0) ? 4 : (N_idx == 1) ? 8 : 32;
        printf("N=%d pairs (a,b) that cancel before c (for ALL other c != a,b):\n", N);
        for (int a = 0; a < N; a++) {
            for (int b = a + 1; b < N; b++) {
                int all_c = 1;
                for (int c = 0; c < N; c++) {
                    if (c == a || c == b) continue;
                    memset(Abuf, 0, N * sizeof(float));
                    for (int k = 0; k < N; k++) Bbuf[k] = 1.0f;
                    Abuf[a] = M;
                    Abuf[b] = -M;
                    Abuf[c] = s;
                    float r = dotpr_call(Abuf, Bbuf, N);
                    if (r != s) { all_c = 0; break; }
                }
                if (all_c) printf("  (%d, %d)", a, b);
            }
        }
        printf("\n");
    }

    // For N=32, find the second-level tree (groups of 4 that cancel before all other elements)
    printf("N=32: for lane 0, which lanes k cancel with 0 before lane 1?\n");
    {
        int N = 32;
        for (int b = 1; b < 32; b++) {
            int count = 0;
            for (int c = 1; c < 32; c++) {
                if (c == b) continue;
                memset(Abuf, 0, N * sizeof(float));
                for (int k = 0; k < N; k++) Bbuf[k] = 1.0f;
                Abuf[0] = M; Abuf[b] = -M; Abuf[c] = s;
                if (dotpr_call(Abuf, Bbuf, N) == s) count++;
            }
            if (count > 0) printf("  pair (0, %2d): cancels before %d/30 other lanes\n", b, count);
        }
    }

    // Check N=0
    float out0 = 42.0f;
    vDSP_dotpr(Abuf, 1, Bbuf, 1, &out0, 0);
    printf("\nN=0: out=%f (bits=%08x)\n", out0, f2u(out0));

    free(a_tmp);
    free(b_tmp);
    free(Abuf);
    free(Bbuf);
    return 0;
}
