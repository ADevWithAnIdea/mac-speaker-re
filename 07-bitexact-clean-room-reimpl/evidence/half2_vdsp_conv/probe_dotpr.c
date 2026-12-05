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
    float out = 0.0f;
    vDSP_dotpr(A, 1, B, 1, &out, N);
    return out;
}

int main(void) {
    float *Abuf = aligned_alloc(64, 4096 * sizeof(float));
    float *Bbuf = aligned_alloc(64, 4096 * sizeof(float));
    memset(Abuf, 0, 4096 * sizeof(float));
    memset(Bbuf, 0, 4096 * sizeof(float));

    printf("=== 1. FMA test for N=2..32 ===\n");
    // a0 = 1.0f + 2^-23, b0 = 1.0f + 2^-23 => exact a0*b0 = 1 + 2^-22 + 2^-46
    // rounded a0*b0 = 1 + 2^-22
    // a1 = -1.0f, b1 = 1.0f + 2^-22 => exact a1*b1 = -(1 + 2^-22)
    // If acc starts with a0*b0 (rounded), then fma(a1, b1, acc) = 0.0f.
    // If acc starts with a1*b1 (exact), then fma(a0, b0, acc) = 2^-46!
    // Wait: let's test BOTH orderings: (pos at 0, neg at j) and (neg at 0, pos at j)
    float p = 1.0f + ldexpf(1.0f, -23);
    float q = 1.0f + ldexpf(1.0f, -22);
    for (int N = 1; N <= 32; N++) {
        // Test neg at 0, pos at j for j=1..N-1
        int first_fma = -1;
        for (int j = 1; j < N; j++) {
            memset(Abuf, 0, N * sizeof(float));
            memset(Bbuf, 0, N * sizeof(float));
            Abuf[0] = -1.0f; Bbuf[0] = q;
            Abuf[j] = p;     Bbuf[j] = p;
            float r = dotpr_call(Abuf, Bbuf, N);
            if (r != 0.0f) {
                first_fma = j;
                break;
            }
        }
        printf("N=%2d: first j where fma(p,p, -q) != 0 with 0: j=%d\n", N, first_fma);
    }

    printf("\n=== 2. Lane equivalence via cancellation probe ===\n");
    // For fixed N, find which indices share an accumulator with index i:
    // Put A[i]=+M, A[j]=s, A[k]=-M where B[all]=1.
    // Specifically, for N=64: put A[0]=+M, A[k]=-M (for k=1..63), and check if any j between 0 and k gets swallowed!
    // Better: for each pair (i, j) with 0 <= i < j < 32, place A[i]=+M, A[j]=s, and A[k]=-M at some k > j.
    // Even simpler: with FMA test above! Notice if neg is at i and pos is at j (i < j),
    // fma(p, p, acc) is nonzero IFF j is accumulated onto acc AFTER i, in the SAME accumulator lane!
    // Wait: let's verify that! If i and j are in DIFFERENT lanes, lane(i) holds -q, lane(j) holds rnd(p*p)=+q, then sum is -q+q=0!
    // If i and j are in the SAME lane, lane starts at 0, then gets -q (at i), then fma(p,p, -q) = +2^-46 (at j)!
    // That's SO CLEAN! It directly detects EXACT same-lane pairs (i -> j)!
    for (int N_idx = 0; N_idx < 14; N_idx++) {
        int Ns[] = {2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 24, 32, 64};
        int N = Ns[N_idx];
        printf("N=%2d same-lane pairs (i->j with fma!=0):\n", N);
        int limit = N < 36 ? N : 36;
        for (int i = 0; i < (N < 16 ? N : 16); i++) {
            printf("  i=%2d ->", i);
            for (int j = i + 1; j < limit; j++) {
                memset(Abuf, 0, N * sizeof(float));
                memset(Bbuf, 0, N * sizeof(float));
                Abuf[i] = -1.0f; Bbuf[i] = q;
                Abuf[j] = p;     Bbuf[j] = p;
                float r = dotpr_call(Abuf, Bbuf, N);
                if (r != 0.0f) printf(" %d", j);
            }
            printf("\n");
        }
    }

    printf("\n=== 3. Alignment invariance test ===\n");
    srand(12345);
    for (int i = 0; i < 1024; i++) {
        Abuf[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
        Bbuf[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
    }
    int align_diffs = 0;
    for (int N = 1; N <= 128; N++) {
        float ref = dotpr_call(Abuf, Bbuf, N);
        for (int offA = 0; offA < 16; offA++) {
            for (int offB = 0; offB < 16; offB++) {
                float *a = aligned_alloc(64, (N + 32) * sizeof(float));
                float *b = aligned_alloc(64, (N + 32) * sizeof(float));
                memcpy(a + offA, Abuf, N * sizeof(float));
                memcpy(b + offB, Bbuf, N * sizeof(float));
                float got = dotpr_call(a + offA, b + offB, N);
                if (f2u(got) != f2u(ref)) {
                    if (align_diffs < 20) {
                        printf("ALIGN DIFF at N=%d offA=%d offB=%d: ref=%08x got=%08x\n",
                               N, offA, offB, f2u(ref), f2u(got));
                    }
                    align_diffs++;
                }
                free(a);
                free(b);
            }
        }
    }
    printf("Total alignment diffs (N=1..128, all 16x16 offsets): %d\n", align_diffs);

    free(Abuf);
    free(Bbuf);
    return 0;
}
