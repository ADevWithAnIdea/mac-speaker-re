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

int main(void) {
    float *Abuf = aligned_alloc(64, 4096 * sizeof(float));
    float *Bbuf = aligned_alloc(64, 4096 * sizeof(float));
    float p = 1.0f + ldexpf(1.0f, -23);
    float q = 1.0f + ldexpf(1.0f, -22);

    int strides[][2] = {{2, 1}, {1, 2}, {-1, 1}, {1, -1}, {-1, -1}, {2, 2}, {3, 1}};
    for (int s = 0; s < 7; s++) {
        int IA = strides[s][0], IB = strides[s][1];
        printf("=== IA=%d, IB=%d ===\n", IA, IB);
        int Ns[] = {2, 4, 8, 16, 32, 64};
        for (int ni = 0; ni < 6; ni++) {
            int N = Ns[ni];
            int first_j = -1;
            for (int j = 1; j < N; j++) {
                memset(Abuf, 0, 4096 * sizeof(float));
                memset(Bbuf, 0, 4096 * sizeof(float));
                float *A = Abuf + 2048;
                float *B = Bbuf + 2048;
                A[0 * IA] = -1.0f; B[0 * IB] = q;
                A[j * IA] = p;     B[j * IB] = p;
                float out = 0.0f;
                vDSP_dotpr(A, IA, B, IB, &out, N);
                if (out != 0.0f) { first_j = j; break; }
            }
            printf("  N=%2d: first j for i=0 -> %d\n", N, first_j);
        }
    }

    // Check IA=2, IB=1 vs scalar FMA for N=1..128
    srand(42);
    for (int i = 0; i < 4096; i++) {
        Abuf[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
        Bbuf[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
    }
    for (int s = 0; s < 7; s++) {
        int IA = strides[s][0], IB = strides[s][1];
        int diffs = 0;
        for (int N = 1; N <= 128; N++) {
            float *A = Abuf + 2048;
            float *B = Bbuf + 2048;
            float ref = 0.0f;
            vDSP_dotpr(A, IA, B, IB, &ref, N);
            float acc = 0.0f;
            for (int k = 0; k < N; k++) acc = fmaf(A[k * IA], B[k * IB], acc);
            if (f2u(ref) != f2u(acc)) diffs++;
        }
        printf("IA=%2d, IB=%2d vs scalar FMA (N=1..128): diffs=%d\n", IA, IB, diffs);
    }

    free(Abuf);
    free(Bbuf);
    return 0;
}
