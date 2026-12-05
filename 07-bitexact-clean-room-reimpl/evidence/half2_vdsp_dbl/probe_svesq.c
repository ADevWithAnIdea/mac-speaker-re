#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint32_t fbits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

int main(void) {
    // 1. Test N=0
    float c = -1.0f;
    float dummy[4] = {1,2,3,4};
    vDSP_svesq(dummy, 1, &c, 0);
    printf("N=0: c=%g (0x%08x)\n", c, fbits(c));

    // 2. Test FMA detection: y = 2^-13 (y^2 = 2^-26), x = 1.0f + 2^-12 (x^2 = 1 + 2^-11 + 2^-24)
    float y = ldexpf(1.0f, -13);
    float x = 1.0f + ldexpf(1.0f, -12);
    float ref_muladd = (x * x) + (y * y);
    float ref_fma = fmaf(x, x, y * y);
    printf("ref_muladd=0x%08x ref_fma=0x%08x\n", fbits(ref_muladd), fbits(ref_fma));

    // Check which pairs (i, j) trigger FMA for various N
    int Ns[] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 17, 20, 24, 31, 32, 33, 40, 48, 64, 65, 96, 128};
    for (int ni = 0; ni < (int)(sizeof(Ns)/sizeof(Ns[0])); ni++) {
        int N = Ns[ni];
        float *A = calloc((size_t)N + 16, sizeof(float));
        int fma_hits = 0;
        printf("N=%d FMA pairs (y->x): ", N);
        for (int i = 0; i < N && fma_hits < 20; i++) {
            for (int j = 0; j < N && fma_hits < 20; j++) {
                if (i == j) continue;
                memset(A, 0, (size_t)N * sizeof(float));
                A[i] = y;
                A[j] = x;
                vDSP_svesq(A, 1, &c, (vDSP_Length)N);
                if (fbits(c) == fbits(ref_fma)) {
                    if (fma_hits < 12) printf("(%d->%d) ", i, j);
                    fma_hits++;
                }
            }
        }
        printf(" [total>=%d]\n", fma_hits);
        free(A);
    }

    // 3. Test alignment sensitivity
    printf("\nAlignment test (N=37, random):\n");
    float buf[256];
    uint32_t rng = 12345;
    for (int i = 0; i < 256; i++) {
        rng = rng * 1664525u + 1013904223u;
        buf[i] = (float)(rng & 0xFFFF) * 1e-3f;
    }
    for (int off = 0; off < 16; off++) {
        float tmp[64];
        for (int i = 0; i < 37; i++) tmp[i + off] = buf[i];
        float out = 0;
        vDSP_svesq(tmp + off, 1, &out, 37);
        printf("  off=%d (addr%%16=%lu): 0x%08x\n", off, ((uintptr_t)(tmp + off)) & 15, fbits(out));
    }

    // 4. Test IA = -1, 2, -2, 3
    printf("\nStride test:\n");
    int strides[] = {1, -1, 2, -2, 3, 4};
    for (int si = 0; si < 6; si++) {
        int IA = strides[si];
        float arr[128];
        memset(arr, 0, sizeof(arr));
        int N = 10;
        float *base = (IA > 0) ? arr : (arr + 120);
        // Check FMA hits for N=10
        int hits = 0;
        printf("IA=%d N=%d FMA pairs: ", IA, N);
        for (int i = 0; i < N && hits < 15; i++) {
            for (int j = 0; j < N && hits < 15; j++) {
                if (i == j) continue;
                memset(arr, 0, sizeof(arr));
                base[i * IA] = y;
                base[j * IA] = x;
                vDSP_svesq(base, IA, &c, (vDSP_Length)N);
                if (fbits(c) == fbits(ref_fma)) {
                    if (hits < 12) printf("(%d->%d) ", i, j);
                    hits++;
                }
            }
        }
        printf(" [hits=%d]\n", hits);
    }

    return 0;
}
