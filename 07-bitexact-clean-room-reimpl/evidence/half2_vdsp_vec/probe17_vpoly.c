#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static float horner_fma(const float *A, vDSP_Stride IA, float x, vDSP_Length P) {
    float acc = A[0];
    for (vDSP_Length k = 1; k <= P; k++) {
        acc = fmaf(acc, x, A[(vDSP_Stride)k * IA]);
    }
    return acc;
}
static float horner_nonfma(const float *A, vDSP_Stride IA, float x, vDSP_Length P) {
    float acc = A[0];
    for (vDSP_Length k = 1; k <= P; k++) {
        acc = acc * x + A[(vDSP_Stride)k * IA];
    }
    return acc;
}
static float estrin3_fma(const float *A, vDSP_Stride IA, float x) {
    float a0 = A[0], a1 = A[IA], a2 = A[2*IA], a3 = A[3*IA];
    float x2 = x * x;
    float hi = fmaf(a0, x, a1);
    float lo = fmaf(a2, x, a3);
    return fmaf(hi, x2, lo);
}
static float estrin3_nonfma(const float *A, vDSP_Stride IA, float x) {
    float a0 = A[0], a1 = A[IA], a2 = A[2*IA], a3 = A[3*IA];
    float x2 = x * x;
    return (a0 * x + a1) * x2 + (a2 * x + a3);
}

int main(void) {
    const size_t MAXN = 2048 + 64;
    float *coeffs = aligned_alloc(64, 64 * sizeof(float));
    float *x = aligned_alloc(64, MAXN * sizeof(float));
    float *y = aligned_alloc(64, MAXN * sizeof(float));

    uint64_t rng = 0x1122334455667788ULL;
    for (size_t i = 0; i < 64; i++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        uint32_t u = (uint32_t)(rng >> 32);
        coeffs[i] = u2f((u & 0x807fffffu) | ((124u + ((u >> 23) & 7u)) << 23));
    }
    for (size_t i = 0; i < MAXN; i++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        uint32_t u = (uint32_t)(rng >> 32);
        x[i] = u2f((u & 0x807fffffu) | ((124u + ((u >> 23) & 7u)) << 23));
    }

    printf("=== PROBE vDSP_vpoly across P=0..8, N=1..1024, strides 1 & 2, alignments 0..3 ===\n");
    size_t lens[] = {1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 128, 512, 1024};
    size_t n_lens = sizeof(lens) / sizeof(lens[0]);

    for (vDSP_Length P = 0; P <= 8; P++) {
        int d_hfma = 0, d_hnon = 0, d_efma = 0, d_enon = 0;
        for (int st = 1; st <= 2; st++) {
            for (int off = 0; off < 4; off++) {
                for (size_t li = 0; li < n_lens; li++) {
                    size_t N = lens[li];
                    vDSP_vpoly(coeffs, st, x + off, st, y + off, st, N, P);
                    for (size_t i = 0; i < N; i++) {
                        float xi = x[off + i * st];
                        float yi = y[off + i * st];
                        if (f2u(yi) != f2u(horner_fma(coeffs, st, xi, P))) d_hfma++;
                        if (f2u(yi) != f2u(horner_nonfma(coeffs, st, xi, P))) d_hnon++;
                        if (P == 3) {
                            if (f2u(yi) != f2u(estrin3_fma(coeffs, st, xi))) d_efma++;
                            if (f2u(yi) != f2u(estrin3_nonfma(coeffs, st, xi))) d_enon++;
                        }
                    }
                }
            }
        }
        printf("  P=%lu: horner_fma=%d horner_nonfma=%d", (unsigned long)P, d_hfma, d_hnon);
        if (P == 3) printf(" estrin_fma=%d estrin_nonfma=%d", d_efma, d_enon);
        printf("\n");
    }

    // If neither matches 0, inspect P=3 per index for N=1, 4, 8, 16, 17, 32, 64!
    printf("\n=== Detailed P=3 per-N breakdown (st=1, off=0) ===\n");
    for (size_t li = 0; li < n_lens; li++) {
        size_t N = lens[li];
        vDSP_vpoly(coeffs, 1, x, 1, y, 1, N, 3);
        int dhf=0, dhn=0, def=0, den=0;
        for (size_t i = 0; i < N; i++) {
            if (f2u(y[i]) != f2u(horner_fma(coeffs, 1, x[i], 3))) dhf++;
            if (f2u(y[i]) != f2u(horner_nonfma(coeffs, 1, x[i], 3))) dhn++;
            if (f2u(y[i]) != f2u(estrin3_fma(coeffs, 1, x[i]))) def++;
            if (f2u(y[i]) != f2u(estrin3_nonfma(coeffs, 1, x[i]))) den++;
        }
        printf("  N=%4zu: hfma=%d hnon=%d efma=%d enon=%d\n", N, dhf, dhn, def, den);
    }

    // Check P=3 with -0.0f and special values
    printf("\n=== P=3 specials (-0.0, 0.0, subnormals, inf, nan) ===\n");
    float sp[] = {0.0f, -0.0f, 1.0f, -1.0f, u2f(0x00000001), u2f(0x80000001), INFINITY, -INFINITY, NAN};
    float c0[] = {0.0f, -0.0f, 0.0f, -0.0f};
    vDSP_vpoly(c0, 1, sp, 1, y, 1, 9, 3);
    int sp_d = 0;
    for (int i = 0; i < 9; i++) {
        float e = horner_fma(c0, 1, sp[i], 3);
        if (f2u(y[i]) != f2u(e)) {
            printf("  sp[%d] x=%08x got=%08x hfma=%08x\n", i, f2u(sp[i]), f2u(y[i]), f2u(e));
            sp_d++;
        }
    }
    printf("  specials diffs (vs horner_fma): %d\n", sp_d);

    free(coeffs); free(x); free(y);
    return 0;
}
