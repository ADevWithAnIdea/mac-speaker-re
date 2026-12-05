#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

static uint32_t rng_state = 0x98765432u;
static uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return rng_state = x;
}

int main(void) {
    const int N = 1024;
    float *A = calloc(N * 4, sizeof(float));
    float *C = calloc(N * 4, sizeof(float));
    float *R_div = calloc(N, sizeof(float));
    float *R_mul = calloc(N, sizeof(float));
    float *vv_div = calloc(N, sizeof(float));
    float *vv_mul = calloc(N, sizeof(float));

    for (int i = 0; i < N; i++) {
        uint32_t r = xorshift32();
        uint32_t u = (r & 0x007fffffu) | (((r >> 23) % 240 + 5) << 23);
        A[i] = u2f(u);
    }

    /* Check unit stride vs various (IA, IC) combinations for B=0.37 and B=1.0 */
    float Bs[] = {1.0f, 0.37f, 0.3f, 7.0f, 1e-6f};
    for (int bi = 0; bi < 5; bi++) {
        float B = Bs[bi];
        float invB = 1.0f / B;
        for (int i = 0; i < N; i++) {
            R_div[i] = A[i] / B;
            R_mul[i] = A[i] * invB;
        }
        int nn = N;
        vvlog10f(vv_div, R_div, &nn);
        vvlog10f(vv_mul, R_mul, &nn);

        for (int F = 0; F <= 1; F++) {
            float k = F ? 20.0f : 10.0f;
            vDSP_vdbcon(A, 1, &B, C, 1, N, F);
            int d_div = 0, d_mul = 0, d_sub = 0;
            float vvA[N], vvB;
            int one = 1;
            vvlog10f(vvA, A, &nn);
            vvlog10f(&vvB, &B, &one);
            for (int i = 0; i < N; i++) {
                if (f2u(k * vv_div[i]) != f2u(C[i])) d_div++;
                if (f2u(k * vv_mul[i]) != f2u(C[i])) d_mul++;
                if (f2u(k * (vvA[i] - vvB)) != f2u(C[i])) d_sub++;
            }
            printf("Unit stride B=%g F=%d: k*vvlog10(A/B)=%d, k*vvlog10(A*(1/B))=%d, k*(vvA-vvB)=%d\n",
                   B, F, d_div, d_mul, d_sub);
        }
    }

    /* Check non-unit stride (IA=2,IC=1), (IA=1,IC=2), (IA=2,IC=3), (IA=-1,IC=1) */
    int strides[][2] = {{1,1}, {2,1}, {1,2}, {2,3}, {-1,1}, {1,-1}};
    float B = 0.37f;
    float invB = 1.0f / B;
    for (int si = 0; si < 6; si++) {
        int IA = strides[si][0], IC = strides[si][1];
        float *pA = (IA < 0) ? (A + 200) : A;
        float *pC = (IC < 0) ? (C + 200) : C;
        int n = 64;
        vDSP_vdbcon(pA, IA, &B, pC, IC, n, 1);

        int d_vv_mul = 0, d_vv_div = 0, d_log10f_mul = 0, d_log10f_div = 0, d_f64 = 0, d_logf_mul = 0, d_log2f_mul = 0;
        for (int i = 0; i < n; i++) {
            float a = pA[i * IA];
            float out = pC[i * IC];
            int one = 1;
            float r1 = a * invB, r2 = a / B, v1, v2;
            vvlog10f(&v1, &r1, &one);
            vvlog10f(&v2, &r2, &one);
            if (f2u(20.0f * v1) != f2u(out)) d_vv_mul++;
            if (f2u(20.0f * v2) != f2u(out)) d_vv_div++;
            if (f2u(20.0f * log10f(r1)) != f2u(out)) d_log10f_mul++;
            if (f2u(20.0f * log10f(r2)) != f2u(out)) d_log10f_div++;
            if (f2u((float)(20.0 * log10((double)a / (double)B))) != f2u(out)) d_f64++;
            if (f2u((float)(20.0 / log(10.0)) * logf(r1)) != f2u(out)) d_logf_mul++;
            if (f2u((float)(20.0 * log10(2.0)) * log2f(r1)) != f2u(out)) d_log2f_mul++;
        }
        printf("Stride IA=%d IC=%d (B=0.37, F=1): vv_mul=%d vv_div=%d log10f_mul=%d log10f_div=%d f64=%d logf_mul=%d log2f_mul=%d\n",
               IA, IC, d_vv_mul, d_vv_div, d_log10f_mul, d_log10f_div, d_f64, d_logf_mul, d_log2f_mul);
    }

    /* Check F values other than 0 and 1! */
    printf("\nCheck F values (A=10.0, B=1.0):\n");
    float a10 = 10.0f, b1 = 1.0f, out;
    for (unsigned int F = 0; F <= 4; F++) {
        vDSP_vdbcon(&a10, 1, &b1, &out, 1, 1, F);
        printf("  F=%u -> %a (0x%08x)\n", F, out, f2u(out));
    }

    /* Also check N=1..20 with IA=1,IC=1 and IA=2,IC=2 */
    printf("\nCheck N=1..20 invariance:\n");
    for (int n = 1; n <= 20; n++) {
        float c1[20], c2[40];
        vDSP_vdbcon(A, 1, &B, c1, 1, n, 1);
        vDSP_vdbcon(A, 2, &B, c2, 2, n, 1);
        int d1 = 0, d2 = 0, d2_l10 = 0;
        for (int i = 0; i < n; i++) {
            int one = 1;
            float r = A[i] * invB, v;
            vvlog10f(&v, &r, &one);
            if (f2u(20.0f * v) != f2u(c1[i])) d1++;
            float r2 = A[2*i] * invB, v2;
            vvlog10f(&v2, &r2, &one);
            if (f2u(20.0f * v2) != f2u(c2[2*i])) d2++;
            if (f2u(20.0f * log10f(A[2*i] / B)) != f2u(c2[2*i])) d2_l10++;
        }
        if (d1 || d2_l10)
            printf("  N=%2d: unit_diff_vvmul=%d  stride2_diff_vvmul=%d  stride2_diff_log10fdiv=%d\n",
                   n, d1, d2, d2_l10);
    }
    free(A); free(C); free(R_div); free(R_mul); free(vv_div); free(vv_mul);
    return 0;
}
