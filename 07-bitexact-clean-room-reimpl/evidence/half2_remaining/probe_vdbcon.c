#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

static uint32_t rng_state = 0x12345678u;
static uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return rng_state = x;
}

int main(void) {
    /* 1. Check invariance across N, alignment, stride, in-place */
    const int MAXN = 256;
    float *A = calloc(MAXN + 16, sizeof(float));
    float *C1 = calloc(MAXN + 16, sizeof(float));
    float *C2 = calloc(MAXN + 16, sizeof(float));

    for (int i = 0; i < MAXN; i++) {
        uint32_t r = xorshift32();
        /* positive normal floats across wide exponent range */
        uint32_t u = (r & 0x007fffffu) | (((r >> 23) % 240 + 5) << 23);
        A[i] = u2f(u);
    }

    float Bs[] = {1.0f, 0.37f, 2.0f, 1e-6f, 1e6f};
    for (int bi = 0; bi < 5; bi++) {
        float B = Bs[bi];
        for (int F = 0; F <= 1; F++) {
            vDSP_vdbcon(A, 1, &B, C1, 1, MAXN, F);
            int diff_n1 = 0, diff_align = 0, diff_stride = 0;
            for (int i = 0; i < MAXN; i++) {
                float out1 = 0;
                vDSP_vdbcon(A + i, 1, &B, &out1, 1, 1, F);
                if (f2u(out1) != f2u(C1[i])) diff_n1++;
            }
            vDSP_vdbcon(A + 1, 1, &B, C2 + 3, 1, MAXN - 4, F);
            for (int i = 0; i < MAXN - 4; i++) {
                if (f2u(C2[3 + i]) != f2u(C1[1 + i])) diff_align++;
            }
            vDSP_vdbcon(A, 2, &B, C2, 3, 64, F);
            for (int i = 0; i < 64; i++) {
                if (f2u(C2[3 * i]) != f2u(C1[2 * i])) diff_stride++;
            }
            printf("Invariance B=%g F=%d: diff(N=1 vs 256)=%d, align=%d, stride=%d\n",
                   B, F, diff_n1, diff_align, diff_stride);
        }
    }

    /* 2. Check candidate formulas for N=256 and N=1 */
    for (int F = 0; F <= 1; F++) {
        float k = F ? 20.0f : 10.0f;
        double kd = F ? 20.0 : 10.0;
        for (int bi = 0; bi < 2; bi++) {
            float B = Bs[bi];
            vDSP_vdbcon(A, 1, &B, C1, 1, MAXN, F);

            /* Also compare against vvlog10f and vvlog2f */
            float ratios[MAXN], ratios_mul[MAXN], vv10[MAXN], vv2[MAXN];
            float invB = 1.0f / B;
            for (int i = 0; i < MAXN; i++) {
                ratios[i] = A[i] / B;
                ratios_mul[i] = A[i] * invB;
            }
            int nn = MAXN;
            vvlog10f(vv10, ratios, &nn);
            vvlog2f(vv2, ratios, &nn);

            int d_log10f_div = 0, d_log10f_mul = 0, d_f64 = 0, d_vv10 = 0, d_vv2 = 0, d_log2f = 0, d_logf = 0;
            int max_ulp_f64 = 0, max_ulp_log10f = 0, max_ulp_vv10 = 0, max_ulp_vv2 = 0;
            for (int i = 0; i < MAXN; i++) {
                uint32_t ref = f2u(C1[i]);
                float c_log10f_div = k * log10f(A[i] / B);
                float c_log10f_mul = k * log10f(A[i] * invB);
                float c_f64 = (float)(kd * log10((double)A[i] / (double)B));
                float c_vv10 = k * vv10[i];
                float c_vv2 = (float)(kd * log10(2.0)) * vv2[i];
                float c_log2f = (float)(kd * log10(2.0)) * log2f(A[i] / B);
                float c_logf = (float)(kd / log(10.0)) * logf(A[i] / B);

                if (f2u(c_log10f_div) != ref) d_log10f_div++;
                if (f2u(c_log10f_mul) != ref) d_log10f_mul++;
                if (f2u(c_f64) != ref) d_f64++;
                if (f2u(c_vv10) != ref) d_vv10++;
                if (f2u(c_vv2) != ref) d_vv2++;
                if (f2u(c_log2f) != ref) d_log2f++;
                if (f2u(c_logf) != ref) d_logf++;

                int u1 = abs((int)f2u(c_f64) - (int)ref);
                if (u1 > max_ulp_f64) max_ulp_f64 = u1;
                int u2 = abs((int)f2u(c_log10f_div) - (int)ref);
                if (u2 > max_ulp_log10f) max_ulp_log10f = u2;
                int u3 = abs((int)f2u(c_vv10) - (int)ref);
                if (u3 > max_ulp_vv10) max_ulp_vv10 = u3;
                int u4 = abs((int)f2u(c_vv2) - (int)ref);
                if (u4 > max_ulp_vv2) max_ulp_vv2 = u4;
            }
            printf("Candidates B=%g F=%d (N=256): log10f_div=%d(max%d) log10f_mul=%d f64=%d(max%d) vv10=%d(max%d) vv2=%d(max%d) log2f=%d logf=%d\n",
                   B, F, d_log10f_div, max_ulp_log10f, d_log10f_mul, d_f64, max_ulp_f64,
                   d_vv10, max_ulp_vv10, d_vv2, max_ulp_vv2, d_log2f, d_logf);

            /* Print first few diffs vs f64 */
            int shown = 0;
            for (int i = 0; i < MAXN && shown < 5; i++) {
                float c_f64 = (float)(kd * log10((double)A[i] / (double)B));
                if (f2u(c_f64) != f2u(C1[i])) {
                    printf("  i=%d A=%a (0x%08x) out=%a (0x%08x) f64=%a (0x%08x) ulp=%d\n",
                           i, A[i], f2u(A[i]), C1[i], f2u(C1[i]), c_f64, f2u(c_f64),
                           (int)f2u(C1[i]) - (int)f2u(c_f64));
                    shown++;
                }
            }
        }
    }

    /* 3. Edge cases */
    float edges[] = {
        0.0f, -0.0f, -1.0f, -0.5f, 1.0f, 10.0f, 0.1f, 2.0f, 0.5f,
        u2f(1), u2f(0x00400000), u2f(0x007fffff), u2f(0x00800000),
        u2f(0x7f7fffff), INFINITY, -INFINITY, NAN, u2f(0x7fc01234)
    };
    int ne = sizeof(edges) / sizeof(edges[0]);
    float B1 = 1.0f;
    float out_edges[32];
    vDSP_vdbcon(edges, 1, &B1, out_edges, 1, ne, 1);
    printf("\nEdge cases (B=1, F=1, N=%d):\n", ne);
    for (int i = 0; i < ne; i++) {
        float out1 = 0;
        vDSP_vdbcon(&edges[i], 1, &B1, &out1, 1, 1, 1);
        printf("  A=%a (0x%08x) -> vec=%a (0x%08x)  n1=%a (0x%08x)\n",
               edges[i], f2u(edges[i]), out_edges[i], f2u(out_edges[i]), out1, f2u(out1));
    }

    /* Also check B edge cases: B=0, B=-1, B=Inf, B=NaN */
    float b_edges[] = {0.0f, -0.0f, -1.0f, -2.0f, INFINITY, -INFINITY, NAN};
    float a_test[4] = {1.0f, 2.0f, 0.0f, -1.0f};
    printf("\nB edge cases (F=1, A={1,2,0,-1}):\n");
    for (int bi = 0; bi < 7; bi++) {
        float o[4];
        vDSP_vdbcon(a_test, 1, &b_edges[bi], o, 1, 4, 1);
        printf("  B=%a (0x%08x) -> [0x%08x (%g), 0x%08x (%g), 0x%08x (%g), 0x%08x (%g)]\n",
               b_edges[bi], f2u(b_edges[bi]),
               f2u(o[0]), o[0], f2u(o[1]), o[1], f2u(o[2]), o[2], f2u(o[3]), o[3]);
    }

    free(A); free(C1); free(C2);
    return 0;
}
