#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static inline float eval_p0(float r, const float c[6]) {
    float r2 = r * r;
    float p = fmaf(r, fmaf(r, fmaf(r, fmaf(r, fmaf(r, c[5], c[4]), c[3]), c[2]), c[1]), c[0]);
    return fmaf(r2, p, r);
}

int main(void) {
    const int CHUNK = 65536;
    float *in = malloc(CHUNK * sizeof(float));
    float *ym = malloc(CHUNK * sizeof(float));
    float bc[6] = { 0.5f, u2f(0x3e2aaaaa), u2f(0x3d2aa9c1), u2f(0x3c088907), u2f(0x3ab743c5), u2f(0x39507198) };

    printf("=== 1. WHERE ARE THE 1479 k=0 MISSES? ===\n");
    for (int sgn = 0; sgn < 2; sgn++) {
        uint32_t a = (sgn == 0) ? 0x32800000u : 0xb2800000u;
        uint32_t b = (sgn == 0) ? 0x3eb17218u : 0xbeb17218u;
        uint64_t m_tiny = 0, m_mid = 0, m_hi = 0;
        int s_tiny = 0, s_hi = 0;
        for (uint32_t u = a; u <= b; u += CHUNK) {
            int k = (b - u + 1 < (uint32_t)CHUNK) ? (int)(b - u + 1) : CHUNK;
            for (int i = 0; i < k; i++) in[i] = u2f(u + i);
            vvexpm1f(ym, in, &k);
            for (int i = 0; i < k; i++) {
                float x = in[i], y = eval_p0(x, bc);
                if (f2u(y) != f2u(ym[i])) {
                    float ax = fabsf(x);
                    if (ax < 0.001f) {
                        m_tiny++;
                        if (s_tiny < 8) {
                            printf("  [sgn=%d TINY] x=0x%08x (%.9g): got=0x%08x ref=0x%08x\n", sgn, u+i, x, f2u(y), f2u(ym[i]));
                            s_tiny++;
                        }
                    } else if (ax < 0.05f) {
                        m_mid++;
                    } else {
                        m_hi++;
                        if (s_hi < 10) {
                            printf("  [sgn=%d HI]   x=0x%08x (%.9g): got=0x%08x ref=0x%08x diff=%+d\n",
                                   sgn, u+i, x, f2u(y), f2u(ym[i]), (int32_t)f2u(y) - (int32_t)f2u(ym[i]));
                            s_hi++;
                        }
                    }
                }
            }
        }
        printf("  sgn=%d: tiny(<0.001)=%llu, mid[0.001,0.05)=%llu, hi[0.05,0.3465]=%llu\n", sgn, m_tiny, m_mid, m_hi);
    }

    printf("\n=== 2. WHERE ARE THE 1263 k!=0 MISSES (hi=0x3f317000, lo=0x3805fdf4)? ===\n");
    float inv_ln2 = u2f(0x3fb8aa3bu);
    float hi = u2f(0x3f317000u), lo = u2f(0x3805fdf4u);
    uint64_t by_k[30] = {0};
    int shown = 0;
    uint64_t m_fma = 0, m_nofma_r = 0, m_nofma_s = 0, m_addsub = 0;
    for (uint32_t u = 0x3eb17219u; u <= f2u(18.0f); u += CHUNK) {
        int k = (f2u(18.0f) - u + 1 < (uint32_t)CHUNK) ? (int)(f2u(18.0f) - u + 1) : CHUNK;
        for (int i = 0; i < k; i++) in[i] = u2f(u + i);
        vvexpm1f(ym, in, &k);
        for (int i = 0; i < k; i++) {
            float x = in[i];
            float kf = rintf(x * inv_ln2);
            int ki = (int)kf;
            float r_fma = fmaf(-kf, lo, fmaf(-kf, hi, x));
            float r_nf  = (x - kf * hi) - kf * lo;
            float p_fma = eval_p0(r_fma, bc);
            float p_nf  = eval_p0(r_nf, bc);
            float scale = u2f((uint32_t)((ki + 127) << 23));
            float y_fma = fmaf(scale, 1.0f + p_fma, -1.0f);
            float y_nf_r = fmaf(scale, 1.0f + p_nf, -1.0f);
            float y_nf_s = scale * (1.0f + p_nf) - 1.0f;
            float y_addsub = fmaf(scale, p_fma, scale - 1.0f);
            uint32_t ref = f2u(ym[i]);
            if (f2u(y_fma) != ref) {
                m_fma++;
                if (ki >= 0 && ki < 30) by_k[ki]++;
                if (shown < 15) {
                    printf("  miss x=0x%08x (%.8g) k=%2d r=%+.6f: got=0x%08x ref=0x%08x diff=%+d\n",
                           u+i, x, ki, r_fma, f2u(y_fma), ref, (int32_t)f2u(y_fma) - (int32_t)ref);
                    shown++;
                }
            }
            if (f2u(y_nf_r) != ref) m_nofma_r++;
            if (f2u(y_nf_s) != ref) m_nofma_s++;
            if (f2u(y_addsub) != ref) m_addsub++;
        }
    }
    printf("  m_fma=%llu  m_nofma_r=%llu  m_nofma_s=%llu  m_addsub=%llu\n", m_fma, m_nofma_r, m_nofma_s, m_addsub);
    printf("  Misses by k:\n");
    for (int ki = 1; ki < 27; ki++) if (by_k[ki]) printf("    k=%2d: %llu\n", ki, by_k[ki]);

    free(in); free(ym);
    return 0;
}
