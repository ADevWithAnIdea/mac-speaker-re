#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

static const uint32_t VVLOG2_INVC[9] = {
    0x3fba8debu, /* [0x3f3504f4, 0x3f380000) */
    0x3faad23bu, /* [0x3f380000, 0x3f480000) */
    0x3f9d7339u, /* [0x3f480000, 0x3f580000) */
    0x3f92c6acu, /* [0x3f580000, 0x3f680000) */
    0x3f8827e9u, /* [0x3f680000, 0x3f780000) */
    0x3f800000u, /* [0x3f780000, 0x3f880000) */
    0x3f642f47u, /* [0x3f880000, 0x3f980000) */
    0x3f4d34fau, /* [0x3f980000, 0x3fa80000) */
    0x3f3a8debu  /* [0x3fa80000, 0x3fb504f4) */
};
static const uint32_t VVLOG2_T[9] = {
    0xbf0b1fb1u,
    0xbed52af4u,
    0xbe98f5dcu,
    0xbe4a3655u,
    0xbdb68248u,
    0x00000000u,
    0x3e29ecacu,
    0x3ea35c65u,
    0x3ee9c09eu
};

static inline float cr_vvlog2f_scalar(float x) {
    uint32_t ux = f2u(x);
    if (ux == 0u || ux == 0x80000000u) return -INFINITY;
    if ((ux & 0x7fffffffu) > 0x7f800000u) return u2f(0x7fc00000u);
    if (ux >= 0x80000000u) return u2f(0x7fc00000u);
    if (ux == 0x7f800000u) return INFINITY;

    int e = 0;
    if (ux < 0x00800000u) {
        x *= 0x1.0p+24f;
        ux = f2u(x);
        e = -24;
    }

    /* Reduce m into [0x3f3504f4, 0x3fb504f4) = [sqrt(2)/2, sqrt(2)) */
    uint32_t u_adj = ux - 0x3f3504f4u;
    e += (int32_t)u_adj >> 23;
    uint32_t um = (u_adj & 0x007fffffu) + 0x3f3504f4u;
    float m = u2f(um);

    /* Table index: round um + 0x80000 >> 20, offset from 0x3f3 */
    int idx = (int)(((um + 0x00080000u) >> 20) - 0x3f3u);
    float invc = u2f(VVLOG2_INVC[idx]);
    float T = u2f(VVLOG2_T[idx]);

    float r = fmaf(m, invc, -1.0f);
    float r2 = r * r;
    float r5 = (r2 * r2) * r;

    const float c1 = u2f(0x3fb8aa3bu);
    const float c2 = u2f(0xbf38aa2du);
    const float c3 = u2f(0x3ef63993u);
    const float c4 = u2f(0xbeb92e1du);
    const float c5 = u2f(0x3e920aa6u);

    float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
    float base = fmaf(r5, c5, (float)e + T);
    return r * p03 + base;
}

int main(void) {
    /* First test all e = -149..127 with 4096 mantissas each, plus check (e + T) vs (T + e) vs (fma(r5,c5,T) + e)! */
    const int CH = 65536;
    float *bx = malloc(CH * 4), *b2 = malloc(CH * 4), *b10 = malloc(CH * 4);
    const float LOG10_2 = u2f(0x3e9a209bu);

    /* Quick test across ALL 256 exponents (2048 mantissas each = 524,288 floats) */
    uint64_t diffs2 = 0, diffs10 = 0;
    for (int exp = 0; exp <= 255; exp++) {
        int cnt = 2048;
        for (int i = 0; i < cnt; i++) {
            uint32_t u = ((uint32_t)exp << 23) | ((uint32_t)i * 4096u);
            bx[i] = u2f(u);
        }
        vvlog2f(b2, bx, &cnt);
        vvlog10f(b10, bx, &cnt);
        for (int i = 0; i < cnt; i++) {
            float p2 = cr_vvlog2f_scalar(bx[i]);
            float p10 = LOG10_2 * p2;
            if (f2u(p2) != f2u(b2[i])) {
                if (diffs2 < 10)
                    printf("  DIFF2 x=0x%08x (exp=%d): vv2=0x%08x pred=0x%08x\n",
                           f2u(bx[i]), exp, f2u(b2[i]), f2u(p2));
                diffs2++;
            }
            if (f2u(p10) != f2u(b10[i])) {
                if (diffs10 < 10)
                    printf("  DIFF10 x=0x%08x (exp=%d): vv10=0x%08x pred=0x%08x\n",
                           f2u(bx[i]), exp, f2u(b10[i]), f2u(p10));
                diffs10++;
            }
        }
    }
    printf("Quick 524k check across all 256 exponents: diffs2=%llu diffs10=%llu\n",
           (unsigned long long)diffs2, (unsigned long long)diffs10);

    if (diffs2 == 0 && diffs10 == 0) {
        /* EXHAUSTIVE 2^32 CHECK!! */
        printf("Running EXHAUSTIVE 2^32 check (all 4,294,967,296 float32 inputs) for vvlog2f and vvlog10f...\n");
        uint64_t tot2 = 0, tot10 = 0;
        for (uint64_t base = 0; base < 0x100000000ULL; base += CH) {
            int cnt = CH;
            for (int i = 0; i < cnt; i++) bx[i] = u2f((uint32_t)(base + i));
            vvlog2f(b2, bx, &cnt);
            vvlog10f(b10, bx, &cnt);
            for (int i = 0; i < cnt; i++) {
                float p2 = cr_vvlog2f_scalar(bx[i]);
                float p10 = LOG10_2 * p2;
                if (f2u(p2) != f2u(b2[i])) {
                    if (tot2 < 10) printf("  EXH DIFF2 x=0x%08x: vv2=0x%08x pred=0x%08x\n",
                                          (uint32_t)(base+i), f2u(b2[i]), f2u(p2));
                    tot2++;
                }
                if (f2u(p10) != f2u(b10[i])) {
                    if (tot10 < 10) printf("  EXH DIFF10 x=0x%08x: vv10=0x%08x pred=0x%08x\n",
                                           (uint32_t)(base+i), f2u(b10[i]), f2u(p10));
                    tot10++;
                }
            }
        }
        printf("EXHAUSTIVE 2^32 RESULT: vvlog2f diffs = %llu / 4294967296, vvlog10f diffs = %llu / 4294967296\n",
               (unsigned long long)tot2, (unsigned long long)tot10);
    }

    free(bx); free(b2); free(b10);
    return 0;
}
