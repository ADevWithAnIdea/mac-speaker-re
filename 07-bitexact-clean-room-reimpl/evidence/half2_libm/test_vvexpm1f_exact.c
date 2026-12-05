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
static inline float eval_p15(float r, const float c[6]) {
    float r2 = r * r;
    float p = fmaf(r, fmaf(r, fmaf(r2, fmaf(r, c[5], c[4]), fmaf(r, c[3], c[2])), c[1]), c[0]);
    return fmaf(r2, p, r);
}
static inline float eval_pA(float r, const float c[6]) {
    float r2 = r * r;
    float p = fmaf(r, fmaf(r, fmaf(r, fmaf(r2, c[5], fmaf(r, c[4], c[3])), c[2]), c[1]), c[0]);
    return fmaf(r2, p, r);
}

int main(void) {
    const int CHUNK = 65536;
    float *in = malloc(CHUNK * sizeof(float));
    float *ym = malloc(CHUNK * sizeof(float));

    float c[6] = { 0.5f, u2f(0x3e2aaaaa), u2f(0x3d2aa9c1), u2f(0x3c088904), u2f(0x3ab743ca), u2f(0x395070a0) };

    // 1. Test p0, p15, pA on ALL float32 in [-0.346573591f, +0.346573591f] (excluding tiny)
    uint64_t m0 = 0, m15 = 0, mA = 0, tot = 0;
    for (int sgn = 0; sgn < 2; sgn++) {
        uint32_t a = (sgn == 0) ? 0x00000000u : 0x80000000u;
        uint32_t b = (sgn == 0) ? 0x3eb17218u : 0xbeb17218u;
        // Skip below 2^-26 with stride 1000, full scan from 2^-26 up to 0x3eb17218
        uint32_t a2 = (sgn == 0) ? 0x32800000u : 0xb2800000u;
        for (uint32_t u = a2; u <= b; u += CHUNK) {
            int k = (b - u + 1 < (uint32_t)CHUNK) ? (int)(b - u + 1) : CHUNK;
            for (int i = 0; i < k; i++) in[i] = u2f(u + i);
            vvexpm1f(ym, in, &k);
            for (int i = 0; i < k; i++) {
                uint32_t r = f2u(ym[i]);
                if (f2u(eval_p0(in[i], c)) != r) m0++;
                if (f2u(eval_p15(in[i], c)) != r) m15++;
                if (f2u(eval_pA(in[i], c)) != r) mA++;
                tot++;
            }
        }
    }
    printf("Initial NEW c on ALL %llu float32 in k=0:\n", tot);
    printf("  p0  misses = %llu\n", m0);
    printf("  p15 misses = %llu\n", m15);
    printf("  pA  misses = %llu\n", mA);

    // 2. Fine-tune c[3..5] by +-few ULPs on p0 / p15 / pA using ALL remaining misses + 20k random!
    int best_mode = (m0 <= m15 && m0 <= mA) ? 0 : (m15 <= mA ? 1 : 2);
    size_t cap = 100000;
    uint32_t *pu = malloc(cap * sizeof(uint32_t));
    uint32_t *py = malloc(cap * sizeof(uint32_t));
    size_t np = 0;
    for (int sgn = 0; sgn < 2; sgn++) {
        uint32_t a = (sgn == 0) ? f2u(0.05f) : f2u(-0.05f);
        uint32_t b = (sgn == 0) ? 0x3eb17218u : 0xbeb17218u;
        for (uint32_t u = a; u <= b; u += CHUNK) {
            int k = (b - u + 1 < (uint32_t)CHUNK) ? (int)(b - u + 1) : CHUNK;
            for (int i = 0; i < k; i++) in[i] = u2f(u + i);
            vvexpm1f(ym, in, &k);
            for (int i = 0; i < k; i++) {
                float y = (best_mode==0)?eval_p0(in[i],c):(best_mode==1)?eval_p15(in[i],c):eval_pA(in[i],c);
                if (f2u(y) != f2u(ym[i]) || ((u + i) % 4099 == 0)) {
                    if (np < cap) { pu[np] = u + i; py[np] = f2u(ym[i]); np++; }
                }
            }
        }
    }
    printf("Hard set for fine-tune (mode %d): %zu pts\n", best_mode, np);

    float bc[6]; for (int k = 0; k < 6; k++) bc[k] = c[k];
    uint64_t bm = np + 1;
    for (int d3 = -1; d3 <= 1; d3++)
    for (int d4 = -1; d4 <= 1; d4++)
    for (int d5 = -3; d5 <= 3; d5++) {
        float tc[6] = {0.5f, u2f(f2u(c[1])+d3), u2f(f2u(c[2])+d4), u2f(f2u(c[3])+d5), c[4], c[5]};
        // For each, step c[4] and c[5] locally
        uint32_t u6 = f2u(c[4]), u7 = f2u(c[5]);
        for (int d6 = -30; d6 <= 30; d6 += 5)
        for (int d7 = -200; d7 <= 200; d7 += 25) {
            tc[4] = u2f(u6 + d6); tc[5] = u2f(u7 + d7);
            uint64_t m = 0;
            for (size_t i = 0; i < np; i++) {
                float x = u2f(pu[i]);
                float y = (best_mode==0)?eval_p0(x,tc):(best_mode==1)?eval_p15(x,tc):eval_pA(x,tc);
                if (f2u(y) != py[i]) { m++; if (m >= bm) break; }
            }
            if (m < bm) {
                bm = m; for (int k = 0; k < 6; k++) bc[k] = tc[k];
            }
        }
    }
    // Fine 1-ULP local search on bc[4], bc[5]!
    for (int32_t st = 16; st >= 1; st >>= 1) {
        int imp = 1;
        while (imp) {
            imp = 0;
            uint32_t b6 = f2u(bc[4]), b7 = f2u(bc[5]);
            for (int d6 = -2; d6 <= 2; d6++)
            for (int d7 = -2; d7 <= 2; d7++) {
                if (!d6 && !d7) continue;
                float tc[6] = {bc[0], bc[1], bc[2], bc[3], u2f(b6 + d6*st), u2f(b7 + d7*st)};
                uint64_t m = 0;
                for (size_t i = 0; i < np; i++) {
                    float x = u2f(pu[i]);
                    float y = (best_mode==0)?eval_p0(x,tc):(best_mode==1)?eval_p15(x,tc):eval_pA(x,tc);
                    if (f2u(y) != py[i]) { m++; if (m >= bm) break; }
                }
                if (m < bm) { bm = m; bc[4] = tc[4]; bc[5] = tc[5]; imp = 1; }
            }
        }
    }
    printf("Fine-tuned mode %d: bm = %llu / %zu | [0x%08x, 0x%08x, 0x%08x, 0x%08x, 0x%08x, 0x%08x]\n",
           best_mode, bm, np, f2u(bc[0]), f2u(bc[1]), f2u(bc[2]), f2u(bc[3]), f2u(bc[4]), f2u(bc[5]));

    // Exhaustive check on ALL k=0!
    uint64_t ex_k0 = 0;
    for (int sgn = 0; sgn < 2; sgn++) {
        uint32_t a = (sgn == 0) ? 0x32800000u : 0xb2800000u;
        uint32_t b = (sgn == 0) ? 0x3eb17218u : 0xbeb17218u;
        for (uint32_t u = a; u <= b; u += CHUNK) {
            int k = (b - u + 1 < (uint32_t)CHUNK) ? (int)(b - u + 1) : CHUNK;
            for (int i = 0; i < k; i++) in[i] = u2f(u + i);
            vvexpm1f(ym, in, &k);
            for (int i = 0; i < k; i++) {
                float y = (best_mode==0)?eval_p0(in[i],bc):(best_mode==1)?eval_p15(in[i],bc):eval_pA(in[i],bc);
                if (f2u(y) != f2u(ym[i])) ex_k0++;
            }
        }
    }
    printf("EXHAUSTIVE k=0 misses = %llu / %llu\n", ex_k0, tot);

    // 3. Test k != 0 on [0.34657362, 18.0] with wide range of Cody-Waite LN2_HI bit-truncations!
    printf("\n=== TESTING CODY-WAITE LN2 SPLITS FOR k != 0 ON [0.34657362, 18.0] ===\n");
    const double LN2 = 0.693147180559945309417232121458176568;
    float inv_ln2 = (float)(1.0 / LN2);
    uint32_t ln2_full = f2u((float)LN2); // 0x3f317218
    for (int mask_bits = 0; mask_bits <= 15; mask_bits++) {
        uint32_t mask = ~((1u << mask_bits) - 1u);
        float hi = u2f(ln2_full & mask);
        float lo = (float)(LN2 - (double)hi);
        float lo2 = (float)(LN2 - (double)hi - (double)lo);
        for (int nterm = 2; nterm <= 3; nterm++) {
            uint64_t d = 0, t = 0;
            for (uint32_t u = 0x3eb17219u; u <= f2u(18.0f); u += CHUNK) {
                int k = (f2u(18.0f) - u + 1 < (uint32_t)CHUNK) ? (int)(f2u(18.0f) - u + 1) : CHUNK;
                for (int i = 0; i < k; i++) in[i] = u2f(u + i);
                vvexpm1f(ym, in, &k);
                for (int i = 0; i < k; i++) {
                    float kf = rintf(in[i] * inv_ln2);
                    int ki = (int)kf;
                    float r = (nterm == 2) ? fmaf(-kf, lo, fmaf(-kf, hi, in[i]))
                                           : fmaf(-kf, lo2, fmaf(-kf, lo, fmaf(-kf, hi, in[i])));
                    float p = (best_mode==0)?eval_p0(r,bc):(best_mode==1)?eval_p15(r,bc):eval_pA(r,bc);
                    float scale = u2f((uint32_t)((ki + 127) << 23));
                    float y = fmaf(scale, 1.0f + p, -1.0f);
                    if (f2u(y) != f2u(ym[i])) d++;
                    t++;
                }
            }
            if (d < 500 || mask_bits == 0 || mask_bits == 8 || mask_bits == 12 || mask_bits == 13 || mask_bits == 14) {
                printf("  mask=%2d hi=0x%08x lo=0x%08x (%d-term): diffs = %llu / %llu\n",
                       mask_bits, f2u(hi), f2u(lo), nterm, d, t);
            }
        }
    }

    free(in); free(ym); free(pu); free(py);
    return 0;
}
