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

    // Collect ALL 1479 misses on k=0 + 15000 random points across [-0.34657, +0.34657]
    size_t cap = 60000;
    uint32_t *pu = malloc(cap * sizeof(uint32_t));
    uint32_t *py = malloc(cap * sizeof(uint32_t));
    size_t np = 0;
    for (int sgn = 0; sgn < 2; sgn++) {
        uint32_t a = (sgn == 0) ? f2u(0.03f) : f2u(-0.03f);
        uint32_t b = (sgn == 0) ? 0x3eb17218u : 0xbeb17218u;
        for (uint32_t u = a; u <= b; u += CHUNK) {
            int k = (b - u + 1 < (uint32_t)CHUNK) ? (int)(b - u + 1) : CHUNK;
            for (int i = 0; i < k; i++) in[i] = u2f(u + i);
            vvexpm1f(ym, in, &k);
            for (int i = 0; i < k; i++) {
                if (f2u(eval_p0(in[i], bc)) != f2u(ym[i]) || ((u + i) % 5003 == 0)) {
                    if (np < cap) { pu[np] = u + i; py[np] = f2u(ym[i]); np++; }
                }
            }
        }
    }
    printf("Collected %zu pts (includes ALL 1479 k=0 misses)\n", np);

    // For each u5 in [0x3c088904 .. 0x3c088920], find optimal u7 via ternary/coarse-to-fine on [0x394f0000 .. 0x39510000]!
    uint64_t best_m = np + 1;
    float best_c[6]; for (int k = 0; k < 6; k++) best_c[k] = bc[k];

    // Check c3 = 0x3e2aaaaa first!
    for (uint32_t u5 = 0x3c088900u; u5 <= 0x3c088928u; u5++) {
        // Coarse scan u7 from 0x394f8000 to 0x3950c000 step 256
        uint32_t best_u7 = 0x39507198u;
        uint64_t best_u7_m = np + 1;
        for (uint32_t u7 = 0x394f8000u; u7 <= 0x3950c000u; u7 += 256) {
            float tc[6] = {0.5f, bc[1], bc[2], u2f(u5), bc[4], u2f(u7)};
            uint64_t m = 0;
            for (size_t i = 0; i < np; i++) {
                if (f2u(eval_p0(u2f(pu[i]), tc)) != py[i]) { m++; if (m >= best_u7_m) break; }
            }
            if (m < best_u7_m) { best_u7_m = m; best_u7 = u7; }
        }
        // Fine scan u7 +-256 step 1
        for (int32_t d = -256; d <= 256; d++) {
            float tc[6] = {0.5f, bc[1], bc[2], u2f(u5), bc[4], u2f(best_u7 + d)};
            uint64_t m = 0;
            for (size_t i = 0; i < np; i++) {
                if (f2u(eval_p0(u2f(pu[i]), tc)) != py[i]) { m++; if (m >= best_m) break; }
            }
            if (m < best_m) {
                best_m = m;
                for (int k = 0; k < 6; k++) best_c[k] = tc[k];
                printf("  [ODD]  NEW BEST m=%llu: u5=0x%08x u7=0x%08x\n", best_m, u5, best_u7 + d);
            }
        }
    }

    // Now scan EVEN (u4 in [0x3d2aa9be..0x3d2aa9c4], u6 in [0x3ab74000..0x3ab74800])!
    for (uint32_t u4 = 0x3d2aa9beu; u4 <= 0x3d2aa9c4u; u4++) {
        uint32_t best_u6 = f2u(best_c[4]);
        uint64_t best_u6_m = np + 1;
        for (uint32_t u6 = 0x3ab74000u; u6 <= 0x3ab74800u; u6 += 16) {
            float tc[6] = {0.5f, best_c[1], u2f(u4), best_c[3], u2f(u6), best_c[5]};
            uint64_t m = 0;
            for (size_t i = 0; i < np; i++) {
                if (f2u(eval_p0(u2f(pu[i]), tc)) != py[i]) { m++; if (m >= best_u6_m) break; }
            }
            if (m < best_u6_m) { best_u6_m = m; best_u6 = u6; }
        }
        for (int32_t d = -16; d <= 16; d++) {
            float tc[6] = {0.5f, best_c[1], u2f(u4), best_c[3], u2f(best_u6 + d), best_c[5]};
            uint64_t m = 0;
            for (size_t i = 0; i < np; i++) {
                if (f2u(eval_p0(u2f(pu[i]), tc)) != py[i]) { m++; if (m >= best_m) break; }
            }
            if (m < best_m) {
                best_m = m;
                for (int k = 0; k < 6; k++) best_c[k] = tc[k];
                printf("  [EVEN] NEW BEST m=%llu: u4=0x%08x u6=0x%08x\n", best_m, u4, best_u6 + d);
            }
        }
    }

    // One more ODD pass with updated EVEN!
    for (uint32_t u5 = f2u(best_c[3]) - 10; u5 <= f2u(best_c[3]) + 10; u5++) {
        for (int32_t d7 = -2000; d7 <= 2000; d7 += 16) {
            float tc[6] = {0.5f, best_c[1], best_c[2], u2f(u5), best_c[4], u2f(f2u(best_c[5]) + d7)};
            uint64_t m = 0;
            for (size_t i = 0; i < np; i++) {
                if (f2u(eval_p0(u2f(pu[i]), tc)) != py[i]) { m++; if (m >= best_m) break; }
            }
            if (m < best_m) {
                best_m = m;
                for (int k = 0; k < 6; k++) best_c[k] = tc[k];
                printf("  [ODD2] NEW BEST m=%llu: u5=0x%08x u7=0x%08x\n", best_m, u5, f2u(tc[5]));
            }
        }
    }
    // Fine u7 +-16
    for (int32_t d7 = -16; d7 <= 16; d7++) {
        float tc[6] = {0.5f, best_c[1], best_c[2], best_c[3], best_c[4], u2f(f2u(best_c[5]) + d7)};
        uint64_t m = 0;
        for (size_t i = 0; i < np; i++) {
            if (f2u(eval_p0(u2f(pu[i]), tc)) != py[i]) { m++; if (m >= best_m) break; }
        }
        if (m < best_m) {
            best_m = m;
            best_c[5] = tc[5];
            printf("  [ODD2f] NEW BEST m=%llu: u7=0x%08x\n", best_m, f2u(tc[5]));
        }
    }

    printf("\nFINAL best_m = %llu / %zu\n", best_m, np);
    for (int k = 0; k < 6; k++) printf("  c[%d] = %.9g (0x%08x)\n", k, best_c[k], f2u(best_c[k]));

    // Check EXHAUSTIVE k=0 and k!=0 [0, 18.0]!!
    uint64_t ex0 = 0, exk = 0;
    for (int sgn = 0; sgn < 2; sgn++) {
        uint32_t a = (sgn == 0) ? 0x32800000u : 0xb2800000u;
        uint32_t b = (sgn == 0) ? 0x3eb17218u : 0xbeb17218u;
        for (uint32_t u = a; u <= b; u += CHUNK) {
            int k = (b - u + 1 < (uint32_t)CHUNK) ? (int)(b - u + 1) : CHUNK;
            for (int i = 0; i < k; i++) in[i] = u2f(u + i);
            vvexpm1f(ym, in, &k);
            for (int i = 0; i < k; i++) if (f2u(eval_p0(in[i], best_c)) != f2u(ym[i])) ex0++;
        }
    }
    float inv_ln2 = u2f(0x3fb8aa3bu), hi = u2f(0x3f317000u), lo = u2f(0x3805fdf4u);
    for (uint32_t u = 0x3eb17219u; u <= f2u(18.0f); u += CHUNK) {
        int k = (f2u(18.0f) - u + 1 < (uint32_t)CHUNK) ? (int)(f2u(18.0f) - u + 1) : CHUNK;
        for (int i = 0; i < k; i++) in[i] = u2f(u + i);
        vvexpm1f(ym, in, &k);
        for (int i = 0; i < k; i++) {
            float x = in[i];
            float kf = rintf(x * inv_ln2);
            int ki = (int)kf;
            float r = fmaf(-kf, lo, fmaf(-kf, hi, x));
            float p = eval_p0(r, best_c);
            float scale = u2f((uint32_t)((ki + 127) << 23));
            float y = fmaf(scale, 1.0f + p, -1.0f);
            if (f2u(y) != f2u(ym[i])) exk++;
        }
    }
    printf("EXHAUSTIVE k=0 misses: %llu\n", ex0);
    printf("EXHAUSTIVE k!=0 [0.34657, 18.0] misses: %llu\n", exk);

    free(in); free(ym); free(pu); free(py);
    return 0;
}
