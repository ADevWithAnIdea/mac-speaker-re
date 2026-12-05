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
// Wait: what about fmaf(r, fmaf(r, ..., c3), 0.5f) with (c4 + r*(c5 + r*(c6 + r*c7)))? That's p0.
// What about c4 + r*c5 + r2*(c6 + r*c7)? That's p15.
// What about c3 + r*(c4 + r*c5) + r3*(c6 + r*c7)? No.
// What about Horner in r all the way, EXCEPT r2 * (0.5f + r * (...)) vs fmaf(r, r*..., r)? We saw tree 1 had 1989 misses!
// So outer is DEFINITELY fmaf(r2, p, r)!

static void refine_k0(int use_p15, const uint32_t *pts_u, const uint32_t *pts_y, size_t npts, float out_c[6]) {
    // Search directly around c = [0x3f000000, 0x3e2aaaaa, 0x3d2aa9c0, 0x3c088911, 0x3ab74529, 0x39505487]
    // First find exact c3, c4, c5, c6, c7 using coordinate + 2D/5D box search!
    float c[6] = {
        0.5f, u2f(0x3e2aaaaa), u2f(0x3d2aa9c0), u2f(0x3c088911), u2f(0x3ab74529), u2f(0x39505487)
    };
    uint64_t best_m = npts + 1;

    // Test c3 in {0x3e2aaaaa, 0x3e2aaaab}, c4 in [0x3d2aa9bc..0x3d2aa9c5],
    // and for each, optimize c5, c6, c7 with coarse-to-fine + box!
    for (uint32_t u3 = 0x3e2aaaaau; u3 <= 0x3e2aaaabu; u3++) {
        for (uint32_t u4 = 0x3d2aa9bcu; u4 <= 0x3d2aa9c5u; u4++) {
            // Start from approximate c5, c6, c7
            uint32_t u5 = (u3 == 0x3e2aaaaau) ? 0x3c088911u : 0x3c088790u;
            uint32_t u6 = 0x3ab74529u - (u4 - 0x3d2aa9c0u) * 316;
            uint32_t u7 = (u3 == 0x3e2aaaaau) ? 0x39505487u : 0x39527000u;

            float tc[6] = {0.5f, u2f(u3), u2f(u4), u2f(u5), u2f(u6), u2f(u7)};
            uint64_t cur_m = 0;
            for (size_t i = 0; i < npts; i++) {
                float y = use_p15 ? eval_p15(u2f(pts_u[i]), tc) : eval_p0(u2f(pts_u[i]), tc);
                if (f2u(y) != pts_y[i]) cur_m++;
            }
            // Coordinate search on (u5, u6, u7) with step halving + diagonal (u5, u7)
            for (int32_t st = 2048; st >= 1; st >>= 1) {
                int imp = 1;
                while (imp) {
                    imp = 0;
                    // 3D +-1*st search on u5, u6, u7
                    uint32_t b5 = u5, b6 = u6, b7 = u7;
                    for (int d5 = -1; d5 <= 1; d5++)
                    for (int d6 = -1; d6 <= 1; d6++)
                    for (int d7 = -1; d7 <= 1; d7++) {
                        if (!d5 && !d6 && !d7) continue;
                        tc[3] = u2f(b5 + d5 * st);
                        tc[4] = u2f(b6 + d6 * st);
                        tc[5] = u2f(b7 + d7 * st);
                        uint64_t m = 0;
                        for (size_t i = 0; i < npts; i++) {
                            float y = use_p15 ? eval_p15(u2f(pts_u[i]), tc) : eval_p0(u2f(pts_u[i]), tc);
                            if (f2u(y) != pts_y[i]) { m++; if (m >= cur_m) break; }
                        }
                        if (m < cur_m) {
                            cur_m = m;
                            u5 = b5 + d5 * st; u6 = b6 + d6 * st; u7 = b7 + d7 * st;
                            imp = 1;
                        }
                    }
                }
            }
            if (cur_m < best_m) {
                best_m = cur_m;
                out_c[0] = 0.5f; out_c[1] = u2f(u3); out_c[2] = u2f(u4);
                out_c[3] = u2f(u5); out_c[4] = u2f(u6); out_c[5] = u2f(u7);
                printf("  [%s] NEW BEST m=%llu/%zu: [0x%08x, 0x%08x, 0x%08x, 0x%08x, 0x%08x, 0x%08x]\n",
                       use_p15 ? "p15" : "p0", best_m, npts,
                       f2u(out_c[0]), f2u(out_c[1]), f2u(out_c[2]), f2u(out_c[3]), f2u(out_c[4]), f2u(out_c[5]));
                if (best_m == 0) return;
            }
        }
    }
}

static inline float cand_vvexpm1f(float u, const float c[6], int use_p15,
                                  float inv_ln2, float ln2_hi, float ln2_lo, float ln2_lo2, int n_cw) {
    float kf = rintf(u * inv_ln2);
    int k = (int)kf;
    float r;
    if (n_cw == 2) {
        r = fmaf(-kf, ln2_lo, fmaf(-kf, ln2_hi, u));
    } else {
        r = fmaf(-kf, ln2_lo2, fmaf(-kf, ln2_lo, fmaf(-kf, ln2_hi, u)));
    }
    float p = use_p15 ? eval_p15(r, c) : eval_p0(r, c);
    if (k == 0) return p;
    // scale = 2^k
    float scale = u2f((uint32_t)((k + 127) << 23));
    return fmaf(scale, 1.0f + p, -1.0f);
}

int main(void) {
    const int CHUNK = 65536;
    float *in = malloc(CHUNK * sizeof(float));
    float *ym = malloc(CHUNK * sizeof(float));

    // Build 300k test points on k=0: [-0.346573591f, +0.346573591f]
    size_t cap = 350000;
    uint32_t *pts_u = malloc(cap * sizeof(uint32_t));
    uint32_t *pts_y = malloc(cap * sizeof(uint32_t));
    size_t npts = 0;
    for (int sgn = 0; sgn < 2; sgn++) {
        uint32_t a = (sgn == 0) ? f2u(0.0005f) : f2u(-0.0005f);
        uint32_t b = (sgn == 0) ? 0x3eb17218u : 0xbeb17218u;
        uint32_t st = (b - a) / 150000;
        for (uint32_t u = a; u <= b; u += st) pts_u[npts++] = u;
    }
    for (size_t i = 0; i < npts; i += CHUNK) {
        int k = (npts - i < (size_t)CHUNK) ? (int)(npts - i) : CHUNK;
        for (int j = 0; j < k; j++) in[j] = u2f(pts_u[i + j]);
        vvexpm1f(ym, in, &k);
        for (int j = 0; j < k; j++) pts_y[i + j] = f2u(ym[j]);
    }

    float c0[6], c15[6];
    printf("=== REFINING p0 (Horner) ===\n");
    refine_k0(0, pts_u, pts_y, npts, c0);
    printf("=== REFINING p15 (Estrin-3) ===\n");
    refine_k0(1, pts_u, pts_y, npts, c15);

    // Exhaustive check on positive k=0 [0.0005, 0x3eb17218]
    uint64_t ex0 = 0, ex15 = 0;
    for (uint32_t u = f2u(0.0005f); u <= 0x3eb17218u; u += CHUNK) {
        int k = (0x3eb17218u - u + 1 < (uint32_t)CHUNK) ? (int)(0x3eb17218u - u + 1) : CHUNK;
        for (int j = 0; j < k; j++) in[j] = u2f(u + j);
        vvexpm1f(ym, in, &k);
        for (int j = 0; j < k; j++) {
            uint32_t r = f2u(ym[j]);
            if (f2u(eval_p0(in[j], c0)) != r) ex0++;
            if (f2u(eval_p15(in[j], c15)) != r) ex15++;
        }
    }
    printf("EXHAUSTIVE k=0 [0.0005, 0x3eb17218]: p0_misses=%llu, p15_misses=%llu\n", ex0, ex15);

    // Now test k != 0 on [0.34657362, 18.0] with standard Cody-Waite LN2 splits!
    printf("\n=== TESTING k != 0 ON [0.34657362, 18.0] ===\n");
    int best_p15 = (ex15 < ex0);
    float *bc = best_p15 ? c15 : c0;

    const double LN2 = 0.693147180559945309417232121458176568;
    float inv_ln2 = (float)(1.0 / LN2); // 0x3fb8aa3b

    // Test Cody-Waite splits:
    // Split A: standard float32 hi + lo: hi = (float)LN2 (0x3f317218), lo = (float)(LN2 - hi) (0xb302e308)
    // Split B: truncated 16-bit hi: 0x3f317200 + lo + lo2
    // Split C: hi = 0x3f317000 + lo + lo2
    // Split D: hi = (float)LN2, lo = (float)(LN2 - hi), lo2 = (float)(LN2 - hi - lo)
    struct { const char *name; float hi, lo, lo2; int n; } splits[5];
    splits[0].name = "2-term full float32 (0x3f317218)";
    splits[0].hi = (float)LN2;
    splits[0].lo = (float)(LN2 - (double)splits[0].hi);
    splits[0].lo2 = 0.0f; splits[0].n = 2;

    splits[1].name = "3-term full float32 (0x3f317218)";
    splits[1].hi = (float)LN2;
    splits[1].lo = (float)(LN2 - (double)splits[1].hi);
    splits[1].lo2 = (float)(LN2 - (double)splits[1].hi - (double)splits[1].lo);
    splits[1].n = 3;

    splits[2].name = "2-term 0x3f317200";
    splits[2].hi = u2f(0x3f317200u);
    splits[2].lo = (float)(LN2 - (double)splits[2].hi);
    splits[2].lo2 = 0.0f; splits[2].n = 2;

    splits[3].name = "3-term 0x3f317200";
    splits[3].hi = u2f(0x3f317200u);
    splits[3].lo = (float)(LN2 - (double)splits[3].hi);
    splits[3].lo2 = (float)(LN2 - (double)splits[3].hi - (double)splits[3].lo);
    splits[3].n = 3;

    splits[4].name = "2-term 0x3f317000";
    splits[4].hi = u2f(0x3f317000u);
    splits[4].lo = (float)(LN2 - (double)splits[4].hi);
    splits[4].lo2 = 0.0f; splits[4].n = 2;

    for (int si = 0; si < 5; si++) {
        uint64_t tot = 0, d = 0;
        int shown = 0;
        for (uint32_t u = 0x3eb17219u; u <= f2u(18.0f); u += CHUNK) {
            int k = (f2u(18.0f) - u + 1 < (uint32_t)CHUNK) ? (int)(f2u(18.0f) - u + 1) : CHUNK;
            for (int j = 0; j < k; j++) in[j] = u2f(u + j);
            vvexpm1f(ym, in, &k);
            for (int j = 0; j < k; j++) {
                float y = cand_vvexpm1f(in[j], bc, best_p15, inv_ln2, splits[si].hi, splits[si].lo, splits[si].lo2, splits[si].n);
                if (f2u(y) != f2u(ym[j])) {
                    d++;
                    if (shown < 5) {
                        printf("    [%s] miss u=0x%08x (%.8g): got=0x%08x ref=0x%08x\n",
                               splits[si].name, u + j, in[j], f2u(y), f2u(ym[j]));
                        shown++;
                    }
                }
                tot++;
            }
        }
        printf("  Split %-35s: diffs = %llu / %llu (%.6f%%)\n",
               splits[si].name, d, tot, 100.0 * d / tot);
    }

    free(in); free(ym); free(pts_u); free(pts_y);
    return 0;
}
