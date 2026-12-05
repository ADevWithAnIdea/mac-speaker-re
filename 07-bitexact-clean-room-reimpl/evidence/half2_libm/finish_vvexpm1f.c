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
// Also check: fmaf(r2, c0, r) vs fmaf(r2, fmaf(r, ..., c0), r)
// What about c1 + r*(c2 + r*(c3 + r*(c4 + r*c5))) with Estrin on c2..c5:
//   fmaf(r, fmaf(r, fmaf(r2, fmaf(r, c5, c4), fmaf(r, c3, c2)), c1), c0) -> that's p15!
// What about Estrin on c3..c5: fmaf(r, fmaf(r, fmaf(r, fmaf(r2, c5, fmaf(r, c4, c3)), c2), c1), c0)
static inline float eval_pA(float r, const float c[6]) {
    float r2 = r * r;
    float p = fmaf(r, fmaf(r, fmaf(r, fmaf(r2, c[5], fmaf(r, c[4], c[3])), c[2]), c[1]), c[0]);
    return fmaf(r2, p, r);
}
// What about c0 + r*(c1 + r2*(c3 + r*c4 + r2*c5) + r*c2)?
static inline float eval_pB(float r, const float c[6]) {
    float r2 = r * r;
    float p = fmaf(r, fmaf(r2, fmaf(r2, c[5], fmaf(r, c[4], c[3])), fmaf(r, c[2], c[1])), c[0]);
    return fmaf(r2, p, r);
}

int main(void) {
    const int CHUNK = 65536;
    float *in = malloc(CHUNK * sizeof(float));
    float *ym = malloc(CHUNK * sizeof(float));

    float c0[6] = { 0.5f, u2f(0x3e2aaaaa), u2f(0x3d2aa9c1), u2f(0x3c088911), u2f(0x3ab743fd), u2f(0x39504877) };

    // 1. Diagnose WHERE the misses of p0 are across [-0.34657, +0.34657]!
    printf("=== 1. MISS DISTRIBUTION OF p0 ON [-0.34657, +0.34657] ===\n");
    for (int b = -7; b < 7; b++) {
        double xa = b * 0.0495, xb = (b + 1) * 0.0495;
        if (fabs(xa) < 0.001) xa = (xa >= 0) ? 0.001 : -0.001;
        if (fabs(xb) < 0.001) xb = (xb >= 0) ? 0.001 : -0.001;
        uint32_t ua = f2u((float)xa), ub = f2u((float)xb);
        if (xa < 0) { uint32_t t = ua; ua = ub; ub = t; }
        uint64_t up = 0, dn = 0, tot = 0;
        for (uint32_t u = ua; u < ub; u += CHUNK) {
            int k = (ub - u < (uint32_t)CHUNK) ? (int)(ub - u) : CHUNK;
            for (int i = 0; i < k; i++) in[i] = u2f(u + i);
            vvexpm1f(ym, in, &k);
            for (int i = 0; i < k; i++) {
                float y = eval_p0(in[i], c0);
                if (f2u(y) != f2u(ym[i])) {
                    if (y > ym[i]) up++; else dn++;
                }
                tot++;
            }
        }
        printf("  [%+6.3f, %+6.3f]: up=%5llu dn=%5llu (tot=%8llu)\n", xa, xb, up, dn, tot);
    }

    // 2. Collect ALL misses of p0 on [-0.34657359, +0.34657359] (with stride 1 on high |r| > 0.15!) + random points
    size_t cap = 400000;
    uint32_t *pts_u = malloc(cap * sizeof(uint32_t));
    uint32_t *pts_y = malloc(cap * sizeof(uint32_t));
    size_t npts = 0;
    for (int sgn = 0; sgn < 2; sgn++) {
        uint32_t a = (sgn == 0) ? f2u(0.01f) : f2u(-0.01f);
        uint32_t b = (sgn == 0) ? 0x3eb17218u : 0xbeb17218u;
        for (uint32_t u = a; u <= b; u += CHUNK) {
            int k = (b - u + 1 < (uint32_t)CHUNK) ? (int)(b - u + 1) : CHUNK;
            for (int i = 0; i < k; i++) in[i] = u2f(u + i);
            vvexpm1f(ym, in, &k);
            for (int i = 0; i < k; i++) {
                float y = eval_p0(in[i], c0);
                if (f2u(y) != f2u(ym[i]) || ((u + i) % 521 == 0)) {
                    if (npts < cap) { pts_u[npts] = u + i; pts_y[npts] = f2u(ym[i]); npts++; }
                }
            }
        }
    }
    printf("\nCollected %zu hard+random points (includes ALL misses on [0.01, 0.34657] both signs)\n", npts);

    // Check p0, p15, pA, pB on hard set with wider 5D search around c0!
    for (int mode = 0; mode < 4; mode++) {
        float bc[6];
        for (int k = 0; k < 6; k++) bc[k] = c0[k];
        uint64_t best_m = npts + 1;
        // Start from u3 in {0x3e2aaaaa, 0x3e2aaaab}, u4 in [0x3d2aa9be..0x3d2aa9c6]
        for (uint32_t u3 = 0x3e2aaaaau; u3 <= 0x3e2aaaabu; u3++) {
            for (uint32_t u4 = 0x3d2aa9beu; u4 <= 0x3d2aa9c5u; u4++) {
                uint32_t u5 = (u3 == 0x3e2aaaaau) ? 0x3c088911u : 0x3c088790u;
                uint32_t u6 = 0x3ab743fdu - (int32_t)(u4 - 0x3d2aa9c1u) * 316;
                uint32_t u7 = (u3 == 0x3e2aaaaau) ? 0x39504877u : 0x39526000u;
                float tc[6] = {0.5f, u2f(u3), u2f(u4), u2f(u5), u2f(u6), u2f(u7)};
                uint64_t cur_m = 0;
                for (size_t i = 0; i < npts; i++) {
                    float x = u2f(pts_u[i]);
                    float y = (mode==0)?eval_p0(x,tc):(mode==1)?eval_p15(x,tc):(mode==2)?eval_pA(x,tc):eval_pB(x,tc);
                    if (f2u(y) != pts_y[i]) cur_m++;
                }
                for (int32_t st = 1024; st >= 1; st >>= 1) {
                    int imp = 1;
                    while (imp) {
                        imp = 0;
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
                                float x = u2f(pts_u[i]);
                                float y = (mode==0)?eval_p0(x,tc):(mode==1)?eval_p15(x,tc):(mode==2)?eval_pA(x,tc):eval_pB(x,tc);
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
                    bc[0]=0.5f; bc[1]=u2f(u3); bc[2]=u2f(u4); bc[3]=u2f(u5); bc[4]=u2f(u6); bc[5]=u2f(u7);
                }
            }
        }
        printf("  mode %d best_m = %llu / %zu | [0x%08x, 0x%08x, 0x%08x, 0x%08x, 0x%08x, 0x%08x]\n",
               mode, best_m, npts, f2u(bc[0]), f2u(bc[1]), f2u(bc[2]), f2u(bc[3]), f2u(bc[4]), f2u(bc[5]));
    }

    free(in); free(ym); free(pts_u); free(pts_y);
    return 0;
}
