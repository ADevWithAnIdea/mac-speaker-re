#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

int main(void) {
    const float c1 = u2f(0x3fb8aa3bu);
    const float c2 = u2f(0xbf38aa2du);
    const float c3 = u2f(0x3ef63993u);
    const float c4 = u2f(0xbeb92e1du);
    const float c5 = u2f(0x3e920aa6u);

    uint32_t bounds[10] = {
        0x3f3504f4u, 0x3f380000u, 0x3f480000u, 0x3f580000u, 0x3f680000u,
        0x3f780000u, 0x3f880000u, 0x3f980000u, 0x3fa80000u, 0x3fb504f4u
    };

    float *xs = malloc(1048576 * 4), *ys = malloc(1048576 * 4);
    int todo[4] = {0, 1, 2, 7};
    for (int ti = 0; ti < 4; ti++) {
        int bi = todo[ti];
        uint32_t lo = bounds[bi], hi = bounds[bi + 1];
        float tx[64], ty[64];
        int nt = 64;
        for (int i = 0; i < nt; i++) tx[i] = u2f(lo + (uint32_t)((uint64_t)i * (hi - lo - 1) / (nt - 1)));
        vvlog2f(ty, tx, &nt);

        double a = (double)u2f(lo), b = (double)u2f(hi);
        double inv_est = 0.5 * (1.0 / a + 1.0 / b);
        uint32_t u_est = f2u((float)inv_est);
        uint32_t u_lo = u_est - 0x100000u;
        uint32_t u_hi = u_est + 0x100000u;

        int found = 0;
        uint32_t found_u = 0, found_T = 0;
        for (uint32_t u = u_lo; u <= u_hi; u++) {
            float invc = u2f(u);
            double l2 = -log2((double)invc);
            float T = (float)l2;
            /* Only check if |l2 - T| < 2e-11 (Gal accurate table!) OR check tx[0] first! */
            if (fabs(l2 - (double)T) > 5e-11) continue;
            int ok = 1;
            for (int i = 0; i < nt; i++) {
                float r = fmaf(tx[i], invc, -1.0f);
                float r2 = r * r, r5 = (r2 * r2) * r;
                float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                float y = r * p03 + fmaf(r5, c5, T);
                if (f2u(y) != f2u(ty[i])) { ok = 0; break; }
            }
            if (ok) { found = 1; found_u = u; found_T = f2u(T); break; }
        }
        /* If not found with 5e-11, check Bin 0 special: invc = 0x3fba8deb, T = 0x3ee9c09e - 1.0f! */
        if (!found) {
            printf("Bin %d: not found with |Tlo|<5e-11! Checking wider...\n", bi);
            for (uint32_t u = u_lo; u <= u_hi; u++) {
                float invc = u2f(u);
                double l2 = -log2((double)invc);
                float T = (float)l2;
                int ok = 1;
                for (int i = 0; i < 4; i++) {
                    float r = fmaf(tx[i], invc, -1.0f);
                    float r2 = r * r, r5 = (r2 * r2) * r;
                    float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                    float y = r * p03 + fmaf(r5, c5, T);
                    if (f2u(y) != f2u(ty[i])) { ok = 0; break; }
                }
                if (ok) {
                    int d = 0;
                    for (int i = 0; i < nt; i++) {
                        float r = fmaf(tx[i], invc, -1.0f);
                        float r2 = r * r, r5 = (r2 * r2) * r;
                        float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                        float y = r * p03 + fmaf(r5, c5, T);
                        if (f2u(y) != f2u(ty[i])) d++;
                    }
                    if (d == 0) { found = 1; found_u = u; found_T = f2u(T); break; }
                }
            }
        }
        if (found) {
            int cnt = (int)(hi - lo);
            for (int i = 0; i < cnt; i++) xs[i] = u2f(lo + i);
            vvlog2f(ys, xs, &cnt);
            float invc = u2f(found_u), T = u2f(found_T);
            int full_d = 0;
            for (int i = 0; i < cnt; i++) {
                float r = fmaf(xs[i], invc, -1.0f);
                float r2 = r * r, r5 = (r2 * r2) * r;
                float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                float y = r * p03 + fmaf(r5, c5, T);
                if (f2u(y) != f2u(ys[i])) full_d++;
            }
            printf("Bin %d [0x%08x..0x%08x]: invc=0x%08x (%.8f) T=0x%08x (|Tlo|=%.3e) FULL DIFFS = %d / %d\n",
                   bi, lo, hi, found_u, invc, found_T, fabs(-log2((double)invc) - (double)T), full_d, cnt);
        } else {
            /* Test invc[8]*2 = 0x3fba8deb directly for Bin 0! */
            if (bi == 0) {
                float invc = u2f(0x3fba8debu);
                float T = u2f(0x3ee9c09eu) - 1.0f;
                int cnt = (int)(hi - lo);
                for (int i = 0; i < cnt; i++) xs[i] = u2f(lo + i);
                vvlog2f(ys, xs, &cnt);
                int d_sub = 0, d_exactT = 0;
                float Tex = (float)(-log2((double)invc));
                for (int i = 0; i < cnt; i++) {
                    float r = fmaf(xs[i], invc, -1.0f);
                    float r2 = r * r, r5 = (r2 * r2) * r;
                    float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                    if (f2u(r * p03 + fmaf(r5, c5, T)) != f2u(ys[i])) d_sub++;
                    if (f2u(r * p03 + fmaf(r5, c5, Tex)) != f2u(ys[i])) d_exactT++;
                }
                printf("Bin 0 direct test invc[8]*2=0x3fba8deb: T=T8-1(0x%08x) diffs=%d/%d, T_ex(0x%08x) diffs=%d/%d\n",
                       f2u(T), d_sub, cnt, f2u(Tex), d_exactT, cnt);
            }
        }
    }

    free(xs); free(ys);
    return 0;
}
