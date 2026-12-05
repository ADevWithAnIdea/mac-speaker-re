#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

/* Coordinate descent / exact solver for vvlog2f bin 0 [0x3f780000, 0x3f880000) */
static int eval_diffs(const float *xs, const float *ys, int n, int stride,
                      uint32_t u1, uint32_t u2, uint32_t u3, uint32_t u4, uint32_t u5, uint32_t u6,
                      int mode) {
    float c1 = u2f(u1), c2 = u2f(u2), c3 = u2f(u3), c4 = u2f(u4), c5 = u2f(u5), c6 = u2f(u6);
    int d = 0;
    for (int i = 0; i < n; i += stride) {
        float r = xs[i] - 1.0f;
        float r2 = r * r;
        float r4 = r2 * r2;
        float r5 = r4 * r;
        float t0 = r * fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
        float p;
        if (mode == 0) p = fmaf(r5, fmaf(r, c6, c5), t0);
        else if (mode == 1) p = t0 + r5 * fmaf(r, c6, c5);
        else if (mode == 2) p = fmaf(r4, r * fmaf(r, c6, c5), t0);
        else if (mode == 3) p = fmaf(r2 * r, r2 * fmaf(r, c6, c5), t0);
        else /* mode 4: t0 = fmaf(r2*r, fmaf(r, c4, c3), r*fmaf(r, c2, c1))? No, try fmaf(r5, c5, fmaf(r4*r2, c6, t0)) */
            p = fmaf(r4 * r2, c6, fmaf(r5, c5, t0));
        if (f2u(p) != f2u(ys[i])) d++;
    }
    return d;
}

int main(void) {
    /* Load ALL 1,048,576 floats of bin 0 */
    const int NF = 1048576;
    float *xs = malloc(NF * 4), *ys = malloc(NF * 4);
    for (int i = 0; i < NF; i++) xs[i] = u2f(0x3f780000u + i);
    int nf = NF;
    vvlog2f(ys, xs, &nf);

    /* First check near-zero range [0x3f7e0000, 0x3f820000) to pin c2, c3, c4 with ZERO interference from c5, c6! */
    const int NZ = 262144;
    float *xz = xs + (0x3f7e0000u - 0x3f780000u);
    float *yz = ys + (0x3f7e0000u - 0x3f780000u);

    uint32_t u1 = 0x3fb8aa3bu;
    uint32_t u2 = 0xbf38aa2du;
    uint32_t u3 = 0x3ef638b0u;
    uint32_t u4 = 0xbeb8f450u;
    uint32_t u5 = 0x3e93ba2fu;
    uint32_t u6 = 0xbe76384fu;

    /* Coordinate descent on NZ for (u2, u3, u4) first */
    int cur = eval_diffs(xz, yz, NZ, 8, u1, u2, u3, u4, u5, u6, 0);
    printf("Initial on NZ (stride 8): %d / %d\n", cur, NZ/8);

    int steps[] = {10000, 2000, 500, 100, 25, 5, 1};
    for (int si = 0; si < 7; si++) {
        int st = steps[si];
        int improved = 1;
        while (improved) {
            improved = 0;
            uint32_t *vars[3] = {&u2, &u3, &u4};
            int max_step[3] = {10, 500, 50000};
            for (int vi = 0; vi < 3; vi++) {
                if (st > max_step[vi]) continue;
                for (int dir = -1; dir <= 1; dir += 2) {
                    uint32_t old = *vars[vi];
                    *vars[vi] = old + (uint32_t)(dir * st);
                    int d = eval_diffs(xz, yz, NZ, (st > 5 ? 8 : 1), u1, u2, u3, u4, u5, u6, 0);
                    int d_old = eval_diffs(xz, yz, NZ, (st > 5 ? 8 : 1), u1,
                                           vi==0?old:u2, vi==1?old:u3, vi==2?old:u4, u5, u6, 0);
                    if (d < d_old) { improved = 1; cur = d; break; }
                    else *vars[vi] = old;
                }
            }
        }
    }
    printf("After NZ tune: c2=0x%08x c3=0x%08x c4=0x%08x -> NZ diffs=%d / %d\n",
           u2, u3, u4, eval_diffs(xz, yz, NZ, 1, u1, u2, u3, u4, u5, u6, 0), NZ);

    /* Now coordinate descent on ALL 6 params (u2..u6) over full bin 0 (stride 16, then 4, then 1)! */
    int steps2[] = {100000, 20000, 5000, 1000, 200, 40, 8, 2, 1};
    for (int si = 0; si < 9; si++) {
        int st = steps2[si];
        int stride = (st >= 1000) ? 32 : (st >= 40 ? 16 : (st >= 2 ? 8 : 4));
        int improved = 1;
        while (improved) {
            improved = 0;
            uint32_t *vars[5] = {&u2, &u3, &u4, &u5, &u6};
            int max_step[5] = {20, 2000, 50000, 500000, 1000000};
            for (int vi = 0; vi < 5; vi++) {
                if (st > max_step[vi]) continue;
                int base_d = eval_diffs(xs, ys, NF, stride, u1, u2, u3, u4, u5, u6, 0);
                uint32_t old = *vars[vi];
                for (int dir = -1; dir <= 1; dir += 2) {
                    *vars[vi] = old + (uint32_t)(dir * st);
                    int d = eval_diffs(xs, ys, NF, stride, u1, u2, u3, u4, u5, u6, 0);
                    if (d < base_d) { improved = 1; base_d = d; old = *vars[vi]; break; }
                    else *vars[vi] = old;
                }
            }
        }
    }

    printf("\nFull bin 0 after coordinate descent:\n");
    printf("  c1 = 0x%08x (%+.9f)\n", u1, u2f(u1));
    printf("  c2 = 0x%08x (%+.9f)\n", u2, u2f(u2));
    printf("  c3 = 0x%08x (%+.9f)\n", u3, u2f(u3));
    printf("  c4 = 0x%08x (%+.9f)\n", u4, u2f(u4));
    printf("  c5 = 0x%08x (%+.9f)\n", u5, u2f(u5));
    printf("  c6 = 0x%08x (%+.9f)\n", u6, u2f(u6));
    for (int mode = 0; mode < 5; mode++) {
        int d = eval_diffs(xs, ys, NF, 1, u1, u2, u3, u4, u5, u6, mode);
        printf("  mode %d full bin 0 diffs = %d / %d\n", mode, d, NF);
    }

    free(xs); free(ys);
    return 0;
}
