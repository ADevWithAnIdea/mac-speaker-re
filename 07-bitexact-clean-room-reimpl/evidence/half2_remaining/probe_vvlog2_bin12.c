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

    /* For Bin 1 [0x3f380000..0x3f480000] and Bin 2 [0x3f480000..0x3f580000],
     * find ALL u with |Tlo| < 1e-11 and check on 1024 points across the bin! */
    uint32_t bounds[3] = {0x3f380000u, 0x3f480000u, 0x3f580000u};
    float *xs = malloc(1048576 * 4), *ys = malloc(1048576 * 4);

    for (int bi = 0; bi < 2; bi++) {
        uint32_t lo = bounds[bi], hi = bounds[bi + 1];
        int cnt = (int)(hi - lo);
        for (int i = 0; i < cnt; i++) xs[i] = u2f(lo + i);
        vvlog2f(ys, xs, &cnt);

        double a = (double)u2f(lo), b = (double)u2f(hi);
        double inv_est = 0.5 * (1.0 / a + 1.0 / b);
        uint32_t u_est = f2u((float)inv_est);
        uint32_t u_lo = u_est - 0x100000u;
        uint32_t u_hi = u_est + 0x100000u;

        int best_d = cnt;
        uint32_t best_u = 0;
        for (uint32_t u = u_lo; u <= u_hi; u++) {
            float invc = u2f(u);
            double l2 = -log2((double)invc);
            float T = (float)l2;
            if (fabs(l2 - (double)T) > 5e-11) continue;
            /* Test on 256 points in middle of bin [lo + 0x20000 .. hi - 0x20000] */
            int d = 0;
            for (int k = 0; k < 256; k++) {
                int idx = 0x20000 + k * 2048;
                float r = fmaf(xs[idx], invc, -1.0f);
                float r2 = r * r, r5 = (r2 * r2) * r;
                float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                float y = r * p03 + fmaf(r5, c5, T);
                if (f2u(y) != f2u(ys[idx])) { d++; if (d > 2) break; }
            }
            if (d == 0) {
                /* Full check! */
                int fd = 0;
                uint32_t first_diff = 0, last_diff = 0;
                for (int i = 0; i < cnt; i++) {
                    float r = fmaf(xs[i], invc, -1.0f);
                    float r2 = r * r, r5 = (r2 * r2) * r;
                    float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
                    float y = r * p03 + fmaf(r5, c5, T);
                    if (f2u(y) != f2u(ys[i])) {
                        if (fd == 0) first_diff = lo + i;
                        last_diff = lo + i;
                        fd++;
                    }
                }
                printf("Bin %d candidate invc=0x%08x (%.8f) T=0x%08x (|Tlo|=%.3e): FULL DIFFS=%d / %d",
                       bi + 1, u, invc, f2u(T), fabs(l2 - (double)T), fd, cnt);
                if (fd > 0) printf(" [first=0x%08x, last=0x%08x]", first_diff, last_diff);
                printf("\n");
                if (fd < best_d) { best_d = fd; best_u = u; }
            }
        }
    }

    free(xs); free(ys);
    return 0;
}
