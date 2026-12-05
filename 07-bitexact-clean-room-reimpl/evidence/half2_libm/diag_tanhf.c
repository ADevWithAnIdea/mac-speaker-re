#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

int main(void) {
    // 1. Inspect the 70 misses on Interval 1 [0.125, 0.50)
    float c1[5] = {
        u2f(0xbeaaaaa6), u2f(0x3e088701), u2f(0xbd5cb07b),
        u2f(0x3cadd49f), u2f(0xbbd62dd2)
    };
    printf("=== INTERVAL 1 [0.125, 0.50) MISS DISTRIBUTION (scheme 0) ===\n");
    for (int b = 0; b < 15; b++) {
        float xa = 0.125f + b * 0.025f;
        float xb = xa + 0.025f;
        uint32_t ua = f2u(xa), ub = f2u(xb);
        uint64_t cnt = 0, up = 0, dn = 0;
        for (uint32_t u = ua; u < ub; u++) {
            float x = u2f(u);
            float x2 = x * x;
            float p = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, c1[4], c1[3]), c1[2]), c1[1]), c1[0]);
            float y = fmaf(x, x2 * p, x);
            float ref = tanhf(x);
            if (f2u(y) != f2u(ref)) {
                if (f2u(y) > f2u(ref)) up++; else dn++;
            }
            cnt++;
        }
        printf("  [%.3f, %.3f]: cnt=%7llu miss=%5llu (up=%4llu dn=%4llu) rate=%.4f%%\n",
               xa, xb, cnt, up + dn, up, dn, 100.0*(up+dn)/cnt);
    }

    // 2. Inspect Interval 2 [0.50, 0.75) miss distribution for scheme 0 AND compare
    // exact double poly vs tanhf(x) noise amplitude!
    float c2[5] = {
        u2f(0xbeaaa8af), u2f(0x3e0851e1), u2f(0xbd585e42),
        u2f(0x3c991981), u2f(0xbb8845cd)
    };
    printf("\n=== INTERVAL 2 [0.50, 0.75) MISS DISTRIBUTION (scheme 0 vs double poly) ===\n");
    for (int b = 0; b < 10; b++) {
        float xa = 0.50f + b * 0.025f;
        float xb = xa + 0.025f;
        uint32_t ua = f2u(xa), ub = f2u(xb);
        uint64_t cnt = 0, up0 = 0, dn0 = 0, upd = 0, dnd = 0;
        double max_d_ulp = 0.0;
        for (uint32_t u = ua; u < ub; u++) {
            float x = u2f(u);
            float x2 = x * x;
            float p = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, c2[4], c2[3]), c2[2]), c2[1]), c2[0]);
            float y0 = fmaf(x, x2 * p, x);
            double xd = (double)x, xd2 = xd * xd;
            double pd = (double)c2[0] + xd2 * ((double)c2[1] + xd2 * ((double)c2[2] + xd2 * ((double)c2[3] + xd2 * (double)c2[4])));
            double yd = xd + xd * xd2 * pd;
            float ref = tanhf(x);
            if (f2u(y0) != f2u(ref)) { if (f2u(y0) > f2u(ref)) up0++; else dn0++; }
            if (f2u((float)yd) != f2u(ref)) {
                if (f2u((float)yd) > f2u(ref)) upd++; else dnd++;
                int eb = (int)((f2u(ref) >> 23) & 0xff);
                double ulp = ldexp(1.0, eb - 127 - 23);
                double e = fabs((double)ref - yd) / ulp;
                if (e > max_d_ulp) max_d_ulp = e;
            }
            cnt++;
        }
        printf("  [%.3f, %.3f]: s0_miss=%6llu(%.2f%% u=%llu d=%llu) | dbl_miss=%6llu(%.2f%% max_ulp=%.4f)\n",
               xa, xb, up0+dn0, 100.0*(up0+dn0)/cnt, up0, dn0, upd+dnd, 100.0*(upd+dnd)/cnt, max_d_ulp);
    }

    // 3. Test MORE evaluation trees on Interval 2 [0.50, 0.75) (stride 10)!
    printf("\n=== TESTING EXTRA EVALUATION TREES ON INTERVAL 2 [0.50, 0.75) ===\n");
    uint32_t u0 = f2u(0.50f), u1 = f2u(0.75f);
    double c2d[5] = {
        -0.333318194042, 0.133124838944, -0.0528242936393, 0.0186889558993, -0.00415881655001
    };
    float f2[5];
    for (int i = 0; i < 5; i++) f2[i] = (float)c2d[i];

    // Tree candidates:
    uint64_t m[25] = {0};
    uint64_t tot = 0;
    for (uint32_t u = u0; u < u1; u += 10) {
        float x = u2f(u);
        uint32_t ur = f2u(tanhf(x));
        float x2 = x * x;
        float x3 = x * x2;
        float x4 = x2 * x2;
        float x5 = x3 * x2;
        float x6 = x4 * x2;
        float x7 = x5 * x2;
        float x8 = x4 * x4;
        float x9 = x7 * x2;
        float x11 = x9 * x2;
        float y[25];

        // 0: fmaf(x, x2*Horner, x)
        float ph = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, f2[4], f2[3]), f2[2]), f2[1]), f2[0]);
        y[0] = fmaf(x, x2 * ph, x);
        // 1: fmaf(x, fmaf(x2, fmaf(x2, ...), 0), x) -- wait same as x2*ph
        // 1: x + fmaf(x3, c0, fmaf(x5, c1, ...))
        y[1] = x + fmaf(x3, f2[0], fmaf(x5, f2[1], fmaf(x7, f2[2], fmaf(x9, f2[3], x11 * f2[4]))));
        // 2: fmaf(x3, c0, x) + x5*(c1 + x2*(c2 + x2*(c3 + x2*c4)))
        float p1 = fmaf(x2, fmaf(x2, fmaf(x2, f2[4], f2[3]), f2[2]), f2[1]);
        y[2] = fmaf(x5, p1, fmaf(x3, f2[0], x));
        // 3: fmaf(x, fmaf(x2, f2[0], 0) + ...) -> p = fmaf(x2, c0, x4 * p1)
        y[3] = fmaf(x, fmaf(x4, p1, x2 * f2[0]), x);
        // 4: fmaf(x, x2*c0 + x4*c1 + ..., x) via Estrin on x2*P:
        float q1 = fmaf(x2, f2[2], f2[1]);
        float q2 = fmaf(x2, f2[4], f2[3]);
        y[4] = fmaf(x, fmaf(x4, fmaf(x4, q2, q1), x2 * f2[0]), x);
        // 5: x * (1 + x2*c0 + x4*c1 + ...) starting from (1 + x2*c0)!
        y[5] = x * fmaf(x4, fmaf(x4, q2, q1), fmaf(x2, f2[0], 1.0f));
        // 6: fmaf(x, fmaf(x4, q2, q1)*x4, fmaf(x3, f2[0], x))
        y[6] = fmaf(x5, fmaf(x4, q2, q1), fmaf(x3, f2[0], x));
        // 7: ((x + x3*c0) + x5*c1) + x7*c2 + ... (low-to-high!)
        y[7] = fmaf(x11, f2[4], fmaf(x9, f2[3], fmaf(x7, f2[2], fmaf(x5, f2[1], fmaf(x3, f2[0], x)))));
        // 8: fmaf(x, fmaf(x2, f2[0], fmaf(x4, f2[1], fmaf(x6, f2[2], fmaf(x8, f2[3], x8*x2*f2[4])))), x)
        y[8] = fmaf(x, fmaf(x2, f2[0], fmaf(x4, f2[1], fmaf(x6, f2[2], fmaf(x8, f2[3], (x8*x2)*f2[4])))), x);
        // 9: fmaf(x3, fmaf(x2, p1, f2[0]), x) -- same as scheme 1
        // 9: fmaf(x2*p1, x3, fmaf(x3, f2[0], x))
        y[9] = fmaf(x3, x2 * p1, fmaf(x3, f2[0], x));
        // 10: fmaf(x, x2*(c0 + x2*c1) + x6*(c2 + x2*c3 + x4*c4), x)
        y[10] = fmaf(x, fmaf(x6, fmaf(x4, f2[4], fmaf(x2, f2[3], f2[2])), x2 * fmaf(x2, f2[1], f2[0])), x);
        // 11: fmaf(x3, fmaf(x2, f2[1], f2[0]), x) + x7 * fmaf(x4, f2[4], fmaf(x2, f2[3], f2[2]))
        y[11] = fmaf(x7, fmaf(x4, f2[4], fmaf(x2, f2[3], f2[2])), fmaf(x3, fmaf(x2, f2[1], f2[0]), x));
        // 12: fmaf(x3, f2[0], x) + x3 * (x2 * p1)
        y[12] = fmaf(x3, f2[0], x) + x3 * (x2 * p1);
        // 13: x + x * (x2 * c0 + x4 * p1)  (no final fma)
        y[13] = x + x * fmaf(x4, p1, x2 * f2[0]);
        // 14: fmaf(x, fmaf(x2, c0, 1.0f), x5 * p1)
        y[14] = fmaf(x5, p1, x * fmaf(x2, f2[0], 1.0f));
        // 15: fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, x3*f2[4], x3*f2[3]), x3*f2[2]), x3*f2[1]), x3*f2[0]) + x
        y[15] = x + fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, x3*f2[4], x3*f2[3]), x3*f2[2]), x3*f2[1]), x3*f2[0]);
        // 16: Horner in x2 on x*c_k: x + x2*(x*c0 + x2*(x*c1 + ...))
        y[16] = fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, x*f2[4], x*f2[3]), x*f2[2]), x*f2[1]), x*f2[0]), x);
        // 17: fmaf(x, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, f2[4], f2[3]), f2[2]), f2[1]), f2[0]), 0.0f), x) -- wait: fmaf(x2, ph, 0) == x2*ph
        // 17: Estrin on (x + x3*c0) + x4*(x*c1 + x3*c2) + x8*(x*c3 + x3*c4)
        y[17] = fmaf(x8, fmaf(x3, f2[4], x*f2[3]), fmaf(x4, fmaf(x3, f2[2], x*f2[1]), fmaf(x3, f2[0], x)));
        // 18: (1 + x2*c0)*x + ... with Estrin-2 from x: fmaf(x, fmaf(x4, q1 + x4*q2, x2*c0), x) -- same as 4
        // 18: What if x2 = fmaf(x, x, 0)? same. What if x2 is computed, then q = x2*ph, then fmaf(x, q, x) vs fmaf(q, x, x) (identical)
        // 18: No-FMA Estrin: x + x*(x2*(c0 + x2*c1 + x4*(c2 + x2*c3 + x4*c4)))
        y[18] = x + x * (x2 * ((f2[0] + x2 * f2[1]) + x4 * ((f2[2] + x2 * f2[3]) + x4 * f2[4])));
        // 19: fmaf(x2, x*ph, x)
        y[19] = fmaf(x2, x * ph, x);
        // 20: fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, fmaf(x2, c4, c3), c2), c1), c0) * x, x) == 19
        // 20: fmaf(x, x2 * (c0 + x2*(c1 + x2*(c2 + x2*(c3 + x2*c4)))), x) (non-fma inner, fma outer!)
        y[20] = fmaf(x, x2 * (f2[0] + x2 * (f2[1] + x2 * (f2[2] + x2 * (f2[3] + x2 * f2[4])))), x);
        // 21: x3 = fmaf(x, x2, 0); y = fmaf(x3, c0, fmaf(x5, c1, ...)) + x
        y[21] = fmaf(x, x2 * f2[0], x) + x5 * p1;
        // 22: fmaf(x, x2 * f2[0], x) + x * (x4 * p1)
        y[22] = fmaf(x, x4 * p1, fmaf(x, x2 * f2[0], x));
        // 23: fmaf(x, x4 * fmaf(x4, q2, q1), fmaf(x, x2 * f2[0], x))
        y[23] = fmaf(x, x4 * fmaf(x4, q2, q1), fmaf(x, x2 * f2[0], x));
        // 24: x * fmaf(x4, fmaf(x4, q2, q1), fmaf(x2, f2[0], 1.0f)) -- same as 5
        // 24: What if p = x2 * f2[0] + x4 * p1, then y = fmaf(x, p, x) -- same as 3
        // 24: fmaf(x, x2 * fmaf(x2, fmaf(x2, fmaf(x2, f2[4], f2[3]), f2[2]), f2[1]), fmaf(x, x2 * f2[0], x))
        y[24] = fmaf(x, x2 * (x2 * p1), fmaf(x, x2 * f2[0], x));

        for (int k = 0; k < 25; k++) {
            if (f2u(y[k]) != ur) m[k]++;
        }
        tot++;
    }
    for (int k = 0; k < 25; k++) {
        printf("  tree %2d: misses = %6llu / %llu (%.4f%%)\n", k, m[k], tot, 100.0 * m[k] / tot);
    }
    return 0;
}
