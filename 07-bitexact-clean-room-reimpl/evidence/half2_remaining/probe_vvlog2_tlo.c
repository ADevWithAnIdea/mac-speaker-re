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

    /* Measure vv2(m) - log2(m) vs (rp + fmaf(r5, c5, T)) around c = 1.125, 1.250, 1.375, 0.75, 0.8125, 0.875, 0.9375!
     * Specifically:
     * 1) For c = 1.125, find where vv2(m) - T jumps! And check exact difference near m = 1.125! */
    printf("Around c = 1.125 (0x3f900000):\n");
    float c = 1.125f, invc = (float)(1.0/1.125), T = (float)log2(1.125);
    for (int k = -10; k <= 10; k++) {
        uint32_t u = 0x3f900000u + k * 1000;
        float m = u2f(u), y;
        int one = 1;
        vvlog2f(&y, &m, &one);
        float r = (m - c) * invc;
        float r2 = r * r, r5 = (r2 * r2) * r;
        float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
        float pred = r * p03 + fmaf(r5, c5, T);
        printf("  0x%08x (m=%.7f): vv2=0x%08x pred=0x%08x (diff=%+d) | vv2-ex=%+10.3e pred-ex=%+10.3e\n",
               u, m, f2u(y), f2u(pred), (int)f2u(y) - (int)f2u(pred),
               (double)y - log2((double)m), (double)pred - log2((double)m));
    }

    /* 2) Measure the EXACT effective center c_eff (where r5*c5 == 0 -> jump points symmetric around c_eff!)
     *    and effective T_eff for Bin 6 (1.125), Bin 7 (1.250), Bin 8 (1.375), Bin 0 (0.71)!!
     *    Wait: at m = 1.125, T = 0x3e2e00d2 = 0.1699250042 (log2(1.125) = 0.1699250014, err = +2.802e-9).
     *    Check avg(vv2 - pred) on [0x3f8f0000, 0x3f910000] (around 1.125) for each bin! */
    uint32_t centers[9] = {
        0x3f300000u, 0x3f400000u, 0x3f500000u, 0x3f600000u, 0x3f700000u,
        0x3f800000u, 0x3f900000u, 0x3fa00000u, 0x3fb00000u
    };
    uint32_t probes[9] = {
        0x3f360000u, 0x3f400000u, 0x3f500000u, 0x3f600000u, 0x3f700000u,
        0x3f800000u, 0x3f900000u, 0x3fa00000u, 0x3fb00000u
    };
    printf("\nAverage (vv2 - pred) over 4096 floats around each center:\n");
    float xs[4096], ys[4096];
    int n = 4096;
    for (int bi = 0; bi < 9; bi++) {
        float cb = u2f(centers[bi]);
        float invcb = (float)(1.0 / (double)cb);
        float Tb = (float)log2((double)cb);
        for (int i = 0; i < n; i++) xs[i] = u2f(probes[bi] + i);
        vvlog2f(ys, xs, &n);
        double s_vp = 0, s_ve = 0, s_pe = 0;
        for (int i = 0; i < n; i++) {
            float m = xs[i];
            float r = (m - cb) * invcb;
            float r2 = r * r, r5 = (r2 * r2) * r;
            float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
            float pred = r * p03 + fmaf(r5, c5, Tb);
            double ex = log2((double)m);
            s_vp += (double)ys[i] - (double)pred;
            s_ve += (double)ys[i] - ex;
            s_pe += (double)pred - ex;
        }
        printf("  Bin %d (c=%.4f): avg(vv2-pred)=%+10.3e  avg(vv2-ex)=%+10.3e  avg(pred-ex)=%+10.3e  (T_exact-Tb=%+10.3e)\n",
               bi, cb, s_vp/n, s_ve/n, s_pe/n, log2((double)cb) - (double)Tb);
    }

    /* 3) WAIT A SECOND! Check Bin 0 [0x3f3504f4, 0x3f380000): what if its center is c = 0.7071... or c = 0.75?! */
    printf("\nCheck Bin 0 (0x3f360000) with c = 0.75 (Bin 1) vs c = 0.6875 vs c = 0.71875:\n");
    float cs0[3] = {0.6875f, 0.71875f, 0.75f};
    for (int ci = 0; ci < 3; ci++) {
        float cb = cs0[ci], invcb = (float)(1.0/cb), Tb = (float)log2((double)cb);
        for (int i = 0; i < n; i++) xs[i] = u2f(0x3f360000u + i);
        vvlog2f(ys, xs, &n);
        double s_vp = 0;
        int d = 0;
        for (int i = 0; i < n; i++) {
            float m = xs[i];
            float r = (m - cb) * invcb;
            float r2 = r * r, r5 = (r2 * r2) * r;
            float p03 = fmaf(r2, fmaf(r, c4, c3), fmaf(r, c2, c1));
            float pred = r * p03 + fmaf(r5, c5, Tb);
            s_vp += (double)ys[i] - (double)pred;
            if (f2u(pred) != f2u(ys[i])) d++;
        }
        printf("  c=%.5f: diffs=%d/%d  avg(vv2-pred)=%+10.3e\n", cb, d, n, s_vp/n);
    }
    return 0;
}
