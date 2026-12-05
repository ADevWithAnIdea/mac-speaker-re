#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static uint32_t rng = 0x5555aaaaU;
static float randf(void) {
    uint32_t x = rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng = x;
    return ((float)(int32_t)x) * 0x1.0p-31f;
}

int main(void) {
    double coeffs[5] = {
        0.131106439916626,  0.262212879833252,  0.131106439916626, -0.747789178258504,  0.272214937925007
    };
    vDSP_biquad_Setup st = vDSP_biquad_CreateSetup(coeffs, 1);

    /* 1. Probe unit impulses on each of the 8 inputs to read out exact precomputed table values! */
    printf("=== 1. Unit impulse readout of N=4 block ===\n");
    const char *names[8] = {"x[-2]", "x[-1]", "y[-2]", "y[-1]", "x[0] ", "x[1] ", "x[2] ", "x[3] "};
    double b0=coeffs[0], b1=coeffs[1], b2=coeffs[2], a1=coeffs[3], a2=coeffs[4];
    double ref_tbl[8][4];
    for (int k = 0; k < 8; k++) {
        float d[4] = {0}, x[4] __attribute__((aligned(16))) = {0}, y[4] __attribute__((aligned(16))) = {0};
        if (k < 4) d[k] = 1.0f; else x[k - 4] = 1.0f;
        vDSP_biquad(st, d, x, 1, y, 1, 4);

        /* Compute exact double DF-I response for comparison */
        double xd[6] = {0}, yd[6] = {0};
        if (k == 0) xd[0] = 1.0;
        if (k == 1) xd[1] = 1.0;
        if (k == 2) yd[0] = 1.0;
        if (k == 3) yd[1] = 1.0;
        if (k >= 4) xd[k - 2] = 1.0;
        for (int n = 0; n < 4; n++) {
            yd[n + 2] = b0*xd[n+2] + b1*xd[n+1] + b2*xd[n] - a1*yd[n+1] - a2*yd[n];
            ref_tbl[k][n] = yd[n + 2];
        }
        printf("  %s -> ", names[k]);
        for (int n = 0; n < 4; n++) {
            float rf = (float)ref_tbl[k][n];
            int ud = (int)f2u(y[n]) - (int)f2u(rf);
            printf("y[%d]=0x%08x(vs_f64:%+d) ", n, f2u(y[n]), ud);
        }
        printf("\n");
    }

    /* 2. Check if y[0] in N=4 equals scalar N=1! */
    printf("\n=== 2. Check y[0..3] in N=4 on 1024 random inputs ===\n");
    const int T = 1024;
    float xs[1024][4] __attribute__((aligned(16)));
    float ds[1024][4];
    float ys[1024][4] __attribute__((aligned(16)));
    float yn1[1024];
    for (int i = 0; i < T; i++) {
        for (int k = 0; k < 4; k++) { xs[i][k] = randf(); ds[i][k] = randf(); }
        float dtmp[4];
        memcpy(dtmp, ds[i], 16);
        vDSP_biquad(st, dtmp, xs[i], 1, ys[i], 1, 4);
        memcpy(dtmp, ds[i], 16);
        vDSP_biquad(st, dtmp, xs[i], 1, &yn1[i], 1, 1);
    }

    int d_y0_vs_n1 = 0;
    for (int i = 0; i < T; i++) if (f2u(ys[i][0]) != f2u(yn1[i])) d_y0_vs_n1++;
    printf("  y[0] (in N=4) vs N=1 scalar: diffs = %d / %d\n", d_y0_vs_n1, T);

    /* Extract exact float32 impulse matrix M[8][4] from oracle (all 0 ulp vs f64? Let's see!) */
    float M[8][4];
    for (int k = 0; k < 8; k++) {
        float d[4] = {0}, x[4] __attribute__((aligned(16))) = {0}, y[4] __attribute__((aligned(16))) = {0};
        if (k < 4) d[k] = 1.0f; else x[k - 4] = 1.0f;
        vDSP_biquad(st, d, x, 1, y, 1, 4);
        for (int n = 0; n < 4; n++) M[k][n] = y[n];
    }

    /* Test hypothesis A: FIR w[n] = fmaf(b2, x[n-2], fmaf(b1, x[n-1], b0*x[n])) then all-pole IIR lookahead! */
    float fb0 = (float)b0, fb1 = (float)b1, fb2 = (float)b2, fa1 = (float)a1, fa2 = (float)a2;
    /* All-pole impulse response in double -> float */
    double hd[4] = {1.0, -a1, a1*a1 - a2, -a1*a1*a1 + 2.0*a1*a2};
    double c1d[4], c2d[4];
    c1d[0] = -a1; c2d[0] = -a2;
    c1d[1] = -a1*c1d[0] - a2; c2d[1] = -a1*c2d[0];
    for (int n = 2; n < 4; n++) {
        c1d[n] = -a1*c1d[n-1] - a2*c1d[n-2];
        c2d[n] = -a1*c2d[n-1] - a2*c2d[n-2];
    }
    float fh[4], fc1[4], fc2[4];
    for (int n = 0; n < 4; n++) { fh[n]=(float)hd[n]; fc1[n]=(float)c1d[n]; fc2[n]=(float)c2d[n]; }

    /* Check y[0] specifically for ALL 120 FMA chains of the 5 inputs {x0, x-1, x-2, y-1, y-2}! */
    printf("\nCheck y[0] in N=4 across all 120 FMA chains of (x0, x-1, x-2, y-1, y-2):\n");
    float c5[5] = {fb0, fb1, fb2, -fa1, -fa2};
    for (int a = 0; a < 5; a++)
    for (int b = 0; b < 5; b++) if (b != a)
    for (int c_ = 0; c_ < 5; c_++) if (c_ != a && c_ != b)
    for (int d_ = 0; d_ < 5; d_++) if (d_ != a && d_ != b && d_ != c_) {
        int e = 10 - a - b - c_ - d_;
        int diffs = 0;
        for (int i = 0; i < T; i++) {
            float v[5] = {xs[i][0], ds[i][1], ds[i][0], ds[i][3], ds[i][2]};
            float acc = c5[a] * v[a];
            acc = fmaf(c5[b], v[b], acc);
            acc = fmaf(c5[c_], v[c_], acc);
            acc = fmaf(c5[d_], v[d_], acc);
            acc = fmaf(c5[e], v[e], acc);
            if (f2u(acc) != f2u(ys[i][0])) diffs++;
        }
        if (diffs == 0) printf("  y[0] EXACT FMA CHAIN: (%d,%d,%d,%d,%d)\n", a, b, c_, d_, e);
    }

    /* Check y[0] for 2+3 trees (e.g., FIR + IIR!): (b0*x0 + b1*x-1 + b2*x-2) + (-a1*y-1 - a2*y-2)! */
    for (int a = 0; a < 5; a++)
    for (int b = 0; b < 5; b++) if (b != a)
    for (int c_ = 0; c_ < 5; c_++) if (c_ != a && c_ != b)
    for (int d_ = 0; d_ < 5; d_++) if (d_ != a && d_ != b && d_ != c_) {
        int e = 10 - a - b - c_ - d_;
        int diffs = 0;
        for (int i = 0; i < T; i++) {
            float v[5] = {xs[i][0], ds[i][1], ds[i][0], ds[i][3], ds[i][2]};
            float A = fmaf(c5[b], v[b], c5[a] * v[a]);
            float B = fmaf(c5[e], v[e], fmaf(c5[d_], v[d_], c5[c_] * v[c_]));
            if (f2u(A + B) != f2u(ys[i][0])) diffs++;
        }
        if (diffs == 0) printf("  y[0] EXACT 2+3 TREE: (%d,%d) + (%d,%d,%d)\n", a, b, c_, d_, e);
    }

    /* Check y[0] for FIR-then-IIR: w0 = fmaf(b2, x-2, fmaf(b1, x-1, b0*x0)), y0 = fmaf(-a2, y-2, fmaf(-a1, y-1, w0)) */
    /* Wait: that's FMA chain (0,1,2,3,4)! Let's also check if y[0..3] uses NON-FMA or TDF-II! */
    {
        int d_nofma = 0;
        for (int i = 0; i < T; i++) {
            float w = (fb0 * xs[i][0] + fb1 * ds[i][1]) + fb2 * ds[i][0];
            float y0 = (w - fa1 * ds[i][3]) - fa2 * ds[i][2];
            if (f2u(y0) != f2u(ys[i][0])) d_nofma++;
        }
        printf("  y[0] no-FMA diffs = %d / %d\n", d_nofma, T);
    }

    /* Check y[0] when ONLY x0, x-1, x-2 are non-zero (y-1 = y-2 = 0) AND when ONLY y-1, y-2 are non-zero! */
    printf("\nIsolate y[0..3] FIR part (y-1=y-2=0) and IIR part (x=0):\n");
    {
        int d_fir_chain[6] = {0}; /* 6 perms of (0,1,2) for y[0] */
        int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
        int d_fir_nofma = 0;
        for (int i = 0; i < T; i++) {
            float d[4] = {ds[i][0], ds[i][1], 0, 0};
            float y[4] __attribute__((aligned(16)));
            vDSP_biquad(st, d, xs[i], 1, y, 1, 4);
            float v[3] = {xs[i][0], ds[i][1], ds[i][0]};
            for (int pi = 0; pi < 6; pi++) {
                int a = perms[pi][0], b = perms[pi][1], cc = perms[pi][2];
                float acc = fmaf(c5[cc], v[cc], fmaf(c5[b], v[b], c5[a] * v[a]));
                if (f2u(acc) != f2u(y[0])) d_fir_chain[pi]++;
            }
            if (f2u((fb0*xs[i][0] + fb1*ds[i][1]) + fb2*ds[i][0]) != f2u(y[0])) d_fir_nofma++;
        }
        for (int pi = 0; pi < 6; pi++)
            printf("  FIR y[0] perm (%d,%d,%d): diffs=%d\n", perms[pi][0], perms[pi][1], perms[pi][2], d_fir_chain[pi]);
        printf("  FIR y[0] no-fma: diffs=%d\n", d_fir_nofma);
    }

    vDSP_biquad_DestroySetup(st);
    return 0;
}
