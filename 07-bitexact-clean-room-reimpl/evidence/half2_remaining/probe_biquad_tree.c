#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static uint32_t rng = 0x11223344u;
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

    /* Extract exact 8x4 impulse matrix M[8][4] from oracle (all = (float)double_exact) */
    /* k=0: x[-2], 1: x[-1], 2: y[-2], 3: y[-1], 4: x[0], 5: x[1], 6: x[2], 7: x[3] */
    float M[8][4];
    for (int k = 0; k < 8; k++) {
        float d[4] = {0}, x[4] __attribute__((aligned(16))) = {0}, y[4] __attribute__((aligned(16))) = {0};
        if (k < 4) d[k] = 1.0f; else x[k - 4] = 1.0f;
        vDSP_biquad(st, d, x, 1, y, 1, 4);
        for (int n = 0; n < 4; n++) M[k][n] = y[n];
    }

    const int T = 1024;
    float xs[1024][4] __attribute__((aligned(16)));
    float ds[1024][4];
    float ys[1024][4] __attribute__((aligned(16)));
    for (int i = 0; i < T; i++) {
        for (int k = 0; k < 4; k++) { xs[i][k] = randf(); ds[i][k] = randf(); }
        float dtmp[4]; memcpy(dtmp, ds[i], 16);
        vDSP_biquad(st, dtmp, xs[i], 1, ys[i], 1, 4);
    }

    /* 1. For y[0], test ALL binary trees of the 5 products p[0..4] (NO FMA!):
     *    p0 = b0*x0, p1 = b1*x-1, p2 = b2*x-2, p3 = -a1*y-1, p4 = -a2*y-2
     *    Remember (p1 + p2) + p0 == 0 when p3=p4=0!
     *    Test:
     *    T0: (((p1 + p2) + p0) + p3) + p4
     *    T1: (((p1 + p2) + p0) + p4) + p3
     *    T2: ((p1 + p2) + p0) + (p3 + p4)
     *    T3: ((p1 + p2) + (p3 + p4)) + p0
     *    T4: (((p1 + p2) + p3) + p4) + p0
     *    T5: (((p1 + p2) + p4) + p3) + p0
     *    T6: ((p1 + p3) + (p2 + p4)) + p0  (Wait: TDF-II?!)
     *    T7: ((p3 + p4) + (p1 + p2)) + p0  (same as T3)
     *    T8: p0 + (p1 + (p2 + (p3 + p4)))
     */
    float b0 = (float)coeffs[0], b1 = (float)coeffs[1], b2 = (float)coeffs[2];
    float na1 = -(float)coeffs[3], na2 = -(float)coeffs[4];
    int dt[10] = {0};
    for (int i = 0; i < T; i++) {
        float p0 = b0 * xs[i][0], p1 = b1 * ds[i][1], p2 = b2 * ds[i][0];
        float p3 = na1 * ds[i][3], p4 = na2 * ds[i][2];
        uint32_t ref = f2u(ys[i][0]);
        if (f2u((((p1 + p2) + p0) + p3) + p4) != ref) dt[0]++;
        if (f2u((((p1 + p2) + p0) + p4) + p3) != ref) dt[1]++;
        if (f2u(((p1 + p2) + p0) + (p3 + p4)) != ref) dt[2]++;
        if (f2u(((p1 + p2) + (p3 + p4)) + p0) != ref) dt[3]++;
        if (f2u((((p1 + p2) + p3) + p4) + p0) != ref) dt[4]++;
        if (f2u((((p1 + p2) + p4) + p3) + p0) != ref) dt[5]++;
        if (f2u(((p1 + p3) + (p2 + p4)) + p0) != ref) dt[6]++;
        if (f2u((((p3 + p4) + p1) + p2) + p0) != ref) dt[7]++;
        if (f2u((((p3 + p4) + p2) + p1) + p0) != ref) dt[8]++;
        if (f2u((p0 + p3) + ((p1 + p2) + p4)) != ref) dt[9]++;
    }
    printf("1. y[0] non-FMA trees (N=%d):\n", T);
    for (int k = 0; k < 10; k++) printf("  T%d: diffs=%d\n", k, dt[k]);

    /* 2. Check y[1], y[2], y[3] for:
     *    Hypothesis 1 (Vector Matrix-Vec of 8 inputs, NO FMA):
     *      Each term t[k] = input[k] * M[k][n] (precomputed 4-float vector!), summed in a binary tree!
     *    Hypothesis 2 (FIR vector first, then 4-sample all-pole IIR lookahead, NO FMA):
     *      w[n] = (b1*x[n-1] + b2*x[n-2]) + b0*x[n]
     *      y[n] = w[n] + h1*w[n-1] + ... + c1[n]*y[-1] + c2[n]*y[-2]
     *    WAIT: We can DISTINGUISH Hypothesis 1 vs Hypothesis 2 in ONE line!
     *    Set ONLY x[-1] and x[-2] non-zero (x[0..3]=0, y[-1]=y[-2]=0) and check y[1]!
     *    In Hyp 1: y[1] = M[1][1]*x[-1] + M[0][1]*x[-2] (2 products + 1 add -> EXACT vs single add!).
     *    In Hyp 2: w[0] = b1*x[-1] + b2*x[-2], w[1] = b2*x[-1], y[1] = w[1] + h1*w[0] (different rounding!!).
     */
    int d_hyp1_y1 = 0, d_hyp2_y1 = 0, d_hyp1_y2 = 0, d_hyp1_y3 = 0;
    float h1 = -(float)coeffs[3];
    for (int i = 0; i < T; i++) {
        float dtmp[4] = {ds[i][0], ds[i][1], 0, 0};
        float xtmp[4] __attribute__((aligned(16))) = {0, 0, 0, 0};
        float ytmp[4] __attribute__((aligned(16)));
        vDSP_biquad(st, dtmp, xtmp, 1, ytmp, 1, 4);
        float p_h1_y1 = M[1][1] * ds[i][1] + M[0][1] * ds[i][0];
        float p_h1_y2 = M[1][2] * ds[i][1] + M[0][2] * ds[i][0];
        float p_h1_y3 = M[1][3] * ds[i][1] + M[0][3] * ds[i][0];
        float w0 = b1 * ds[i][1] + b2 * ds[i][0];
        float w1 = b2 * ds[i][1];
        float p_h2_y1 = w1 + h1 * w0;
        if (f2u(p_h1_y1) != f2u(ytmp[1])) d_hyp1_y1++;
        if (f2u(p_h2_y1) != f2u(ytmp[1])) d_hyp2_y1++;
        if (f2u(p_h1_y2) != f2u(ytmp[2])) d_hyp1_y2++;
        if (f2u(p_h1_y3) != f2u(ytmp[3])) d_hyp1_y3++;
    }
    printf("\n2. Distinguish Direct 8-vec lookahead (Hyp1) vs FIR-then-IIR (Hyp2) on x[-1],x[-2] only:\n");
    printf("  Hyp1 (direct M*v): y1=%d  y2=%d  y3=%d\n", d_hyp1_y1, d_hyp1_y2, d_hyp1_y3);
    printf("  Hyp2 (FIR->IIR)  : y1=%d\n", d_hyp2_y1);

    /* Also check x[0], x[1], x[2], x[3] ONLY (d = {0,0,0,0}) for y[1], y[2], y[3]! */
    printf("\n3. Check x[0..3] only (d=0) on y[1..3]:\n");
    int d_x01_add = 0, d_x01_fma01 = 0, d_x01_fma10 = 0;
    int d_x012_a = 0, d_x012_b = 0, d_x012_c = 0;
    for (int i = 0; i < T; i++) {
        float dtmp[4] = {0, 0, 0, 0};
        float ytmp[4] __attribute__((aligned(16)));
        vDSP_biquad(st, dtmp, xs[i], 1, ytmp, 1, 4);
        /* y[1] depends ONLY on x[0] and x[1]: M[4][1]*x[0] + M[5][1]*x[1] */
        float q0 = M[4][1] * xs[i][0], q1 = M[5][1] * xs[i][1];
        if (f2u(q0 + q1) != f2u(ytmp[1])) d_x01_add++;
        if (f2u(fmaf(M[4][1], xs[i][0], q1)) != f2u(ytmp[1])) d_x01_fma01++;
        if (f2u(fmaf(M[5][1], xs[i][1], q0)) != f2u(ytmp[1])) d_x01_fma10++;

        /* y[2] depends ONLY on x[0], x[1], x[2] */
        float r0 = M[4][2] * xs[i][0], r1 = M[5][2] * xs[i][1], r2 = M[6][2] * xs[i][2];
        if (f2u((r0 + r1) + r2) != f2u(ytmp[2])) d_x012_a++;
        if (f2u((r1 + r2) + r0) != f2u(ytmp[2])) d_x012_b++;
        if (f2u((r0 + r2) + r1) != f2u(ytmp[2])) d_x012_c++;
    }
    printf("  y[1] (x0,x1): add=%d fma01=%d fma10=%d\n", d_x01_add, d_x01_fma01, d_x01_fma10);
    printf("  y[2] (x0,x1,x2): (r0+r1)+r2=%d  (r1+r2)+r0=%d  (r0+r2)+r1=%d\n", d_x012_a, d_x012_b, d_x012_c);

    vDSP_biquad_DestroySetup(st);
    return 0;
}
