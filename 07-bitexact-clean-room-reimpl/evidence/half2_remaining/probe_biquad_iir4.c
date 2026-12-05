#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static uint32_t rng = 0x76543210u;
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

    double a1 = coeffs[3], a2 = coeffs[4];
    float b0 = (float)coeffs[0], b1 = (float)coeffs[1], b2 = (float)coeffs[2];

    /* Precompute exact double -> float all-pole tables:
     * H[k]  = response to w[0] at k = 0,1,2,3: 1, -a1, a1^2 - a2, -a1^3 + 2*a1*a2
     * C1[k] = response to y[-1] at k = 0,1,2,3: -a1, a1^2 - a2, -a1^3 + 2*a1*a2, ...
     * C2[k] = response to y[-2] at k = 0,1,2,3: -a2, a1*a2, -a2*(a1^2 - a2), ...
     * Note: C1[k] == H[k+1], C2[k] == -a2 * H[k]!!
     */
    double hd[5];
    hd[0] = 1.0;
    hd[1] = -a1;
    hd[2] = -a1 * hd[1] - a2 * hd[0];
    hd[3] = -a1 * hd[2] - a2 * hd[1];
    hd[4] = -a1 * hd[3] - a2 * hd[2];
    float H[5], C1[4], C2[4];
    for (int k = 0; k < 5; k++) H[k] = (float)hd[k];
    for (int k = 0; k < 4; k++) { C1[k] = (float)hd[k + 1]; C2[k] = (float)(-a2 * hd[k]); }

    /* Collect 2048 random (x[0..3], d[0..3]) trials */
    const int T = 2048;
    float xs[2048][4] __attribute__((aligned(16)));
    float ds[2048][4];
    float ys[2048][4] __attribute__((aligned(16)));
    float ws[2048][4];
    for (int i = 0; i < T; i++) {
        for (int k = 0; k < 4; k++) { xs[i][k] = randf(); ds[i][k] = randf(); }
        float dtmp[4]; memcpy(dtmp, ds[i], 16);
        vDSP_biquad(st, dtmp, xs[i], 1, ys[i], 1, 4);
        ws[i][0] = (b1 * ds[i][1] + b2 * ds[i][0]) + b0 * xs[i][0];
        ws[i][1] = (b1 * xs[i][0] + b2 * ds[i][1]) + b0 * xs[i][1];
        ws[i][2] = (b1 * xs[i][1] + b2 * xs[i][0]) + b0 * xs[i][2];
        ws[i][3] = (b1 * xs[i][2] + b2 * xs[i][1]) + b0 * xs[i][3];
    }

    /* Check y[1] first! y[1] has ONLY 4 terms: w[1], H[1]*w[0], C2[1]*y[-2], C1[1]*y[-1]!
     * Wait: test ALL possible binary non-FMA trees + recursive doubling on y[1]!
     * Notice recursive doubling:
     *   Step A: U = W + [0, w0, w1, w2] * H[1]  --> U[1] = w[1] + H[1]*w[0]
     *   Step B: V = U + [0, 0, U[0], U[1]] * (a1^2 - a2)? Wait:
     *     (1 - a1 z^-1) -> 1 + (a2 - a1^2) z^-2 + (-a1*a2) z^-3 !!
     *   OR direct Toeplitz 3-step:
     *   Step 1: W1 = W + [0, w0, w1, w2] * H[1]
     *   Step 2: W2 = W1 + [0, 0, w0, w1] * H[2]
     *   Step 3: W3 = W2 + [0, 0, 0, w0] * H[3]
     *   AND where are C2*y[-2] and C1*y[-1] added? Before W1, or after W3?!
     */
    /* Test all 4-term non-FMA orders for y[1]: t0=w1, t1=H1*w0, t2=C2[1]*y-2, t3=C1[1]*y-1 */
    printf("=== 1. Check y[1] (4 terms: 0=w1, 1=H1*w0, 2=C2*y-2, 3=C1*y-1) ===\n");
    for (int a = 0; a < 4; a++)
    for (int b = 0; b < 4; b++) if (b != a)
    for (int c = 0; c < 4; c++) if (c != a && c != b) {
        int d = 6 - a - b - c;
        int d_left = 0, d_bal = 0;
        for (int i = 0; i < T; i++) {
            float t[4] = {ws[i][1], H[1]*ws[i][0], C2[1]*ds[i][2], C1[1]*ds[i][3]};
            if (f2u(((t[a] + t[b]) + t[c]) + t[d]) != f2u(ys[i][1])) d_left++;
            if (f2u((t[a] + t[b]) + (t[c] + t[d])) != f2u(ys[i][1])) d_bal++;
        }
        if (d_left == 0 && a < b) printf("  y[1] EXACT LEFT: ((%d + %d) + %d) + %d\n", a, b, c, d);
        if (d_bal == 0 && a < b && c < d && a < c) printf("  y[1] EXACT BAL : (%d + %d) + (%d + %d)\n", a, b, c, d);
    }

    /* Check if y[1] uses FMA or if y[1] computes y[0] FIRST and uses y[0]!!
     * WAIT A SECOND! What if y[1] = (w[1] + (-a2)*y[-1]) + (-a1)*y[0]? No, we already tested that (2681 diffs)!
     * What if Step A adds y[-2], y[-1] to W FIRST:
     *   T[k] = (W[k] + C2[k]*y[-2]) + C1[k]*y[-1]
     *   Then Toeplitz on W (not T!) or on T?!
     * Wait: if T[0] = y[0], and you add H[1]*T[0] to W[1], you get:
     *   W[1] + H[1]*(W[0] - a2*y[-2] - a1*y[-1]) = W[1] + H[1]*W[0] + a1*a2*y[-2] + a1^2*y[-1] -> missing -a2*y[-1]!
     *   Wait: W[1] - a2*y[-1] + (-a1)*y[0] IS the scalar recurrence!
     *   Check if y[1] = ((w1 + (-a1)*w0) + C2[1]*y-2) + C1[1]*y-1 -> that's LEFT ((0+1)+2)+3 above!
     *   Check ALSO if C1[1] and C2[1] are computed in f32 vs f64, OR if y[1] uses 2-step:
     *   e.g. y[k] = W_step[k] + ... with FMA! Let's test FMA on y[1] too!
     */
    printf("Check y[1] with FMA and alternative state terms:\n");
    {
        /* Test y[1] when y[-1] = y[-2] = 0 FIRST (only w[1] and w[0]!) */
        int d_add = 0, d_fma = 0, d_other = 0;
        for (int i = 0; i < T; i++) {
            float dtmp[4] = {ds[i][0], ds[i][1], 0, 0};
            float ytmp[4] __attribute__((aligned(16)));
            vDSP_biquad(st, dtmp, xs[i], 1, ytmp, 1, 4);
            if (f2u(ws[i][1] + H[1] * ws[i][0]) != f2u(ytmp[1])) d_add++;
            if (f2u(fmaf(H[1], ws[i][0], ws[i][1])) != f2u(ytmp[1])) d_fma++;
        }
        printf("  y[1] (y-1=y-2=0): w1 + H1*w0 = %d, fma(H1,w0,w1) = %d\n", d_add, d_fma);

        /* Test y[2] and y[3] when y[-1] = y[-2] = 0! */
        int d2_a=0, d2_b=0, d2_c=0, d2_rd=0;
        int d3_a=0, d3_b=0, d3_c=0, d3_rd1=0, d3_rd2=0, d3_rd3=0;
        float r2_coeff = (float)(a1*a1 - a2); /* = H[2] */
        float r3_coeff = (float)(-a1*a2);
        for (int i = 0; i < T; i++) {
            float dtmp[4] = {ds[i][0], ds[i][1], 0, 0};
            float ytmp[4] __attribute__((aligned(16)));
            vDSP_biquad(st, dtmp, xs[i], 1, ytmp, 1, 4);
            float w0 = ws[i][0], w1 = ws[i][1], w2 = ws[i][2], w3 = ws[i][3];
            /* Direct Toeplitz for y[2]: w2, H1*w1, H2*w0 */
            if (f2u((w2 + H[1]*w1) + H[2]*w0) != f2u(ytmp[2])) d2_a++;
            if (f2u((w2 + H[2]*w0) + H[1]*w1) != f2u(ytmp[2])) d2_b++;
            if (f2u(w2 + (H[1]*w1 + H[2]*w0)) != f2u(ytmp[2])) d2_c++;
            /* Recursive doubling for y[2]:
             * u[k] = w[k] + (-a1)*w[k-1] -> u0=w0, u1=w1-a1*w0, u2=w2-a1*w1, u3=w3-a1*w2
             * Wait: y2 = u2 + (a1^2 - a2)*u0? Wait u2 + (a1^2-a2)*w0 = w2 - a1*w1 + (a1^2-a2)*w0 == d2_a!
             * What about u2 + (-a2)*w0 + (-a1)*u1? */
            float u0 = w0, u1 = w1 + H[1]*w0, u2 = w2 + H[1]*w1, u3 = w3 + H[1]*w2;
            if (f2u((w2 + (-((float)a2))*w0) + H[1]*u1) != f2u(ytmp[2])) d2_rd++;

            /* Direct Toeplitz for y[3]: w3, H1*w2, H2*w1, H3*w0 */
            if (f2u(((w3 + H[1]*w2) + H[2]*w1) + H[3]*w0) != f2u(ytmp[3])) d3_a++;
            if (f2u((w3 + H[1]*w2) + (H[2]*w1 + H[3]*w0)) != f2u(ytmp[3])) d3_b++;
            if (f2u(((w3 + H[3]*w0) + H[2]*w1) + H[1]*w2) != f2u(ytmp[3])) d3_c++;
            /* Recursive doubling for y[3]:
             * Step 1: u[k] = w[k] + (-a1)*w[k-1]  (kills z^-1, leaves 1 - (a1^2-a2)z^-2 + a1*a2 z^-3)
             * Step 2: y[3] = u[3] + (a1^2 - a2)*u[1] + (-a1*a2)*u[0] !!
             * CHECK ALGEBRA: u3 + (a1^2-a2)*u1 - a1*a2*u0
             *   = (w3 - a1*w2) + (a1^2-a2)*(w1 - a1*w0) - a1*a2*w0
             *   = w3 - a1*w2 + (a1^2-a2)*w1 + (-a1^3 + a1*a2 - a1*a2)*w0 -> WAIT: +2*a1*a2*w0 needs +a1*a2*u0!
             *   CHECK: (1 - a1 z^-1)*(1 + a1 z^-1 + a2 z^-2) = 1 + (a2 - a1^2) z^-2 - a1*a2 z^-3!
             *   So 1/(1 + a1 z^-1 + a2 z^-2) = (1 - a1 z^-1) / (1 + (a2 - a1^2) z^-2 - a1*a2 z^-3)
             *   = (1 - a1 z^-1) * (1 + (a1^2 - a2) z^-2 + a1*a2 z^-3 + ...) !!
             *   SIGN IS +a1*a2*u0! */
            float pos_a1a2 = (float)(a1 * a2);
            if (f2u((u3 + r2_coeff * u1) + pos_a1a2 * u0) != f2u(ytmp[3])) d3_rd1++;
            if (f2u((u3 + pos_a1a2 * u0) + r2_coeff * u1) != f2u(ytmp[3])) d3_rd2++;
            if (f2u(u3 + (r2_coeff * u1 + pos_a1a2 * u0)) != f2u(ytmp[3])) d3_rd3++;
        }
        printf("  y[2] (y-1=y-2=0): (w2+H1w1)+H2w0=%d  (w2+H2w0)+H1w1=%d  w2+(H1w1+H2w0)=%d  rd=%d\n",
               d2_a, d2_b, d2_c, d2_rd);
        printf("  y[3] (y-1=y-2=0): left=%d  bal=%d  rev=%d  rd1=%d  rd2=%d  rd3=%d\n",
               d3_a, d3_b, d3_c, d3_rd1, d3_rd2, d3_rd3);
    }

    vDSP_biquad_DestroySetup(st);
    return 0;
}
