/* Crack EXACT 0-ULP (b0, b1, b2, a1, a2) of lp_g using the 15-point cryptographic DC fingerprint
 * across bs = 1, 4, 8 and g = -12, -6, -3, 0, +3.5, +6, +12 dB!
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { float b0, b1, b2, a1, a2, H[8], C1[8], C2[8]; } FastBq;
static void fastbq_init(FastBq *q, float b0, float b1, float b2, float a1, float a2) {
    q->b0 = b0; q->b1 = b1; q->b2 = b2; q->a1 = a1; q->a2 = a2;
    double bd0 = b0, bd1 = b1, bd2 = b2, ad1 = a1, ad2 = a2, z1 = 0, z2 = 0;
    for (int k = 0; k < 8; k++) {
        double x = (k == 0) ? 1.0 : 0.0;
        double y = bd0*x + z1; z1 = bd1*x - ad1*y + z2; z2 = bd2*x - ad2*y;
        q->H[k] = (float)y;
    }
    z1 = 1; z2 = 0;
    for (int k = 0; k < 8; k++) { double y = z1; z1 = -ad1*y + z2; z2 = -ad2*y; q->C1[k] = (float)y; }
    z1 = 0; z2 = 1;
    for (int k = 0; k < 8; k++) { double y = z1; z1 = -ad1*y + z2; z2 = -ad2*y; q->C2[k] = (float)y; }
}

static float dc_bs1(float b0, float b1, float b2, float a1, float a2, float g) {
    float z1 = g * (1.0f - b0), z2 = g * (b2 - a2), y = g;
    for (int it = 0; it < 20000; it++) {
        y  = fmaf(b0, g, z1);
        z1 = fmaf(-a1, y, fmaf(b1, g, z2));
        z2 = fmaf(b2, g, -a2 * y);
    }
    return y;
}

static float dc_bs48(const FastBq *q, int bs, float g) {
    float z1 = g * (1.0f - q->b0), z2 = g * (q->b2 - q->a2);
    float x[8] = {g,g,g,g,g,g,g,g}, y[8];
    int n_it = 20000 / bs;
    for (int it = 0; it < n_it; it++) {
        if (bs == 8) {
            for (int k = 0; k < 4; k++) {
                float acc = q->H[k]*x[0];
                for (int j = 1; j <= k; j++) acc = fmaf(q->H[k-j], x[j], acc);
                y[k] = fmaf(q->C2[k], z2, fmaf(q->C1[k], z1, acc));
            }
            for (int k = 4; k < 8; k++) {
                float A = fmaf(q->C1[k], z1, fmaf(q->H[k-3], x[3], fmaf(q->H[k-2], x[2], fmaf(q->H[k-1], x[1], q->H[k]*x[0]))));
                float B = fmaf(q->C2[k], z2, q->H[k-4]*x[4]);
                for (int j = 5; j <= k; j++) B = fmaf(q->H[k-j], x[j], B);
                y[k] = A + B;
            }
            z1 = fmaf(-q->a1, y[7], fmaf(-q->a2, y[6], fmaf(q->b1, x[7], q->b2*x[6])));
            z2 = fmaf(-q->a2, y[7], q->b2*x[7]);
        } else {
            for (int k = 0; k < 4; k++) {
                float acc = q->H[k]*x[0];
                for (int j = 1; j <= k; j++) acc = fmaf(q->H[k-j], x[j], acc);
                y[k] = fmaf(q->C2[k], z2, fmaf(q->C1[k], z1, acc));
            }
            z1 = fmaf(-q->a1, y[3], fmaf(-q->a2, y[2], fmaf(q->b1, x[3], q->b2*x[2])));
            z2 = fmaf(-q->a2, y[3], q->b2*x[3]);
        }
    }
    return y[bs - 1];
}

int main(void) {
    /* Exact Oracle fingerprint across 7 gains! */
    const float g[7] = {
        powf(10.0f, -12.0f/20.0f), powf(10.0f, -6.0f/20.0f), powf(10.0f, -3.0f/20.0f),
        1.0f,
        powf(10.0f,  +3.5f/20.0f), powf(10.0f, +6.0f/20.0f), powf(10.0f, +12.0f/20.0f)
    };
    const double t1[7] = { 0.2508160, -1, -1, 1.0000000, 1.4910938, 2.0030399, 4.0103025 };
    const double t4[7] = { 0.2521694, 0.5028938, 0.7101712, 1.0040141, 1.5014398, 2.0021335, 3.9944938 };
    const double t8[7] = { 0.2542073, 0.5079386, 0.7135081, 1.0136606, 1.5047756, 2.0229248, 4.0079216 };

    /* Wait: first check Q=0.651, Q=0.642, and WIDE on ALL 7 gains! */
    struct { const char *n; float b0, a1, a2; } cands[3];
    double K = tan(M_PI * 20.0 / 48000.0);
    double d1 = 1 + K/0.651 + K*K, d2 = 1 + K/0.642 + K*K;
    cands[0] = (typeof(cands[0])){"Q=0.651", (float)(K*K/d1), (float)(2*(K*K-1)/d1), (float)((1-K/0.651+K*K)/d1)};
    cands[1] = (typeof(cands[1])){"Q=0.642", (float)(K*K/d2), (float)(2*(K*K-1)/d2), (float)((1-K/0.642+K*K)/d2)};
    cands[2] = (typeof(cands[2])){"WIDE#1",  1.709999992e-6f, -1.995981812f, 0.995988607f};
    for (int ci = 0; ci < 3; ci++) {
        FastBq fb; fastbq_init(&fb, cands[ci].b0, 2*cands[ci].b0, cands[ci].b0, cands[ci].a1, cands[ci].a2);
        double e1=0, e4=0, e8=0;
        printf("=== %s (b0=%.8e a1=%.9f a2=%.9f) ===\n", cands[ci].n, cands[ci].b0, cands[ci].a1, cands[ci].a2);
        for (int j = 0; j < 7; j++) {
            float y1 = dc_bs1(fb.b0, fb.b1, fb.b2, fb.a1, fb.a2, g[j]);
            float y4 = dc_bs48(&fb, 4, g[j]);
            float y8 = dc_bs48(&fb, 8, g[j]);
            if (t1[j] > 0) e1 += fabs(y1 - t1[j]);
            e4 += fabs(y4 - t4[j]); e8 += fabs(y8 - t8[j]);
            printf("  g[%d]=%.4f: bs1=%.6f(%.6f) bs4=%.6f(%.6f) bs8=%.6f(%.6f)\n",
                   j, g[j], y1, t1[j], y4, t4[j], y8, t8[j]);
        }
        printf("  SUM_ERR: e1=%.6f e4=%.6f e8=%.6f tot=%.6f\n", e1, e4, e8, e1+e4+e8);
    }

    /* Now scan ALL (a1, a2) with sum = 113..115 * 2^-24 and Q in [0.640..0.665] using ultra-fast bs1(1.496236) filter! */
    printf("\n=== Scanning full (a1, a2, b0) space against ALL 18 DC points (bs1 + bs4 + bs8)! ===\n");
    double best_tot = 1e9;
    for (float a1 = -1.996100f; a1 <= -1.995860f; a1 += ldexpf(1.0f, -23)) {
        for (int ksum = 113; ksum <= 115; ksum++) {
            float a2 = (float)(-1.0 - (double)a1 + ksum * ldexp(1.0, -24));
            if (fabs((1.0 + (double)a1 + (double)a2) * 16777216.0 - ksum) > 0.01) continue;
            double sum_a = 1.0 + (double)a1 + (double)a2;
            double Q = sqrt(sum_a) / (1.0 - (double)a2);
            if (Q < 0.640 || Q > 0.665) continue;

            for (int ib = 0; ib <= 60; ib++) {
                float b0 = (float)(1.680e-6 + ib * 1.0e-9);
                /* Ultra-fast bs1 filter at g=+3.5 dB and g=+6.0 dB! */
                float y1_4 = dc_bs1(b0, 2*b0, b0, a1, a2, g[4]);
                if (fabs(y1_4 - t1[4]) > 0.0020) continue;
                float y1_5 = dc_bs1(b0, 2*b0, b0, a1, a2, g[5]);
                if (fabs(y1_5 - t1[5]) > 0.0020) continue;
                float y1_3 = dc_bs1(b0, 2*b0, b0, a1, a2, g[3]);
                if (fabs(y1_3 - t1[3]) > 0.0010) continue;

                FastBq fb; fastbq_init(&fb, b0, 2*b0, b0, a1, a2);
                double e1 = fabs(y1_3 - t1[3]) + fabs(y1_4 - t1[4]) + fabs(y1_5 - t1[5])
                          + fabs(dc_bs1(b0,2*b0,b0,a1,a2,g[0]) - t1[0])
                          + fabs(dc_bs1(b0,2*b0,b0,a1,a2,g[6]) - t1[6]);
                double e4 = 0, e8 = 0;
                for (int j = 0; j < 7; j++) {
                    e4 += fabs(dc_bs48(&fb, 4, g[j]) - t4[j]);
                    e8 += fabs(dc_bs48(&fb, 8, g[j]) - t8[j]);
                }
                double tot = e1 + e4 + e8;
                if (tot < best_tot) {
                    best_tot = tot;
                    printf("  HIT: b0=%.9e a1=%.9f a2=%.9f (k=%d Q=%.5f fc=%.4f) | e1=%.6f e4=%.6f e8=%.6f tot=%.6f\n",
                           b0, a1, a2, ksum, Q, sqrt(sum_a)*48000/(2*M_PI), e1, e4, e8, tot);
                }
            }
        }
    }
    return 0;
}
