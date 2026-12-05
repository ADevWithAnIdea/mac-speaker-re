/* Exact 0-ULP solver for lp_g against the 30-point (bs=4, bs=8) x 15 gains curve
 * from probe_lpg_curve.py (where BP(12k, Q=0.5) is bit-exact 1.0!).
 * Checks BOTH b1 = 2*b0 AND exact float32 ULP neighborhoods!
 */
#include <Accelerate/Accelerate.h>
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

/* Simulate exact step from 1.0 (zero init -> 0->g? Wait: in probe_lpg_curve.py, lp_g started at 1.0 and ran 32768 samples at g!) */
static float sim_settle(const FastBq *q, int bs, float g) {
    /* Start from settled 1.0 state, run 24576 samples at g (same as probe_lpg_curve.py!) */
    float z1 = 1.0f - q->b0, z2 = q->b2 - q->a2;
    float x[8] = {g,g,g,g,g,g,g,g}, y[8];
    int n_it = 24576 / bs;
    for (int it = 0; it < n_it; it++) {
        if (bs == 8) {
            for (int k=0;k<4;k++){float acc=q->H[k]*x[0]; for(int j=1;j<=k;j++) acc=fmaf(q->H[k-j],x[j],acc); y[k]=fmaf(q->C2[k],z2,fmaf(q->C1[k],z1,acc));}
            for (int k=4;k<8;k++){float A=fmaf(q->C1[k],z1,fmaf(q->H[k-3],x[3],fmaf(q->H[k-2],x[2],fmaf(q->H[k-1],x[1],q->H[k]*x[0])))); float B=fmaf(q->C2[k],z2,q->H[k-4]*x[4]); for(int j=5;j<=k;j++) B=fmaf(q->H[k-j],x[j],B); y[k]=A+B;}
            z1=fmaf(-q->a1,y[7],fmaf(-q->a2,y[6],fmaf(q->b1,x[7],q->b2*x[6])));
            z2=fmaf(-q->a2,y[7],q->b2*x[7]);
        } else {
            for (int k=0;k<4;k++){float acc=q->H[k]*x[0]; for(int j=1;j<=k;j++) acc=fmaf(q->H[k-j],x[j],acc); y[k]=fmaf(q->C2[k],z2,fmaf(q->C1[k],z1,acc));}
            z1=fmaf(-q->a1,y[3],fmaf(-q->a2,y[2],fmaf(q->b1,x[3],q->b2*x[2])));
            z2=fmaf(-q->a2,y[3],q->b2*x[3]);
        }
    }
    return y[bs-1];
}

int main(void) {
    const float g[15] = { 0.50f, 0.60f, 0.62f, 0.64f, 0.645f, 0.650f, 0.655f, 0.66f, 0.68f, 0.70f, 0.728f, 0.75f, 0.80f, 0.90f, 1.00f };
    const double t4[15] = { 0.5020238, 0.6021223, 0.6218253, 0.6421207, 0.6475294, 0.6522666, 0.6564878, 0.6629673, 0.6826461, 0.7023564, 0.7304112, 0.7529419, 0.8025777, 0.9014541, 1.0040373 };
    const double t8[15] = { 0.5067646, 0.6098386, 0.6292003, 0.6393085, 0.6429239, 0.6516331, 0.6554557, 0.6587257, 0.6820940, 0.7065138, 0.7371279, 0.7531328, 0.8053480, 0.9113538, 1.0136722 };

    /* Check Q=0.642 and Q=0.651 first! */
    double K = tan(M_PI * 20.0 / 48000.0);
    double Qs[2] = {0.642, 0.651};
    for (int qi = 0; qi < 2; qi++) {
        double Q = Qs[qi], d = 1 + K/Q + K*K;
        FastBq fb; fastbq_init(&fb, (float)(K*K/d), 2*(float)(K*K/d), (float)(K*K/d), (float)(2*(K*K-1)/d), (float)((1-K/Q+K*K)/d));
        double e4=0, e8=0, m8=0;
        for (int j=0;j<15;j++) {
            float y4 = sim_settle(&fb, 4, g[j]), y8 = sim_settle(&fb, 8, g[j]);
            e4 += fabs(y4 - t4[j]); e8 += fabs(y8 - t8[j]);
            if (fabs(y8 - t8[j]) > m8) m8 = fabs(y8 - t8[j]);
        }
        printf("Q=%.3f: e4=%.6f e8=%.6f max8=%.6f | g=0.645: bs8=%.6f(ora %.6f) | g=0.650: bs8=%.6f(ora %.6f)\n",
               Q, e4, e8, m8, sim_settle(&fb,8,0.645f), t8[4], sim_settle(&fb,8,0.650f), t8[5]);
    }

    /* Full scan: ALL a1 in [-1.99610 .. -1.99585] with k=114, b0 in [1.7080e-6 .. 1.7130e-6] step 1e-10!
     * Wait: first filter with g=1.0 (bs8 == 1.0136722 ± 0.0005) AND g=0.645 (bs8 == 0.64292 ± 0.0010)!
     */
    printf("\nScanning ALL a1 in [-1.99615 .. -1.99580] (k=114) x b0 in [1.7080e-6 .. 1.7140e-6] (step 2e-10)...\n");
    double best = 1e9;
    float ba1=0, ba2=0, bb0=0;
    for (float a1 = -1.996150f; a1 <= -1.995800f; a1 += ldexpf(1.0f, -23)) {
        float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
        if (fabs((1.0 + (double)a1 + (double)a2)*16777216.0 - 114.0) > 0.01) continue;
        for (int ib = 0; ib <= 300; ib++) {
            float b0 = (float)(1.7080e-6 + ib * 2.0e-10);
            FastBq fb; fastbq_init(&fb, b0, 2.0f*b0, b0, a1, a2);
            /* Fast filter: g=1.0 bs8 AND g=0.645 bs8 AND g=0.620 bs8! */
            float y8_14 = sim_settle(&fb, 8, 1.00f);
            if (fabs(y8_14 - t8[14]) > 0.0008) continue;
            float y8_4  = sim_settle(&fb, 8, 0.645f);
            if (fabs(y8_4 - t8[4]) > 0.0015) continue;
            float y8_2  = sim_settle(&fb, 8, 0.620f);
            if (fabs(y8_2 - t8[2]) > 0.0015) continue;
            float y4_14 = sim_settle(&fb, 4, 1.00f);
            if (fabs(y4_14 - t4[14]) > 0.0005) continue;

            double e4=0, e8=0, m8=0;
            for (int j=0;j<15;j++) {
                double d4 = fabs(sim_settle(&fb, 4, g[j]) - t4[j]);
                double d8 = fabs(sim_settle(&fb, 8, g[j]) - t8[j]);
                e4 += d4; e8 += d8;
                if (d8 > m8) m8 = d8;
            }
            if (e4 + e8 < best) {
                best = e4 + e8; ba1 = a1; ba2 = a2; bb0 = b0;
                double Q = sqrt(1.0+a1+a2) / (1.0 - a2);
                printf("  HIT: b0=%.9e a1=%.9f a2=%.9f (Q=%.5f) | e4=%.6f e8=%.6f max8=%.6f tot=%.6f\n",
                       b0, a1, a2, Q, e4, e8, m8, best);
            }
        }
    }
    if (best < 1.0) {
        printf("\n=== Detailed 15-point match for BEST (b0=%.9e a1=%.9f a2=%.9f) ===\n", bb0, ba1, ba2);
        FastBq fb; fastbq_init(&fb, bb0, 2*bb0, bb0, ba1, ba2);
        for (int j = 0; j < 15; j++) {
            float y4 = sim_settle(&fb, 4, g[j]), y8 = sim_settle(&fb, 8, g[j]);
            printf("  g=%.3f | bs4=%.7f (ora %.7f, d=%+.2e) | bs8=%.7f (ora %.7f, d=%+.2e)\n",
                   g[j], y4, t4[j], y4-t4[j], y8, t8[j], y8-t8[j]);
        }
    }
    return 0;
}
