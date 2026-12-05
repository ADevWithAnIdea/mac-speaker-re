/* Ultra-fine 0-ULP refinement of lp_g around (a1 = -1.995981812, a2 = 0.995988607, b0 = 1.7100e-6)!
 * Scans a1 ± 8 ULPs (k = 114) x b0 in [1.7090e-6 .. 1.7115e-6] in fine steps (2e-11, then 1 ULP = 1.137e-13!)
 * against ALL 30 points (bs=4, bs=8) x 15 gains + checks 4096-sample step response!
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

static float sim_settle(const FastBq *q, int bs, float g) {
    float z1 = 1.0f - q->b0, z2 = q->b2 - q->a2;
    float x[8] = {g,g,g,g,g,g,g,g}, y[8];
    for (int it = 0; it < 24576 / bs; it++) {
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

    /* Note: in probe_lpg_curve.py, g_in = 10^(g_db/20) was passed via param override g_db = 20*log10(g_in)
     * in float32, so the actual input to lp_g is powf(10.0f, (float)(20.0*log10(g_in))/20.0f) — same to ~1e-7!
     */
    float a1_c = -1.995981812f;
    double best = 1e9;
    float ba1=0, ba2=0, bb0=0;
    printf("Fine scan a1 ± 16 ULPs around -1.995981812 (k=114) x b0 in [1.7090e-6..1.7115e-6] step 1e-11...\n");
    for (int da1 = -16; da1 <= 16; da1++) {
        float a1 = a1_c + da1 * ldexpf(1.0f, -23);
        float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
        for (int ib = 0; ib <= 250; ib++) {
            float b0 = (float)(1.7090e-6 + ib * 1.0e-11);
            FastBq fb; fastbq_init(&fb, b0, 2.0f*b0, b0, a1, a2);
            /* Fast filter on g=0.800 (the sharp discriminant!) and g=1.000! */
            float y8_12 = sim_settle(&fb, 8, 0.80f);
            if (fabs(y8_12 - t8[12]) > 0.0008) continue;
            float y8_14 = sim_settle(&fb, 8, 1.00f);
            if (fabs(y8_14 - t8[14]) > 0.0005) continue;
            float y4_14 = sim_settle(&fb, 4, 1.00f);
            if (fabs(y4_14 - t4[14]) > 0.0004) continue;

            double e4=0, e8=0, m8=0, m4=0;
            for (int j=0;j<15;j++) {
                double d4 = fabs(sim_settle(&fb, 4, g[j]) - t4[j]);
                double d8 = fabs(sim_settle(&fb, 8, g[j]) - t8[j]);
                e4 += d4; e8 += d8;
                if (d4 > m4) m4 = d4;
                if (d8 > m8) m8 = d8;
            }
            if (e4 + e8 < best) {
                best = e4 + e8; ba1 = a1; ba2 = a2; bb0 = b0;
                printf("  HIT da1=%+3d: b0=%.10e a1=%.9f a2=%.9f | e4=%.6f(m=%.2e) e8=%.6f(m=%.2e) tot=%.6f\n",
                       da1, b0, a1, a2, e4, m4, e8, m8, best);
            }
        }
    }
    if (best < 1.0) {
        printf("\n=== Detailed 15-point match for BEST ===\n");
        FastBq fb; fastbq_init(&fb, bb0, 2*bb0, bb0, ba1, ba2);
        for (int j = 0; j < 15; j++) {
            float y4 = sim_settle(&fb, 4, g[j]), y8 = sim_settle(&fb, 8, g[j]);
            printf("  g=%.3f | bs4=%.7f (ora %.7f, d=%+.2e) | bs8=%.7f (ora %.7f, d=%+.2e)\n",
                   g[j], y4, t4[j], y4-t4[j], y8, t8[j], y8-t8[j]);
        }
    }
    return 0;
}
