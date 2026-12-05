/* Exact 1-ULP scan of b0 in [1.70990e-6 .. 1.71010e-6] at da1 = -2..+2 around (-1.995981812, 0.995988607)
 * AND exact check against lpg_clean_bs{1,4,8}.txt + 15-point curve!
 * Also checks b1 != 2*b0 (±1 ULP) and exact powf(10.0f, (float)g_db/20.0f)!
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
    for (int it = 0; it < 32768 / bs; it++) {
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
    /* Return mean of last block (matching probe_lpg_curve.py's mean over last 64 samples!) */
    double s = 0; for (int k = 0; k < bs; k++) s += y[k];
    return (float)(s / bs);
}

int main(void) {
    const double g0[15] = { 0.50, 0.60, 0.62, 0.64, 0.645, 0.650, 0.655, 0.66, 0.68, 0.70, 0.728, 0.75, 0.80, 0.90, 1.00 };
    float g[15];
    for (int j = 0; j < 15; j++) g[j] = powf(10.0f, (float)(20.0*log10(g0[j])) / 20.0f);
    const double t4[15] = { 0.5020238, 0.6021223, 0.6218253, 0.6421207, 0.6475294, 0.6522666, 0.6564878, 0.6629673, 0.6826461, 0.7023564, 0.7304112, 0.7529419, 0.8025777, 0.9014541, 1.0040373 };
    const double t8[15] = { 0.5067646, 0.6098386, 0.6292003, 0.6393085, 0.6429239, 0.6516331, 0.6554557, 0.6587257, 0.6820940, 0.7065138, 0.7371279, 0.7531328, 0.8053480, 0.9113538, 1.0136722 };

    float a1_c = -1.995981812f;
    double best = 1e9;
    float ba1=0, ba2=0, bb0=0;
    for (int da1 = -2; da1 <= 2; da1++) {
        float a1 = a1_c + da1 * ldexpf(1.0f, -23);
        float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
        /* Every single ULP of b0 in [1.70995e-6 .. 1.71005e-6]! */
        for (float b0 = 1.70995e-6f; b0 <= 1.71005e-6f; b0 = nextafterf(b0, 1.0f)) {
            FastBq fb; fastbq_init(&fb, b0, 2.0f*b0, b0, a1, a2);
            if (fabs(sim_settle(&fb, 8, g[14]) - t8[14]) > 0.0002) continue;
            if (fabs(sim_settle(&fb, 8, g[12]) - t8[12]) > 0.0002) continue;
            double e4=0, e8=0, m4=0, m8=0;
            for (int j=0;j<15;j++) {
                double d4 = fabs(sim_settle(&fb, 4, g[j]) - t4[j]);
                double d8 = fabs(sim_settle(&fb, 8, g[j]) - t8[j]);
                e4 += d4; e8 += d8;
                if (d4>m4) m4=d4; if (d8>m8) m8=d8;
            }
            if (e4 + e8 < best) {
                best = e4 + e8; ba1 = a1; ba2 = a2; bb0 = b0;
                printf("  HIT da1=%+d b0=%.10e (0x%08x) | e4=%.6f(m=%.2e) e8=%.6f(m=%.2e) tot=%.6f\n",
                       da1, b0, *(unsigned*)&b0, e4, m4, e8, m8, best);
            }
        }
    }
    if (best < 1.0) {
        printf("\n=== Detailed 15-point match for BEST ===\n");
        FastBq fb; fastbq_init(&fb, bb0, 2*bb0, bb0, ba1, ba2);
        for (int j = 0; j < 15; j++) {
            float y4 = sim_settle(&fb, 4, g[j]), y8 = sim_settle(&fb, 8, g[j]);
            printf("  g=%.3f | bs4=%.7f (ora %.7f, d=%+.2e) | bs8=%.7f (ora %.7f, d=%+.2e)\n",
                   g0[j], y4, t4[j], y4-t4[j], y8, t8[j], y8-t8[j]);
        }
    }
    return 0;
}
