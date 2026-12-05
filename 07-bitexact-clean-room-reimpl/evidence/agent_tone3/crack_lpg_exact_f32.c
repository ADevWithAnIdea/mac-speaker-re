/* Test EVERY standard float32 analytical 2nd-order LPF formula at fc=20 Hz (and nearby)
 * against the 18-point (bs=1, 4, 8) x 7-gain DC fingerprint AND lpg_clean_bs{1,4,8}.txt!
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
    float z1 = g*(1.0f-b0), z2 = g*(b2-a2), y = g;
    for (int it = 0; it < 20000; it++) {
        y  = fmaf(b0, g, z1);
        z1 = fmaf(-a1, y, fmaf(b1, g, z2));
        z2 = fmaf(b2, g, -a2*y);
    }
    return y;
}
static float dc_bs48(const FastBq *q, int bs, float g) {
    float z1 = g*(1.0f-q->b0), z2 = g*(q->b2-q->a2), x[8]={g,g,g,g,g,g,g,g}, y[8];
    for (int it = 0; it < 20000/bs; it++) {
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

static void eval_5(const char *lbl, float b0, float b1, float b2, float a1, float a2) {
    const float g[7] = { powf(10,-12.f/20), powf(10,-6.f/20), powf(10,-3.f/20), 1.0f, powf(10,3.5f/20), powf(10,6.f/20), powf(10,12.f/20) };
    const double t1[7] = { 0.2508160, -1, -1, 1.0000000, 1.4910938, 2.0030399, 4.0103025 };
    const double t4[7] = { 0.2521694, 0.5028938, 0.7101712, 1.0040141, 1.5014398, 2.0021335, 3.9944938 };
    const double t8[7] = { 0.2542073, 0.5079386, 0.7135081, 1.0136606, 1.5047756, 2.0229248, 4.0079216 };
    FastBq fb; fastbq_init(&fb, b0, b1, b2, a1, a2);
    double e1=0, e4=0, e8=0;
    for (int j=0;j<7;j++) {
        if (t1[j]>0) e1 += fabs(dc_bs1(b0,b1,b2,a1,a2,g[j]) - t1[j]);
        e4 += fabs(dc_bs48(&fb,4,g[j]) - t4[j]);
        e8 += fabs(dc_bs48(&fb,8,g[j]) - t8[j]);
    }
    if (e1+e4+e8 < 0.025)
        printf("%-36s | k=%5.1f | b0=%.8e a1=%.9f a2=%.9f | e1=%.5f e4=%.5f e8=%.5f tot=%.5f\n",
               lbl, (1.0+a1+a2)*16777216.0, b0, a1, a2, e1, e4, e8, e1+e4+e8);
}

int main(void) {
    const float fs = 48000.0f;
    const float PIf = 3.14159265358979323846f;
    /* 1. Test RBJ float32, Bilinear float32, Bilinear float64, Proakis-Mitra float32, Matched-Z at fc=20.0 Hz across Q=0.64..0.67 */
    double Qs[] = {0.642, 0.645, 0.648, 0.65, 0.6505, 0.651, 0.6513, 0.6515, 0.652, 0.653, 0.654, 0.65465367, 0.655, 0.66, 0.66666667, 0.70710678};
    for (int qi = 0; qi < 16; qi++) {
        float Q = (float)Qs[qi];
        char lbl[64];
        /* Bilinear float32 (tanf) */
        {
            float K = tanf(PIf * 20.0f / fs), d = 1.0f + K/Q + K*K;
            float b0 = (K*K)/d, a1 = 2.0f*(K*K - 1.0f)/d, a2 = (1.0f - K/Q + K*K)/d;
            snprintf(lbl, sizeof(lbl), "bil_f32 fc=20 Q=%.5f", Q);
            eval_5(lbl, b0, 2*b0, b0, a1, a2);
            /* With 1/d multiply */
            float id = 1.0f / d;
            b0 = (K*K)*id; a1 = 2.0f*(K*K - 1.0f)*id; a2 = (1.0f - K/Q + K*K)*id;
            snprintf(lbl, sizeof(lbl), "bil_f32_mul fc=20 Q=%.5f", Q);
            eval_5(lbl, b0, 2*b0, b0, a1, a2);
        }
        /* RBJ float32 (sinf, cosf) */
        {
            float w0 = 2.0f*PIf*20.0f/fs, cw = cosf(w0), sw = sinf(w0), al = sw/(2.0f*Q), a0 = 1.0f + al;
            float b0 = ((1.0f - cw)*0.5f)/a0, b1 = (1.0f - cw)/a0, a1 = (-2.0f*cw)/a0, a2 = (1.0f - al)/a0;
            snprintf(lbl, sizeof(lbl), "rbj_f32 fc=20 Q=%.5f", Q);
            eval_5(lbl, b0, b1, b0, a1, a2);
        }
        /* RBJ double -> float */
        {
            double w0 = 2.0*M_PI*20.0/48000.0, cw = cos(w0), sw = sin(w0), al = sw/(2.0*Qs[qi]), a0 = 1.0 + al;
            float b0 = (float)(((1.0 - cw)*0.5)/a0), b1 = (float)((1.0 - cw)/a0), a1 = (float)((-2.0*cw)/a0), a2 = (float)((1.0 - al)/a0);
            snprintf(lbl, sizeof(lbl), "rbj_f64 fc=20 Q=%.5f", Q);
            eval_5(lbl, b0, b1, b0, a1, a2);
        }
        /* Proakis-Mitra float32 (exact Tone3 design_butterworth!) */
        {
            float w0 = 2.0f*PIf*20.0f/fs, cw = cosf(w0), sw = sinf(w0), sp = 0.5f/Q;
            float a2 = fmaf(-sp, sw, 1.0f)/fmaf(sp, sw, 1.0f), a1 = -(1.0f + a2)*cw, b0 = ((1.0f+a2)+a1)*0.25f;
            snprintf(lbl, sizeof(lbl), "pm_f32 fc=20 Q=%.5f", Q);
            eval_5(lbl, b0, 2*b0, b0, a1, a2);
        }
        /* Matched-Z / impulse-invariant poles: r = exp(-w0/(2Q)), a1 = -2*r*cos(w0*sqrt(1-1/(4Q^2))), a2 = r^2 */
        {
            double w0 = 2.0*M_PI*20.0/48000.0, r = exp(-w0/(2.0*Qs[qi]));
            double wd = w0 * sqrt(1.0 - 1.0/(4.0*Qs[qi]*Qs[qi]));
            float a1 = (float)(-2.0*r*cos(wd)), a2 = (float)(r*r);
            float b0 = (float)((1.0 + a1 + a2)*0.25);
            snprintf(lbl, sizeof(lbl), "mz_f64 fc=20 Q=%.5f", Q);
            eval_5(lbl, b0, 2*b0, b0, a1, a2);
        }
    }

    /* 2. Fine ULP scan around Q=0.642..0.655 with b0 = exact (1+a1+a2)/4 vs b0 = K^2/d in BOTH double & float!
     * Check if b0 = ((1+a2)+a1)/4 (Proakis-Mitra normalization!) EVER hits tot < 0.002!
     */
    printf("\n=== Fine scan: b0 = (1+a1+a2)/4 vs b0 = 1.710e-6 around k=114 ===\n");
    for (float a1 = -1.996050f; a1 <= -1.995900f; a1 += ldexpf(1.0f, -23)) {
        float a2 = (float)(-1.0 - (double)a1 + 114.0 * ldexp(1.0, -24));
        if (fabs((1.0 + (double)a1 + (double)a2)*16777216.0 - 114.0) > 0.01) continue;
        /* Test b0 = 114/4 * 2^-24 = 1.6987324e-6, plus 1.707e-6..1.713e-6 in 2e-10 steps */
        float b0s[] = { (float)((1.0 + (double)a1 + (double)a2)*0.25), 1.708e-6f, 1.709e-6f, 1.710e-6f, 1.71003e-6f, 1.711e-6f };
        for (int ib = 0; ib < 6; ib++) {
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "k114 Q=%.5f ib=%d", sqrt(1.0+a1+a2)/(1.0-a2), ib);
            eval_5(lbl, b0s[ib], 2*b0s[ib], b0s[ib], a1, a2);
        }
    }
    return 0;
}
