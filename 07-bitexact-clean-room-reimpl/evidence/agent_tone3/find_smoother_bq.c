#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float z1, z2;
} Bq3;

static void bq3_init(Bq3 *q, float b0, float b1, float b2, float a1, float a2) {
    q->b0=b0; q->b1=b1; q->b2=b2; q->a1=a1; q->a2=a2;
    q->z1=0; q->z2=0;
    double bd0=b0, bd1=b1, bd2=b2, ad1=a1, ad2=a2;
    double z1=0, z2=0;
    for (int k=0; k<8; k++) {
        double x = (k==0) ? 1.0 : 0.0;
        double y = bd0*x + z1;
        z1 = bd1*x - ad1*y + z2;
        z2 = bd2*x - ad2*y;
        q->H[k] = (float)y;
    }
    z1=1; z2=0;
    for (int k=0; k<8; k++) {
        double y = z1;
        z1 = -ad1*y + z2;
        z2 = -ad2*y;
        q->C1[k] = (float)y;
    }
    z1=0; z2=1;
    for (int k=0; k<8; k++) {
        double y = z1;
        z1 = -ad1*y + z2;
        z2 = -ad2*y;
        q->C2[k] = (float)y;
    }
}

static float run_const(float b0, float b1, float b2, float a1, float a2, float val, int bs) {
    Bq3 q; bq3_init(&q, b0, b1, b2, a1, a2);
    float x[8], y[8];
    for (int i=0; i<8; i++) x[i] = val;
    float z1 = 0, z2 = 0;
    // Converge for 12000 samples (250 ms, > 20 time constants of 20 Hz LPF!)
    int nblk = 24000 / bs;
    for (int blk=0; blk < nblk; blk++) {
        if (bs == 8) {
            for (int k=0; k<4; k++) {
                float acc = q.H[k] * x[0];
                for (int j=1; j<=k; j++) acc = fmaf(q.H[k-j], x[j], acc);
                acc = fmaf(q.C1[k], z1, acc);
                acc = fmaf(q.C2[k], z2, acc);
                y[k] = acc;
            }
            for (int k=4; k<8; k++) {
                float A = fmaf(q.C1[k], z1, fmaf(q.H[k-3], x[3], fmaf(q.H[k-2], x[2], fmaf(q.H[k-1], x[1], q.H[k]*x[0]))));
                float B = fmaf(q.C2[k], z2, q.H[k-4] * x[4]);
                for (int j=5; j<=k; j++) B = fmaf(q.H[k-j], x[j], B);
                y[k] = A + B;
            }
            z1 = fmaf(-q.a1, y[7], fmaf(-q.a2, y[6], fmaf(q.b1, x[7], q.b2 * x[6])));
            z2 = fmaf(-q.a2, y[7], q.b2 * x[7]);
        } else if (bs == 4) {
            for (int k=0; k<4; k++) {
                float acc = q.H[k] * x[0];
                for (int j=1; j<=k; j++) acc = fmaf(q.H[k-j], x[j], acc);
                acc = fmaf(q.C1[k], z1, acc);
                acc = fmaf(q.C2[k], z2, acc);
                y[k] = acc;
            }
            z1 = fmaf(-q.a1, y[3], fmaf(-q.a2, y[2], fmaf(q.b1, x[3], q.b2 * x[2])));
            z2 = fmaf(-q.a2, y[3], q.b2 * x[3]);
        } else {
            float xv = x[0];
            float yv = fmaf(q.b0, xv, z1);
            z1 = fmaf(-q.a1, yv, fmaf(q.b1, xv, z2));
            z2 = fmaf(q.b2, xv, -q.a2 * yv);
            y[0] = yv;
        }
    }
    return y[bs-1];
}

int main(void) {
    // Target from oracle:
    // a1 ≈ -1.99598626, a2 ≈ 0.99599312 (fc ≈ 20.02 Hz, Q ≈ 0.6528)
    // At G=1.0: bs=1 -> +0.000000 dB, bs=4 -> +0.035010 dB, bs=8 -> +0.117807 dB
    // At G=0.501187 (-6 dB): bs=1 -> -5.985714 dB, bs=8 -> -5.883645 dB
    // At G=0.251189 (-12 dB): bs=1 -> -12.006316 dB, bs=8 -> -11.854736 dB
    const double PId = 3.14159265358979323846;
    // Sweep fc around 18..22 Hz and Q around 0.50..0.75 (especially clean values: fc=20, Q=0.65, 0.7071, 2/3, 1/sqrt(2), etc.)!
    double fcs[] = {18.0, 18.5, 19.0, 19.5, 20.0, 20.02, 20.5, 21.0};
    double Qs[]  = {0.5, 0.57735027, 0.6, 0.65, 0.652755, 0.66666667, 0.7, 0.70710678};
    for (int fi=0; fi<8; fi++)
    for (int qi=0; qi<8; qi++) {
        double fc = fcs[fi], Q = Qs[qi];
        double K = tan(PId * fc / 48000.0);
        double d = 1.0 + K/Q + K*K;
        float a1 = (float)(2.0*(K*K - 1.0)/d);
        float a2 = (float)((1.0 - K/Q + K*K)/d);
        float b0 = (float)(K*K/d);
        float y1 = run_const(b0, 2*b0, b0, a1, a2, 1.0f, 1);
        float y4 = run_const(b0, 2*b0, b0, a1, a2, 1.0f, 4);
        float y8 = run_const(b0, 2*b0, b0, a1, a2, 1.0f, 8);
        double d1 = 20*log10(y1), d4 = 20*log10(y4), d8 = 20*log10(y8);
        if (fabs(d1) < 0.02 && fabs(d4 - 0.035) < 0.03 && fabs(d8 - 0.118) < 0.05) {
            printf("HIT fc=%5.2f Q=%7.5f: a1=%.7f a2=%.7f | bs1=%+.5f bs4=%+.5f bs8=%+.5f\n", fc, Q, a1, a2, d1, d4, d8);
        }
    }
    // Also directly test exact fitted (a1, a2) with +-2 ULP neighborhood on (b0, a1, a2)!
    printf("\nDirect neighborhood of fitted a1=-1.99598626, a2=0.99599312:\n");
    float a1_0 = -1.99598626f, a2_0 = 0.99599312f;
    // wait: b0 = (1+a1+a2)/4 = (1 - 1.99598626 + 0.99599312)/4 = 1.715e-6!
    for (int da1 = -3; da1 <= 3; da1++)
    for (int da2 = -3; da2 <= 3; da2++) {
        float a1 = a1_0; for(int k=0;k<abs(da1);k++) a1 = nextafterf(a1, da1>0?0:-10);
        float a2 = a2_0; for(int k=0;k<abs(da2);k++) a2 = nextafterf(a2, da2>0?10:0);
        float b0 = (1.0f + a1 + a2) * 0.25f;
        if (b0 <= 0) continue;
        float y1 = run_const(b0, 2*b0, b0, a1, a2, 1.0f, 1);
        float y4 = run_const(b0, 2*b0, b0, a1, a2, 1.0f, 4);
        float y8 = run_const(b0, 2*b0, b0, a1, a2, 1.0f, 8);
        double d1 = 20*log10(y1), d4 = 20*log10(y4), d8 = 20*log10(y8);
        if (fabs(d1) < 0.01 && fabs(d4 - 0.035) < 0.015 && fabs(d8 - 0.118) < 0.02) {
            float y1_6 = run_const(b0, 2*b0, b0, a1, a2, 0.50118723f, 1);
            float y8_6 = run_const(b0, 2*b0, b0, a1, a2, 0.50118723f, 8);
            float y1_12 = run_const(b0, 2*b0, b0, a1, a2, 0.25118864f, 1);
            float y8_12 = run_const(b0, 2*b0, b0, a1, a2, 0.25118864f, 8);
            printf("  da=(%+d,%+d) a=(%.8f,%.8f) b0=%.9e | G1:(%+.5f,%+.5f,%+.5f) G-6:(%+.5f,%+.5f) G-12:(%+.5f,%+.5f)\n",
                   da1, da2, a1, a2, b0, d1, d4, d8, 20*log10(y1_6), 20*log10(y8_6), 20*log10(y1_12), 20*log10(y8_12));
        }
    }
    return 0;
}
