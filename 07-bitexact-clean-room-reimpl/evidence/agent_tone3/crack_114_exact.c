#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct { float b0,b1,b2,a1,a2, H[8],C1[8],C2[8]; } Bq3;
static void bq3_init(Bq3 *q, float b0, float b1, float b2, float a1, float a2) {
    q->b0=b0; q->b1=b1; q->b2=b2; q->a1=a1; q->a2=a2;
    double bd0=b0,bd1=b1,bd2=b2,ad1=a1,ad2=a2,z1=0,z2=0;
    for(int k=0;k<8;k++){double x=(k==0)?1.0:0.0, y=bd0*x+z1; z1=bd1*x-ad1*y+z2; z2=bd2*x-ad2*y; q->H[k]=(float)y;}
    z1=1;z2=0; for(int k=0;k<8;k++){double y=z1; z1=-ad1*y+z2; z2=-ad2*y; q->C1[k]=(float)y;}
    z1=0;z2=1; for(int k=0;k<8;k++){double y=z1; z1=-ad1*y+z2; z2=-ad2*y; q->C2[k]=(float)y;}
}
static float run3(const Bq3 *q, float val, int bs) {
    float z1=0, z2=0, y[8];
    int nblk = 20000 / bs;
    for(int blk=0; blk<nblk; blk++) {
        if(bs==8){
            for(int k=0;k<4;k++){float acc=q->H[k]*val; for(int j=1;j<=k;j++) acc=fmaf(q->H[k-j],val,acc); y[k]=fmaf(q->C2[k],z2,fmaf(q->C1[k],z1,acc));}
            for(int k=4;k<8;k++){float A=fmaf(q->C1[k],z1,fmaf(q->H[k-3],val,fmaf(q->H[k-2],val,fmaf(q->H[k-1],val,q->H[k]*val)))); float B=fmaf(q->C2[k],z2,q->H[k-4]*val); for(int j=5;j<=k;j++) B=fmaf(q->H[k-j],val,B); y[k]=A+B;}
            z1=fmaf(-q->a1,y[7],fmaf(-q->a2,y[6],fmaf(q->b1,val,q->b2*val)));
            z2=fmaf(-q->a2,y[7],q->b2*val);
        } else if(bs==4){
            for(int k=0;k<4;k++){float acc=q->H[k]*val; for(int j=1;j<=k;j++) acc=fmaf(q->H[k-j],val,acc); y[k]=fmaf(q->C2[k],z2,fmaf(q->C1[k],z1,acc));}
            z1=fmaf(-q->a1,y[3],fmaf(-q->a2,y[2],fmaf(q->b1,val,q->b2*val)));
            z2=fmaf(-q->a2,y[3],q->b2*val);
        } else {
            float yv=fmaf(q->b0,val,z1);
            z1=fmaf(-q->a1,yv,fmaf(q->b1,val,z2));
            z2=fmaf(q->b2,val,-q->a2*yv);
            y[0]=yv;
        }
    }
    return y[bs-1];
}

int main(void) {
    // ALSO test: what if the 20 Hz smoother is a 2nd-order Butterworth/Bessel/Cheby/Critically-damped/RBJ filter
    // designed in float32 OR double, OR with a1, a2 around (-1.995986, +0.995993) where 1+a1+a2 = 114 * 2^-24!
    // Wait: FIRST check ALL clean filter designs where 1 + a1 + a2 == 114 * 2^-24 (6.7949295e-6)!
    // Let a1 range around -1.99598626 +- 60 ULPs, and set a2 = (float)(114.0/16777216.0 - 1.0 - (double)a1)!
    // And let b0 = (1+a1+a2)/4 * scale where scale in [0.985..1.025] (or K^2/d)!
    // WAIT: first check standard b0 = K^2/d vs (1+a1+a2)/4 for continuous fc in [19.5..20.5] x Q in [0.60..0.72]!
    const double PId = 3.14159265358979323846;
    const float  PIf = 3.14159265358979323846f;
    printf("=== 1. Sweep fc=[19.5..20.5 step 0.01] x Q=[0.64..0.72 step 0.005] (plus 1/sqrt(2), 2/3, 0.65) ===\n");
    double Qlist[20]; int nQ = 0;
    for (int i=0; i<=16; i++) Qlist[nQ++] = 0.64 + i*0.005;
    Qlist[nQ++] = 1.0/sqrt(2.0); Qlist[nQ++] = 2.0/3.0; Qlist[nQ++] = 0.652755;

    for (int fi = 0; fi <= 100; fi++) {
        double fc = 19.5 + fi * 0.01;
        for (int qi = 0; qi < nQ; qi++) {
            double Q = Qlist[qi];
            for (int mode = 0; mode < 4; mode++) {
                float a1, a2, b0;
                if (mode == 0) { // double bilinear, K^2/d
                    double K = tan(PId*fc/48000.0), d = 1 + K/Q + K*K;
                    a1 = (float)(2*(K*K-1)/d); a2 = (float)((1-K/Q+K*K)/d); b0 = (float)(K*K/d);
                } else if (mode == 1) { // float32 bilinear!
                    float K = tanf(PIf*(float)fc/48000.0f), d = 1.0f + K/(float)Q + K*K;
                    a1 = 2.0f*(K*K-1.0f)/d; a2 = (1.0f-K/(float)Q+K*K)/d; b0 = (K*K)/d;
                } else if (mode == 2) { // float32 RBJ!
                    float w0 = 2.0f*PIf*(float)fc/48000.0f, al = sinf(w0)/(2.0f*(float)Q), d = 1.0f+al;
                    a1 = -2.0f*cosf(w0)/d; a2 = (1.0f-al)/d; b0 = (1.0f-cosf(w0))*0.5f/d;
                } else { // double RBJ!
                    double w0 = 2.0*PId*fc/48000.0, al = sin(w0)/(2.0*Q), d = 1.0+al;
                    a1 = (float)(-2.0*cos(w0)/d); a2 = (float)((1.0-al)/d); b0 = (float)((1.0-cos(w0))*0.5/d);
                }
                double s = 1.0 + (double)a1 + (double)a2;
                int n114 = (int)llround(s * 16777216.0);
                if (n114 != 114) continue;
                Bq3 q; bq3_init(&q, b0, 2*b0, b0, a1, a2);
                float y8 = run3(&q, 1.0f, 8);
                double d8 = 20*log10(y8);
                if (fabs(d8 - 0.117807) < 0.008) {
                    float y4 = run3(&q, 1.0f, 4);
                    float y1 = run3(&q, 1.0f, 1);
                    double d4 = 20*log10(y4), d1 = 20*log10(y1);
                    if (fabs(d4 - 0.035010) < 0.008 && fabs(d1) < 0.005) {
                        float y1_6 = run3(&q, 0.50118723f, 1);
                        float y8_6 = run3(&q, 0.50118723f, 8);
                        printf("BINGO!! m=%d fc=%.3f Q=%.6f a=(%.8f,%.8f) b0=%.9e | G1=(%+.5f,%+.5f,%+.5f) G-6=(%+.5f,%+.5f)\n",
                               mode, fc, Q, a1, a2, b0, d1, d4, d8, 20*log10(y1_6), 20*log10(y8_6));
                    }
                }
            }
        }
    }

    // ALSO check if the smoother is a 2nd-order filter with 1+a1+a2 == 114*2^-24 and arbitrary b0 in +-1.5%!
    printf("\n=== 2. Direct (a1, b0) search with 1+a1+a2 == 114*2^-24 ===\n");
    float a1_c = -1.99598622f;
    int hits = 0;
    for (int da1 = -25; da1 <= 25; da1++) {
        float a1 = a1_c; for(int k=0;k<abs(da1);k++) a1 = nextafterf(a1, da1>0?0:-10);
        float a2 = (float)(114.0/16777216.0 - 1.0 - (double)a1);
        float b0_nom = (float)(114.0/16777216.0 * 0.25);
        for (int s = -10; s <= 30; s++) {
            float b0 = b0_nom * (1.0f + s * 0.001f);
            Bq3 q; bq3_init(&q, b0, 2*b0, b0, a1, a2);
            float y8 = run3(&q, 1.0f, 8);
            double d8 = 20*log10(y8);
            if (fabs(d8 - 0.117807) < 0.003) {
                float y4 = run3(&q, 1.0f, 4);
                double d4 = 20*log10(y4);
                if (fabs(d4 - 0.035010) < 0.003) {
                    float y1 = run3(&q, 1.0f, 1);
                    double d1 = 20*log10(y1);
                    if (fabs(d1) < 0.002) {
                        float y1_6 = run3(&q, 0.50118723f, 1);
                        float y8_6 = run3(&q, 0.50118723f, 8);
                        float y1_12 = run3(&q, 0.25118864f, 1);
                        float y8_12 = run3(&q, 0.25118864f, 8);
                        printf("HIT da1=%+3d s=%+3d a=(%.8f,%.8f) b0=%.9e | G1=(%+.5f,%+.5f,%+.5f) G-6=(%+.5f,%+.5f) G-12=(%+.5f,%+.5f)\n",
                               da1, s, a1, a2, b0, d1, d4, d8, 20*log10(y1_6), 20*log10(y8_6), 20*log10(y1_12), 20*log10(y8_12));
                        hits++;
                    }
                }
            }
        }
    }
    printf("Total direct hits: %d\n", hits);
    return 0;
}
