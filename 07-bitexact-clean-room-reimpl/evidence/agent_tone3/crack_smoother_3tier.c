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
    float z1=0, z2=0;
    float y[8];
    // For constant input val, precompute Hsum[k] = sum_{j=0..k} H[j] * val? No, keep EXACT FMA order!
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
    // Target: bs1 = +0.000000, bs4 = +0.035010, bs8 = +0.117807 (at G=1.0!)
    //         AND at G=0.50118723: bs1 = -5.985714, bs8 = -5.883645!
    //         AND at G=0.25118864: bs1 = -12.006316, bs8 = -11.854736!
    // Check clean (fc, Q) across fc = 10..30 (step 0.5) x Q = {0.5, 0.57735027, 0.6, 0.65, 0.66666667, 0.7, 0.70710678, 0.75}
    // for BOTH bilinear LP2 (b0,2*b0,b0) AND all-pole (b0,0,0) AND b0=(1+a1+a2)/4 vs K^2/d AND float32 vs double design!
    const double PId = 3.14159265358979323846;
    const float  PIf = 3.14159265358979323846f;
    double Qs[8] = {0.5, 0.5773502691896258, 0.6, 0.65, 0.6666666666666666, 0.7, 0.7071067811865476, 0.75};
    for (int fci = 20; fci <= 60; fci++) { // fc = 10.0 .. 30.0 step 0.5
        double fc = fci * 0.5;
        for (int qi = 0; qi < 8; qi++) {
            double Q = Qs[qi];
            for (int mode = 0; mode < 4; mode++) {
                float a1, a2, b0, b1, b2;
                if (mode == 0 || mode == 1) {
                    double K = tan(PId * fc / 48000.0);
                    double d = 1.0 + K/Q + K*K;
                    a1 = (float)(2.0*(K*K - 1.0)/d);
                    a2 = (float)((1.0 - K/Q + K*K)/d);
                    if (mode == 0) { b0 = (float)(K*K/d); b1 = 2.0f*b0; b2 = b0; }
                    else { b0 = (float)(4.0*K*K/d); b1 = 0; b2 = 0; }
                } else {
                    // float32 RBJ!
                    float w0 = 2.0f*PIf*(float)fc/48000.0f;
                    float al = sinf(w0)/(2.0f*(float)Q);
                    float a0 = 1.0f + al;
                    a1 = -2.0f*cosf(w0)/a0; a2 = (1.0f - al)/a0;
                    if (mode == 2) { b0 = (1.0f - cosf(w0))*0.5f/a0; b1 = 2.0f*b0; b2 = b0; }
                    else { b0 = (1.0f + a1 + a2)*0.25f; b1 = 2.0f*b0; b2 = b0; }
                }
                Bq3 q; bq3_init(&q, b0, b1, b2, a1, a2);
                float y8 = run3(&q, 1.0f, 8);
                double d8 = 20*log10(y8);
                if (fabs(d8 - 0.117807) < 0.015) {
                    float y1 = run3(&q, 1.0f, 1);
                    float y4 = run3(&q, 1.0f, 4);
                    double d1 = 20*log10(y1), d4 = 20*log10(y4);
                    if (fabs(d1) < 0.02 && fabs(d4 - 0.035010) < 0.02) {
                        printf("EXACT HIT!! mode=%d fc=%5.1f Q=%7.5f: bs1=%+.6f bs4=%+.6f bs8=%+.6f | a=(%.8f,%.8f) b0=%.9e\n",
                               mode, fc, Q, d1, d4, d8, a1, a2, b0);
                    }
                }
            }
        }
    }
    // Also check exact neighborhood around a1=-1.99598626, a2=0.99599312 with +-15 ULPs on a1, a2, b0=K^2/d (+-2 ULPs)!
    printf("\nSearching +-15 ULP neighborhood of a1=-1.99598626, a2=0.99599312 (K^2/d & all-pole):\n");
    float a1_c = -1.99598626f, a2_c = 0.99599312f;
    for (int da1 = -15; da1 <= 15; da1++) {
        float a1 = a1_c; for(int k=0;k<abs(da1);k++) a1 = nextafterf(a1, da1>0?0:-10);
        for (int da2 = -15; da2 <= 15; da2++) {
            float a2 = a2_c; for(int k=0;k<abs(da2);k++) a2 = nextafterf(a2, da2>0?10:0);
            double s = 1.0 + (double)a1 + (double)a2;
            if (s <= 5e-6 || s >= 9e-6) continue;
            for (int db0 = -2; db0 <= 2; db0++) {
                float b0 = (float)(s * 0.25);
                for(int k=0;k<abs(db0);k++) b0 = nextafterf(b0, db0>0?1:0);
                Bq3 q; bq3_init(&q, b0, 2*b0, b0, a1, a2);
                float y8 = run3(&q, 1.0f, 8);
                double d8 = 20*log10(y8);
                if (fabs(d8 - 0.117807) < 0.005) {
                    float y4 = run3(&q, 1.0f, 4);
                    double d4 = 20*log10(y4);
                    if (fabs(d4 - 0.035010) < 0.005) {
                        float y1 = run3(&q, 1.0f, 1);
                        double d1 = 20*log10(y1);
                        if (fabs(d1) < 0.005) {
                            float y1_6 = run3(&q, 0.50118723f, 1);
                            float y8_6 = run3(&q, 0.50118723f, 8);
                            printf("  NEIGH HIT da=(%+3d,%+3d,%+d) a=(%.8f,%.8f) b0=%.9e | G1=(%+.5f,%+.5f,%+.5f) G-6=(%+.5f,%+.5f)\n",
                                   da1, da2, db0, a1, a2, b0, d1, d4, d8, 20*log10(y1_6), 20*log10(y8_6));
                        }
                    }
                }
            }
        }
    }
    return 0;
}
