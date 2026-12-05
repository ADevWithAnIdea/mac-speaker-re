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
static float run3(const Bq3 *q, float val, int bs, int n_samp) {
    float z1=0, z2=0, y[8];
    int nblk = n_samp / bs;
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
    // Target: G=1.0 -> bs1=+0.000000, bs4=+0.035010, bs8=+0.117807
    //         G=0.50118723 -> bs1=-5.985714, bs8=-5.883645
    //         G=0.25118864 -> bs1=-12.006316, bs8=-11.854736
    //         G=0.64016288 (-3.8742 dB, L=-18.0!) -> bs8=-3.86542 (+0.0087 dB!)
    // Scan a1 in [-1.99595 .. -1.99610] (~1260 values) x b0 in [1.690e-6 .. 1.720e-6] (31 values) with 1+a1+a2 = 114*2^-24!
    float a1 = -1.99595f;
    int hits = 0;
    while (a1 > -1.99610f) {
        float a2 = (float)(114.0/16777216.0 - 1.0 - (double)a1);
        for (int bi = 0; bi <= 30; bi++) {
            float b0 = 1.690e-6f + bi * 1.0e-9f;
            Bq3 q; bq3_init(&q, b0, 2.0f*b0, b0, a1, a2);
            float y8 = run3(&q, 1.0f, 8, 8000);
            double d8 = 20.0*log10(y8);
            if (fabs(d8 - 0.117807) < 0.004) {
                float y8L = run3(&q, 1.0f, 8, 24000);
                double d8L = 20.0*log10(y8L);
                if (fabs(d8L - 0.117807) < 0.002) {
                    float y4 = run3(&q, 1.0f, 4, 24000);
                    double d4 = 20.0*log10(y4);
                    if (fabs(d4 - 0.035010) < 0.004) {
                        float y1 = run3(&q, 1.0f, 1, 24000);
                        double d1 = 20.0*log10(y1);
                        if (fabs(d1) < 0.002) {
                            float y1_6 = run3(&q, 0.50118723f, 1, 24000);
                            float y8_6 = run3(&q, 0.50118723f, 8, 24000);
                            float y8_387 = run3(&q, 0.64016288f, 8, 24000);
                            double d8_387 = 20.0*log10(y8_387) - (-3.8742);
                            if (fabs(20.0*log10(y8_6) - (-5.8836)) < 0.025) {
                                printf("JACKPOT!! a=(%.8f,%.8f) b0=%.9e | G1=(%+.5f,%+.5f,%+.5f) G-6=(%+.5f,%+.5f) G-3.87=%+.5f\n",
                                       a1, a2, b0, d1, d4, d8L, 20*log10(y1_6), 20*log10(y8_6), d8_387);
                                hits++;
                            }
                        }
                    }
                }
            }
        }
        a1 = nextafterf(a1, -10.0f);
    }
    printf("Total jackpots: %d\n", hits);
    return 0;
}
