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
    // Exhaustively scan ALL float32 a1 from -1.9945 (Q=0.47) to -1.9970 (Q=0.87) with 1+a1+a2 = 114 * 2^-24!
    // AND b0 = (1+a1+a2)/4 (+-2 ULP)!
    float s = (float)(114.0 / 16777216.0);
    float b0_base = s * 0.25f;
    float a1 = -1.9945f;
    int checked = 0, hits = 0;
    while (a1 > -1.9970f) {
        float a2 = (float)(114.0/16777216.0 - 1.0 - (double)a1);
        for (int db = -1; db <= 1; db++) {
            float b0 = b0_base;
            if (db < 0) b0 = nextafterf(b0, 0);
            if (db > 0) b0 = nextafterf(b0, 1);
            Bq3 q; bq3_init(&q, b0, 2.0f*b0, b0, a1, a2);
            float y8 = run3(&q, 1.0f, 8, 8000);
            double d8 = 20.0*log10(y8);
            if (fabs(d8 - 0.117807) < 0.005) {
                float y8L = run3(&q, 1.0f, 8, 24000);
                double d8L = 20.0*log10(y8L);
                if (fabs(d8L - 0.117807) < 0.002) {
                    float y4 = run3(&q, 1.0f, 4, 24000);
                    double d4 = 20.0*log10(y4);
                    if (fabs(d4 - 0.035010) < 0.004) {
                        float y1 = run3(&q, 1.0f, 1, 24000);
                        double d1 = 20.0*log10(y1);
                        double K = sqrt((1.0+a1+a2)/(1.0-a1+a2));
                        double cK = 2.0*(1.0-a2)/(1.0-a1+a2);
                        double fc = atan(K)*48000.0/M_PI, Q = K/cK;
                        float y1_6 = run3(&q, 0.50118723f, 1, 24000);
                        float y8_6 = run3(&q, 0.50118723f, 8, 24000);
                        printf("EXACT HIT!! a1=%.8f a2=%.8f db=%+d (fc=%.4f Q=%.6f) | G1=(%+.6f,%+.6f,%+.6f) G-6=(%+.5f,%+.5f)\n",
                               a1, a2, db, fc, Q, d1, d4, d8L, 20*log10(y1_6), 20*log10(y8_6));
                        hits++;
                    }
                }
            }
        }
        a1 = nextafterf(a1, -10.0f);
        checked++;
    }
    printf("Scanned %d a1 values, %d hits.\n", checked, hits);
    return 0;
}
