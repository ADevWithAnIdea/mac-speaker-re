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
static float run3(const Bq3 *q, float val, int bs, int no_fma_scalar) {
    float z1=0, z2=0, y[8];
    int nblk = 24000 / bs;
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
        } else if (no_fma_scalar) {
            float yv = q->b0*val + z1;
            z1 = q->b1*val - q->a1*yv + z2;
            z2 = q->b2*val - q->a2*yv;
            y[0] = yv;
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
    // WAIT A SECOND!! Check 1 + a1 + a2 = 114 * 2^-24 = 6.7949295e-6!
    // What is (fc, Q) for 1 + a1 + a2 = 6.7949295e-6 and a2 = 0.99599312?
    // Check BOTH scalar with FMA and scalar WITHOUT FMA!
    // Wait: why did scalar bs=1 snap to EXACT multiples of 1/114 = 2^-24 / (1 + a1 + a2)!!
    // Check if run3(bs=1) snaps to 1/114 with FMA vs NO FMA!
    double K = tan(M_PI * 20.0 / 48000.0);
    double Q = 0.65;
    double d = 1.0 + K/Q + K*K;
    float a1 = (float)(2.0*(K*K - 1.0)/d);
    float a2 = (float)((1.0 - K/Q + K*K)/d);
    float b0 = (float)(K*K/d);
    printf("fc=20, Q=0.65: a1=%.8f a2=%.8f (1+a1+a2=%.8e, /2^-24=%.2f) b0=%.9e\n",
           a1, a2, 1.0+(double)a1+(double)a2, (1.0+(double)a1+(double)a2)/(1.0/16777216.0), b0);
    Bq3 q; bq3_init(&q, b0, 2*b0, b0, a1, a2);
    printf("  G_in    | bs1(fma)   bs1(nofma) | bs8(3tier)  err_bs8_dB\n");
    for (int i = 0; i <= 12; i++) {
        double g_db = -0.5 * i;
        float G = (float)pow(10.0, g_db/20.0);
        float y1f = run3(&q, G, 1, 0);
        float y1n = run3(&q, G, 1, 1);
        float y8  = run3(&q, G, 8, 0);
        printf("  %6.2fdB (%.5f) | %.6f   %.6f   | %.6f (%+8.5f dB)\n",
               g_db, G, y1f, y1n, y8, 20*log10(y8/G));
    }
    return 0;
}
