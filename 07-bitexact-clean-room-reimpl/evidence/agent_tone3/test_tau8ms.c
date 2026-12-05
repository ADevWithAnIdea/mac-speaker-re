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
    // Test tau = 8ms (fc = 19.894368 Hz), fc = 20 Hz, fc = 19.9 Hz, etc. across Q = 0.5, 0.577, 0.65, 0.7071
    // AND ALSO check 2nd-order Sallen-Key / RBJ / Bilinear / Impulse-invariant / Two 1-poles!
    double fcs[] = {19.89436788648692, 19.9, 19.9135, 19.95, 20.0};
    double Qs[]  = {0.5, 0.57735027, 0.65, 0.66666667, 0.7071067811865476};
    for (int fi=0; fi<5; fi++)
    for (int qi=0; qi<5; qi++) {
        double fc = fcs[fi], Q = Qs[qi];
        double K = tan(M_PI*fc/48000.0), d = 1 + K/Q + K*K;
        float a1 = (float)(2*(K*K-1)/d), a2 = (float)((1-K/Q+K*K)/d);
        float b0 = (float)(K*K/d);
        int n = (int)llround((1.0+(double)a1+(double)a2)*16777216.0);
        Bq3 q; bq3_init(&q, b0, 2*b0, b0, a1, a2);
        double d1=20*log10(run3(&q,1.0f,1)), d4=20*log10(run3(&q,1.0f,4)), d8=20*log10(run3(&q,1.0f,8));
        if (n == 114 || fabs(d8 - 0.118) < 0.03) {
            printf("fc=%8.4f Q=%7.5f n=%3d | bs1=%+.5f bs4=%+.5f bs8=%+.5f | a=(%.8f,%.8f) b0=%.8e\n",
                   fc, Q, n, d1, d4, d8, a1, a2, b0);
        }
    }
    return 0;
}
