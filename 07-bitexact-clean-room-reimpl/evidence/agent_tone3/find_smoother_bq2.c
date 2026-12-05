#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>

// Also test vDSP_biquad AND 3-tier TDF-II biquad AND 2nd-order Butterworth with fc = 20 Hz!
typedef struct { float b0,b1,b2,a1,a2, H[8],C1[8],C2[8]; } Bq3;
static void bq3_init(Bq3 *q, float b0, float b1, float b2, float a1, float a2) {
    q->b0=b0; q->b1=b1; q->b2=b2; q->a1=a1; q->a2=a2;
    double bd0=b0,bd1=b1,bd2=b2,ad1=a1,ad2=a2,z1=0,z2=0;
    for(int k=0;k<8;k++){double x=(k==0)?1.0:0.0, y=bd0*x+z1; z1=bd1*x-ad1*y+z2; z2=bd2*x-ad2*y; q->H[k]=(float)y;}
    z1=1;z2=0; for(int k=0;k<8;k++){double y=z1; z1=-ad1*y+z2; z2=-ad2*y; q->C1[k]=(float)y;}
    z1=0;z2=1; for(int k=0;k<8;k++){double y=z1; z1=-ad1*y+z2; z2=-ad2*y; q->C2[k]=(float)y;}
}
static float run3(float b0, float b1, float b2, float a1, float a2, float val, int bs) {
    Bq3 q; bq3_init(&q, b0, b1, b2, a1, a2);
    float x[8], y[8]; for(int i=0;i<8;i++) x[i]=val;
    float z1=0, z2=0;
    for(int blk=0; blk<24000/bs; blk++) {
        if(bs==8){
            for(int k=0;k<4;k++){float acc=q.H[k]*x[0]; for(int j=1;j<=k;j++) acc=fmaf(q.H[k-j],x[j],acc); y[k]=fmaf(q.C2[k],z2,fmaf(q.C1[k],z1,acc));}
            for(int k=4;k<8;k++){float A=fmaf(q.C1[k],z1,fmaf(q.H[k-3],x[3],fmaf(q.H[k-2],x[2],fmaf(q.H[k-1],x[1],q.H[k]*x[0])))); float B=fmaf(q.C2[k],z2,q.H[k-4]*x[4]); for(int j=5;j<=k;j++) B=fmaf(q.H[k-j],x[j],B); y[k]=A+B;}
            z1=fmaf(-q.a1,y[7],fmaf(-q.a2,y[6],fmaf(q.b1,x[7],q.b2*x[6])));
            z2=fmaf(-q.a2,y[7],q.b2*x[7]);
        } else if(bs==4){
            for(int k=0;k<4;k++){float acc=q.H[k]*x[0]; for(int j=1;j<=k;j++) acc=fmaf(q.H[k-j],x[j],acc); y[k]=fmaf(q.C2[k],z2,fmaf(q.C1[k],z1,acc));}
            z1=fmaf(-q.a1,y[3],fmaf(-q.a2,y[2],fmaf(q.b1,x[3],q.b2*x[2])));
            z2=fmaf(-q.a2,y[3],q.b2*x[3]);
        } else {
            float xv=x[0], yv=fmaf(q.b0,xv,z1);
            z1=fmaf(-q.a1,yv,fmaf(q.b1,xv,z2));
            z2=fmaf(q.b2,xv,-q.a2*yv);
            y[0]=yv;
        }
    }
    return y[bs-1];
}
static float run_vdsp(float b0, float b1, float b2, float a1, float a2, float val, int bs) {
    double c[5] = {b0, b1, b2, a1, a2};
    vDSP_biquad_Setup s = vDSP_biquad_CreateSetup(c, 1);
    float d[4] = {0}, x[8], y[8];
    for(int i=0;i<8;i++) x[i]=val;
    for(int blk=0; blk<24000/bs; blk++) vDSP_biquad(s, d, x, 1, y, 1, bs);
    vDSP_biquad_DestroySetup(s);
    return y[bs-1];
}

int main(void) {
    // Check BOTH 3-tier AND vDSP_biquad at a1=-1.99598626, a2=0.99599312 AND at fc=20Hz Butterworth/Bessel/Q=0.65!
    const double PId = 3.14159265358979323846;
    double tests[][2] = {{20.0, 0.70710678}, {20.0, 0.65}, {20.0, 0.652755}, {20.0212, 0.652755}, {18.5, 0.70710678}, {15.0, 0.70710678}};
    for (int i=0; i<6; i++) {
        double fc=tests[i][0], Q=tests[i][1];
        double K=tan(PId*fc/48000.0), d=1+K/Q+K*K;
        float a1=(float)(2*(K*K-1)/d), a2=(float)((1-K/Q+K*K)/d), b0=(float)(K*K/d);
        printf("fc=%7.4f Q=%7.5f (a1=%.7f a2=%.7f b0=%.8e):\n", fc, Q, a1, a2, b0);
        printf("  3tier(K2/d): bs1=%+.5f bs4=%+.5f bs8=%+.5f\n",
               20*log10(run3(b0,2*b0,b0,a1,a2,1.0f,1)), 20*log10(run3(b0,2*b0,b0,a1,a2,1.0f,4)), 20*log10(run3(b0,2*b0,b0,a1,a2,1.0f,8)));
        printf("  vDSP (K2/d): bs1=%+.5f bs4=%+.5f bs8=%+.5f\n",
               20*log10(run_vdsp(b0,2*b0,b0,a1,a2,1.0f,1)), 20*log10(run_vdsp(b0,2*b0,b0,a1,a2,1.0f,4)), 20*log10(run_vdsp(b0,2*b0,b0,a1,a2,1.0f,8)));
    }
    // Wait: WHAT ABOUT A 2ND-ORDER BUTTERWORTH AT fc = 20 Hz WITH b0 = (1+a1+a2)/4 in vDSP_biquad?!
    // AND WHAT ABOUT A 1-POLE + 1-POLE (TWO CASCADED 1ST-ORDER) OR CRITICALLY DAMPED?!
    printf("\nCheck vDSP_biquad with fc=15..25 Hz (Q=0.5, 0.577, 0.65, 0.7071):\n");
    for (int fci=15; fci<=25; fci++) {
        double fc = fci, Q = 0.7071067811865476;
        double K=tan(PId*fc/48000.0), d=1+K/Q+K*K;
        float a1=(float)(2*(K*K-1)/d), a2=(float)((1-K/Q+K*K)/d), b0=(float)(K*K/d);
        printf("  vDSP fc=%2d Q=.707: bs1=%+.5f bs4=%+.5f bs8=%+.5f\n", fci,
               20*log10(run_vdsp(b0,2*b0,b0,a1,a2,1.0f,1)), 20*log10(run_vdsp(b0,2*b0,b0,a1,a2,1.0f,4)), 20*log10(run_vdsp(b0,2*b0,b0,a1,a2,1.0f,8)));
    }
    return 0;
}
