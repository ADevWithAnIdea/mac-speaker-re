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
    // Check ALL clean fc in {16, 17, 18, 18.5, 19, 19.5, 20, 20.5, 21, 22, 24, 25} x Q in {0.5, 0.577, 0.65, 0.7071}
    // with float32 RBJ, float32 bilinear, float32 cot (just like LP1!!), and double bilinear!
    const float PIf = 3.14159265358979323846f;
    double fcs[] = {16, 17, 18, 18.5, 19, 19.5, 19.894368, 20, 20.5, 21, 22, 25};
    double Qs[]  = {0.5, 0.57735027, 0.6, 0.65, 0.7071067811865476};
    for (int fi=0; fi<12; fi++)
    for (int qi=0; qi<5; qi++) {
        float fc = (float)fcs[fi], Q = (float)Qs[qi];
        // 1. float32 RBJ
        float w0 = 2.0f*PIf*fc/48000.0f;
        float c = cosf(w0), s = sinf(w0), al = s/(2.0f*Q), a0 = 1.0f + al;
        float a1 = -2.0f*c/a0, a2 = (1.0f-al)/a0;
        float b0 = (1.0f-c)*0.5f/a0;
        int n = (int)llround((1.0+(double)a1+(double)a2)*16777216.0);
        if (n >= 112 && n <= 116) {
            Bq3 q; bq3_init(&q, b0, 2*b0, b0, a1, a2);
            double d1=20*log10(run3(&q,1.0f,1)), d4=20*log10(run3(&q,1.0f,4)), d8=20*log10(run3(&q,1.0f,8));
            printf("f32_RBJ fc=%7.3f Q=%6.4f n=%3d | bs1=%+.5f bs4=%+.5f bs8=%+.5f | a=(%.8f,%.8f) b0=%.8e\n", fc, Q, n, d1, d4, d8, a1, a2, b0);
        }
        // 2. float32 bilinear (tanf)
        float K = tanf(PIf*fc/48000.0f), d = 1.0f + K/Q + K*K;
        a1 = 2.0f*(K*K-1.0f)/d; a2 = (1.0f-K/Q+K*K)/d; b0 = (K*K)/d;
        n = (int)llround((1.0+(double)a1+(double)a2)*16777216.0);
        if (n >= 112 && n <= 116) {
            Bq3 q; bq3_init(&q, b0, 2*b0, b0, a1, a2);
            double d1=20*log10(run3(&q,1.0f,1)), d4=20*log10(run3(&q,1.0f,4)), d8=20*log10(run3(&q,1.0f,8));
            printf("f32_BIL fc=%7.3f Q=%6.4f n=%3d | bs1=%+.5f bs4=%+.5f bs8=%+.5f | a=(%.8f,%.8f) b0=%.8e\n", fc, Q, n, d1, d4, d8, a1, a2, b0);
        }
        // 3. float32 cot (1/tan)
        float g = (float)(1.0/tan((double)PIf*fc/48000.0)), dc = 1.0f + g/Q + g*g;
        a1 = 2.0f*(1.0f-g*g)/dc; a2 = (1.0f-g/Q+g*g)/dc; b0 = 1.0f/dc;
        n = (int)llround((1.0+(double)a1+(double)a2)*16777216.0);
        if (n >= 112 && n <= 116) {
            Bq3 q; bq3_init(&q, b0, 2*b0, b0, a1, a2);
            double d1=20*log10(run3(&q,1.0f,1)), d4=20*log10(run3(&q,1.0f,4)), d8=20*log10(run3(&q,1.0f,8));
            printf("f32_COT fc=%7.3f Q=%6.4f n=%3d | bs1=%+.5f bs4=%+.5f bs8=%+.5f | a=(%.8f,%.8f) b0=%.8e\n", fc, Q, n, d1, d4, d8, a1, a2, b0);
        }
    }
    return 0;
}
