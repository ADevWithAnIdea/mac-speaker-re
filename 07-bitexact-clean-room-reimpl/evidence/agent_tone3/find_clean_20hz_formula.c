#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { float b0,b1,b2,a1,a2, H[8],C1[8],C2[8], z1,z2; } Bq3;
static void bq3_init(Bq3 *q, float b0, float b1, float b2, float a1, float a2) {
    q->b0=b0; q->b1=b1; q->b2=b2; q->a1=a1; q->a2=a2; q->z1=0; q->z2=0;
    double bd0=b0,bd1=b1,bd2=b2,ad1=a1,ad2=a2,z1=0,z2=0;
    for(int k=0;k<8;k++){double x=(k==0)?1.0:0.0, y=bd0*x+z1; z1=bd1*x-ad1*y+z2; z2=bd2*x-ad2*y; q->H[k]=(float)y;}
    z1=1;z2=0; for(int k=0;k<8;k++){double y=z1; z1=-ad1*y+z2; z2=-ad2*y; q->C1[k]=(float)y;}
    z1=0;z2=1; for(int k=0;k<8;k++){double y=z1; z1=-ad1*y+z2; z2=-ad2*y; q->C2[k]=(float)y;}
}
static inline float ss8(Bq3 *q, float target) {
    float z1 = target * (1.0f - q->b0), z2 = target * (q->b2 - q->a2), y[8];
    for (int iter = 0; iter < 400; iter++) {
        for(int k=0;k<4;k++){float acc=q->H[k]*target; for(int j=1;j<=k;j++) acc=fmaf(q->H[k-j],target,acc); y[k]=fmaf(q->C2[k],z2,fmaf(q->C1[k],z1,acc));}
        for(int k=4;k<8;k++){float A=fmaf(q->C1[k],z1,fmaf(q->H[k-3],target,fmaf(q->H[k-2],target,fmaf(q->H[k-1],target,q->H[k]*target)))); float B=fmaf(q->C2[k],z2,q->H[k-4]*target); for(int j=5;j<=k;j++) B=fmaf(q->H[k-j],target,B); y[k]=A+B;}
        z1=fmaf(-q->a1,y[7],fmaf(-q->a2,y[6],fmaf(q->b1,target,q->b2*target)));
        z2=fmaf(-q->a2,y[7],q->b2*target);
    }
    return y[7];
}
static inline float ss4(Bq3 *q, float target) {
    float z1 = target * (1.0f - q->b0), z2 = target * (q->b2 - q->a2), y[4];
    for (int iter = 0; iter < 800; iter++) {
        for(int k=0;k<4;k++){float acc=q->H[k]*target; for(int j=1;j<=k;j++) acc=fmaf(q->H[k-j],target,acc); y[k]=fmaf(q->C2[k],z2,fmaf(q->C1[k],z1,acc));}
        z1=fmaf(-q->a1,y[3],fmaf(-q->a2,y[2],fmaf(q->b1,target,q->b2*target)));
        z2=fmaf(-q->a2,y[3],q->b2*target);
    }
    return y[3];
}
static inline float ss1(Bq3 *q, float target) {
    float z1 = target * (1.0f - q->b0), z2 = target * (q->b2 - q->a2), yv = target;
    for (int iter = 0; iter < 3000; iter++) {
        yv = fmaf(q->b0, target, z1);
        z1 = fmaf(-q->a1, yv, fmaf(q->b1, target, z2));
        z2 = fmaf(q->b2, target, -q->a2 * yv);
    }
    return yv;
}

static void check_one(const char *name, float b0, float a1, float a2) {
    double n = (1.0 + (double)a1 + (double)a2) * 16777216.0;
    if (fabs(n - 114.0) > 0.5) return;
    Bq3 q; bq3_init(&q, b0, 2*b0, b0, a1, a2);
    double g1 = 20*log10(ss1(&q, 1.0f));
    double g4 = 20*log10(ss4(&q, 1.0f));
    double g8 = 20*log10(ss8(&q, 1.0f));
    double g8_387 = 20*log10(ss8(&q, 0.64016f) / 0.64016f);
    double g8_5 = 20*log10(ss8(&q, 0.501187f) / 0.501187f);
    if (fabs(g1) < 0.01 && fabs(g8 - 0.118) < 0.015 && fabs(g8_387 - 0.014) < 0.025) {
        printf("%-32s | a1=%.8f a2=%.8f b0=%.6e | bs1=%+.4f bs4=%+.4f bs8=%+.4f d387=%+.4f d6=%+.4f\n",
               name, a1, a2, b0, g1, g4, g8, g8_387, g8_5);
    }
}

int main(void) {
    double fs = 48000.0;
    const float PIf = 3.14159265358979323846f;
    // Test clean Qs and clean fcs across:
    //   1. Bilinear f64->f32
    //   2. Bilinear f32
    //   3. RBJ f64->f32
    //   4. RBJ f32
    //   5. Matched-Z / Impulse-invariant poles + b0=(1+a1+a2)/4 or w0^2/4!
    double fcs[] = {19.89436789, 19.9, 19.95, 20.0, 20.05};
    double Qs[]  = {0.65, 0.653, 0.654, 0.655, 0.656, 0.6565, 0.657, 0.66, 0.6666667, 0.70710678};
    char buf[64];
    for (int fi=0; fi<5; fi++) {
        for (int qi=0; qi<10; qi++) {
            double fc = fcs[fi], Q = Qs[qi];
            // 1. Bilin f64
            { double K=tan(M_PI*fc/fs), d=1+K/Q+K*K;
              snprintf(buf,64,"bilin64 fc=%.2f Q=%.4f",fc,Q);
              check_one(buf, (float)(K*K/d), (float)(2*(K*K-1)/d), (float)((1-K/Q+K*K)/d)); }
            // 2. Bilin f32
            { float K=tanf(PIf*(float)fc/(float)fs), d=1.0f+K/(float)Q+K*K;
              snprintf(buf,64,"bilin32 fc=%.2f Q=%.4f",fc,Q);
              check_one(buf, (K*K)/d, 2.0f*(K*K-1.0f)/d, (1.0f-K/(float)Q+K*K)/d); }
            // 3. RBJ f64
            { double w=2*M_PI*fc/fs, al=sin(w)/(2*Q), d=1+al;
              snprintf(buf,64,"rbj64   fc=%.2f Q=%.4f",fc,Q);
              check_one(buf, (float)(0.5*(1-cos(w))/d), (float)(-2*cos(w)/d), (float)((1-al)/d)); }
            // 4. RBJ f32
            { float w=2*PIf*(float)fc/(float)fs, al=sinf(w)/(2*(float)Q), d=1+al;
              snprintf(buf,64,"rbj32   fc=%.2f Q=%.4f",fc,Q);
              check_one(buf, 0.5f*(1-cosf(w))/d, -2*cosf(w)/d, (1-al)/d); }
            // 5. Imp-inv poles (double->float) + exact w0^2/4 b0
            { double w=2*M_PI*fc/fs, sig=w/(2*Q), wd=sqrt(w*w-sig*sig);
              double a1d=-2*exp(-sig)*cos(wd), a2d=exp(-2*sig), b0d=0.25*(1+a1d+a2d);
              snprintf(buf,64,"imp64   fc=%.2f Q=%.4f",fc,Q);
              check_one(buf, (float)b0d, (float)a1d, (float)a2d); }
            // 6. Imp-inv poles (float32) + b0=(1+a1+a2)/4 in double
            { float w=2*PIf*(float)fc/(float)fs, sig=w/(2*(float)Q), wd=sqrtf(w*w-sig*sig);
              float a1=-2*expf(-sig)*cosf(wd), a2=expf(-2*sig);
              double b0d=0.25*(1.0 + (-2*exp(-(double)sig)*cos((double)wd)) + exp(-2.0*(double)sig));
              snprintf(buf,64,"imp32   fc=%.2f Q=%.4f",fc,Q);
              check_one(buf, (float)b0d, a1, a2); }
        }
    }
    return 0;
}
