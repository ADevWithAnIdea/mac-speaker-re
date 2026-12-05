#include <math.h>
#include <stdio.h>
#include <stdint.h>

typedef struct { float b0,b1,b2,a1,a2, H[8],C1[8],C2[8], z1,z2; } Bq3;
static void bq3_init(Bq3 *q, float b0, float b1, float b2, float a1, float a2) {
    q->b0=b0; q->b1=b1; q->b2=b2; q->a1=a1; q->a2=a2; q->z1=0; q->z2=0;
    double bd0=b0,bd1=b1,bd2=b2,ad1=a1,ad2=a2,z1=0,z2=0;
    for(int k=0;k<8;k++){double x=(k==0)?1.0:0.0, y=bd0*x+z1; z1=bd1*x-ad1*y+z2; z2=bd2*x-ad2*y; q->H[k]=(float)y;}
    z1=1;z2=0; for(int k=0;k<8;k++){double y=z1; z1=-ad1*y+z2; z2=-ad2*y; q->C1[k]=(float)y;}
    z1=0;z2=1; for(int k=0;k<8;k++){double y=z1; z1=-ad1*y+z2; z2=-ad2*y; q->C2[k]=(float)y;}
}
static void bq3_proc(Bq3 *q, const float *in, float *out, size_t n) {
    float z1=q->z1, z2=q->z2; size_t i=0;
    while (i+8 <= n) {
        const float *x=in+i; float *y=out+i;
        for(int k=0;k<4;k++){float acc=q->H[k]*x[0]; for(int j=1;j<=k;j++) acc=fmaf(q->H[k-j],x[j],acc); y[k]=fmaf(q->C2[k],z2,fmaf(q->C1[k],z1,acc));}
        for(int k=4;k<8;k++){float A=fmaf(q->C1[k],z1,fmaf(q->H[k-3],x[3],fmaf(q->H[k-2],x[2],fmaf(q->H[k-1],x[1],q->H[k]*x[0])))); float B=fmaf(q->C2[k],z2,q->H[k-4]*x[4]); for(int j=5;j<=k;j++) B=fmaf(q->H[k-j],x[j],B); y[k]=A+B;}
        z1=fmaf(-q->a1,y[7],fmaf(-q->a2,y[6],fmaf(q->b1,x[7],q->b2*x[6])));
        z2=fmaf(-q->a2,y[7],q->b2*x[7]);
        i += 8;
    }
    while (i+4 <= n) {
        const float *x=in+i; float *y=out+i;
        for(int k=0;k<4;k++){float acc=q->H[k]*x[0]; for(int j=1;j<=k;j++) acc=fmaf(q->H[k-j],x[j],acc); y[k]=fmaf(q->C2[k],z2,fmaf(q->C1[k],z1,acc));}
        z1=fmaf(-q->a1,y[3],fmaf(-q->a2,y[2],fmaf(q->b1,x[3],q->b2*x[2])));
        z2=fmaf(-q->a2,y[3],q->b2*x[3]);
        i += 4;
    }
    while (i < n) {
        float xv=in[i], yv=fmaf(q->b0,xv,z1);
        z1=fmaf(-q->a1,yv,fmaf(q->b1,xv,z2));
        z2=fmaf(q->b2,xv,-q->a2*yv);
        out[i++]=yv;
    }
    q->z1=z1; q->z2=z2;
}

static double ss(float b0, float a1, float a2, float target, size_t bs) {
    Bq3 q; bq3_init(&q, b0, 2.0f*b0, b0, a1, a2);
    float in[512], out[512];
    for (int i=0;i<512;i++) in[i]=target;
    for (int iter=0; iter < 40000/(int)bs; iter++) bq3_proc(&q, in, out, bs);
    return out[bs-1];
}

int main(void) {
    // Check clean analytical (fc, Q) designs in double and float32:
    // Target: 1 + a1 + a2 == 114 * 2^-24, bs1(1.0) ~ 0.000 dB, bs4(1.0) ~ +0.035 dB, bs8(1.0) ~ +0.118 dB!
    // Remember: Butterworth Q=0.7071, Bessel Q=0.57735, Linkwitz-Riley Q=0.5, Critically damped,
    // OR 20 Hz with various Q = 0.60..0.72!
    double fs = 48000.0;
    double Qs[] = {0.57735027, 0.60, 0.625, 0.65, 0.653, 0.654, 0.66, 0.70710678};
    double fcs[] = {19.8, 19.9, 19.91, 19.92, 19.95, 20.0, 20.05};
    printf("fc     Q       | n114 | bs1(1)   bs4(1)   bs8(1)  | bs8(0.501) bs8(0.640) | b0\n");
    for (int fi=0; fi<7; fi++) {
        for (int qi=0; qi<8; qi++) {
            double fc = fcs[fi], Q = Qs[qi];
            double K = tan(M_PI * fc / fs);
            double d = 1.0 + K/Q + K*K;
            float a1 = (float)(2.0*(K*K - 1.0)/d);
            float a2 = (float)((1.0 - K/Q + K*K)/d);
            float b0 = (float)((K*K)/d);
            double n = (1.0 + (double)a1 + (double)a2) * 16777216.0;
            if (fabs(n - 114.0) < 1.5) {
                double g1 = 20*log10(ss(b0,a1,a2, 1.0f, 1));
                double g4 = 20*log10(ss(b0,a1,a2, 1.0f, 4));
                double g8 = 20*log10(ss(b0,a1,a2, 1.0f, 8));
                double gm6 = 20*log10(ss(b0,a1,a2, 0.5011872f, 8));
                double gm387 = 20*log10(ss(b0,a1,a2, 0.640472f, 8)) + 3.87;
                if (fabs(g8 - 0.118) < 0.03) {
                    printf("%5.2f  %.5f | %4.0f | %+7.4f  %+7.4f  %+7.4f | %+7.4f    %+7.4f    | %.7e\n",
                           fc, Q, n, g1, g4, g8, gm6, gm387, b0);
                }
            }
        }
    }
    // Also check exact float32 tanf / f32 design at fc = 20.0 Hz, Q = 0.65..0.71!
    printf("\n--- float32 bilinear at fc = 20.0 Hz ---\n");
    for (double Q = 0.50; Q <= 0.75; Q += 0.01) {
        float K = tanf(3.14159265358979323846f * 20.0f / 48000.0f);
        float d = 1.0f + K/(float)Q + K*K;
        float a1 = 2.0f*(K*K - 1.0f)/d;
        float a2 = (1.0f - K/(float)Q + K*K)/d;
        float b0 = (K*K)/d;
        double n = (1.0 + (double)a1 + (double)a2) * 16777216.0;
        double g1 = 20*log10(ss(b0,a1,a2, 1.0f, 1));
        double g4 = 20*log10(ss(b0,a1,a2, 1.0f, 4));
        double g8 = 20*log10(ss(b0,a1,a2, 1.0f, 8));
        if (fabs(n - 114.0) < 2.5 && fabs(g8 - 0.118) < 0.04) {
            printf("f32 20Hz Q=%.2f | n=%4.0f | bs1=%+7.4f bs4=%+7.4f bs8=%+7.4f | a1=%.8f a2=%.8f b0=%.7e\n",
                   Q, n, g1, g4, g8, a1, a2, b0);
        }
    }
    return 0;
}
