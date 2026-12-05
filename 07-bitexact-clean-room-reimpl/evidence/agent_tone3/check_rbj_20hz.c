#include <math.h>
#include <stdio.h>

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
    // Test RBJ LPF in float32 AND double at fc = 20.0 Hz, Q = 0.60..0.72, AND classic resonant/damped damping ratios!
    double fs = 48000.0;
    for (double fc = 19.8; fc <= 20.2; fc += 0.1) {
        for (double Q = 0.64; Q <= 0.72; Q += 0.005) {
            double w0 = 2.0 * M_PI * fc / fs;
            double al = sin(w0) / (2.0 * Q);
            double d = 1.0 + al;
            float a1 = (float)(-2.0 * cos(w0) / d);
            float a2 = (float)((1.0 - al) / d);
            float b0 = (float)(0.5 * (1.0 - cos(w0)) / d);
            double n = (1.0 + (double)a1 + (double)a2) * 16777216.0;
            if (fabs(n - 114.0) < 0.5) {
                double g1 = 20*log10(ss(b0,a1,a2, 1.0f, 1));
                double g4 = 20*log10(ss(b0,a1,a2, 1.0f, 4));
                double g8 = 20*log10(ss(b0,a1,a2, 1.0f, 8));
                double gm387 = 20*log10(ss(b0,a1,a2, 0.640472f, 8)) + 3.87;
                if (fabs(g1) < 0.01 && fabs(g4 - 0.035) < 0.025 && fabs(g8 - 0.118) < 0.025) {
                    printf("RBJ(d) fc=%4.1f Q=%.3f | n=%.0f | bs1=%+7.4f bs4=%+7.4f bs8=%+7.4f gm387=%+7.4f | a1=%.8f a2=%.8f b0=%.7e\n",
                           fc, Q, n, g1, g4, g8, gm387, a1, a2, b0);
                }
            }
            // Also check float32 b0 = ((1 + a2) + a1) * 0.25f!
            float b0n = ((1.0f + a2) + a1) * 0.25f;
            if (fabs(n - 114.0) < 0.5) {
                double g1 = 20*log10(ss(b0n,a1,a2, 1.0f, 1));
                double g4 = 20*log10(ss(b0n,a1,a2, 1.0f, 4));
                double g8 = 20*log10(ss(b0n,a1,a2, 1.0f, 8));
                if (fabs(g1) < 0.01 && fabs(g4 - 0.035) < 0.025 && fabs(g8 - 0.118) < 0.025) {
                    printf("NORM   fc=%4.1f Q=%.3f | n=%.0f | bs1=%+7.4f bs4=%+7.4f bs8=%+7.4f | b0n=%.7e\n",
                           fc, Q, n, g1, g4, g8, b0n);
                }
            }
        }
    }
    return 0;
}
