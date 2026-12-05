#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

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
static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

int main(void) {
    // Only search b0 in steps of 1e-9 (~30 steps!) x a1 in [-1.99610..-1.99594] (~1300 steps) => 39,000 total (< 1 sec!)
    // Exact targets from Table 1 (bs=512 minus hard-knee ideal):
    float G_pts[5]  = { 1.0f,   0.71827f, 0.64016f, 0.57054f, 0.501187f };
    double T_off[5] = { 0.1179, 0.1588,   0.0142,   0.1331,   0.1053 };

    uint32_t ua1_lo = f2u(-1.99594f), ua1_hi = f2u(-1.99610f);
    double best_err = 1e9;
    float best_a1=0, best_a2=0, best_b0=0;
    for (uint32_t ua1 = ua1_lo; ua1 <= ua1_hi; ua1++) {
        float a1 = u2f(ua1);
        float a2 = (float)((114.0 / 16777216.0 - 1.0) - (double)a1);
        if (fabs((1.0 + (double)a1 + (double)a2) * 16777216.0 - 114.0) > 1e-6) continue;
        for (int bi = 0; bi <= 24; bi++) {
            float b0 = 1.696e-6f + bi * 1.0e-9f;
            Bq3 q; bq3_init(&q, b0, 2.0f*b0, b0, a1, a2);
            double o0 = 20.0*log10(ss8(&q, 1.0f));
            if (fabs(o0 - 0.1179) > 0.025) continue;
            double o2 = 20.0*log10(ss8(&q, G_pts[2]) / G_pts[2]);
            if (fabs(o2 - 0.0142) > 0.035) continue;
            double os[5]; os[0]=o0; os[2]=o2;
            os[1] = 20.0*log10(ss8(&q, G_pts[1]) / G_pts[1]);
            os[3] = 20.0*log10(ss8(&q, G_pts[3]) / G_pts[3]);
            os[4] = 20.0*log10(ss8(&q, G_pts[4]) / G_pts[4]);
            double o4 = 20.0*log10(ss4(&q, 1.0f));
            double o1 = 20.0*log10(ss1(&q, 1.0f));
            double err = (o4 - 0.0350)*(o4 - 0.0350) + o1*o1;
            for (int p=0;p<5;p++) { double d = os[p] - T_off[p]; err += d*d; }
            if (err < best_err) { best_err = err; best_a1 = a1; best_a2 = a2; best_b0 = b0; }
            if (err < 0.0025) {
                printf("HIT err=%.5f | a1=%.8f a2=%.8f b0=%.6e | bs1=%+.4f bs4=%+.4f bs8=[%+.4f %+.4f %+.4f %+.4f %+.4f]\n",
                       err, a1, a2, b0, o1, o4, os[0], os[1], os[2], os[3], os[4]);
            }
        }
    }
    printf("Best err=%.5f: a1=%.9f a2=%.9f b0=%.7e\n", best_err, best_a1, best_a2, best_b0);
    return 0;
}
