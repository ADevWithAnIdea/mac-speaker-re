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
static inline void bq3_step8(Bq3 *q, float xv, float *y_out) {
    float z1=q->z1, z2=q->z2;
    float y[8];
    for(int k=0;k<4;k++){float acc=q->H[k]*xv; for(int j=1;j<=k;j++) acc=fmaf(q->H[k-j],xv,acc); y[k]=fmaf(q->C2[k],z2,fmaf(q->C1[k],z1,acc));}
    for(int k=4;k<8;k++){float A=fmaf(q->C1[k],z1,fmaf(q->H[k-3],xv,fmaf(q->H[k-2],xv,fmaf(q->H[k-1],xv,q->H[k]*xv)))); float B=fmaf(q->C2[k],z2,q->H[k-4]*xv); for(int j=5;j<=k;j++) B=fmaf(q->H[k-j],xv,B); y[k]=A+B;}
    q->z1=fmaf(-q->a1,y[7],fmaf(-q->a2,y[6],fmaf(q->b1,xv,q->b2*xv)));
    q->z2=fmaf(-q->a2,y[7],q->b2*xv);
    *y_out = y[7];
}
static inline float ss8(Bq3 *q, float target) {
    // Initialize near target for fast convergence (exact fixed point of 8-wide map from above/below)
    q->z1 = target * (1.0f - q->b0);
    q->z2 = target * (q->b2 - q->a2);
    float y = target;
    for (int i = 0; i < 600; i++) bq3_step8(q, target, &y);
    return y;
}
static inline float ss4(Bq3 *q, float target) {
    q->z1 = target * (1.0f - q->b0);
    q->z2 = target * (q->b2 - q->a2);
    float z1 = q->z1, z2 = q->z2, y[4];
    for (int iter = 0; iter < 1200; iter++) {
        for(int k=0;k<4;k++){float acc=q->H[k]*target; for(int j=1;j<=k;j++) acc=fmaf(q->H[k-j],target,acc); y[k]=fmaf(q->C2[k],z2,fmaf(q->C1[k],z1,acc));}
        z1=fmaf(-q->a1,y[3],fmaf(-q->a2,y[2],fmaf(q->b1,target,q->b2*target)));
        z2=fmaf(-q->a2,y[3],q->b2*target);
    }
    return y[3];
}
static inline float ss1(Bq3 *q, float target) {
    q->z1 = target * (1.0f - q->b0);
    q->z2 = target * (q->b2 - q->a2);
    float z1 = q->z1, z2 = q->z2, yv = target;
    for (int iter = 0; iter < 5000; iter++) {
        yv = fmaf(q->b0, target, z1);
        z1 = fmaf(-q->a1, yv, fmaf(q->b1, target, z2));
        z2 = fmaf(q->b2, target, -q->a2 * yv);
    }
    return yv;
}

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

int main(void) {
    // Measured exact oracle targets on Tone1 Slot 1 (from Table 1):
    //   G = 1.000000: bs1 = +0.0000 dB, bs4 = +0.0350 dB, bs8 = +0.1179 dB
    //   L=-22 (G=0.8059): bs8 - bs1 = +0.0996 -> bs8_off ≈ +0.111 dB (bs8 = -1.7629 vs ideal -1.8742)
    //   L=-20 (G=0.7183): bs8 = -2.7154 vs ideal -2.8742 -> off = +0.1588 dB
    //   L=-18 (G=0.6401): bs8 = -3.8600 vs ideal -3.8742 -> off = +0.0142 dB  <-- HUGE SIGNATURE DIP!
    //   L=-16 (G=0.5705): bs8 = -4.7411 vs ideal -4.8742 -> off = +0.1331 dB
    //   L=-15 (G=0.5386): bs8 = -5.2262 vs ideal -5.3742 -> off = +0.1480 dB
    //   L=-10 (G=0.5012): bs8 = -5.8947 vs ideal -6.0000 -> off = +0.1053 dB
    float G_pts[5] = { 1.0f, 0.71827f, 0.64016f, 0.57054f, 0.501187f };
    double T_off[5]= { 0.1179, 0.1588, 0.0142, 0.1331, 0.1053 };

    // Search a1 in [-1.99610 .. -1.99590] (with a2 = (114*2^-24 - 1.0) - a1 EXACT!)
    // and b0 in [1.695e-6 .. 1.725e-6]
    uint32_t ua1_lo = f2u(-1.99590f), ua1_hi = f2u(-1.99612f); // negative floats: larger uint = more negative
    uint32_t ub0_lo = f2u(1.695e-6f), ub0_hi = f2u(1.725e-6f);
    printf("Searching a1 ULP count = %u, b0 ULP count = %u\n", ua1_hi - ua1_lo + 1, ub0_hi - ub0_lo + 1);

    int hits = 0;
    double best_err = 1e9;
    float best_a1 = 0, best_a2 = 0, best_b0 = 0;
    for (uint32_t ua1 = ua1_lo; ua1 <= ua1_hi; ua1++) {
        float a1 = u2f(ua1);
        float a2 = (float)((114.0 / 16777216.0 - 1.0) - (double)a1);
        // Verify exact 114
        if (fabs((1.0 + (double)a1 + (double)a2) * 16777216.0 - 114.0) > 1e-6) continue;
        for (uint32_t ub0 = ub0_lo; ub0 <= ub0_hi; ub0 += 4) {
            float b0 = u2f(ub0);
            Bq3 q; bq3_init(&q, b0, 2.0f*b0, b0, a1, a2);
            double o0 = 20.0*log10(ss8(&q, 1.0f));
            if (fabs(o0 - 0.1179) > 0.015) continue;
            double o2 = 20.0*log10(ss8(&q, G_pts[2]) / G_pts[2]);
            if (fabs(o2 - 0.0142) > 0.025) continue;
            // Refine b0 at 1-ULP step around ub0!
            for (int db = -4; db <= 4; db++) {
                float b0f = u2f(ub0 + db);
                Bq3 qf; bq3_init(&qf, b0f, 2.0f*b0f, b0f, a1, a2);
                double err = 0;
                double os[5];
                for (int p = 0; p < 5; p++) {
                    os[p] = 20.0*log10(ss8(&qf, G_pts[p]) / G_pts[p]);
                    double d = os[p] - T_off[p];
                    err += d*d;
                }
                double o4 = 20.0*log10(ss4(&qf, 1.0f));
                double o1 = 20.0*log10(ss1(&qf, 1.0f));
                err += (o4 - 0.0350)*(o4 - 0.0350) + (o1 - 0.0)*(o1 - 0.0);
                if (err < best_err) {
                    best_err = err; best_a1 = a1; best_a2 = a2; best_b0 = b0f;
                }
                if (err < 0.0005 && hits < 20) {
                    hits++;
                    printf("HIT err=%.6f | a1=%.9f (0x%08x) a2=%.9f b0=%.9e | bs1=%+.4f bs4=%+.4f bs8=[%+.4f, %+.4f, %+.4f, %+.4f, %+.4f]\n",
                           err, a1, f2u(a1), a2, b0f, o1, o4, os[0], os[1], os[2], os[3], os[4]);
                }
            }
        }
    }
    printf("Best err=%.6f: a1=%.9f (0x%08x) a2=%.9f (0x%08x) b0=%.9e (0x%08x)\n",
           best_err, best_a1, f2u(best_a1), best_a2, f2u(best_a2), best_b0, f2u(best_b0));
    return 0;
}
