#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

static void compute_deesser_coeffs(double freq, double strength, double Q, double sr,
                                   double pre[5], double post[5]) {
    double w0 = 2.0 * M_PI * freq / sr;
    double G  = pow(10.0, strength / 20.0);
    double sig = w0 / (2.0 * Q);
    double disc_p = w0 * w0 - sig * sig;
    double a1_b = -2.0 * exp(-sig) * cos(sqrt(disc_p));
    double a2_b = exp(-2.0 * sig);
    double s32 = sqrt(3.0) * 0.5;
    double r1 = 1.0 + 0.5 * a1_b - 0.5 * a2_b, i1 = s32 * (a1_b + a2_b);
    double r2 = 1.0 - 0.5 * a1_b - 0.5 * a2_b, i2 = s32 * (a1_b - a2_b);
    double A1 = r1 * r1 + i1 * i1, A2 = r2 * r2 + i2 * i2;
    double w1 = M_PI / 3.0, w2 = 2.0 * M_PI / 3.0;
    double d1 = w0 * w0 - w1 * w1, d2 = w0 * w0 - w2 * w2;
    double n1 = w0 * w1 * G / Q, k1 = w0 * w1 / Q;
    double n2 = w0 * w2 * G / Q, k2 = w0 * w2 / Q;
    double h1_sq = (d1 * d1 + n1 * n1) / (d1 * d1 + k1 * k1);
    double h2_sq = (d2 * d2 + n2 * n2) / (d2 * d2 + k2 * k2);
    double s0 = 1.0 + a1_b + a2_b;
    double M0 = s0 * s0, M1 = A1 * h1_sq, M2 = A2 * h2_sq;
    double B1 = M0 - 2.0 * M1 + 2.0 * M2;
    double B2 = 2.0 * M1 - (4.0 / 3.0) * M0 - (2.0 / 3.0) * M2;
    double sB1 = sqrt(B1);
    double W = 0.5 * (s0 + sB1), b1_b = 0.5 * (s0 - sB1);
    double b0_b = 0.5 * (W + sqrt(W * W + B2)), b2_b = W - b0_b;
    post[0] = b0_b; post[1] = b1_b; post[2] = b2_b; post[3] = a1_b; post[4] = a2_b;
    pre[0] = 1.0 / b0_b; pre[1] = a1_b / b0_b; pre[2] = a2_b / b0_b; pre[3] = b1_b / b0_b; pre[4] = b2_b / b0_b;
}

int main(void) {
    double pre[5], post[5];
    compute_deesser_coeffs(10000.0, 12.0, 1.0, 48000.0, pre, post);

    printf("=== 1. Test vDSP_biquad (f32) on DeEsser flav=0 unit impulse (bs=1,2,3,4,8,512) ===\n");
    printf("  Oracle flav=0 y[100..105]: [1.0, +9.84567e-09, +1.53750e-08, +9.68765e-09, +9.47110e-09, -7.14836e-09]\n");

    vDSP_biquad_Setup sp = vDSP_biquad_CreateSetup(pre, 1);
    vDSP_biquad_Setup sb = vDSP_biquad_CreateSetup(post, 1);
    /* Also test with pre/post cast to float32 before CreateSetup */
    double pre_f[5], post_f[5];
    for (int i = 0; i < 5; i++) { pre_f[i] = (double)(float)pre[i]; post_f[i] = (double)(float)post[i]; }
    vDSP_biquad_Setup spf = vDSP_biquad_CreateSetup(pre_f, 1);
    vDSP_biquad_Setup sbf = vDSP_biquad_CreateSetup(post_f, 1);

    float imp[1024] = {0}; imp[100] = 1.0f;
    float y512[1024], y1[1024], y2[1024], y4[1024], mid[1024];

    for (int q = 0; q < 2; q++) {
        vDSP_biquad_Setup s1 = q ? spf : sp, s2 = q ? sbf : sb;
        int bss[] = {1, 2, 4, 8, 512};
        float outs[5][1024];
        for (int bi = 0; bi < 5; bi++) {
            int bs = bss[bi];
            float d1[4] = {0}, d2[4] = {0};
            for (int p = 0; p < 1024; p += bs) {
                vDSP_biquad(s1, d1, imp + p, 1, mid + p, 1, (vDSP_Length)bs);
                vDSP_biquad(s2, d2, mid + p, 1, outs[bi] + p, 1, (vDSP_Length)bs);
            }
        }
        int d12 = 0, d24 = 0, d48 = 0, d85 = 0;
        for (int i = 0; i < 1024; i++) {
            if (f2u(outs[0][i]) != f2u(outs[1][i])) d12++;
            if (f2u(outs[1][i]) != f2u(outs[2][i])) d24++;
            if (f2u(outs[2][i]) != f2u(outs[3][i])) d48++;
            if (f2u(outs[3][i]) != f2u(outs[4][i])) d85++;
        }
        printf("  vDSP_biquad(q=%d): diffs (1v2=%d, 2v4=%d, 4v8=%d, 8v512=%d)\n", q, d12, d24, d48, d85);
        printf("    y512[100..105] = [%.8g, %+.6e, %+.6e, %+.6e, %+.6e, %+.6e]\n",
               outs[4][100], outs[4][101], outs[4][102], outs[4][103], outs[4][104], outs[4][105]);
    }

    /* Also test scalar f32 TDF-II (non-FMA and FMA) and DF-I! */
    printf("\n=== 2. Test scalar f32 TDF-II (FMA vs non-FMA) ===\n");
    for (int fma = 0; fma < 2; fma++) {
        float y[1024] = {0};
        float z1a = 0, z2a = 0, z1b = 0, z2b = 0;
        float b0a = (float)pre[0], b1a = (float)pre[1], b2a = (float)pre[2], a1a = (float)pre[3], a2a = (float)pre[4];
        float b0b = (float)post[0], b1b = (float)post[1], b2b = (float)post[2], a1b = (float)post[3], a2b = (float)post[4];
        for (int i = 0; i < 1024; i++) {
            float x = imp[i], m, o;
            if (!fma) {
                m = b0a * x + z1a; z1a = b1a * x - a1a * m + z2a; z2a = b2a * x - a2a * m;
                o = b0b * m + z1b; z1b = b1b * m - a1b * o + z2b; z2b = b2b * m - a2b * o;
            } else {
                m = fmaf(b0a, x, z1a); z1a = fmaf(-a1a, m, fmaf(b1a, x, z2a)); z2a = fmaf(b2a, x, -a2a * m);
                o = fmaf(b0b, m, z1b); z1b = fmaf(-a1b, o, fmaf(b1b, m, z2b)); z2b = fmaf(b2b, m, -a2b * o);
            }
            y[i] = o;
        }
        printf("  scalar TDF-II fma=%d: y[100..105] = [%.8g, %+.6e, %+.6e, %+.6e, %+.6e, %+.6e]\n",
               fma, y[100], y[101], y[102], y[103], y[104], y[105]);
    }
    return 0;
}
