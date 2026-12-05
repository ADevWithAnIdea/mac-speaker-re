#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float next_ulp(float x, int delta) {
    uint32_t u; memcpy(&u, &x, 4);
    if (x >= 0.0f) u += (uint32_t)delta;
    else u -= (uint32_t)delta;
    float r; memcpy(&r, &u, 4);
    return r;
}

/* Load G1b.f64 (49152 samples) to check transient! */
static double G1b[49152];

static double ss_biquadm_quick(const double c[5], float val, int bs, int n_samp) {
    vDSP_biquadm_Setup st = vDSP_biquadm_CreateSetup(c, 1, 1);
    float in[16], out[16];
    for (int i = 0; i < bs; i++) in[i] = val;
    const float *ins[1] = {in};
    float *outs[1] = {out};
    int nblk = n_samp / bs;
    double acc = 0.0; int cnt = 0;
    for (int b = 0; b < nblk; b++) {
        vDSP_biquadm(st, ins, 1, outs, 1, (vDSP_Length)bs);
        if (b >= (nblk * 3) / 4) {
            for (int i = 0; i < bs; i++) acc += out[i];
            cnt += bs;
        }
    }
    vDSP_biquadm_DestroySetup(st);
    return acc / cnt;
}

/* Also test DynBq3 directly! */
static double ss_dynbq3(float b0, float b1, float b2, float a1, float a2, float val, int bs, int n_samp) {
    double bd0 = b0, bd1 = b1, bd2 = b2, ad1 = a1, ad2 = a2;
    float H[8], C1[8], C2[8];
    double dz1 = 0, dz2 = 0;
    for (int k = 0; k < 8; k++) {
        double x = (k == 0) ? 1.0 : 0.0, y = bd0*x + dz1;
        dz1 = bd1*x - ad1*y + dz2; dz2 = bd2*x - ad2*y; H[k] = (float)y;
    }
    dz1 = 1; dz2 = 0;
    for (int k = 0; k < 8; k++) { double y = dz1; dz1 = -ad1*y + dz2; dz2 = -ad2*y; C1[k] = (float)y; }
    dz1 = 0; dz2 = 1;
    for (int k = 0; k < 8; k++) { double y = dz1; dz1 = -ad1*y + dz2; dz2 = -ad2*y; C2[k] = (float)y; }
    float z1 = 0.0f, z2 = 0.0f;
    float x[8], y[8];
    for (int i = 0; i < 8; i++) x[i] = val;
    int nblk = n_samp / bs;
    double acc = 0.0; int cnt = 0;
    for (int b = 0; b < nblk; b++) {
        if (bs == 8) {
            for (int k = 0; k < 4; k++) {
                float s = H[k]*x[0]; for (int j=1;j<=k;j++) s=fmaf(H[k-j],x[j],s);
                y[k] = fmaf(C2[k], z2, fmaf(C1[k], z1, s));
            }
            for (int k = 4; k < 8; k++) {
                float A = fmaf(C1[k], z1, fmaf(H[k-3],x[3], fmaf(H[k-2],x[2], fmaf(H[k-1],x[1], H[k]*x[0]))));
                float B = fmaf(C2[k], z2, H[k-4]*x[4]);
                for (int j=5;j<=k;j++) B = fmaf(H[k-j],x[j],B);
                y[k] = A + B;
            }
            z1 = fmaf(-a1, y[7], fmaf(-a2, y[6], fmaf(b1, x[7], b2*x[6])));
            z2 = fmaf(-a2, y[7], b2*x[7]);
        } else if (bs == 4) {
            for (int k = 0; k < 4; k++) {
                float s = H[k]*x[0]; for (int j=1;j<=k;j++) s=fmaf(H[k-j],x[j],s);
                y[k] = fmaf(C2[k], z2, fmaf(C1[k], z1, s));
            }
            z1 = fmaf(-a1, y[3], fmaf(-a2, y[2], fmaf(b1, x[3], b2*x[2])));
            z2 = fmaf(-a2, y[3], b2*x[3]);
        } else {
            y[0] = fmaf(b0, val, z1);
            z1 = fmaf(-a1, y[0], fmaf(b1, val, z2));
            z2 = fmaf(b2, val, -a2*y[0]);
        }
        if (b >= (nblk * 3) / 4) { for (int i = 0; i < bs; i++) acc += y[i]; cnt += bs; }
    }
    return acc / cnt;
}

int main(void) {
    /* Compare vDSP_biquadm vs DynBq3 on Q=0.642, 20 Hz */
    double K = tan(M_PI * 20.0 / 48000.0), d = 1.0 + K/0.642 + K*K;
    double c[5] = {K*K/d, 2*K*K/d, K*K/d, 2*(K*K-1)/d, (1-K/0.642+K*K)/d};
    printf("vDSP_biquadm (f64 c): bs1=%.8f bs4=%.8f bs8=%.8f\n",
           ss_biquadm_quick(c, 1.0f, 1, 24576), ss_biquadm_quick(c, 1.0f, 4, 24576), ss_biquadm_quick(c, 1.0f, 8, 24576));
    double cf[5] = {(float)c[0], (float)c[1], (float)c[2], (float)c[3], (float)c[4]};
    printf("vDSP_biquadm (f32 c): bs1=%.8f bs4=%.8f bs8=%.8f\n",
           ss_biquadm_quick(cf, 1.0f, 1, 24576), ss_biquadm_quick(cf, 1.0f, 4, 24576), ss_biquadm_quick(cf, 1.0f, 8, 24576));
    printf("DynBq3       (f32 c): bs1=%.8f bs4=%.8f bs8=%.8f\n",
           ss_dynbq3((float)c[0],(float)c[1],(float)c[2],(float)c[3],(float)c[4], 1.0f, 1, 24576),
           ss_dynbq3((float)c[0],(float)c[1],(float)c[2],(float)c[3],(float)c[4], 1.0f, 4, 24576),
           ss_dynbq3((float)c[0],(float)c[1],(float)c[2],(float)c[3],(float)c[4], 1.0f, 8, 24576));
    printf("Check 1+a1+a2 in f64 = %.12e, 4*b0 = %.12e, ratio = %.8f\n",
           1.0 + cf[3] + cf[4], 4.0*cf[0], 4.0*cf[0] / (1.0 + cf[3] + cf[4]));
    return 0;
}
