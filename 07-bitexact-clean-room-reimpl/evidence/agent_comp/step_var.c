
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
extern void lsm_biquad_init(void *q, float b0, float b1, float b2, float a1, float a2);
extern void lsm_biquad_process_block(void *q, const float *in, float *out, size_t n);

void test_step_variants(float mk_db, double rt_ms, int w_mode, int mk_mode, int rel_mode, int fir_mode,
                        float *outL, size_t n) {
    const double fs = 48000.0;
    float mk_lin;
    if (mk_mode == 0) mk_lin = (float)pow(10.0, (double)mk_db / 20.0);
    else if (mk_mode == 1) mk_lin = powf(10.0f, mk_db / 20.0f);
    else if (mk_mode == 2) mk_lin = __exp10f(mk_db * 0.05f);
    else mk_lin = expf(mk_db * (float)(M_LN10 / 20.0));

    float w48[48];
    if (w_mode == 0) {
        double sw = 0.0, wt[48];
        for (int i=0;i<48;i++){ wt[i]=sin(M_PI*(i+1)/49.0); sw+=wt[i]; }
        for (int i=0;i<48;i++) w48[i] = (float)(wt[i]/sw);
    } else if (w_mode == 1) {
        float sw = 0.0f;
        for (int i=0;i<48;i++){ w48[i]=sinf((float)M_PI*(float)(i+1)/49.0f); sw+=w48[i]; }
        for (int i=0;i<48;i++) w48[i] /= sw;
    } else if (w_mode == 2) {
        /* 0..47 -> i/48? No, we verified i+1/49 earlier; try float32 sum of double taps! */
        double sw = 0.0, wt[48];
        for (int i=0;i<48;i++){ wt[i]=sin(M_PI*(i+1)/49.0); sw+=wt[i]; }
        float s32 = 0.0f;
        for (int i=0;i<48;i++){ w48[i]=(float)wt[i]; s32 += w48[i]; }
        for (int i=0;i<48;i++) w48[i] /= s32;
    } else if (w_mode == 3) {
        /* Hann? No, half-sine; try i+0.5 / 48.0! */
        double sw = 0.0, wt[48];
        for (int i=0;i<48;i++){ wt[i]=sin(M_PI*(i+0.5)/48.0); sw+=wt[i]; }
        for (int i=0;i<48;i++) w48[i] = (float)(wt[i]/sw);
    }
    float w48_rev[48];
    for (int i=0;i<48;i++) w48_rev[47-i] = w48[i];

    double k50 = tan(M_PI*50.0/fs);
    float b0_50 = (float)(k50/(1.0+k50)), a1_50 = (float)((k50-1.0)/(1.0+k50));
    __attribute__((aligned(16))) char bq50[2048];
    lsm_biquad_init(bq50, b0_50, b0_50, 0.0f, a1_50, 0.0f);

    float *g_in = malloc((47 + n) * 4);
    float *gf = malloc(n * 4);
    float *gs = malloc(n * 4);
    for (int i=0;i<47;i++) g_in[i] = 1.0f;

    double tau = rt_ms * 0.001 * fs;
    double d_a = (rt_ms > 0.0) ? exp(-1.0 / tau) : 0.0;
    float f_a = (float)d_a;
    float f_b = (rt_ms > 0.0) ? (float)(-expm1(-1.0 / tau)) : 1.0f;
    float f_a2 = (rt_ms > 0.0) ? expf(-1.0f / (float)tau) : 0.0f;
    double dg = 1.0; float fg = 1.0f;
    for (size_t i=0;i<n;i++) {
        if (mk_lin < fg || rt_ms <= 0.0) { fg = mk_lin; dg = mk_lin; }
        else if (rel_mode == 0) { dg = d_a*dg + (1.0-d_a)*(double)mk_lin; fg = (float)dg; }
        else if (rel_mode == 1) { fg = fg + f_b*(mk_lin - fg); }
        else if (rel_mode == 2) { fg = fmaf(f_b, mk_lin - fg, fg); }
        else if (rel_mode == 3) { fg = fmaf(f_a, fg, f_b * mk_lin); }
        else if (rel_mode == 4) { fg = fmaf(f_a2, fg, (1.0f - f_a2) * mk_lin); }
        else if (rel_mode == 5) { float b2 = (float)(1.0 - d_a); fg = fmaf(f_a, fg, b2 * mk_lin); }
        g_in[47 + i] = fg;
    }
    if (fir_mode == 0) {
        vDSP_conv(g_in, 1, w48_rev, 1, gf, 1, n, 48);
    } else if (fir_mode == 1) {
        for (size_t i=0;i<n;i++){
            float s=0; for (int k=0;k<48;k++) s = fmaf(w48[k], g_in[47+i-k], s); gf[i]=s;
        }
    } else {
        for (size_t i=0;i<n;i++){
            float s=0; for (int k=0;k<48;k++) s += w48[k] * g_in[47+i-k]; gf[i]=s;
        }
    }
    lsm_biquad_process_block(bq50, gf, gs, n);
    for (size_t i=0;i<n;i++) {
        float f = gf[i], s = gs[i];
        outL[i] = (f < s && s > 1e-20f) ? (f + (f/s)*(f/s)*(s - f)) : s;
    }
    free(g_in); free(gf); free(gs);
}
