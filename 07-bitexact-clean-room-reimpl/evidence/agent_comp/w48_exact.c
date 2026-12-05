
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
extern void lsm_biquad_init(void *q, float b0, float b1, float b2, float a1, float a2);
extern void lsm_biquad_process_block(void *q, const float *in, float *out, size_t n);

void test_w48_exact(float mk_db, double rt_ms, int w_mode, int qb_mode, int rel_mode, float *outL, size_t n) {
    const double fs = 48000.0;
    float mk_lin = (float)pow(10.0, (double)mk_db / 20.0);
    float w48[48];
    if (w_mode == 0) {
        double sw = 0.0, wt[48];
        for (int i=0;i<48;i++){ wt[i]=sin(M_PI*(i+1)/49.0); sw+=wt[i]; }
        for (int i=0;i<48;i++) w48[i] = (float)(wt[i]/sw);
    } else if (w_mode == 1) {
        /* float32 sinf + vDSP_sve + vDSP_vsdiv */
        for (int i=0;i<48;i++) w48[i] = sinf((float)M_PI * (float)(i+1) / 49.0f);
        float s = 0.0f; vDSP_sve(w48, 1, &s, 48);
        vDSP_vsdiv(w48, 1, &s, w48, 1, 48);
    } else if (w_mode == 2) {
        /* double sin -> float32 + vDSP_sve + vDSP_vsdiv */
        for (int i=0;i<48;i++) w48[i] = (float)sin(M_PI * (i+1) / 49.0);
        float s = 0.0f; vDSP_sve(w48, 1, &s, 48);
        vDSP_vsdiv(w48, 1, &s, w48, 1, 48);
    } else if (w_mode == 3) {
        /* float32 sinf + 1/s * w */
        for (int i=0;i<48;i++) w48[i] = sinf((float)M_PI * (float)(i+1) / 49.0f);
        float s = 0.0f; for (int i=0;i<48;i++) s += w48[i];
        float inv = 1.0f / s;
        for (int i=0;i<48;i++) w48[i] *= inv;
    } else if (w_mode == 4) {
        /* double sin -> float32 + inv = 1.0f / s */
        for (int i=0;i<48;i++) w48[i] = (float)sin(M_PI * (i+1) / 49.0);
        float s = 0.0f; for (int i=0;i<48;i++) s += w48[i];
        float inv = 1.0f / s;
        for (int i=0;i<48;i++) w48[i] *= inv;
    } else if (w_mode == 5) {
        /* Hann window? No, try sin(pi*(i+1)/49) with float32 sum via vDSP_sve and inv = 1.0f/s */
        for (int i=0;i<48;i++) w48[i] = (float)sin(M_PI * (i+1) / 49.0);
        float s = 0.0f; vDSP_sve(w48, 1, &s, 48);
        float inv = 1.0f / s;
        vDSP_vsmul(w48, 1, &inv, w48, 1, 48);
    } else if (w_mode == 6) {
        /* sinf + vDSP_sve + inv * vDSP_vsmul */
        for (int i=0;i<48;i++) w48[i] = sinf((float)M_PI * (float)(i+1) / 49.0f);
        float s = 0.0f; vDSP_sve(w48, 1, &s, 48);
        float inv = 1.0f / s;
        vDSP_vsmul(w48, 1, &inv, w48, 1, 48);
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
    float fa_f = (rt_ms > 0.0) ? expf(-1.0f / (float)tau) : 0.0f;
    float fb_f = 1.0f - fa_f;
    float fg = 1.0f;
    for (size_t i=0;i<n;i++) {
        if (mk_lin < fg || rt_ms <= 0.0) fg = mk_lin;
        else if (rel_mode == 0) fg = fmaf(fa_f, fg, fb_f * mk_lin);
        else if (rel_mode == 1) fg = fa_f * fg + fb_f * mk_lin;
        else if (rel_mode == 2) fg = fmaf(fb_f, mk_lin - fg, fg);
        else if (rel_mode == 3) fg = fg + fb_f * (mk_lin - fg);
        else if (rel_mode == 4) { float b = (float)(-expm1(-1.0/tau)); fg = fmaf(fa_f, fg, b * mk_lin); }
        else if (rel_mode == 5) { float a = (float)exp(-1.0/tau); fg = fmaf(a, fg, (1.0f-a)*mk_lin); }
        g_in[47 + i] = fg;
    }
    vDSP_conv(g_in, 1, w48_rev, 1, gf, 1, n, 48);
    lsm_biquad_process_block(bq50, gf, gs, n);
    for (size_t i=0;i<n;i++) {
        float f = gf[i], s = gs[i];
        if (f < s && s > 1e-20f) {
            float r = f / s;
            float r2 = r * r;
            if (qb_mode == 0) outL[i] = f + r2 * (s - f);
            else if (qb_mode == 1) outL[i] = fmaf(r2, s - f, f);
            else if (qb_mode == 2) outL[i] = fmaf(1.0f - r2, f, r2 * s);
            else if (qb_mode == 3) outL[i] = (1.0f - r2) * f + r2 * s;
            else if (qb_mode == 4) outL[i] = f * (1.0f - r2) + s * r2;
            else outL[i] = fmaf(r2, s, fmaf(-r2, f, f));
        } else {
            outL[i] = s;
        }
    }
    free(g_in); free(gf); free(gs);
}
