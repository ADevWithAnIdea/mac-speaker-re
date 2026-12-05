
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
extern void lsm_biquad_init(void *q, float b0, float b1, float b2, float a1, float a2);
extern void lsm_biquad_process_block(void *q, const float *in, float *out, size_t n);

void test_quiet_ramp(int stride, float mk_db, float rt_ms, float amp,
                     int mk_m, int ra_m, int ru_m, int li_m, float *out, size_t n) {
    const double fs = 48000.0;
    float mk;
    if (mk_m == 0) mk = (float)pow(10.0, (double)mk_db / 20.0);
    else if (mk_m == 1) mk = powf(10.0f, mk_db / 20.0f);
    else mk = __exp10f(mk_db * 0.05f);

    float ra;
    if (ra_m == 0) ra = expf(-1.0f / ((rt_ms * 0.001f * 48000.0f) / (float)stride));
    else if (ra_m == 1) ra = expf(-(float)stride / (rt_ms * 0.001f * 48000.0f));
    else if (ra_m == 2) ra = (float)exp(-(double)stride / ((double)rt_ms * 0.001 * fs));
    else ra = expf(-1.0f / (float)(((double)rt_ms * 0.001 * fs) / (double)stride));
    float rb = 1.0f - ra;
    float rb_expm1 = (float)(-expm1(-(double)stride / ((double)rt_ms * 0.001 * fs)));

    float w48[48], w48_rev[48];
    for (int i=0;i<48;i++) w48[i] = (float)sin(M_PI*(i+1)/49.0);
    float sw = 0.0f; vDSP_sve(w48, 1, &sw, 48); vDSP_vsdiv(w48, 1, &sw, w48, 1, 48);
    for (int i=0;i<48;i++) w48_rev[47-i] = w48[i];

    double k50 = tan(M_PI*50.0/fs);
    float b0_50 = (float)(k50/(1.0+k50)), a1_50 = (float)((k50-1.0)/(1.0+k50));
    __attribute__((aligned(16))) char bq50[2048];
    lsm_biquad_init(bq50, b0_50, b0_50, 0.0f, a1_50, 0.0f);

    float *g_in = malloc((47 + n) * 4);
    float *gf = malloc(n * 4);
    float *gs = malloc(n * 4);
    for (int i=0;i<47;i++) g_in[i] = 1.0f;

    float g_rel = 1.0f, g_prev = 1.0f;
    for (size_t i=0;i<n;i++) {
        int sub = (int)(i % (size_t)stride);
        if (sub == 0) {
            g_prev = g_rel;
            if (ru_m == 0) g_rel = fmaf(ra, g_rel, rb * mk);
            else if (ru_m == 1) g_rel = ra * g_rel + rb * mk;
            else if (ru_m == 2) g_rel = g_rel + rb * (mk - g_rel);
            else if (ru_m == 3) g_rel = fmaf(rb, mk - g_rel, g_rel);
            else if (ru_m == 4) g_rel = g_rel + rb_expm1 * (mk - g_rel);
            else if (ru_m == 5) g_rel = fmaf(rb_expm1, mk - g_rel, g_rel);
        }
        float frac = (float)(sub + 1) / (float)stride;
        float v;
        if (li_m == 0) v = g_prev + frac * (g_rel - g_prev);
        else if (li_m == 1) v = fmaf(frac, g_rel - g_prev, g_prev);
        else if (li_m == 2) v = (1.0f - frac) * g_prev + frac * g_rel;
        else if (li_m == 3) v = fmaf(1.0f - frac, g_prev, frac * g_rel);
        else if (li_m == 4) { float f0 = (float)sub / (float)stride; v = g_prev + f0 * (g_rel - g_prev); }
        else { float f0 = (float)sub / (float)stride; v = fmaf(f0, g_rel - g_prev, g_prev); }
        g_in[47 + i] = v;
    }
    vDSP_conv(g_in, 1, w48_rev, 1, gf, 1, n, 48);
    lsm_biquad_process_block(bq50, gf, gs, n);
    for (size_t i=0;i<n;i++) out[i] = amp * gs[i];
    free(g_in); free(gf); free(gs);
}
