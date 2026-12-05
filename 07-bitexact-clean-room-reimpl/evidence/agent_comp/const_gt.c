
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#pragma STDC FP_CONTRACT OFF
extern void lsm_biquad_init(void *q, float b0, float b1, float b2, float a1, float a2);
extern void lsm_biquad_process_block(void *q, const float *in, float *out, size_t n);

void run_const_gt(float gt, float amp, float *out, size_t n) {
    float w48[48], w48_rev[48];
    for (int i=0;i<48;i++) w48[i] = (float)sin(M_PI*(i+1)/49.0);
    float sw = 0.0f; vDSP_sve(w48, 1, &sw, 48); vDSP_vsdiv(w48, 1, &sw, w48, 1, 48);
    for (int i=0;i<48;i++) w48_rev[47-i] = w48[i];
    double k50 = tan(M_PI*50.0/48000.0);
    float b0_50 = (float)(k50/(1.0+k50)), a1_50 = (float)((k50-1.0)/(1.0+k50));
    __attribute__((aligned(16))) char bq50[2048];
    lsm_biquad_init(bq50, b0_50, b0_50, 0.0f, a1_50, 0.0f);
    float *g_in = malloc((47 + n)*4), *gf = malloc(n*4), *gs = malloc(n*4);
    for (int i=0;i<47;i++) g_in[i] = 1.0f;
    for (size_t i=0;i<n;i++) g_in[47+i] = gt;
    vDSP_conv(g_in, 1, w48_rev, 1, gf, 1, n, 48);
    lsm_biquad_process_block(bq50, gf, gs, n);
    for (size_t i=0;i<n;i++) {
        float f = gf[i], s = gs[i];
        float g_out = (f < s && s > 1e-20f) ? fmaf((f/s)*(f/s), s - f, f) : s;
        out[i] = amp * g_out;
    }
    free(g_in); free(gf); free(gs);
}
