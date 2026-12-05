
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
extern void lsm_biquad_init(void *q, float b0, float b1, float b2, float a1, float a2);
extern void lsm_biquad_process_block(void *q, const float *in, float *out, size_t n);

static float u32(uint32_t h) { union { uint32_t u; float f; } x = {h}; return x.f; }
static void bq_scalar(float b0, float b1, float b2, float a1, float a2, const float *x, float *y, size_t n) {
    float z1=0, z2=0;
    for (size_t i=0; i<n; i++) {
        float xi = x[i];
        float yi = fmaf(b0, xi, z1);
        z1 = fmaf(-a1, yi, fmaf(b1, xi, z2));
        z2 = fmaf(-a2, yi, b2 * xi);
        y[i] = yi;
    }
}
static void bq_vec(float b0, float b1, float b2, float a1, float a2, const float *x, float *y, size_t n) {
    __attribute__((aligned(16))) char q[2048];
    lsm_biquad_init(q, b0, b1, b2, a1, a2);
    lsm_biquad_process_block(q, x, y, n);
}
void test_b1_xover(int use_vec, const float *inL, float *outL, size_t n) {
    float in_g = (float)pow(10.0, -10.0/20.0), out_g = (float)pow(10.0, 14.5/20.0);
    float bg1 = (float)pow(10.0, -0.5/20.0);
    float *a = malloc(n*4), *b = malloc(n*4);
    for (size_t i=0;i<n;i++) a[i] = inL[i] * in_g;
    float b0_lp1=u32(0x3b9aad80), a1_1=u32(0xbfe5f26e), a2_1=u32(0x3f50ba49);
    float b0_hp0=u32(0x3f7b4df3), a1_0=u32(0xbffb42ee), a2_0=u32(0x3f76b1f6);
    float a1_2=u32(0xbf1f7f6a), a2_2=u32(0x3e76d4ed);
    void (*fn)(float,float,float,float,float,const float*,float*,size_t) = use_vec ? bq_vec : bq_scalar;
    fn(b0_lp1, 2*b0_lp1, b0_lp1, a1_1, a2_1, a, b, n);
    fn(b0_hp0*bg1, -2*b0_hp0*bg1, b0_hp0*bg1, a1_0, a2_0, b, a, n);
    fn(b0_hp0, -2*b0_hp0, b0_hp0, a1_0, a2_0, a, b, n);
    fn(b0_lp1, 2*b0_lp1, b0_lp1, a1_1, a2_1, b, a, n);
    fn(a2_2, a1_2, 1.0f, a1_2, a2_2, a, b, n);
    for (size_t i=0;i<n;i++) outL[i] = b[i] * out_g;
    free(a); free(b);
}
