#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

typedef struct {
    float fc;
    uint32_t b0, a1, a2;
} Target;

static const Target T[11] = {
    {  20.0f, 0x3f7f86cd, 0xbfff86af, 0x3f7f0dcf },
    {  30.0f, 0x3f7f4a45, 0xbfff4a05, 0x3f7e950d },
    {  40.0f, 0x3f7f0dcf, 0xbfff0d5c, 0x3f7e1c82 },
    {  50.0f, 0x3f7ed168, 0xbffed0b5, 0x3f7da433 },
    {  75.0f, 0x3f7e3aa0, 0xbffe390e, 0x3f7c7862 },
    { 100.0f, 0x3f7da433, 0xbffda16a, 0x3f7b4df4 },
    { 125.0f, 0x3f7d0e1e, 0xbffd09c8, 0x3f7a24e8 },
    { 150.0f, 0x3f7c7863, 0xbffc7228, 0x3f78fd3b },
    { 175.0f, 0x3f7be2fd, 0xbffbda89, 0x3f77d6ea },
    { 200.0f, 0x3f7b4df3, 0xbffb42ee, 0x3f76b1f6 },
    { 230.0f, 0x3f7a9b8f, 0xbffa8d05, 0x3f755433 },
};

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static int udiff(float x, uint32_t t) { return (int)f2u(x) - (int)t; }

typedef void (*FormulaFn)(float fc, float *b0, float *a1, float *a2);

static void test(const char *name, FormulaFn fn) {
    int tot = 0, maxu = 0;
    for (int i = 0; i < 11; i++) {
        float b0, a1, a2;
        fn(T[i].fc, &b0, &a1, &a2);
        int d0 = udiff(b0, T[i].b0);
        int d1 = udiff(a1, T[i].a1);
        int d2 = udiff(a2, T[i].a2);
        tot += abs(d0) + abs(d1) + abs(d2);
        if (abs(d0) > maxu) maxu = abs(d0);
        if (abs(d1) > maxu) maxu = abs(d1);
        if (abs(d2) > maxu) maxu = abs(d2);
    }
    printf("[tot=%3d max=%2d] %-34s", tot, maxu, name);
    for (int i = 0; i < 11; i++) {
        float b0, a1, a2;
        fn(T[i].fc, &b0, &a1, &a2);
        printf(" (%+d,%+d,%+d)", udiff(b0, T[i].b0), udiff(a1, T[i].a1), udiff(a2, T[i].a2));
    }
    printf("\n");
}

static void f_f32_tan_nofma(float fc, float *b0, float *a1, float *a2) {
    float k = tanf((float)M_PI * fc / 48000.0f);
    float s2 = (float)M_SQRT2;
    float k2 = k * k;
    float sk = s2 * k;
    float d = 1.0f + sk + k2;
    *b0 = 1.0f / d;
    *a1 = 2.0f * (k2 - 1.0f) / d;
    *a2 = (1.0f - sk + k2) / d;
}

static void f_f32_tan_nofma_ord2(float fc, float *b0, float *a1, float *a2) {
    float k = tanf((float)M_PI * fc / 48000.0f);
    float s2 = (float)M_SQRT2;
    float k2 = k * k;
    float sk = s2 * k;
    float d = k2 + sk + 1.0f;
    *b0 = 1.0f / d;
    *a1 = 2.0f * (k2 - 1.0f) / d;
    *a2 = (k2 - sk + 1.0f) / d;
}

// Wait: What if s-plane LP->HP uses `tan` in DOUBLE, then polynomial/biquad in FLOAT?
static void f_f64k_f32_ops(float fc, float *b0, float *a1, float *a2) {
    float k = (float)tan(M_PI * (double)fc / 48000.0);
    float s2 = (float)M_SQRT2;
    float k2 = k * k;
    float sk = s2 * k;
    float d = 1.0f + sk + k2;
    *b0 = 1.0f / d;
    *a1 = 2.0f * (k2 - 1.0f) / d;
    *a2 = (1.0f - sk + k2) / d;
}

// What about RBJ with NO FMA, and with `c = cos(w0)` in double -> float?
static void f_f32_rbj_nofma(float fc, float *b0, float *a1, float *a2) {
    float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
    float cs = cosf(w0);
    float sn = sinf(w0);
    float alpha = sn / (float)M_SQRT2;
    float a0 = 1.0f + alpha;
    *b0 = ((1.0f + cs) * 0.5f) / a0;
    *a1 = (-2.0f * cs) / a0;
    *a2 = (1.0f - alpha) / a0;
}

// WAIT: What about `a0 = 1 + alpha` with `b0 = (1 + cosf(w0)) / (2 * a0)`?
static void f_f32_rbj_2a0(float fc, float *b0, float *a1, float *a2) {
    float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
    float cs = cosf(w0);
    float sn = sinf(w0);
    float alpha = sn * 0.5f / (float)M_SQRT1_2;
    float a0 = 1.0f + alpha;
    *b0 = (1.0f + cs) / (2.0f * a0);
    *a1 = (-2.0f * cs) / a0;
    *a2 = (1.0f - alpha) / a0;
}

// WAIT A SECOND! What about `cos(w0)` in f32 via `cos(double)`?
// AND what about `sinf(w0) / (2 * Q)` where `Q = 0.70710678f` vs `sqrtf(0.5f)`?
// Wait: what about **b0 = (1 + cos)/2 / a0** when `w0 = 2*pi*f/sr` in DOUBLE, then `cos`, `sin` in DOUBLE, then `a0, b0, a1, a2` in FLOAT?
static void f_f64trig_f32_rbj(float fc, float *b0, float *a1, float *a2) {
    double w0 = 2.0 * M_PI * (double)fc / 48000.0;
    float cs = (float)cos(w0);
    float sn = (float)sin(w0);
    float alpha = sn * (float)M_SQRT1_2;
    float a0 = 1.0f + alpha;
    *b0 = ((1.0f + cs) * 0.5f) / a0;
    *a1 = (-2.0f * cs) / a0;
    *a2 = (1.0f - alpha) / a0;
}

// WAIT A SECOND! What about **S-PLANE POLES** -> **Z-PLANE POLES** -> **NORMALIZED AT NYQUIST** in FLOAT32?!
// Wait: earlier we computed H(-1) = 4*b0/(1 - a1 + a2), and at fc=20 it was 1.0000001045 (+1.7 ULP)!
// Wait: what if `b0` is NOT normalized at Nyquist, what if `b0 = 1 / a0` where `a0 = 1 + s2*k + k^2`...
// WAIT: Look at `f_f32_tan_nofma` first! Let's see why it had tot > 28!

// ALSO TEST: **VDSP_BIQUADM WITH DOUBLE COEFFS**?
// Wait: if VirtBass computes coeffs in `float32`, why did `f_f32_rbj_fma` get `tot=16` (BETTER than `f64_tan`'s `tot=22`!)?!
// Look at `f_f32_rbj_fma` in explore15:
//   20:(-2,-1,+0) 50:(-1,-1,+0) 100:(+0,+0,+0) 200:(+3,+1,+0)
// WAIT A SECOND!! Look at the `a2` column of `f_f32_rbj_fma`:
//   20: +0, 50: +0, 100: +0, 200: +0  <-- ALL FOUR `a2` WERE ZERO ULP!!
// Let's check ALL 11 frequencies of `f_f32_rbj_fma` and `f_f32_rbj_nofma`!!

// What about `cos(w0/2)^2` = `(1 + cos(w0))/2`?
static void f_f32_rbj_coshalf(float fc, float *b0, float *a1, float *a2) {
    float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
    float cs = cosf(w0);
    float sn = sinf(w0);
    float ch = cosf(w0 * 0.5f);
    float alpha = sn / (float)M_SQRT2;
    float a0 = 1.0f + alpha;
    *b0 = (ch * ch) / a0;
    *a1 = (-2.0f * cs) / a0;
    *a2 = (1.0f - alpha) / a0;
}

// What about `double` k, `double` a1/a2, then `vDSP_biquadm`? No, we tested `f64_tan` and got tot=22!
// WAIT A SECOND!! WHAT ABOUT **DOUBLE** `w0`, **DOUBLE** `k`, **UNWARPED**? No, unwarped is off by 1e-5 at 200 Hz!
// WHAT ABOUT **WARPED** WITH **`pi = 3.141592653589793` vs `3.1415927f`** AND **`c = cot`**?
// Let's also check **Biquad from `tan(pi*fc/sr)` with `a0 = 1 + 2*c*k + k^2`** where `c = sin((2k+1)*pi/(2n))`!
static void f_f32_tan_sinpi4(float fc, float *b0, float *a1, float *a2) {
    float k = tanf((float)M_PI * fc / 48000.0f);
    float c = 2.0f * sinf((float)M_PI / 4.0f);
    float k2 = k * k;
    float d = 1.0f + c * k + k2;
    *b0 = 1.0f / d;
    *a1 = 2.0f * (k2 - 1.0f) / d;
    *a2 = (1.0f - c * k + k2) / d;
}

// What about `2*fs = 96000` with `wc = 2*fs*tan(pi*fc/fs)` NO FMA?
static void f_f32_2fs_nofma(float fc, float *b0, float *a1, float *a2) {
    float K = 2.0f * 48000.0f;
    float wc = K * tanf((float)M_PI * fc / 48000.0f);
    float K2 = K * K;
    float wc2 = wc * wc;
    float mid = (float)M_SQRT2 * wc * K;
    float d = K2 + mid + wc2;
    *b0 = K2 / d;
    *a1 = 2.0f * (wc2 - K2) / d;
    *a2 = (K2 - mid + wc2) / d;
}

// WAIT: What about `a1` and `a2` computed in `f64`, or `b0` computed via `pow`/`exp`/`tan`?
// WAIT A SECOND! Look at `f_f32_rbj_fma`: WHY were ALL 4 `a2` ZERO ULP?!
// Let's print ALL 11 freqs for ALL of these!
int main(void) {
    test("f32_tan_nofma", f_f32_tan_nofma);
    test("f32_tan_nofma_ord2", f_f32_tan_nofma_ord2);
    test("f64k_f32_ops", f_f64k_f32_ops);
    test("f32_rbj_nofma", f_f32_rbj_nofma);
    test("f32_rbj_2a0", f_f32_rbj_2a0);
    test("f64trig_f32_rbj", f_f64trig_f32_rbj);
    test("f32_rbj_coshalf", f_f32_rbj_coshalf);
    test("f32_tan_sinpi4", f_f32_tan_sinpi4);
    test("f32_2fs_nofma", f_f32_2fs_nofma);
    return 0;
}
