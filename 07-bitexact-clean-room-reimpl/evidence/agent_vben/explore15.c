#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static int udiff(float x, uint32_t t) {
    uint32_t u = f2u(x);
    return (int)u - (int)t;
}

typedef void (*FormulaFn)(float fc, float *b0, float *a1, float *a2);

static void test(const char *name, FormulaFn fn) {
    int tot = 0, maxu = 0;
    for (int i = 0; i < 11; i++) {
        float b0, a1, a2;
        fn(T[i].fc, &b0, &a1, &a2);
        int d0 = udiff(b0, T[i].b0);
        int d1 = udiff(a1, T[i].a1);
        int d2 = udiff(a2, T[i].a2);
        int a = (d0 < 0 ? -d0 : d0) + (d1 < 0 ? -d1 : d1) + (d2 < 0 ? -d2 : d2);
        tot += a;
        if (abs(d0) > maxu) maxu = abs(d0);
        if (abs(d1) > maxu) maxu = abs(d1);
        if (abs(d2) > maxu) maxu = abs(d2);
    }
    if (tot <= 28) {
        printf("[tot=%2d max=%d] %-44s", tot, maxu, name);
        for (int i = 0; i < 4; i++) {
            int idx = (i == 0 ? 0 : i == 1 ? 3 : i == 2 ? 5 : 9);
            float b0, a1, a2;
            fn(T[idx].fc, &b0, &a1, &a2);
            printf(" %d:(%+d,%+d,%+d)", (int)T[idx].fc, udiff(b0, T[idx].b0), udiff(a1, T[idx].a1), udiff(a2, T[idx].a2));
        }
        printf("\n");
    }
}

// 1. f64 ref
static void f_f64_tan(float fc, float *b0, float *a1, float *a2) {
    double k = tan(M_PI * (double)fc / 48000.0);
    double d = 1.0 + M_SQRT2 * k + k * k;
    *b0 = (float)(1.0 / d);
    *a1 = (float)(2.0 * (k * k - 1.0) / d);
    *a2 = (float)((1.0 - M_SQRT2 * k + k * k) / d);
}

// 2. f32 tanf (with FMA enabled!)
static void f_f32_tan_fma(float fc, float *b0, float *a1, float *a2) {
    float k = tanf((float)M_PI * fc / 48000.0f);
    float s2 = (float)M_SQRT2;
    float d = 1.0f + s2 * k + k * k;
    *b0 = 1.0f / d;
    *a1 = 2.0f * (k * k - 1.0f) / d;
    *a2 = (1.0f - s2 * k + k * k) / d;
}

// 3. f32 cot = 1/tanf (with FMA!)
static void f_f32_cot_fma(float fc, float *b0, float *a1, float *a2) {
    float c = 1.0f / tanf((float)M_PI * fc / 48000.0f);
    float s2 = (float)M_SQRT2;
    float c2 = c * c;
    float d = 1.0f + s2 * c + c2;
    *b0 = c2 / d;
    *a1 = 2.0f * (1.0f - c2) / d;
    *a2 = (1.0f - s2 * c + c2) / d;
}

static void f_f32_cot_mul_fma(float fc, float *b0, float *a1, float *a2) {
    float c = 1.0f / tanf((float)M_PI * fc / 48000.0f);
    float s2 = (float)M_SQRT2;
    float c2 = c * c;
    float inv = 1.0f / (1.0f + s2 * c + c2);
    *b0 = c2 * inv;
    *a1 = 2.0f * (1.0f - c2) * inv;
    *a2 = (1.0f - s2 * c + c2) * inv;
}

static void f_f32_cot_order2_fma(float fc, float *b0, float *a1, float *a2) {
    float c = 1.0f / tanf((float)M_PI * fc / 48000.0f);
    float s2 = (float)M_SQRT2;
    float d = c * c + s2 * c + 1.0f;
    *b0 = (c * c) / d;
    *a1 = (2.0f - 2.0f * c * c) / d;
    *a2 = (c * c - s2 * c + 1.0f) / d;
}

// 4. f32 K = 2*fs bilinear (with FMA!)
static void f_f32_bilin_2fs(float fc, float *b0, float *a1, float *a2) {
    float K = 2.0f * 48000.0f;
    float wc = K * tanf((float)M_PI * fc / 48000.0f);
    float s2 = (float)M_SQRT2;
    float d = K * K + s2 * wc * K + wc * wc;
    *b0 = (K * K) / d;
    *a1 = 2.0f * (wc * wc - K * K) / d;
    *a2 = (K * K - s2 * wc * K + wc * wc) / d;
}

// 5. f32 K = 2*fs bilinear, inv mul
static void f_f32_bilin_2fs_mul(float fc, float *b0, float *a1, float *a2) {
    float K = 2.0f * 48000.0f;
    float wc = K * tanf((float)M_PI * fc / 48000.0f);
    float s2 = (float)M_SQRT2;
    float inv = 1.0f / (K * K + s2 * wc * K + wc * wc);
    *b0 = (K * K) * inv;
    *a1 = 2.0f * (wc * wc - K * K) * inv;
    *a2 = (K * K - s2 * wc * K + wc * wc) * inv;
}

// 6. RBJ f32 (with FMA!)
static void f_f32_rbj_fma(float fc, float *b0, float *a1, float *a2) {
    float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
    float cs = cosf(w0);
    float sn = sinf(w0);
    float alpha = sn / (float)M_SQRT2;
    float a0 = 1.0f + alpha;
    *b0 = ((1.0f + cs) * 0.5f) / a0;
    *a1 = (-2.0f * cs) / a0;
    *a2 = (1.0f - alpha) / a0;
}

// 7. RBJ f32 with inv_a0
static void f_f32_rbj_mul_fma(float fc, float *b0, float *a1, float *a2) {
    float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
    float cs = cosf(w0);
    float sn = sinf(w0);
    float alpha = sn * (float)M_SQRT1_2;
    float inv = 1.0f / (1.0f + alpha);
    *b0 = ((1.0f + cs) * 0.5f) * inv;
    *a1 = (-2.0f * cs) * inv;
    *a2 = (1.0f - alpha) * inv;
}

// 8. Analog Butterworth LP -> HP via complex poles in f32!
// Analog LP pole: s_lp = -cos(pi/4) + j*sin(pi/4)
// LP->HP: s_hp = wc / s_lp = wc * (-cos(pi/4) - j*sin(pi/4))
// Bilinear z = (2*fs + s_hp) / (2*fs - s_hp)
// Or normalized T=2: z = (1 + k*s) / (1 - k*s)
static void f_f32_zpole(float fc, float *b0, float *a1, float *a2) {
    float k = tanf((float)M_PI * fc / 48000.0f);
    float re = -k * (float)M_SQRT1_2;
    float im =  k * (float)M_SQRT1_2;
    // z = (1 + re + j*im) / (1 - re - j*im)
    float dr = 1.0f - re;
    float di = -im;
    float d2 = dr * dr + di * di;
    float zr = ((1.0f + re) * dr + im * di) / d2;
    float zi = (im * dr - (1.0f + re) * di) / d2;
    *a1 = -2.0f * zr;
    *a2 = zr * zr + zi * zi;
    *b0 = 1.0f / d2;
}

// 9. Z-pole with b0 = (1 - a1 + a2)/4 vs 1/d2, with wc = 2*fs*tanf
static void f_f32_zpole_2fs(float fc, float *b0, float *a1, float *a2) {
    float K = 2.0f * 48000.0f;
    float wc = K * tanf((float)M_PI * fc / 48000.0f);
    float re = -wc * (float)M_SQRT1_2;
    float im =  wc * (float)M_SQRT1_2;
    float dr = K - re;
    float di = -im;
    float d2 = dr * dr + di * di;
    float zr = ((K + re) * dr + im * di) / d2;
    float zi = (im * dr - (K + re) * di) / d2;
    *a1 = -2.0f * zr;
    *a2 = zr * zr + zi * zi;
    *b0 = (K * K) / d2;
}

// 10. Linkwitz-Riley / Butterworth using Q = 1 / (2 * cos(pi/4)) in f32
static void f_f32_sin_cos_q(float fc, float *b0, float *a1, float *a2) {
    float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
    float c = cosf(w0);
    float s = sinf(w0);
    float q = 1.0f / (2.0f * cosf((float)M_PI * 0.25f));
    float alpha = s / (2.0f * q);
    float a0 = 1.0f + alpha;
    *b0 = ((1.0f + c) / 2.0f) / a0;
    *a1 = (-2.0f * c) / a0;
    *a2 = (1.0f - alpha) / a0;
}

// 11. WAIT: What if VirtBass computes a0, a1, a2 via 4th-order LR4 polynomial and then factors? No, p3=4 is 2x Butt2.
// What about `cos(w0) / sin(w0)`? Wait: `cot(pi*fc/sr)` with `cosf(w/2)/sinf(w/2)`!
static void f_f32_cos_sin_cot(float fc, float *b0, float *a1, float *a2) {
    float w = (float)M_PI * fc / 48000.0f;
    float c = cosf(w) / sinf(w);
    float s2 = (float)M_SQRT2;
    float d = c * c + s2 * c + 1.0f;
    *b0 = (c * c) / d;
    *a1 = 2.0f * (1.0f - c * c) / d;
    *a2 = (c * c - s2 * c + 1.0f) / d;
}

// 12. What about Zolzer DAFX 2nd-order HPF: K = tan(pi*fc/fs), b0 = 1/(1 + sqrt(2)*K + K^2), ...
// Wait: what if `sqrt(2)` is `2 * sinf(pi/4)` or `2 * cosf(pi/4)` and `b0 = 1 / (1 + sqrt2*K + K^2)` with NO FMA?
// Wait: what about **Tustin / State-Variable / Chamberlin / Cytomic / Simper**?
// Cytomic SVF HP: g = tan(pi*fc/sr), k = sqrt(2), a1 = 1/(1 + g*(g+k)), a2 = g*a1, a3 = g*a2
//   b0 = a1, b1 = -2*a1, b2 = a1, d1 = -2*(1 - g*g)*a1 = ... wait:
//   g*(g+k) in float32!!
static void f_f32_svf_g(float fc, float *b0, float *a1, float *a2) {
    float g = tanf((float)M_PI * fc / 48000.0f);
    float k = (float)M_SQRT2;
    float d = 1.0f + g * (g + k);
    *b0 = 1.0f / d;
    *a1 = 2.0f * (g * g - 1.0f) / d;
    *a2 = (1.0f + g * (g - k)) / d;
}

// 13. WAIT: What about `fc` stored as double vs float, OR `1/fs` multiplied instead of `/fs`?
static void f_f32_invfs_cot(float fc, float *b0, float *a1, float *a2) {
    float w = fc * ((float)M_PI / 48000.0f);
    float c = 1.0f / tanf(w);
    float s2 = (float)M_SQRT2;
    float c2 = c * c;
    float d = c2 + s2 * c + 1.0f;
    *b0 = c2 / d;
    *a1 = (2.0f - 2.0f * c2) / d;
    *a2 = (c2 - s2 * c + 1.0f) / d;
}

// 14. Wait: What about `a1` and `a2` from `c = 1/tan`, `b0 = 1/(1 + s2*c + c^2) * c^2`?
// WAIT A SECOND! What about Apple's classic `Biquad` HPF from CoreAudio / AudioUnit (AULowpass/AUHighpass / AUBiquad)?
// How does CoreAudio compute Butterworth HPF?!
// Wait: in CoreAudio SDK public sample code (`FilterKernel.cpp` / `AUFilter` / `CASpectralProcessor`),
// let's check standard formulas:
//   a) `f_norm = fc / (0.5 * sr)` (Nyquist normalized: `0..1`), `w = M_PI * f_norm`
//   b) `K = tan(0.5 * w)`
//   c) `b0 = 1 / (1 + sqrt2*K + K^2)`
// Wait: what if `f_norm` is in `float32`, or `Q = 1/sqrt(2)` -> `alpha = sin(w)/(2*Q)` where `2*Q = sqrt(2)` -> `alpha = sin(w) / (2 * 0.70710678f)`?
// Wait: what if `g = 10^(-3/20)`? No, Butterworth is exact 1/sqrt(2).
// WAIT A SECOND! What if `w0 = 2*pi*fc/sr`, AND we compute `b0 = (1 + cos(w0)) / (2 * a0)` vs `(1 + cos(w0)) * 0.5 / a0`?
// No, we already checked `f_f32_rbj_fma`! Let's run and see ALL scores first!

// 15. What about `vDSP_biquadm` with `double` coeffs where `fc` is NOT exact, OR where `b0` is computed from `gain`?
// WAIT: Check `tanf` vs `tan` with `cos(w)` in `f32_cot` when `c = 1/tan` in `f32` WITHOUT FMA vs WITH FMA!

// 16. Analog prototype s-plane -> bilinear with `w_a = tan(pi*fc/sr)` and `s = (1 - z^-1)/(1 + z^-1)` in COMPLEX FLOAT32:
//     LP: H(s) = 1 / ((s - p)(s - p*)), HP: s -> w_a / s
static void f_f32_spole_hp(float fc, float *b0, float *a1, float *a2) {
    float wa = tanf((float)M_PI * fc / 48000.0f);
    // p = wa * exp(j*3*pi/4) = (-wa*s2/2) + j*(wa*s2/2)
    float pr = -wa * (float)M_SQRT1_2;
    float pi =  wa * (float)M_SQRT1_2;
    // (s - p)(s - p*) = s^2 - 2*pr*s + (pr^2 + pi^2)
    // s = (1 - z^-1)/(1 + z^-1)
    // num = (1 - z^-1)^2
    // den = (1 - z^-1)^2 - 2*pr*(1 - z^-2) + (pr^2 + pi^2)*(1 + z^-1)^2
    float p2 = pr * pr + pi * pi;
    float a0 = 1.0f - 2.0f * pr + p2;
    *b0 = 1.0f / a0;
    *a1 = (2.0f * p2 - 2.0f) / a0;
    *a2 = (1.0f + 2.0f * pr + p2) / a0;
}

// 17. What about `tan(w0/2)` where `w0 = 2*pi*fc/sr`?
static void f_f32_tan_halfw(float fc, float *b0, float *a1, float *a2) {
    float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
    float k = tanf(w0 * 0.5f);
    float s2 = (float)M_SQRT2;
    float d = 1.0f + s2 * k + k * k;
    *b0 = 1.0f / d;
    *a1 = 2.0f * (k * k - 1.0f) / d;
    *a2 = (1.0f - s2 * k + k * k) / d;
}

// 18. What about `exp(-w0)` / matched-Z? No, HP matched-Z differs much more.
// 19. What about `a0 = 1 + 2*cos(theta)*k + k*k` where `theta = pi/4` computed as `cosf(M_PI / 4.0f)`?
static void f_f32_cos_pi4(float fc, float *b0, float *a1, float *a2) {
    float k = tanf((float)M_PI * fc / 48000.0f);
    float c4 = 2.0f * cosf((float)M_PI / 4.0f);
    float d = 1.0f + c4 * k + k * k;
    *b0 = 1.0f / d;
    *a1 = 2.0f * (k * k - 1.0f) / d;
    *a2 = (1.0f - c4 * k + k * k) / d;
}

// 20. Wait: What if `VirtBass` uses `float` `M_PI = 3.14159265f` AND `c = 1/tanf` with `b0 = 1 / (1 + sqrt2/c + 1/(c*c))`?!
static void f_f32_cot_invform(float fc, float *b0, float *a1, float *a2) {
    float c = 1.0f / tanf((float)M_PI * fc / 48000.0f);
    float s2 = (float)M_SQRT2;
    float b0_ = 1.0f / (1.0f + s2 * c + c * c);
    *b0 = b0_ * c * c;
    *a1 = 2.0f * (1.0f - c * c) * b0_;
    *a2 = (1.0f - s2 * c + c * c) * b0_;
}

// 21. Butterworth HPF via `b0 = 1 / (1 + s2*c + c^2)`? Wait that's LP `b0_lp`, then HP `b0 = c*c*b0_lp`!
// What about **HPF = 1 - LPF**? No, 2nd order HP != 1 - LP.
// What about `c = tan(pi * (0.5 - fc/sr))` in f32 WITH FMA?!
static void f_f32_cot_half(float fc, float *b0, float *a1, float *a2) {
    float c = tanf((float)M_PI * (0.5f - fc / 48000.0f));
    float s2 = (float)M_SQRT2;
    float c2 = c * c;
    float d = 1.0f + s2 * c + c2;
    *b0 = c2 / d;
    *a1 = 2.0f * (1.0f - c2) / d;
    *a2 = (1.0f - s2 * c + c2) / d;
}

// 22. What about `b0 = 1.0f / (1.0f + s2*k + k*k)` with `k` from `sinf/cosf`?
static void f_f32_sincos_k(float fc, float *b0, float *a1, float *a2) {
    float w = (float)M_PI * fc / 48000.0f;
    float k = sinf(w) / cosf(w);
    float s2 = (float)M_SQRT2;
    float d = 1.0f + s2 * k + k * k;
    *b0 = 1.0f / d;
    *a1 = 2.0f * (k * k - 1.0f) / d;
    *a2 = (1.0f - s2 * k + k * k) / d;
}

int main(void) {
    test("f64_tan", f_f64_tan);
    test("f32_tan_fma", f_f32_tan_fma);
    test("f32_cot_fma", f_f32_cot_fma);
    test("f32_cot_mul_fma", f_f32_cot_mul_fma);
    test("f32_cot_order2_fma", f_f32_cot_order2_fma);
    test("f32_bilin_2fs", f_f32_bilin_2fs);
    test("f32_bilin_2fs_mul", f_f32_bilin_2fs_mul);
    test("f32_rbj_fma", f_f32_rbj_fma);
    test("f32_rbj_mul_fma", f_f32_rbj_mul_fma);
    test("f32_zpole", f_f32_zpole);
    test("f32_zpole_2fs", f_f32_zpole_2fs);
    test("f32_sin_cos_q", f_f32_sin_cos_q);
    test("f32_cos_sin_cot", f_f32_cos_sin_cot);
    test("f32_svf_g", f_f32_svf_g);
    test("f32_invfs_cot", f_f32_invfs_cot);
    test("f32_spole_hp", f_f32_spole_hp);
    test("f32_tan_halfw", f_f32_tan_halfw);
    test("f32_cos_pi4", f_f32_cos_pi4);
    test("f32_cot_invform", f_f32_cot_invform);
    test("f32_cot_half", f_f32_cot_half);
    test("f32_sincos_k", f_f32_sincos_k);
    return 0;
}
