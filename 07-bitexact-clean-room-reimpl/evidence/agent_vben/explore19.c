#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { float fc; uint32_t b0, a1, a2; } Target;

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

// Test ONLY b0 (since a1 and a2 are ALREADY 11/11 0-ULP exact!)
#define TEST_B0(NAME, EXPR) do { \
    int tot = 0, ma = 0; \
    for (int i = 0; i < 11; i++) { \
        float fc = T[i].fc; \
        float w0 = 2.0f * (float)M_PI * fc / 48000.0f; \
        float sn = sinf(w0), cs = cosf(w0); \
        float alpha = sn / (float)M_SQRT2; \
        float a2 = (1.0f - alpha) / (1.0f + alpha); \
        float a1 = -cs * (1.0f + a2); \
        float beta = 0.5f * a2; \
        float gamma = (0.5f + beta) * cs; \
        float b0 = (EXPR); \
        int d = udiff(b0, T[i].b0); \
        tot += abs(d); if (abs(d) > ma) ma = abs(d); \
    } \
    if (tot <= 10) { \
        printf("[tot=%2d max=%d] %-48s", tot, ma, NAME); \
        for (int i = 0; i < 11; i++) { \
            float fc = T[i].fc; \
            float w0 = 2.0f * (float)M_PI * fc / 48000.0f; \
            float sn = sinf(w0), cs = cosf(w0); \
            float alpha = sn / (float)M_SQRT2; \
            float a2 = (1.0f - alpha) / (1.0f + alpha); \
            float a1 = -cs * (1.0f + a2); \
            float beta = 0.5f * a2; \
            float gamma = (0.5f + beta) * cs; \
            float b0 = (EXPR); \
            printf(" %+d", udiff(b0, T[i].b0)); \
        } \
        printf("\n"); \
    } \
} while(0)

int main(void) {
    // Wait: prevent FMA in some, allow in others via volatile
    TEST_B0("(1.0f - a1 + a2) * 0.25f", (1.0f - a1 + a2) * 0.25f);
    TEST_B0("(a2 - a1 + 1.0f) * 0.25f", (a2 - a1 + 1.0f) * 0.25f);
    TEST_B0("(1.0f + a2 - a1) * 0.25f", (1.0f + a2 - a1) * 0.25f);
    TEST_B0("(0.5f + beta + gamma) * 0.5f", (0.5f + beta + gamma) * 0.5f);
    TEST_B0("(0.5f + gamma + beta) * 0.5f", (0.5f + gamma + beta) * 0.5f);
    TEST_B0("(beta + gamma + 0.5f) * 0.5f", (beta + gamma + 0.5f) * 0.5f);
    TEST_B0("(0.5f + beta) * 0.5f + gamma * 0.5f", (0.5f + beta) * 0.5f + gamma * 0.5f);
    TEST_B0("(0.5f + gamma) * 0.5f + beta * 0.5f", (0.5f + gamma) * 0.5f + beta * 0.5f);
    TEST_B0("0.25f + 0.5f * beta + 0.5f * gamma", 0.25f + 0.5f * beta + 0.5f * gamma);
    TEST_B0("0.25f - 0.25f * a1 + 0.25f * a2", 0.25f - 0.25f * a1 + 0.25f * a2);
    TEST_B0("0.25f + 0.25f * a2 - 0.25f * a1", 0.25f + 0.25f * a2 - 0.25f * a1);
    TEST_B0("(1.0f + cs) * (1.0f + a2) * 0.25f", (1.0f + cs) * (1.0f + a2) * 0.25f);
    TEST_B0("(1.0f + a2) * (1.0f + cs) * 0.25f", (1.0f + a2) * (1.0f + cs) * 0.25f);
    TEST_B0("((1.0f + cs) * 0.5f) * ((1.0f + a2) * 0.5f)", ((1.0f + cs) * 0.5f) * ((1.0f + a2) * 0.5f));
    TEST_B0("((1.0f + a2) - a1) * 0.25f", ((1.0f + a2) - a1) * 0.25f);
    TEST_B0("((1.0f - a1) + a2) * 0.25f", ((1.0f - a1) + a2) * 0.25f);
    // What about sqrtf((1-a1+a2)^2 / 16) or something with 1/(1+alpha)?
    TEST_B0("1.0f / (1.0f + alpha) * (1.0f + cs) * 0.5f", 1.0f / (1.0f + alpha) * (1.0f + cs) * 0.5f);
    TEST_B0("(1.0f + cs) / (2.0f * (1.0f + alpha))", (1.0f + cs) / (2.0f * (1.0f + alpha)));
    TEST_B0("((1.0f + cs) / (1.0f + alpha)) * 0.5f", ((1.0f + cs) / (1.0f + alpha)) * 0.5f);
    // WAIT A SECOND! What if `b0 = 1.0f / (1.0f + alpha)`? No, cs != 1!
    // What if `b0` is computed from **sqrt(H_LR4)**?!
    // WAIT A SECOND!! STOP!! FREEZE!!
    // For Linkwitz-Riley 4th order (LR4), the HPF is `Butt2^2`!
    // What if someone computed `b0` via **`sqrtf(b0_lr4)`** or **`gain` = `1 / |H(fc)|` = `1/sqrt(2)`**?!
    // TEST `b0` FROM `|H(fc)| = 1/sqrt(2)`!!
    // At w0, H_unnorm(e^{jw0}) = (1 - 2*e^{-jw0} + e^{-2jw0}) / (1 + a1*e^{-jw0} + a2*e^{-2jw0})!
    // Let's compute `|den(e^{jw0})| / |num(e^{jw0})| / sqrt(2)` in float32!!
    TEST_B0("norm_at_fc (|den|/|num|/sqrt2)", ({
        float c1 = cs, s1 = -sn;
        float c2 = cosf(2.0f * w0), s2 = -sinf(2.0f * w0);
        float nr = 1.0f - 2.0f * c1 + c2, ni = -2.0f * s1 + s2;
        float dr = 1.0f + a1 * c1 + a2 * c2, di = a1 * s1 + a2 * s2;
        sqrtf((dr*dr + di*di) / (nr*nr + ni*ni)) * (float)M_SQRT1_2;
    }));
    // What about `norm_at_nyquist` via `sqrtf`?
    // Wait: what about **1 - a1 + a2** in float32 with `a1 = -2*gamma` vs `a1 = -cs*(1+a2)` when `b0` is computed BEFORE `a1`?
    // Wait: in `TEST_B0("(1.0f - a1 + a2) * 0.25f")` with FMA ON, Clang compiles `0.25f - 0.25f*a1 + ...`!
    // Let's also check `fmaf` explicitly!
    TEST_B0("fmaf(-0.25f, a1, fmaf(0.25f, a2, 0.25f))", fmaf(-0.25f, a1, fmaf(0.25f, a2, 0.25f)));
    TEST_B0("fmaf(0.25f, a2, fmaf(-0.25f, a1, 0.25f))", fmaf(0.25f, a2, fmaf(-0.25f, a1, 0.25f)));
    TEST_B0("fmaf(0.5f, gamma, fmaf(0.5f, beta, 0.25f))", fmaf(0.5f, gamma, fmaf(0.5f, beta, 0.25f)));
    TEST_B0("fmaf(0.5f, beta, fmaf(0.5f, gamma, 0.25f))", fmaf(0.5f, beta, fmaf(0.5f, gamma, 0.25f)));
    // What about `0.5f * (1.0f + a2 - a1) * 0.5f` with NO FMA?
    // Wait: what about `sqrtf(1.0f / (4.0f / ...))` or **HPF = 1 - LPF_something**?!
    // WAIT A SECOND!! CHECK **Butterworth LP + HP complementary**!
    // For Butt2: b0_lp = (1 + a1 + a2)/4, b0_hp = (1 - a1 + a2)/4!
    // Notice `b0_hp + b0_lp = (1 + a2)/2`! So `b0_hp = (1 + a2)/2 - b0_lp`!
    TEST_B0("(1+a2)/2 - (1+a1+a2)/4", 0.5f * (1.0f + a2) - 0.25f * (1.0f + a1 + a2));
    // And what about `b0_hp = 0.5f * (0.5f + beta + gamma)` where `beta` was computed as `(1 - tan)/(1 + tan)`?!
    // Wait: what about `b0 = (0.5f + beta + gamma) / 2.0f` when `beta = 0.5f * (1.0f - d*0.5f*sn)/(1.0f + d*0.5f*sn)`?
    // WAIT A SECOND!! Look at `20 Hz`: `b0_t = 0x3f7f86cd = 0.9981506467`!
    // And `(1.0f - a1 + a2) * 0.25f = 0x3f7f86cc = 0.9981505871`!
    // Notice `1.0f - a1_t + a2_t` in EXACT ARITHMETIC is `3.9926021695`, divided by 4 is `0.9981505424` (`0x3f7f86cb`)!
    // HOW CAN `b0_t` BE `0.9981506467` (`0x3f7f86cd`), WHICH IS **+1.04e-7 HIGHER** THAN `(1 - a1_t + a2_t)/4 = 0.9981505424`?!
    // WAIT A SECOND!! COMPUTE `b0_t * 4.0` vs `1.0 - a1_t + a2_t` AT ALL 11 FREQUENCIES!
    // Wait: at 20 Hz, `4*b0_t = 3.9926025867`, while `1 - a1_t + a2_t = 3.9926021695` (diff = `+4.17e-7`!!).
    // At 175 Hz, `4*b0_t = 3.9357292652`, while `1 - a1_t + a2_t = 3.9357298613` (diff = `-5.96e-7`!!).
    // At 200 Hz, `4*b0_t = 3.9266326427`, while `1 - a1_t + a2_t = 3.9266330600` (diff = `-4.17e-7`!!).
    // WHOA!! `4.17e-7` IS ALMOST `2 ULP` OF `4.0` (`2.38e-7 * 1.75`)!!
    // WAIT A SECOND!! WHAT ABOUT `b0 = 1.0f - something` OR **`a1` AND `a2` FROM `vDSP_biquadm` WERE *NOT* WHAT WE THOUGHT — WAIT COULD `b1` BE SLIGHTLY DIFFERENT FROM `-2*b0`?!**
    return 0;
}
