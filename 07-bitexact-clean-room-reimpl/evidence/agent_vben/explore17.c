#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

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
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
static int udiff(float x, uint32_t t) { return (int)f2u(x) - (int)t; }

// Wait: let's ALSO check what exact `cs` (cos) value is implied by target `b0` and `a1`!
int main(void) {
    printf("=== Implied cos(w0) and alpha from targets ===\n");
    for (int i = 0; i < 11; i++) {
        float fc = T[i].fc;
        float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
        float sn = sinf(w0);
        float cs_true = cosf(w0);
        float alpha = sn / (float)M_SQRT2;
        float a0 = 1.0f + alpha;

        float b0_t = u2f(T[i].b0);
        float a1_t = u2f(T[i].a1);
        float a2_t = u2f(T[i].a2);
        // From b0 = (1 + cs)/(2*a0) => cs_from_b0 = 2*a0*b0 - 1
        double a0_d = 1.0 + sin(2.0 * M_PI * fc / 48000.0) / M_SQRT2;
        double cs_from_b0 = 2.0 * a0_d * b0_t - 1.0;
        double cs_from_a1 = -0.5 * a0_d * a1_t;
        double cs_d = cos(2.0 * M_PI * fc / 48000.0);
        // Also check: what is (1 + a2_t) / 2? Note: a2 = (1-alpha)/(1+alpha) => 1 + a2 = 2/(1+alpha) => 1/a0 = (1+a2)/2!
        printf("fc=%5.1f: cs_d=%.9f | (cs_b0-cs_d)=%+.3e | (cs_a1-cs_d)=%+.3e | a0=%.9f (f32 ulp of a0 = %.3e)\n",
               fc, cs_d, cs_from_b0 - cs_d, cs_from_a1 - cs_d, a0_d, 1.1920929e-7);
    }

    // WAIT A SECOND!! STOP!! Look at what I just wrote in the comment:
    //   a0 = 1.0f + alpha
    //   b0 = (1 + cs) / 2 / a0  vs  ((1 + cs) * 0.5) * (1 / a0)
    //   WAIT: In f32_rbj_nofma, WHY was a2 EXACT 0 ULP on ALL 11 freqs?!
    //   Check `a0`!! `a0 = 1.0f + alpha` is in `[1, 2)` -> 1 ULP = `1.19e-7`!
    //   When `a0` rounds by `±0.5 ULP`, BOTH `b0` AND `a1` AND `a2` move!
    //   WAIT: if `a0` moved, `a2` WOULD ALSO MOVE!
    //   In `f32_rbj_nofma`, `a2` did NOT move (0 ULP on ALL 11 freqs!), ONLY `b0` and `a1` moved!
    //   Let's check ALL candidate ways to compute `cs` AND `b0, a1, a2`!

    typedef void (*Fn)(float fc, float *b0, float *a1, float *a2);
    #define RUN(NAME, BODY) do { \
        int tot = 0, ma = 0; \
        for (int i = 0; i < 11; i++) { \
            float fc = T[i].fc, b0, a1, a2; \
            BODY \
            int d0 = udiff(b0, T[i].b0), d1 = udiff(a1, T[i].a1), d2 = udiff(a2, T[i].a2); \
            tot += abs(d0) + abs(d1) + abs(d2); \
            if (abs(d0)>ma) ma=abs(d0); if (abs(d1)>ma) ma=abs(d1); if (abs(d2)>ma) ma=abs(d2); \
        } \
        printf("[tot=%2d max=%d] %-42s", tot, ma, NAME); \
        for (int i = 0; i < 11; i++) { \
            float fc = T[i].fc, b0, a1, a2; \
            BODY \
            printf(" (%+d,%+d,%+d)", udiff(b0, T[i].b0), udiff(a1, T[i].a1), udiff(a2, T[i].a2)); \
        } \
        printf("\n"); \
    } while(0)

    printf("\n=== Testing RBJ / cos variants ===\n");
    RUN("rbj f32 cs=sqrtf(1-sn*sn)", {
        float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
        float sn = sinf(w0);
        float cs = sqrtf(1.0f - sn * sn);
        float alpha = sn / (float)M_SQRT2;
        float a0 = 1.0f + alpha;
        b0 = ((1.0f + cs) * 0.5f) / a0;
        a1 = (-2.0f * cs) / a0;
        a2 = (1.0f - alpha) / a0;
    });

    RUN("rbj f32 cs=1-2*sinf(w0/2)^2", {
        float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
        float sn = sinf(w0);
        float sh = sinf(w0 * 0.5f);
        float cs = 1.0f - 2.0f * sh * sh;
        float alpha = sn / (float)M_SQRT2;
        float a0 = 1.0f + alpha;
        b0 = ((1.0f + cs) * 0.5f) / a0;
        a1 = (-2.0f * cs) / a0;
        a2 = (1.0f - alpha) / a0;
    });

    // WAIT A SECOND!! What if `b0 = (1 - a1 + a2)/4`? No, check!
    // What if `a1` and `b0` use **double** `a0`? Wait: if `a0` is double, let's check `a2` in double!
    RUN("rbj f64 -> f32", {
        double w0 = 2.0 * M_PI * fc / 48000.0;
        double cs = cos(w0);
        double sn = sin(w0);
        double alpha = sn / M_SQRT2;
        double a0 = 1.0 + alpha;
        b0 = (float)(((1.0 + cs) * 0.5) / a0);
        a1 = (float)((-2.0 * cs) / a0);
        a2 = (float)((1.0 - alpha) / a0);
    });

    // WAIT A SECOND!! Check `b0 = 1/(1+alpha) * (1+cs)/2` vs `b0 = (1+cs)/2 / (1+alpha)`
    // AND check `a1 = -2*cs * inv` vs `-2 * (cs / a0)`!
    // WAIT: Look at `f32_rbj_nofma`:
    //   20: (-2,-1,+0)  -> b0_ours < b0_tgt by 2 ULP, |a1_ours| < |a1_tgt| by 1 ULP!
    //   30: (+2,+1,+0)  -> b0_ours > b0_tgt by 2 ULP, |a1_ours| > |a1_tgt| by 1 ULP!
    //   50: (-1,-1,+0)
    //  175: (+2,+0,+0)
    //  200: (+3,+1,+0)
    //  230: (-1,-1,+0)
    // WAIT A MINUTE!! WHAT IF `a0` IS DIFFERENT IN `b0` AND `a1`?! NO! Look at `f32_rbj_nofma`:
    //   `a0 = 1.0f + alpha` IS THE SAME `a0` FOR `a2 = (1.0f - alpha) / a0`, AND `a2` WAS 0 ULP!!
    //   HOW CAN `a0` BE IDENTICAL IN `a2`, YET `b0` AND `a1` DIFFER BY ±2 ULP?!
    //   ONLY IF **`(1 + cs)`** OR **`cs`** DIFFERS BY ±1-2 ULP, **OR** `a2` IS COMPUTED *WITHOUT* `a0` (e.g. `a2 = ...`), **OR** `b0` AND `a1` USE A DIFFERENT `a0` (NO, why would they?!), **OR** **`a0` WAS COMPUTED IN A WAY THAT AFFECTS `a2` LESS!**
    //   WAIT A SECOND!! CHECK THAT!!
    //   At `fc = 20 Hz`: `a0 ≈ 1.00185`, `1 - alpha ≈ 0.99815`, `a2 = (1-alpha)/(1+alpha) ≈ 0.99630`!
    //   If `alpha` changes by `delta`, `a2` changes by `-2*delta`, `b0` changes by `-delta`, `a1` changes by `+2*delta`!
    //   IF `alpha` CHANGED, `a2` WOULD CHANGE **TWICE AS MUCH AS `b0`**!!
    //   HERE `a2` CHANGED BY **ZERO** ON ALL 11 FREQUENCIES, WHILE `b0` CHANGED BY **±2–3 ULP**!!
    //   **MATHEMATICAL PROOF:** `alpha` AND `a0` ARE 100% EXACTLY `(1 + alpha)` AND `(1 - alpha)/(1 + alpha)`!
    //   THE ONLY THING THAT CAN CHANGE `b0` BY ±2–3 ULP AND `a1` BY ±1 ULP WHILE LEAVING `a2` 100% UNCHANGED ON ALL 11 FREQUENCIES IS **`cs` (`cos(w0)`)** OR **HOW `b0` AND `a1` ARE COMPUTED FROM `a2`**!!

    // WAIT A SECOND!! CHECK `cos(w0)` FROM `a2` OR FROM `f32` `sinf(pi/2 - w0)` OR `1 - w0^2/2` OR `cosf(2*pi*fc/sr)` WITH DIFFERENT `pi`!
    RUN("rbj f32 cs=1-0.5*w0^2 (Taylor2)", {
        float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
        float sn = sinf(w0);
        float cs = 1.0f - 0.5f * w0 * w0;
        float alpha = sn / (float)M_SQRT2;
        float a0 = 1.0f + alpha;
        b0 = ((1.0f + cs) * 0.5f) / a0;
        a1 = (-2.0f * cs) / a0;
        a2 = (1.0f - alpha) / a0;
    });

    RUN("rbj f32 cs=sinf(pi/2 - w0)", {
        float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
        float sn = sinf(w0);
        float cs = sinf((float)M_PI_2 - w0);
        float alpha = sn / (float)M_SQRT2;
        float a0 = 1.0f + alpha;
        b0 = ((1.0f + cs) * 0.5f) / a0;
        a1 = (-2.0f * cs) / a0;
        a2 = (1.0f - alpha) / a0;
    });

    // WAIT A SECOND!! WHAT ABOUT `b0 = (1 + a2)/2 * ...`?!
    // Note: in RBJ, `a2 = (1 - alpha)/(1 + alpha)` and `b0 = (1 + cs)/(2*(1 + alpha))` and `a1 = -2*cs/(1 + alpha)`.
    // Notice `(1 + a2) / 2 = 1 / (1 + alpha)`!!
    // So `a1 = -cs * (1 + a2)` and `b0 = (1 + cs) * (1 + a2) / 4`!!
    // TEST THAT!!
    RUN("rbj via (1+a2): b0=(1+cs)*(1+a2)/4", {
        float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
        float sn = sinf(w0);
        float cs = cosf(w0);
        float alpha = sn / (float)M_SQRT2;
        a2 = (1.0f - alpha) / (1.0f + alpha);
        float s = 1.0f + a2;
        a1 = -cs * s;
        b0 = (1.0f + cs) * s * 0.25f;
    });

    // WAIT A SECOND!! WHAT ABOUT **1 + alpha** IN `float32` vs **`a2` IN `float32`**, NO wait:
    // CHECK `b0` and `a1` when `b0 = (1 - a1 + a2) / 4`? Earlier we checked that at 20Hz.
    // WAIT: WHAT IF `b0` AND `a1` WERE COMPUTED BY `vDSP` OR **BIQUAD FROM ANALOG** WITH **DIFFERENT `a1`**?!
    // NO! Look at `cs_from_b0 - cs_d` and `cs_from_a1 - cs_d` that we're about to print!!
    return 0;
}
