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

#define RUN(NAME, BODY) do { \
    int tot = 0, ma = 0; \
    for (int i = 0; i < 11; i++) { \
        float fc = T[i].fc, b0, a1, a2; \
        BODY \
        int d0 = udiff(b0, T[i].b0), d1 = udiff(a1, T[i].a1), d2 = udiff(a2, T[i].a2); \
        tot += abs(d0) + abs(d1) + abs(d2); \
        if (abs(d0)>ma) ma=abs(d0); if (abs(d1)>ma) ma=abs(d1); if (abs(d2)>ma) ma=abs(d2); \
    } \
    printf("[tot=%2d max=%d] %-44s", tot, ma, NAME); \
    for (int i = 0; i < 11; i++) { \
        float fc = T[i].fc, b0, a1, a2; \
        BODY \
        printf(" (%+d,%+d,%+d)", udiff(b0, T[i].b0), udiff(a1, T[i].a1), udiff(a2, T[i].a2)); \
    } \
    printf("\n"); \
} while(0)

int main(void) {
    // 1. Classic beta/gamma Pirkle/Mitra formula!
    RUN("beta/gamma: b0=0.5*(0.5+beta+gamma)", {
        float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
        float d = (float)M_SQRT2;
        float s = sinf(w0);
        float c = cosf(w0);
        float beta = 0.5f * ((1.0f - 0.5f * d * s) / (1.0f + 0.5f * d * s));
        float gamma = (0.5f + beta) * c;
        b0 = 0.5f * (0.5f + beta + gamma);
        a1 = -2.0f * gamma;
        a2 = 2.0f * beta;
    });

    RUN("beta/gamma: b0=(0.5+beta+gamma)*0.5", {
        float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
        float d = (float)M_SQRT2;
        float s = sinf(w0);
        float c = cosf(w0);
        float ds = 0.5f * d * s;
        float beta = 0.5f * (1.0f - ds) / (1.0f + ds);
        float gamma = (0.5f + beta) * c;
        b0 = (0.5f + beta + gamma) * 0.5f;
        a1 = -2.0f * gamma;
        a2 = 2.0f * beta;
    });

    // 2. Check b0 = (1 - a1 + a2) * 0.25 from (a1, a2)!
    RUN("(1 - a1 + a2) * 0.25", {
        float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
        float sn = sinf(w0);
        float cs = cosf(w0);
        float alpha = sn / (float)M_SQRT2;
        a2 = (1.0f - alpha) / (1.0f + alpha);
        a1 = -cs * (1.0f + a2);
        b0 = (1.0f - a1 + a2) * 0.25f;
    });

    RUN("(1 + a2 - a1) * 0.25", {
        float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
        float sn = sinf(w0);
        float cs = cosf(w0);
        float alpha = sn / (float)M_SQRT2;
        a2 = (1.0f - alpha) / (1.0f + alpha);
        a1 = -cs * (1.0f + a2);
        b0 = (1.0f + a2 - a1) * 0.25f;
    });

    // 3. Check b0 = 0.5*(1+a2) * 0.5*(1+cs) vs ...
    RUN("b0 = (1+a2)*0.5f * (1+cs)*0.5f", {
        float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
        float sn = sinf(w0);
        float cs = cosf(w0);
        float alpha = sn / (float)M_SQRT2;
        a2 = (1.0f - alpha) / (1.0f + alpha);
        float s = 1.0f + a2;
        a1 = -cs * s;
        b0 = (s * 0.5f) * ((1.0f + cs) * 0.5f);
    });

    // 4. WAIT: What if `beta` is computed with `d = 2*sin(pi/4)` or `1/(2*Q)` or `1 - d*0.5*s`?
    //    AND what if `b0 = (0.5f + beta + gamma) * 0.5f` with `gamma = (0.5f + beta) * cosf(w0)`?
    //    Wait: what if `b0` is normalized by `0.5*(1+cs)` AFTER `1 + a2`?
    //    WAIT A SECOND! Look at the 6 non-zero b0 diffs in `rbj via (1+a2)`:
    //      20:(-1) 30:(+1) 40:(-1) 50:(-1) 175:(+2) 200:(+2)
    //    LOOK AT `175:(+2)` AND `200:(+2)`!!
    //    How can `b0` be `+2 ULP` HIGHER than target at BOTH 175 and 200 Hz when `a1` and `a2` are BOTH `0 ULP`?!
    //    TEST `1.0f / (1.0f + alpha)` vs `0.5f * (1.0f + a2)` AND `b0 = (1 - a1 + a2)/4` vs `b0 = ...`!
    //    WAIT: WHAT IF `b0` IS `0.25f * (1.0f + a2 - a1)` vs **`b0 = 0.5f * (1.0f + a2) - ...`** vs **`b0` FROM `1 / |H(nyq)|`**?!
    RUN("b0 = 1.0f / (4.0f / (1.0f - a1 + a2))", {
        float w0 = 2.0f * (float)M_PI * fc / 48000.0f;
        float sn = sinf(w0);
        float cs = cosf(w0);
        float alpha = sn / (float)M_SQRT2;
        a2 = (1.0f - alpha) / (1.0f + alpha);
        a1 = -cs * (1.0f + a2);
        b0 = 1.0f / (4.0f / (1.0f - a1 + a2));
    });

    // 5. WAIT A SECOND! What if `b0 = (1.0f + a2) * (1.0f + cs) * 0.25f` vs **NORMALIZING BY `H(z=-1)` IN COMPLEX ARITHMETIC** or **H_HP = (1 - z^-1)^2 / ...**?!
    //    Check `g = (1 - z)^2` at z = -1 -> 4; den = 1 - a1 + a2 -> `b0 = (1 - a1 + a2) / 4`!
    //    WAIT: What if `beta = 0.5*(1 - alpha)/(1 + alpha)` AND `a1 = -2*gamma`, `a2 = 2*beta`,
    //    AND `b0` is computed from `k = tan(w0/2)`?! NO, let's check what `explore18` prints first!

    // 6. What if `sin(w0)` and `cos(w0)` are computed via `double`, then cast to `float`, OR `a2` and `a1` are in `double`?!
    RUN("beta/gamma with f64 alpha -> f32", {
        double w0 = 2.0 * M_PI * fc / 48000.0;
        float sn = (float)sin(w0);
        float cs = (float)cos(w0);
        float alpha = sn / (float)M_SQRT2;
        a2 = (1.0f - alpha) / (1.0f + alpha);
        a1 = -cs * (1.0f + a2);
        b0 = (1.0f + a2 - a1) * 0.25f;
    });

    // 7. WAIT A SECOND! What if `b0` is NOT `(1 + cs)*(1 + a2)/4`, what if `b0` IS **`0.5 * (1 + a2) * ...`** with **FMA** vs **NO FMA**?!
    // Let's also check `b0 = 0.5f * ((0.5f + beta) + gamma)` vs `b0 = 0.25f * ((1.0f + a2) - a1)` vs `b0 = (0.5f + beta + gamma) / 2.0f`!
    // And what about **VÄLIMÄKI / ZÖLZER / `b0 = (1 + b_lp) ...`**?
    // Wait: What is `b0_tgt - (1 - a1_tgt + a2_tgt)/4` for ALL 11 frequencies?! Let's print it!
    printf("\n=== Exact check: b0_tgt vs (1 - a1_tgt + a2_tgt)/4 ===\n");
    for (int i = 0; i < 11; i++) {
        float b0_t, a1_t, a2_t;
        memcpy(&b0_t, &T[i].b0, 4);
        memcpy(&a1_t, &T[i].a1, 4);
        memcpy(&a2_t, &T[i].a2, 4);
        float q = (1.0f - a1_t + a2_t) * 0.25f;
        float q2 = (1.0f + a2_t - a1_t) * 0.25f;
        double qd = (1.0 - (double)a1_t + (double)a2_t) * 0.25;
        printf("fc=%5.1f: b0_t=%08x q(1-a1+a2)=%08x(%+d) q(1+a2-a1)=%08x(%+d) qd=%08x(%+d)\n",
               T[i].fc, T[i].b0,
               f2u(q), udiff(q, T[i].b0),
               f2u(q2), udiff(q2, T[i].b0),
               f2u((float)qd), udiff((float)qd, T[i].b0));
    }
    return 0;
}
