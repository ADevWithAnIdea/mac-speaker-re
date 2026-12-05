#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "invpio2_106.h"

#pragma STDC FP_CONTRACT OFF

static inline uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
static inline double cr_rint(double x) {
    return (x >= 0.0) ? (x + 0x1.0p52) - 0x1.0p52 : (x - 0x1.0p52) + 0x1.0p52;
}

static float (*volatile apple_tanf)(float) = tanf;

/* Measure apple_tanf(x) - exact tan(r) on [pi/4, 3*pi/4] and print max error in ULPs */
static const double TO[7] = {
    0x1.55559bdd25b2fp-2,
    0x1.10feafbea0e49p-3,
    0x1.bd40cbbe57265p-5,
    0x1.4645603309cd3p-6,
    0x1.cc6d6afac5179p-7,
    -0x1.d933224e03055p-9,
    0x1.8b8ca64bd2dc9p-8
};
static inline double eval_T15(double r, const double c[7]) {
    double r2 = r * r;
    double p = fma(r2, c[6], c[5]);
    p = fma(r2, p, c[4]);
    p = fma(r2, p, c[3]);
    p = fma(r2, p, c[2]);
    p = fma(r2, p, c[1]);
    p = fma(r2, p, c[0]);
    return fma(r * r2, p, r);
}

int main(void) {
    /* Print TO[i] - exact Taylor coeff of tan(r) */
    double taylor[7] = {
        1.0/3.0, 2.0/15.0, 17.0/315.0, 62.0/2835.0,
        1382.0/155925.0, 21844.0/6081075.0, 929569.0/638512875.0
    };
    printf("TO vs Taylor of tan(r):\n");
    for (int i = 0; i < 7; i++) {
        printf("  c[%d] (r^%2d): TO=%+.15e  taylor=%+.15e  diff=%+.4e\n",
               i, 2*i+3, TO[i], taylor[i], TO[i] - taylor[i]);
    }
    printf("\nResidual eval_T15(r, TO) - tan(r) at r = 0.05..0.785:\n");
    for (int i = 1; i <= 16; i++) {
        double r = i * 0.05;
        if (r > 0.785398) r = 0.7853981633974483;
        double e = eval_T15(r, TO) - tan(r);
        printf("  r=%.4f  err=%+.6e  rel=%+.6e\n", r, e, e / tan(r));
    }
    return 0;
}
