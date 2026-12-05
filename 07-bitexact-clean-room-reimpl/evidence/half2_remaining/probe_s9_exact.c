#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static const double S3 = -0x1.55553c1e4cb45p-3;
static const double S5 =  0x1.110c7557a9ac2p-7;
static const double S7 = -0x1.9f084f36d84aap-13;
static const double S9 =  0x1.5869b16057741p-19;

static inline double eval_S9(double t) {
    double t2 = t * t;
    return fma(t * t2, fma(t2, fma(t2, fma(t2, S9, S7), S5), S3), t);
}

int main(void) {
    float (*volatile p_sinf)(float) = sinf;
    float (*volatile p_cosf)(float) = cosf;
    double (*volatile p_sin)(double) = sin;
    double (*volatile p_cos)(double) = cos;

    /* Check u=0x4c80081f in detail */
    uint32_t us[] = { 0x4c80081fu, 0x4c8035e2u, 0x4c805fd2u, 0x4c80676du };
    for (int i = 0; i < 4; i++) {
        float x = u2f(us[i]);
        double dx = (double)x;
        double dcos = p_cos(dx);
        double dsin = p_sin(dx);
        /* Exact t from atan2(dcos, dsin)! Wait: cos(x) = sin(t), sin(x) = cos(t) up to sign! */
        double t_exact = asin(dcos);
        float a = p_cosf(x);
        double s9 = eval_S9(t_exact);
        printf("u=%08x x=%.0f: apple=%08x (%.10g) d64=%.10g S9(t_exact)=%.10g (%08x) t_exact=%.15f\n",
               us[i], dx, f2u(a), a, dcos, s9, f2u((float)s9), t_exact);
    }

    /* Check using EXACT t = asin(sin(dx)) for sinf and asin(cos(dx)) for cosf across exp=7..127! */
    printf("\n--- Using EXACT t = asin(sin/cos(dx)) across exp=7..127 ---\n");
    for (int e = 7; e <= 127; e += (e < 36 ? 1 : 8)) {
        uint32_t base = (uint32_t)(e + 127) << 23;
        int ds = 0, dc = 0;
        for (uint32_t k = 0; k < 50000; k++) {
            uint32_t u = base + k * 157;
            float x = u2f(u);
            double dx = (double)x;
            double ts = asin(p_sin(dx));
            double tc = asin(p_cos(dx));
            if (f2u((float)eval_S9(ts)) != f2u(p_sinf(x))) ds++;
            if (f2u((float)eval_S9(tc)) != f2u(p_cosf(x))) dc++;
        }
        printf("exp=%3d: sin_diffs=%5d / 50k, cos_diffs=%5d / 50k\n", e, ds, dc);
    }
    return 0;
}
