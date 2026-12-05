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

    int exps[] = { 24, 25, 26, 27, 28, 52, 76 };
    for (int ei = 0; ei < 7; ei++) {
        int e = exps[ei];
        uint32_t base = (uint32_t)(e + 127) << 23;
        int bins[8] = {0};
        int tot = 0, smaller_mag = 0, larger_mag = 0;
        double min_t = 10, max_t = 0;
        for (uint32_t k = 0; k < 50000; k++) {
            uint32_t u = base + k * 157;
            float x = u2f(u);
            double dx = (double)x;
            double dval = p_sin(dx);
            double ts = asin(dval);
            float a = p_sinf(x);
            float m = (float)eval_S9(ts);
            if (f2u(a) != f2u(m)) {
                tot++;
                double at = fabs(ts);
                int b = (int)(at / (M_PI / 2.0) * 8.0);
                if (b > 7) b = 7;
                bins[b]++;
                if (at < min_t) min_t = at;
                if (at > max_t) max_t = at;
                if (fabsf(a) < fabsf(m)) smaller_mag++; else larger_mag++;
            }
        }
        printf("exp=%2d: tot=%3d (|a|<|m|:%3d |a|>|m|:%3d) |t|=[%.3f,%.3f] bins=[%d,%d,%d,%d,%d,%d,%d,%d]\n",
               e, tot, smaller_mag, larger_mag, min_t, max_t,
               bins[0], bins[1], bins[2], bins[3], bins[4], bins[5], bins[6], bins[7]);
    }
    return 0;
}
