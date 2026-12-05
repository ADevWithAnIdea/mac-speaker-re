#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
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
    double INV_PI = 1.0 / M_PI;
    double PI_HI  = 0x1.921fb54442d18p+1;
    double PI_LO  = 0x1.1a62633145c07p-53;

    /* 1. Check sinf diffs across exponents 7..35 with S9 + exact double pi-reduction */
    printf("--- sinf vs S9(exact_pi_red) across exponents ---\n");
    for (int e = 7; e <= 35; e++) {
        uint32_t base = (uint32_t)(e + 127) << 23;
        int ds = 0, dc = 0;
        for (uint32_t k = 0; k < 100000; k++) {
            uint32_t u = base + k * 83;
            float x = u2f(u);
            double dx = (double)x;
            /* sin */
            double kd = rint(dx * INV_PI);
            int64_t ki = (int64_t)kd;
            double t = fma(-kd, PI_LO, fma(-kd, PI_HI, dx));
            if (ki & 1) t = -t;
            if (f2u((float)eval_S9(t)) != f2u(p_sinf(x))) ds++;
            /* cos */
            double kdc = rint(dx * INV_PI + 0.5);
            int64_t kic = (int64_t)kdc;
            double tc = fma(-(kdc - 0.5), PI_LO, fma(-(kdc - 0.5), PI_HI, dx));
            if (kic & 1) tc = -tc;
            if (f2u((float)eval_S9(tc)) != f2u(p_cosf(x))) dc++;
        }
        printf("exp=%2d: sin_diffs=%5d / 100k, cos_diffs=%5d / 100k\n", e, ds, dc);
    }

    /* 2. Print the 16 diffs in [128, 256) */
    printf("\n--- sinf [128, 256) diffs ---\n");
    int cnt = 0;
    for (uint32_t u = 0x43000000u; u < 0x43800000u && cnt < 20; u += 11) {
        float x = u2f(u);
        double dx = (double)x;
        double kd = rint(dx * INV_PI);
        int64_t ki = (int64_t)kd;
        double t = fma(-kd, PI_LO, fma(-kd, PI_HI, dx));
        if (ki & 1) t = -t;
        double r = eval_S9(t);
        float a = p_sinf(x);
        if (f2u((float)r) != f2u(a)) {
            cnt++;
            printf("u=%08x k=%lld t=%+.15f apple=%08x mine=%08x (diff=%+d) r-mid=%+.3e\n",
                   u, (long long)ki, t, f2u(a), f2u((float)r), (int)(f2u(a)-f2u((float)r)),
                   r - 0.5*((double)a + (double)(float)r));
        }
    }

    /* 3. Print 15 cosf [2^26, 2^27) diffs with sign of error vs cos(t) */
    printf("\n--- cosf [2^26, 2^27) diffs ---\n");
    cnt = 0;
    for (uint32_t u = 0x4c800000u; u < 0x4d000000u && cnt < 15; u += 11) {
        float x = u2f(u);
        double dx = (double)x;
        double kdc = rint(dx * INV_PI + 0.5);
        int64_t kic = (int64_t)kdc;
        double tc = fma(-(kdc - 0.5), PI_LO, fma(-(kdc - 0.5), PI_HI, dx));
        if (kic & 1) tc = -tc;
        double r = eval_S9(tc);
        float a = p_cosf(x);
        if (f2u((float)r) != f2u(a)) {
            cnt++;
            double mid = 0.5 * ((double)a + (double)(float)r);
            double dt_est = (mid - r) / cos(tc);
            printf("u=%08x k=%lld t=%+.9f err_dir=%+d r-mid=%+.3e dt_est=%+.3e (in 2^-32*pi: %+.3f)\n",
                   u, (long long)kic, tc, (a > (float)r ? +1 : -1), r - mid, dt_est,
                   dt_est / (M_PI * 0x1.0p-32));
        }
    }
    return 0;
}
