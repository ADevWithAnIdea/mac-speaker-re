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
    float (*volatile p_cosf)(float) = cosf;
    float (*volatile p_sinf)(float) = sinf;
    double (*volatile p_cos)(double) = cos;
    double (*volatile p_sin)(double) = sin;

    uint32_t us[] = { 0x4c80081fu, 0x4c8035e2u, 0x4c805fd2u, 0x4c80676du };
    for (int i = 0; i < 4; i++) {
        float x = u2f(us[i]);
        double dx = (double)x;
        double dcos = p_cos(dx);
        double t = asin(dcos);
        double t_alt = (t > 0 ? M_PI - t : -M_PI - t);
        float a = p_cosf(x);
        double s1 = eval_S9(t);
        double s2 = eval_S9(t_alt);
        printf("u=%08x: apple=%08x S9(t)=%08x (%.10g) S9(pi-t)=%08x (%.10g) t=%.6f t_alt=%.6f\n",
               us[i], f2u(a), f2u((float)s1), s1, f2u((float)s2), s2, t, t_alt);
    }

    /* Check sinf at exp=25 with k = rintf(x * (float)(1/pi))!! */
    float INV_PI_F = (float)(1.0 / M_PI);
    double PI_HI = 0x1.921fb54442d18p+1;
    double PI_LO = 0x1.1a62633145c07p-53;
    for (int e = 22; e <= 25; e++) {
        uint32_t base = (uint32_t)(e + 127) << 23;
        int d_exact = 0, d_fk = 0, d_fk_nolo = 0;
        for (uint32_t j = 0; j < 100000; j++) {
            uint32_t u = base + j * 83;
            float x = u2f(u);
            double dx = (double)x;
            float a = p_sinf(x);
            /* exact k */
            double kd = rint(dx * (1.0 / M_PI));
            double t = fma(-kd, PI_LO, fma(-kd, PI_HI, dx));
            if (((int64_t)kd) & 1) t = -t;
            if (f2u((float)eval_S9(t)) != f2u(a)) d_exact++;
            /* float k = rintf(x * INV_PI_F) */
            double kf = (double)rintf(x * INV_PI_F);
            double tf = fma(-kf, PI_LO, fma(-kf, PI_HI, dx));
            if (((int64_t)kf) & 1) tf = -tf;
            if (f2u((float)eval_S9(tf)) != f2u(a)) d_fk++;
            /* float k + single double PI */
            double tf2 = fma(-kf, PI_HI, dx);
            if (((int64_t)kf) & 1) tf2 = -tf2;
            if (f2u((float)eval_S9(tf2)) != f2u(a)) d_fk_nolo++;
        }
        printf("exp=%2d: exact_k=%4d, float_k=%4d, float_k_nolo=%4d / 100k\n", e, d_exact, d_fk, d_fk_nolo);
    }
    return 0;
}
