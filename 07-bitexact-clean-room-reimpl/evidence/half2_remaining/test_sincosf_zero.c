#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "invpi_table.h"

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static const double F_S3 = -0x1.55554526896fcp-3;
static const double F_S5 =  0x1.11073afcc5e7dp-7;
static const double F_S7 = -0x1.9943e0dfb6049p-13;
static const double F_C2 = -0x1.ffffffcb821fcp-2;
static const double F_C4 =  0x1.55553c786501dp-5;
static const double F_C6 = -0x1.6c07f15ea2eebp-10;
static const double F_C8 =  0x1.99169ef92cbb4p-16;

static const double INV_PIO2 = 0x1.45f306dc9c883p-1;
static const double PIO2_HI  = 0x1.921fb54442d18p+0;
static const double PIO2_LO  = 0x1.1a62633145c07p-54;
/* Also 33-bit / 24-bit / 29-bit splits of PIO2: */
static const double PIO2_A = 0x1.921fb544p+0;        /* 33 bits */
static const double PIO2_B = 0x1.0b4611a626331p-34;  /* exact rem */

static inline double eval_S7(double r) {
    double r2 = r * r;
    return fma(r * r2, fma(r2, fma(r2, F_S7, F_S5), F_S3), r);
}
static inline double eval_C8(double r) {
    double r2 = r * r;
    return fma(r2, fma(r2, fma(r2, fma(r2, F_C8, F_C6), F_C4), F_C2), 1.0);
}

int main(void) {
    float (*volatile p_sinf)(float) = sinf;
    float (*volatile p_cosf)(float) = cosf;

    /* Test reduction variants on ALL of fast-path sinf [pi/4, 120.0f] */
    int d_fma2 = 0, d_nofma2 = 0, d_fma1 = 0, d_nofma1 = 0, d_split33 = 0;
    for (uint32_t u = 0x3f490fdcu; u <= 0x42f00000u; u++) {
        float x = u2f(u);
        double dx = (double)x;
        double qd = rint(dx * INV_PIO2);
        int64_t q = (int64_t)qd;
        uint32_t a = f2u(p_sinf(x));

        double rs[5];
        rs[0] = fma(-qd, PIO2_LO, fma(-qd, PIO2_HI, dx));
        rs[1] = (dx - qd * PIO2_HI) - qd * PIO2_LO;
        rs[2] = fma(-qd, PIO2_HI, dx);
        rs[3] = dx - qd * PIO2_HI;
        rs[4] = (dx - qd * PIO2_A) - qd * PIO2_B;
        int *cnts[5] = { &d_fma2, &d_nofma2, &d_fma1, &d_nofma1, &d_split33 };
        for (int m = 0; m < 5; m++) {
            double r = rs[m];
            double res = (q & 1) ? eval_C8(r) : eval_S7(r);
            if (q & 2) res = -res;
            if (f2u((float)res) != a) (*cnts[m])++;
        }
    }
    printf("sinf [pi/4, 120]: fma2=%d, nofma2=%d, fma1=%d, nofma1=%d, split33=%d\n",
           d_fma2, d_nofma2, d_fma1, d_nofma1, d_split33);

    /* Same on cosf [pi/4, 128] */
    d_fma2 = d_nofma2 = d_fma1 = d_nofma1 = d_split33 = 0;
    for (uint32_t u = 0x3f490fdcu; u < 0x43000000u; u++) {
        float x = u2f(u);
        double dx = (double)x;
        double qd = rint(dx * INV_PIO2);
        int64_t q = (int64_t)qd;
        uint32_t a = f2u(p_cosf(x));

        double rs[5];
        rs[0] = fma(-qd, PIO2_LO, fma(-qd, PIO2_HI, dx));
        rs[1] = (dx - qd * PIO2_HI) - qd * PIO2_LO;
        rs[2] = fma(-qd, PIO2_HI, dx);
        rs[3] = dx - qd * PIO2_HI;
        rs[4] = (dx - qd * PIO2_A) - qd * PIO2_B;
        int *cnts[5] = { &d_fma2, &d_nofma2, &d_fma1, &d_nofma1, &d_split33 };
        for (int m = 0; m < 5; m++) {
            double r = rs[m];
            double res = (q & 1) ? eval_S7(r) : eval_C8(r);
            if ((q + 1) & 2) res = -res;
            if (f2u((float)res) != a) (*cnts[m])++;
        }
    }
    printf("cosf [pi/4, 128]: fma2=%d, nofma2=%d, fma1=%d, nofma1=%d, split33=%d\n",
           d_fma2, d_nofma2, d_fma1, d_nofma1, d_split33);

    /* Test large-path S9 evaluation variants on exp=32..35 (33.55M floats) */
    const double L_S3 = -0x1.55553c1e9b3cap-3;
    const double L_S5 =  0x1.110c755fcd6a1p-7;
    const double L_S7 = -0x1.9f085097a111ep-13;
    const double L_S9 =  0x1.5869c5bb8f2cdp-19;
    const double PI_D =  0x1.921fb54442d18p+1;
    const double P1 = PI_D;
    const double P3 = L_S3 * PI_D * PI_D * PI_D;
    const double P5 = L_S5 * pow(PI_D, 5);
    const double P7 = L_S7 * pow(PI_D, 7);
    const double P9 = L_S9 * pow(PI_D, 9);
    int dl[6] = {0};
    for (uint32_t u = 0x4f800000u; u < 0x51800000u; u++) {
        float x = u2f(u);
        int e = (int)(u >> 23) - 127;
        int idx = (e - 23) >> 1;
        double dx = (double)x;
        double q_hi = dx * INVPI_HI[idx];
        double q = rint(q_hi);
        double frac_fma = fma(dx, INVPI_LO[idx], q_hi - q);
        double frac_add = (q_hi - q) + dx * INVPI_LO[idx];
        int neg = (int)(((int64_t)q) & 1);
        uint32_t a = f2u(p_sinf(x));

        double f0 = neg ? -frac_fma : frac_fma;
        double f1 = neg ? -frac_add : frac_add;
        double t0 = f0 * PI_D, t0_2 = t0 * t0, t0_4 = t0_2 * t0_2;
        double t1 = f1 * PI_D, t1_2 = t1 * t1;
        double f0_2 = f0 * f0, f0_4 = f0_2 * f0_2;

        double v[6];
        /* 0: fma frac, horner S9(t) */
        v[0] = fma(t0 * t0_2, fma(t0_2, fma(t0_2, fma(t0_2, L_S9, L_S7), L_S5), L_S3), t0);
        /* 1: add frac, horner S9(t) */
        v[1] = fma(t1 * t1_2, fma(t1_2, fma(t1_2, fma(t1_2, L_S9, L_S7), L_S5), L_S3), t1);
        /* 2: fma frac, estrin S9(t) */
        v[2] = fma(t0 * t0_2, fma(t0_4, fma(t0_2, L_S9, L_S7), fma(t0_2, L_S5, L_S3)), t0);
        /* 3: fma frac, no-fma S9(t) */
        v[3] = t0 + (t0 * t0_2) * (L_S3 + t0_2 * (L_S5 + t0_2 * (L_S7 + t0_2 * L_S9)));
        /* 4: fma frac, P(f) horner */
        v[4] = f0 * fma(f0_2, fma(f0_2, fma(f0_2, fma(f0_2, P9, P7), P5), P3), P1);
        /* 5: fma frac, P(f) estrin */
        v[5] = f0 * fma(f0_2, fma(f0_4, fma(f0_2, P9, P7), fma(f0_2, P5, P3)), P1);
        for (int m = 0; m < 6; m++)
            if (f2u((float)v[m]) != a) dl[m]++;
    }
    printf("large sinf [2^32, 2^36) (33.55M): fma_H=%d add_H=%d fma_E=%d nofma_H=%d Pf_H=%d Pf_E=%d\n",
           dl[0], dl[1], dl[2], dl[3], dl[4], dl[5]);
    return 0;
}
