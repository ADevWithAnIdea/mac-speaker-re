#pragma STDC FP_CONTRACT OFF
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint64_t dbits(double x) {
    uint64_t u;
    memcpy(&u, &x, 8);
    return u;
}

typedef struct { double hi, lo; } dd;
static dd dd_two_sum(double a, double b) {
    double s = a + b; double v = s - a;
    return (dd){s, (a - (s - v)) + (b - v)};
}
static dd dd_two_prod(double a, double b) {
    double p = a * b;
    return (dd){p, fma(a, b, -p)};
}
static dd dd_mul(dd a, dd b) {
    dd p = dd_two_prod(a.hi, b.hi);
    return dd_two_sum(p.hi, fma(a.hi, b.lo, fma(a.lo, b.hi, p.lo)));
}

int main(void) {
    // 1. Test a2 = 0 across 1000 random a1: compare Y[2], Y[3] against dd(m1^3), dd(m1^4), pow(), mul!
    uint64_t rng = 0x1234567890abcdefULL;
    int m2_dd = 0, m3_dd = 0, m2_mul = 0, m3_mul = 0, m2_pow = 0, m3_pow = 0;
    for (int t = 0; t < 1000; t++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double a1 = (double)(int64_t)(rng >> 11) * ldexp(1.0, -52);
        double m1 = -a1;
        double cc[5] = {1, 0, 0, a1, 0};
        vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(cc, 1);
        double Xz[4] = {0}, D[4] = {0, 0, 0, 1.0}, Y[4] = {0};
        vDSP_biquadD(st, D, Xz, 1, Y, 1, 4);
        vDSP_biquad_DestroySetupD(st);

        dd dm1 = {m1, 0};
        dd dm2 = dd_mul(dm1, dm1);
        dd dm3 = dd_mul(dm2, dm1);
        dd dm4 = dd_mul(dm2, dm2);

        double p2 = m1 * m1;
        double p3 = p2 * m1;
        double p4 = p3 * m1;

        if (dbits(Y[2]) != dbits(dm3.hi)) {
            m2_dd++;
            if (m2_dd <= 5) printf("a2=0 Y[2] vs dd: ref=0x%016llx dd=0x%016llx mul=0x%016llx (lo=%g)\n",
                                   (unsigned long long)dbits(Y[2]), (unsigned long long)dbits(dm3.hi),
                                   (unsigned long long)dbits(p3), dm3.lo);
        }
        if (dbits(Y[3]) != dbits(dm4.hi)) {
            m3_dd++;
            if (m3_dd <= 5) printf("a2=0 Y[3] vs dd: ref=0x%016llx dd=0x%016llx mul=0x%016llx (lo=%g)\n",
                                   (unsigned long long)dbits(Y[3]), (unsigned long long)dbits(dm4.hi),
                                   (unsigned long long)dbits(p4), dm4.lo);
        }
        if (dbits(Y[2]) != dbits(p3)) m2_mul++;
        if (dbits(Y[3]) != dbits(p4)) m3_mul++;
        if (dbits(Y[2]) != dbits(pow(m1, 3.0))) m2_pow++;
        if (dbits(Y[3]) != dbits(pow(m1, 4.0))) m3_pow++;
    }
    printf("a2=0 (1000 trials): Y[2] mism dd=%d mul=%d pow=%d | Y[3] mism dd=%d mul=%d pow=%d\n",
           m2_dd, m2_mul, m2_pow, m3_dd, m3_mul, m3_pow);

    // 2. Inspect t=3 (from probe_biquadD6) with exact values of a1, a2 and ALL candidate formulas for c1[0..3], c2[0..3]!
    rng = 0xdeadbeef12345678ULL;
    for (int t = 0; t <= 5; t++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double a1 = (double)(int64_t)(rng >> 11) * ldexp(1.0, -52);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double a2 = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        if (t < 3) continue;
        double cc[5] = {1, 0, 0, a1, a2};
        vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(cc, 1);
        double Xz[4] = {0}, Dy1[4] = {0,0,0,1}, Yy1[4] = {0}, Dy2[4] = {0,0,1,0}, Yy2[4] = {0};
        vDSP_biquadD(st, Dy1, Xz, 1, Yy1, 1, 4);
        vDSP_biquadD(st, Dy2, Xz, 1, Yy2, 1, 4);
        vDSP_biquad_DestroySetupD(st);

        // Wait! Try ALL possible simple combinations of (-a1, -a2, c1[1], c2[1])!
        double m1 = -a1, m2 = -a2;
        double c1_1 = m1 * m1 + m2; // plain!
        double c2_1 = m1 * m2;

        // Candidate formulas for c1[2] = m1^3 + 2*m1*m2:
        double c1_2_a = m1 * c1_1 + c2_1;             // plain
        double c1_2_b = fma(m1, c1_1, c2_1);          // fma
        double c1_2_c = m1 * (m1 * m1 + 2.0 * m2);    // factored
        double c1_2_d = m1 * fma(m1, m1, 2.0 * m2);
        double c1_2_e = fma(m1, c1_1, m2 * m1);       // same as b
        double c1_2_f = m1 * (c1_1 + m2);
        double c1_2_g = fma(m1, m1*m1, 2.0*m1*m2);
        double c1_2_h = (m1 * m1) * m1 + (2.0 * m1) * m2;
        double c1_2_i = fma(m2, m1, m1 * c1_1);
        // What about 2-step recurrence on EVEN/ODD?!
        // Wait: y[0] = m1*y[-1] + m2*y[-2]
        //       y[1] = c1_1*y[-1] + c2_1*y[-2]
        //       y[2] = c1_1*y[0] + c2_1*y[-1]  (using y[0]!) -> c1_1*m1 + c2_1 (same as a/b!)
        //       y[2] = (c1_1 + m2)*y[0] - (m2^2)*y[-2]  <-- SCATTERED LOOKAHEAD!!
        //       Check scattered lookahead: d1 = a1^2 - 2*a2 = m1^2 + 2*m2, d2 = -a2^2 = -m2^2!
        //       Then y[2] = d1 * y[0] + d2 * y[-2]  => coeff of y[-1] is d1 * m1 = (m1^2 + 2*m2)*m1!!
        //       AND  y[3] = d1 * y[1] + d2 * y[-1]  => coeff of y[-1] is d1 * c1_1 + d2!!
        //                                           => coeff of y[-2] is d1 * c2_1!!
        double d1 = m1 * m1 + 2.0 * m2; // or fma(m1, m1, 2*m2)
        double d1_f = fma(m1, m1, 2.0 * m2);
        double d2 = -(m2 * m2);
        double sc_c1_2 = d1 * m1;
        double sc_c1_2f = d1_f * m1;
        double sc_c1_3 = d1 * c1_1 + d2;
        double sc_c1_3f = fma(d1_f, c1_1, d2);
        double sc_c2_2 = d1 * m2 + d2;
        double sc_c2_2f = fma(d1_f, m2, d2);
        double sc_c2_3 = d1 * c2_1;
        double sc_c2_3f = d1_f * c2_1;

        printf("\nt=%d (a1=%.10g, a2=%.10g):\n", t, a1, a2);
        printf("  c1[2] ref = 0x%016llx\n", (unsigned long long)dbits(Yy1[2]));
        printf("    a=0x%016llx b=0x%016llx c=0x%016llx d=0x%016llx f=0x%016llx g=0x%016llx h=0x%016llx i=0x%016llx\n",
               (unsigned long long)dbits(c1_2_a), (unsigned long long)dbits(c1_2_b),
               (unsigned long long)dbits(c1_2_c), (unsigned long long)dbits(c1_2_d),
               (unsigned long long)dbits(c1_2_f), (unsigned long long)dbits(c1_2_g),
               (unsigned long long)dbits(c1_2_h), (unsigned long long)dbits(c1_2_i));
        printf("    sc_c1_2=0x%016llx sc_c1_2f=0x%016llx\n",
               (unsigned long long)dbits(sc_c1_2), (unsigned long long)dbits(sc_c1_2f));
        printf("  c1[3] ref = 0x%016llx | sc=0x%016llx sc_f=0x%016llx\n",
               (unsigned long long)dbits(Yy1[3]), (unsigned long long)dbits(sc_c1_3), (unsigned long long)dbits(sc_c1_3f));
        printf("  c2[2] ref = 0x%016llx | sc=0x%016llx sc_f=0x%016llx\n",
               (unsigned long long)dbits(Yy2[2]), (unsigned long long)dbits(sc_c2_2), (unsigned long long)dbits(sc_c2_2f));
        printf("  c2[3] ref = 0x%016llx | sc=0x%016llx sc_f=0x%016llx\n",
               (unsigned long long)dbits(Yy2[3]), (unsigned long long)dbits(sc_c2_3), (unsigned long long)dbits(sc_c2_3f));
    }

    return 0;
}
