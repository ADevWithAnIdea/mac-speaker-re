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

// Double-double helpers (pure IEEE-754 double + fma)
typedef struct { double hi, lo; } dd;

static dd dd_two_sum(double a, double b) {
    double s = a + b;
    double v = s - a;
    double e = (a - (s - v)) + (b - v);
    return (dd){s, e};
}

static dd dd_two_prod(double a, double b) {
    double p = a * b;
    double e = fma(a, b, -p);
    return (dd){p, e};
}

static dd dd_add(dd a, dd b) {
    dd s = dd_two_sum(a.hi, b.hi);
    double t = a.lo + b.lo;
    dd r = dd_two_sum(s.hi, s.lo + t);
    return r;
}

static dd dd_mul(dd a, dd b) {
    dd p = dd_two_prod(a.hi, b.hi);
    double e = fma(a.hi, b.lo, fma(a.lo, b.hi, p.lo));
    return dd_two_sum(p.hi, e);
}

int main(void) {
    // 1. Test whether CreateSetupD computes the lookahead coeffs to exact double rounding (double-double)!
    uint64_t rng = 0xdeadbeef12345678ULL;
    int c1_dd_mism[4] = {0}, c2_dd_mism[4] = {0};
    int c1_d_mism[4]  = {0}, c2_d_mism[4]  = {0};
    int c1_f_mism[4]  = {0}, c2_f_mism[4]  = {0};
    for (int t = 0; t < 500; t++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double a1 = (double)(int64_t)(rng >> 11) * ldexp(1.0, -52); // [-2, 2]
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double a2 = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53); // [-1, 1]
        if (t == 0) { a1 = -(1.0 + ldexp(1.0, -27)); a2 = 0.0; }
        if (t == 1) { a1 = -(0.75 + ldexp(1.0, -27)); a2 = 0.0; }

        double cc[5] = { 1.0, 0.0, 0.0, a1, a2 };
        vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(cc, 1);
        double Xz[4] = {0,0,0,0};
        double Dy1[4] = {0,0,0,1.0}, Yy1[4] = {0};
        double Dy2[4] = {0,0,1.0,0}, Yy2[4] = {0};
        vDSP_biquadD(st, Dy1, Xz, 1, Yy1, 1, 4);
        vDSP_biquadD(st, Dy2, Xz, 1, Yy2, 1, 4);
        vDSP_biquad_DestroySetupD(st);

        // Compute in double-double:
        dd m1 = {-a1, 0.0}, m2 = {-a2, 0.0};
        dd c1[4], c2[4];
        c1[0] = m1;
        c2[0] = m2;
        c1[1] = dd_add(dd_mul(m1, c1[0]), m2);
        c2[1] = dd_mul(m1, c2[0]);
        for (int k = 2; k < 4; k++) {
            c1[k] = dd_add(dd_mul(m1, c1[k-1]), dd_mul(m2, c1[k-2]));
            c2[k] = dd_add(dd_mul(m1, c2[k-1]), dd_mul(m2, c2[k-2]));
        }

        // Compute in plain double (no fma) and plain double (fma):
        double d1[4], d2[4], f1[4], f2[4];
        d1[0] = f1[0] = -a1; d2[0] = f2[0] = -a2;
        d1[1] = (-a1)*d1[0] + (-a2); f1[1] = fma(-a1, f1[0], -a2);
        d2[1] = (-a1)*d2[0];         f2[1] = (-a1)*f2[0];
        for (int k = 2; k < 4; k++) {
            d1[k] = (-a1)*d1[k-1] + (-a2)*d1[k-2];
            d2[k] = (-a1)*d2[k-1] + (-a2)*d2[k-2];
            f1[k] = fma(-a1, f1[k-1], (-a2)*f1[k-2]);
            f2[k] = fma(-a1, f2[k-1], (-a2)*f2[k-2]);
        }

        for (int k = 0; k < 4; k++) {
            if (dbits(Yy1[k]) != dbits(c1[k].hi)) {
                c1_dd_mism[k]++;
                if (c1_dd_mism[k] <= 3)
                    printf("c1[%d] dd mism t=%d: ref=0x%016llx dd=0x%016llx (lo=%g)\n",
                           k, t, (unsigned long long)dbits(Yy1[k]), (unsigned long long)dbits(c1[k].hi), c1[k].lo);
            }
            if (dbits(Yy2[k]) != dbits(c2[k].hi)) {
                c2_dd_mism[k]++;
                if (c2_dd_mism[k] <= 3)
                    printf("c2[%d] dd mism t=%d: ref=0x%016llx dd=0x%016llx (lo=%g)\n",
                           k, t, (unsigned long long)dbits(Yy2[k]), (unsigned long long)dbits(c2[k].hi), c2[k].lo);
            }
            if (dbits(Yy1[k]) != dbits(d1[k])) c1_d_mism[k]++;
            if (dbits(Yy2[k]) != dbits(d2[k])) c2_d_mism[k]++;
            if (dbits(Yy1[k]) != dbits(f1[k])) c1_f_mism[k]++;
            if (dbits(Yy2[k]) != dbits(f2[k])) c2_f_mism[k]++;
        }
    }
    printf("500 trials c1 mism (dd / plain-d / fma-d):\n");
    for (int k = 0; k < 4; k++)
        printf("  k=%d: dd=%d  plain=%d  fma=%d\n", k, c1_dd_mism[k], c1_d_mism[k], c1_f_mism[k]);
    printf("500 trials c2 mism (dd / plain-d / fma-d):\n");
    for (int k = 0; k < 4; k++)
        printf("  k=%d: dd=%d  plain=%d  fma=%d\n", k, c2_dd_mism[k], c2_d_mism[k], c2_f_mism[k]);

    // 2. Also probe ALL 6 terms (y[-2], y[-1], x[0], x[1], x[2], x[3]) for Y[0], Y[1], Y[2], Y[3]!
    // Use b0=1, b1=0, b2=0, a1=-1, a2=-1 -> all coeffs positive!
    // Wait: with a1=-1, a2=-1:
    //   c1 = [1, 2, 3, 5], c2 = [1, 1, 2, 3]
    //   Y[0] = x0 + 1*y[-1] + 1*y[-2]
    //   Y[1] = x1 + 1*x0 + 2*y[-1] + 1*y[-2]
    //   Y[2] = x2 + 1*x1 + 2*x0 + 3*y[-1] + 2*y[-2]
    //   Y[3] = x3 + 1*x2 + 2*x1 + 3*x0 + 5*y[-1] + 3*y[-2]
    // To cancel term i (coeff ci) and term j (coeff cj), put L/ci on i and -L/cj on j!
    // Even cleaner: use a1 = -1, a2 = -1, L = 2^60 * 15 (divisible by 1, 2? 2^60 * 15 * 2 = 2^61*15 divisible by 1,2,3,5!)
    printf("\n=== Full 6-term cancellation (b0=1, a1=-1, a2=-1) for Y[0..3] ===\n");
    {
        double cc[5] = { 1.0, 0.0, 0.0, -1.0, -1.0 };
        vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(cc, 1);
        double L = ldexp(15.0, 60); // divisible by 1,2,3,5 exactly in double!
        const char *tn[6] = {"y[-2]", "y[-1]", "x[0]", "x[1]", "x[2]", "x[3]"};
        double mult[4][6] = {
            {1, 1, 1, 0, 0, 0},
            {1, 2, 1, 1, 0, 0},
            {2, 3, 2, 1, 1, 0},
            {3, 5, 3, 2, 1, 1}
        };
        for (int outk = 0; outk < 4; outk++) {
            int nterms = outk + 3;
            printf("Y[%d]:\n", outk);
            for (int i = 0; i < nterms; i++) {
                for (int j = i + 1; j < nterms; j++) {
                    printf("  (%s, %s) before: ", tn[i], tn[j]);
                    for (int k = 0; k < nterms; k++) {
                        if (k == i || k == j) continue;
                        double v[6] = {0};
                        v[i] =  L / mult[outk][i];
                        v[j] = -L / mult[outk][j];
                        v[k] = 1.0 / mult[outk][k];
                        double D[4] = {0, 0, v[0], v[1]};
                        double X[4] = {v[2], v[3], v[4], v[5]};
                        double Y[4] = {0};
                        vDSP_biquadD(st, D, X, 1, Y, 1, 4);
                        if (fabs(Y[outk] - 1.0) < 1e-6) printf("%s ", tn[k]);
                    }
                    printf("\n");
                }
            }
        }
        vDSP_biquad_DestroySetupD(st);
    }

    return 0;
}
