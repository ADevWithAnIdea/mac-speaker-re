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

int main(void) {
    double a1 = 0.57906520354793378;
    double a2 = 0.080845836450902042;
    double x0 = 0.77021383953212885;
    double y2 = 0.36375394000369365;
    double y1 = 0.99031811238106415;
    double m1 = -a1, m2 = -a2;

    double cc[5] = {1, 0, 0, a1, a2};
    vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(cc, 1);
    double xx[4] = {x0, 0, 0, 0}, yy[4] = {0}, d[4] = {0, 0, y2, y1};
    vDSP_biquadD(st, d, xx, 1, yy, 1, 4);
    vDSP_biquad_DestroySetupD(st);

    // Exact sum via double-double
    double p1 = m1 * y1, e1 = fma(m1, y1, -p1);
    double p2 = m2 * y2, e2 = fma(m2, y2, -p2);
    // Use extended sum
    double s1 = x0 + p1; double v1 = s1 - x0; double es1 = (x0 - (s1 - v1)) + (p1 - v1);
    double s2 = s1 + p2; double v2 = s2 - s1; double es2 = (s1 - (s2 - v2)) + (p2 - v2);
    double exact = s2 + (es1 + es2 + e1 + e2);
    printf("ref    = 0x%016llx (%.17g)\n", (unsigned long long)dbits(yy[0]), yy[0]);
    printf("exact  = 0x%016llx (%.17g)\n", (unsigned long long)dbits(exact), exact);
    printf("err    = %+.3e (ulp=%.3e)\n", yy[0] - exact, ldexp(1.0, -55));

    printf("fma(m2,y2, fma(m1,y1, x0)) = 0x%016llx\n", (unsigned long long)dbits(fma(m2, y2, fma(m1, y1, x0))));
    printf("fma(m1,y1, x0) + m2*y2     = 0x%016llx\n", (unsigned long long)dbits(fma(m1, y1, x0) + m2*y2));

    // WAIT A SECOND! Check if Y[0] on t=16 is computed with DF-II?!
    // In DF-II, state w[-1], w[-2] = y[-1], y[-2] when b0=1, b1=b2=0!
    // No, DF-II would give the same 3 terms.
    // WHAT ABOUT: dividing by something? Multiplying by something and dividing?
    // NO! Check N=4 vs N=8 vs N=16 on t=16!
    st = vDSP_biquad_CreateSetupD(cc, 1);
    double xx16[16] = {x0}; double yy16[16] = {0};
    double d16[4] = {0, 0, y2, y1};
    vDSP_biquadD(st, d16, xx16, 1, yy16, 1, 16);
    printf("N=16 Y[0] = 0x%016llx\n", (unsigned long long)dbits(yy16[0]));

    // WAIT A SECOND! What if we use TWO sections or check what happens when we scale y1, y2, x0 by 1.0?!
    // Wait: WHAT IF Y[0] IS COMPUTED BY ADDING AND SUBTRACTING SOMETHING, LIKE:
    //   y0 = (x0 + m2*y2 + m1*y1) via TWO PASSES (e.g. partial fractions / complex poles / 2-section)?!
    // TEST: Check if Y[0] depends on a1^2 - 4*a2 (discriminant of characteristic polynomial)!!
    // For t=16: a1^2 - 4*a2 = 0.3353 - 0.3234 = +0.0119 > 0 (REAL POLES!)
    // For t=0..17, check discriminant a1^2 - 4*a2!
    printf("t=16 discriminant a1^2 - 4*a2 = %g\n", a1*a1 - 4*a2);

    // TEST: Set x0 = 1.0, y1 = 1.0, y2 = 1.0, vary a1 and a2!
    // Specifically check when a1=0.5, a2=0.5 (complex poles: 0.25 - 2 = -1.75 < 0)
    // vs a1=1.5, a2=0.5 (real poles: 2.25 - 2 = +0.25 > 0)!
    double cc_c[5] = {1, 0, 0, 0.5000000001, 0.5000000002};
    double cc_r[5] = {1, 0, 0, 1.5000000001, 0.5000000002};
    vDSP_biquad_SetupD sc = vDSP_biquad_CreateSetupD(cc_c, 1);
    vDSP_biquad_SetupD sr = vDSP_biquad_CreateSetupD(cc_r, 1);
    double dc[4]={0,0,y2,y1}, yc[4]={0};
    double dr[4]={0,0,y2,y1}, yr[4]={0};
    vDSP_biquadD(sc, dc, xx, 1, yc, 1, 4);
    vDSP_biquadD(sr, dr, xx, 1, yr, 1, 4);
    printf("complex poles Y[0]=0x%016llx vs fma(m2,y2,x0)+m1*y1=0x%016llx\n",
           (unsigned long long)dbits(yc[0]), (unsigned long long)dbits(fma(-cc_c[4],y2,x0) + (-cc_c[3])*y1));
    printf("real poles    Y[0]=0x%016llx vs fma(m2,y2,x0)+m1*y1=0x%016llx\n",
           (unsigned long long)dbits(yr[0]), (unsigned long long)dbits(fma(-cc_r[4],y2,x0) + (-cc_r[3])*y1));

    // WAIT A SECOND! Look at t=16's exact value vs yy[0]:
    // How can yy[0] be 2 ULPs away from exact when exact is ONLY 3 terms?!
    // Let's test perturbing x0, y1, y2 by 1.0 + eps or scaling all by 2^k, AND
    // let's test the 3 terms with a1=0.579..., a2=0.0808... where we set EACH pair to 0!
    {
        double d_xy1[4]={0,0,0,y1}, y_xy1[4]; vDSP_biquadD(st, d_xy1, xx, 1, y_xy1, 1, 4);
        double d_xy2[4]={0,0,y2,0}, y_xy2[4]; vDSP_biquadD(st, d_xy2, xx, 1, y_xy2, 1, 4);
        double d_y12[4]={0,0,y2,y1}, xz[4]={0}, y_y12[4]; vDSP_biquadD(st, d_y12, xz, 1, y_y12, 1, 4);
        printf("t=16 x0+m1*y1:   ref=0x%016llx add=0x%016llx fma=0x%016llx\n",
               (unsigned long long)dbits(y_xy1[0]), (unsigned long long)dbits(x0+m1*y1), (unsigned long long)dbits(fma(m1,y1,x0)));
        printf("t=16 x0+m2*y2:   ref=0x%016llx add=0x%016llx fma=0x%016llx\n",
               (unsigned long long)dbits(y_xy2[0]), (unsigned long long)dbits(x0+m2*y2), (unsigned long long)dbits(fma(m2,y2,x0)));
        printf("t=16 m1*y1+m2*y2:ref=0x%016llx add=0x%016llx fma1=0x%016llx fma2=0x%016llx\n",
               (unsigned long long)dbits(y_y12[0]), (unsigned long long)dbits(m1*y1+m2*y2),
               (unsigned long long)dbits(fma(m2,y2,m1*y1)), (unsigned long long)dbits(fma(m1,y1,m2*y2)));
    }
    // WAIT A SECOND! Look at t=16:
    // What is (x0 + m2*y2) + m1*y1 vs fma(m2, y2, x0) + m1*y1 vs
    // WHAT IF m1*y1 is negated via: -(a1*y1) vs (-a1)*y1? Identical!
    // WHAT IF Y[0] DOES:
    //   acc = fma(m2, y2, x0) - a1*y1   (identical to + m1*y1)
    // WAIT: WHAT IF Y[0] COMPUTES:
    //   y0 = x0 - a1*y1 - a2*y2  WITH **FMA** ON **a1*y1**?! NO, WE ALREADY CHECKED `fma(m1, y1, x0) + m2*y2` AND `fma(m2, y2, fma(m1, y1, x0))`!
    // Let's see what `fma(m2, y2, fma(m1, y1, x0))` printed!

    vDSP_biquad_DestroySetupD(sc);
    vDSP_biquad_DestroySetupD(sr);
    vDSP_biquad_DestroySetupD(st);
    return 0;
}
