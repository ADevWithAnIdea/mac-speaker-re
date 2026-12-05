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
    // Print Y0 mismatch details!
    double c[5] = { 1.0, 0.0, 0.0, -0.7123456789012345, 0.3456789012345678 };
    double X[4] = { 0.5678901234567890, -0.1234567890123456, 0.2345678901234567, -0.3456789012345678 };
    double D[4] = { 0, 0, 0.8765432109876543, -0.6543210987654321 };
    double Y[4] = {0};
    vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
    vDSP_biquadD(st, D, X, 1, Y, 1, 4);
    vDSP_biquad_DestroySetupD(st);

    double x0 = X[0], y2 = D[2], y1 = D[3], m1 = -c[3], m2 = -c[4];
    printf("Y[0] ref = 0x%016llx\n", (unsigned long long)dbits(Y[0]));
    printf("  fma(m2, y2, x0) + m1*y1      = 0x%016llx\n", (unsigned long long)dbits(fma(m2, y2, x0) + m1*y1));
    printf("  fma(m1, y1, fma(m2, y2, x0)) = 0x%016llx\n", (unsigned long long)dbits(fma(m1, y1, fma(m2, y2, x0))));
    printf("  (x0 + m2*y2) + m1*y1         = 0x%016llx\n", (unsigned long long)dbits((x0 + m2*y2) + m1*y1));
    printf("  fma(m2, y2, x0 + m1*y1)      = 0x%016llx\n", (unsigned long long)dbits(fma(m2, y2, x0 + m1*y1)));
    printf("  fma(m2, y2, fma(m1, y1, x0)) = 0x%016llx\n", (unsigned long long)dbits(fma(m2, y2, fma(m1, y1, x0))));
    printf("  x0 + fma(m2, y2, m1*y1)      = 0x%016llx\n", (unsigned long long)dbits(x0 + fma(m2, y2, m1*y1)));
    printf("  x0 + fma(m1, y1, m2*y2)      = 0x%016llx\n", (unsigned long long)dbits(x0 + fma(m1, y1, m2*y2)));
    printf("  x0 + (m1*y1 + m2*y2)         = 0x%016llx\n", (unsigned long long)dbits(x0 + (m1*y1 + m2*y2)));

    // WAIT A SECOND! Test with D = {0, 0, y2, y1} vs D = {0, 0, y2, 0} vs D = {0, 0, 0, y1}!
    // Check if Y[0] has FMA when y1 != 0 and y2 == 0, or y2 != 0 and y1 == 0!
    double fa = 1.0 + ldexp(1.0, -27);
    double fb = 1.0 + ldexp(1.0, -26);
    double tiny = ldexp(1.0, -55);
    uint64_t rf = dbits(fma(fa, fb, tiny));
    uint64_t rm = dbits((fa * fb) + tiny);
    printf("\nMicro FMA check on Y[0] (ref_fma=0x%016llx, ref_mul=0x%016llx):\n",
           (unsigned long long)rf, (unsigned long long)rm);

    // Case A: x0 = tiny, m1 = fa, y1 = fb, y2 = 0
    {
        double cc[5] = {1, 0, 0, -fa, 0};
        double dd[4] = {0, 0, 0, fb}, xx[4] = {tiny, 0, 0, 0}, yy[4] = {0};
        vDSP_biquad_SetupD s = vDSP_biquad_CreateSetupD(cc, 1);
        vDSP_biquadD(s, dd, xx, 1, yy, 1, 4);
        vDSP_biquad_DestroySetupD(s);
        printf("  x0=tiny, m1*y1=fa*fb: Y[0]=0x%016llx (%s)\n", (unsigned long long)dbits(yy[0]),
               dbits(yy[0])==rf ? "FMA" : "MUL+ADD");
    }
    // Case B: x0 = tiny, m2 = fa, y2 = fb, y1 = 0
    {
        double cc[5] = {1, 0, 0, 0, -fa};
        double dd[4] = {0, 0, fb, 0}, xx[4] = {tiny, 0, 0, 0}, yy[4] = {0};
        vDSP_biquad_SetupD s = vDSP_biquad_CreateSetupD(cc, 1);
        vDSP_biquadD(s, dd, xx, 1, yy, 1, 4);
        vDSP_biquad_DestroySetupD(s);
        printf("  x0=tiny, m2*y2=fa*fb: Y[0]=0x%016llx (%s)\n", (unsigned long long)dbits(yy[0]),
               dbits(yy[0])==rf ? "FMA" : "MUL+ADD");
    }
    // Case C: b0 = fa, x0 = fb, m1*y1 = tiny
    {
        double cc[5] = {fa, 0, 0, -1.0, 0};
        double dd[4] = {0, 0, 0, tiny}, xx[4] = {fb, 0, 0, 0}, yy[4] = {0};
        vDSP_biquad_SetupD s = vDSP_biquad_CreateSetupD(cc, 1);
        vDSP_biquadD(s, dd, xx, 1, yy, 1, 4);
        vDSP_biquad_DestroySetupD(s);
        printf("  m1*y1=tiny, b0*x0=fa*fb: Y[0]=0x%016llx (%s)\n", (unsigned long long)dbits(yy[0]),
               dbits(yy[0])==rf ? "FMA" : "MUL+ADD");
    }
    // Case D: b0 = fa, x0 = fb, m2*y2 = tiny
    {
        double cc[5] = {fa, 0, 0, 0, -1.0};
        double dd[4] = {0, 0, tiny, 0}, xx[4] = {fb, 0, 0, 0}, yy[4] = {0};
        vDSP_biquad_SetupD s = vDSP_biquad_CreateSetupD(cc, 1);
        vDSP_biquadD(s, dd, xx, 1, yy, 1, 4);
        vDSP_biquad_DestroySetupD(s);
        printf("  m2*y2=tiny, b0*x0=fa*fb: Y[0]=0x%016llx (%s)\n", (unsigned long long)dbits(yy[0]),
               dbits(yy[0])==rf ? "FMA" : "MUL+ADD");
    }

    // WAIT A SECOND! Check NEGATIVE a1, a2 vs POSITIVE a1, a2!
    // In probe_biquadD10, we had:
    //   double D[4] = {0, 0, y2, y1};
    //   vDSP_biquadD(st, D, ff, 1, Yref, 1, 4);
    // Wait: D IS MODIFIED IN PLACE BY vDSP_biquadD, THAT'S FINE because we didn't reuse D.
    // What about c1[0] = -a1 vs +a1? Wait: if Y[0] = fma(m2, y2, x0) + m1*y1, why didn't ANY of the 8 above match?!
    // Let's check!
    return 0;
}
