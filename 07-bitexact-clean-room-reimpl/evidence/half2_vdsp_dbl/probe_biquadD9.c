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
    uint64_t rng = 0xdeadbeef12345678ULL;
    // Test many candidate formulas for c1[0..3] and c2[0..3] across 1000 random (a1, a2)
    int m_c1_2[10] = {0}, m_c1_3[12] = {0}, m_c2_2[10] = {0}, m_c2_3[10] = {0};

    for (int t = 0; t < 1000; t++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double a1 = (double)(int64_t)(rng >> 11) * ldexp(1.0, -52);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        double a2 = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);

        double cc[5] = {1, 0, 0, a1, a2};
        vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(cc, 1);
        double Xz[4] = {0}, Dy1[4] = {0,0,0,1}, Yy1[4] = {0}, Dy2[4] = {0,0,1,0}, Yy2[4] = {0};
        vDSP_biquadD(st, Dy1, Xz, 1, Yy1, 1, 4);
        vDSP_biquadD(st, Dy2, Xz, 1, Yy2, 1, 4);
        vDSP_biquad_DestroySetupD(st);

        double p2 = pow(a1, 2.0);
        double p3 = pow(a1, 3.0);
        double p4 = pow(a1, 4.0);
        double a1_2 = a1 * a1;
        double a2_2 = a2 * a2;
        double pa2_2 = pow(a2, 2.0);

        // c1[2] = 2*a1*a2 - a1^3
        double f_c1_2[10] = {
            2.0*a1*a2 - p3,
            fma(2.0*a1, a2, -p3),
            fma(2.0*a2, a1, -p3),
            fma(a1, 2.0*a2, -p3),
            -p3 + 2.0*(a1*a2),
            fma(-a1, a1_2, 2.0*a1*a2),
            fma(a1, -a1_2, 2.0*a1*a2),
            pow(-a1, 3.0) + 2.0*a1*a2,
            fma(2.0, a1*a2, -p3),
            -a1*(a1_2 - 2.0*a2)
        };
        for (int i = 0; i < 10; i++) if (dbits(Yy1[2]) != dbits(f_c1_2[i])) m_c1_2[i]++;

        // c1[3] = a1^4 - 3*a1^2*a2 + a2^2
        double f_c1_3[12] = {
            (p4 - 3.0*p2*a2) + a2_2,
            (p4 + a2_2) - 3.0*p2*a2,
            p4 - (3.0*p2*a2 - a2_2),
            (p4 - (3.0*a1_2)*a2) + a2_2,
            (p4 - 3.0*(a1_2*a2)) + a2_2,
            fma(-3.0*a2, a1_2, p4) + a2_2,
            fma(a2, a2, p4 - 3.0*a1_2*a2),
            fma(a2, a2, fma(-3.0*a1_2, a2, p4)),
            fma(-3.0*a1_2, a2, p4 + a2_2),
            fma(-3.0*a2, p2, p4 + pa2_2),
            (a2_2 - 3.0*a1_2*a2) + p4,
            fma(a2, a2 - 3.0*a1_2, p4)
        };
        for (int i = 0; i < 12; i++) if (dbits(Yy1[3]) != dbits(f_c1_3[i])) m_c1_3[i]++;

        // c2[2] = a2^2 - a1^2 * a2
        double f_c2_2[10] = {
            a2_2 - a1_2*a2,
            a2_2 - p2*a2,
            fma(-a1_2, a2, a2_2),
            fma(a2, a2, -a1_2*a2),
            fma(a2, -a1_2, a2_2),
            a2 * (a2 - a1_2),
            (-a2) * (a1_2 - a2),
            fma(-a2, a1_2, pa2_2),
            pa2_2 - (a1*a2)*a1,
            fma(-a1, a1*a2, a2_2)
        };
        for (int i = 0; i < 10; i++) if (dbits(Yy2[2]) != dbits(f_c2_2[i])) m_c2_2[i]++;

        // c2[3] = a1^3*a2 - 2*a1*a2^2
        double f_c2_3[10] = {
            p3*a2 - 2.0*a1*a2_2,
            p3*a2 - 2.0*(a1*a2_2),
            fma(p3, a2, -2.0*a1*a2_2),
            fma(-2.0*a1, a2_2, p3*a2),
            fma(-2.0*a2_2, a1, p3*a2),
            a2 * (p3 - 2.0*a1*a2),
            (-a2) * (2.0*a1*a2 - p3),
            (a1*a2) * (a1_2 - 2.0*a2),
            fma(a2, p3, (-2.0*a1)*a2_2),
            (p3 - 2.0*a1*a2) * a2
        };
        for (int i = 0; i < 10; i++) if (dbits(Yy2[3]) != dbits(f_c2_3[i])) m_c2_3[i]++;
    }

    printf("c1[2] mism:"); for (int i=0;i<10;i++) printf(" [%d]=%d", i, m_c1_2[i]); printf("\n");
    printf("c1[3] mism:"); for (int i=0;i<12;i++) printf(" [%d]=%d", i, m_c1_3[i]); printf("\n");
    printf("c2[2] mism:"); for (int i=0;i<10;i++) printf(" [%d]=%d", i, m_c2_2[i]); printf("\n");
    printf("c2[3] mism:"); for (int i=0;i<10;i++) printf(" [%d]=%d", i, m_c2_3[i]); printf("\n");
    return 0;
}
