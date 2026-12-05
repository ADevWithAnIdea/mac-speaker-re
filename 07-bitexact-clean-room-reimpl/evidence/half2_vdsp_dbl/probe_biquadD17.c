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

static void make_coeffs(double a1, double a2, double c1[4], double c2[4]) {
    double a1_2 = a1 * a1;
    double a2_2 = a2 * a2;
    double p3 = pow(a1, 3.0);
    double p4 = pow(a1, 4.0);
    c1[0] = -a1;
    c1[1] = a1_2 - a2;
    c1[2] = fma(2.0 * a1, a2, -p3);
    c1[3] = fma(-3.0 * a1_2, a2, p4 + a2_2);
    c2[0] = -a2;
    c2[1] = a1 * a2;
    c2[2] = fma(-a1_2, a2, a2_2);
    c2[3] = fma(p3, a2, -2.0 * a1 * a2_2);
}

int main(void) {
    uint64_t rng = 0x123456789abcdef0ULL;
    // 1. Re-run separation check WITH 16-byte aligned Yref and Yff!
    int ff_sep_mism[4] = {0};
    for (int t = 0; t < 500; t++) {
        double c[5], X[4], D[4];
        __attribute__((aligned(16))) double Yref[4];
        __attribute__((aligned(16))) double Yff[4];
        for (int k = 0; k < 5; k++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            c[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        }
        for (int k = 0; k < 4; k++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            X[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            D[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        }
        double xh[6] = {D[0], D[1], X[0], X[1], X[2], X[3]};
        double ff[4];
        for (int k = 0; k < 4; k++) {
            ff[k] = (c[1] * xh[k+1] + c[2] * xh[k]) + c[0] * xh[k+2];
        }
        double D1[4]; memcpy(D1, D, sizeof(D));
        vDSP_biquad_SetupD st1 = vDSP_biquad_CreateSetupD(c, 1);
        vDSP_biquadD(st1, D1, X, 1, Yref, 1, 4);
        vDSP_biquad_DestroySetupD(st1);

        double c_iir[5] = {1.0, 0.0, 0.0, c[3], c[4]};
        double D2[4] = {0, 0, D[2], D[3]};
        vDSP_biquad_SetupD st2 = vDSP_biquad_CreateSetupD(c_iir, 1);
        vDSP_biquadD(st2, D2, ff, 1, Yff, 1, 4);
        vDSP_biquad_DestroySetupD(st2);

        for (int k = 0; k < 4; k++) if (dbits(Yref[k]) != dbits(Yff[k])) ff_sep_mism[k]++;
    }
    printf("ALIGNED Separation check mism / 500: Y0=%d Y1=%d Y2=%d Y3=%d\n",
           ff_sep_mism[0], ff_sep_mism[1], ff_sep_mism[2], ff_sep_mism[3]);

    // 2. Re-run Y0, Y1, Y2, Y3 candidate tests WITH 16-byte aligned Yref!
    int my0 = 0, my1[9] = {0}, my2[18] = {0}, my3[36] = {0};
    for (int t = 0; t < 500; t++) {
        double c[5] = {1, 0, 0, 0, 0}, ff[4], y2, y1;
        __attribute__((aligned(16))) double Yref[4];
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        c[3] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -52);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        c[4] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        for (int k = 0; k < 4; k++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            ff[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        }
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        y2 = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        y1 = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);

        double D[4] = {0, 0, y2, y1};
        vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
        vDSP_biquadD(st, D, ff, 1, Yref, 1, 4);
        vDSP_biquad_DestroySetupD(st);

        double c1[4], c2[4];
        make_coeffs(c[3], c[4], c1, c2);

        if (dbits(Yref[0]) != dbits(fma(c2[0], y2, ff[0]) + c1[0] * y1)) my0++;

        double y1e[3] = {
            fma(c1[0], ff[0], c2[1] * y2),
            fma(c2[1], y2, c1[0] * ff[0]),
            c1[0] * ff[0] + c2[1] * y2
        };
        double y1o[3] = {
            fma(c1[1], y1, ff[1]),
            ff[1] + c1[1] * y1,
            fma(1.0, ff[1], c1[1] * y1)
        };
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                if (dbits(Yref[1]) != dbits(y1e[a] + y1o[b])) my1[a*3+b]++;

        double y2e[6] = {
            fma(c1[1], ff[0], c2[2] * y2) + ff[2],
            fma(c2[2], y2, c1[1] * ff[0]) + ff[2],
            (c1[1] * ff[0] + c2[2] * y2) + ff[2],
            fma(c1[1], ff[0], fma(c2[2], y2, ff[2])),
            fma(c2[2], y2, fma(c1[1], ff[0], ff[2])),
            fma(c1[1], ff[0], ff[2] + c2[2] * y2)
        };
        double y2o[3] = {
            fma(c1[0], ff[1], c1[2] * y1),
            fma(c1[2], y1, c1[0] * ff[1]),
            c1[0] * ff[1] + c1[2] * y1
        };
        for (int a = 0; a < 6; a++)
            for (int b = 0; b < 3; b++)
                if (dbits(Yref[2]) != dbits(y2e[a] + y2o[b])) my2[a*3+b]++;

        double y3e[6] = {
            fma(c1[0], ff[2], fma(c1[2], ff[0], c2[3] * y2)),
            fma(c1[0], ff[2], fma(c2[3], y2, c1[2] * ff[0])),
            fma(c1[0], ff[2], c1[2] * ff[0] + c2[3] * y2),
            fma(c1[2], ff[0], c2[3] * y2) + c1[0] * ff[2],
            fma(c2[3], y2, c1[2] * ff[0]) + c1[0] * ff[2],
            (c1[2] * ff[0] + c2[3] * y2) + c1[0] * ff[2]
        };
        double y3o[6] = {
            fma(c1[1], ff[1], c1[3] * y1) + ff[3],
            fma(c1[3], y1, c1[1] * ff[1]) + ff[3],
            (c1[1] * ff[1] + c1[3] * y1) + ff[3],
            fma(c1[1], ff[1], fma(c1[3], y1, ff[3])),
            fma(c1[3], y1, fma(c1[1], ff[1], ff[3])),
            fma(c1[1], ff[1], ff[3] + c1[3] * y1)
        };
        for (int a = 0; a < 6; a++)
            for (int b = 0; b < 6; b++)
                if (dbits(Yref[3]) != dbits(y3e[a] + y3o[b])) my3[a*6+b]++;
    }
    printf("ALIGNED Pure IIR my0=%d\n", my0);
    printf("ALIGNED Pure IIR my1:"); for (int i=0;i<9;i++) if (my1[i]<50) printf(" [%d,%d]=%d", i/3, i%3, my1[i]); printf("\n");
    printf("ALIGNED Pure IIR my2:"); for (int i=0;i<18;i++) if (my2[i]<50) printf(" [%d,%d]=%d", i/3, i%3, my2[i]); printf("\n");
    printf("ALIGNED Pure IIR my3:"); for (int i=0;i<36;i++) if (my3[i]<50) printf(" [%d,%d]=%d", i/6, i%6, my3[i]); printf("\n");
    return 0;
}
