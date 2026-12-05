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
    // Check Y[0] properly (reading y2, y1 BEFORE vDSP_biquadD!)
    uint64_t rng = 0x123456789abcdef0ULL;
    int m0[6] = {0};
    for (int t = 0; t < 500; t++) {
        double c[5], X[4], D[4], Y[4];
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
        double x2 = D[0], x1 = D[1], y2 = D[2], y1 = D[3];
        double ff0 = (c[1] * x1 + c[2] * x2) + c[0] * X[0];
        vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(c, 1);
        vDSP_biquadD(st, D, X, 1, Y, 1, 4);
        vDSP_biquad_DestroySetupD(st);

        double m1 = -c[3], m2 = -c[4];
        double v[6] = {
            fma(m2, y2, ff0) + m1 * y1,
            fma(m1, y1, fma(m2, y2, ff0)),
            (ff0 + m2 * y2) + m1 * y1,
            fma(m2, y2, ff0 + m1 * y1),
            fma(m2, y2, (c[1]*x1 + c[2]*x2) + c[0]*X[0]) + m1 * y1,
            fma(m2, y2, fma(c[0], X[0], c[1]*x1 + c[2]*x2)) + m1 * y1
        };
        for (int i = 0; i < 6; i++) {
            if (dbits(Y[0]) != dbits(v[i])) {
                m0[i]++;
                if (i == 0 && m0[0] <= 3) {
                    printf("Y[0] mism t=%d: ref=0x%016llx v0=0x%016llx ulp=%lld\n",
                           t, (unsigned long long)dbits(Y[0]), (unsigned long long)dbits(v[0]),
                           (long long)(dbits(Y[0]) - dbits(v[0])));
                }
            }
        }
    }
    printf("Y[0] full b0,b1,b2,a1,a2 mism / 500:");
    for (int i = 0; i < 6; i++) printf(" [%d]=%d", i, m0[i]);
    printf("\n");

    // Check pure IIR (b0=1, b1=b2=0) Y[0..3] again and print ALL mismatch counts!
    int my0 = 0, my1[9] = {0}, my2[18] = {0}, my3[36] = {0};
    for (int t = 0; t < 500; t++) {
        double c[5] = {1, 0, 0, 0, 0}, ff[4], y2, y1, Yref[4];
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

        // Also print first sample of Y[0], Y[1], Y[2], Y[3] diffs!
        if (t == 0) {
            printf("t=0 Yref[0]=0x%016llx vs fma(c2[0],y2,ff0)+c1[0]*y1=0x%016llx\n",
                   (unsigned long long)dbits(Yref[0]), (unsigned long long)dbits(fma(c2[0], y2, ff[0]) + c1[0]*y1));
            printf("    Yref[1]=0x%016llx vs fma(c1[0],ff0,c2[1]*y2)+fma(c1[1],y1,ff1)=0x%016llx\n",
                   (unsigned long long)dbits(Yref[1]), (unsigned long long)dbits(fma(c1[0],ff[0],c2[1]*y2) + fma(c1[1],y1,ff[1])));
            printf("    Yref[1] approx = %.17g, cand = %.17g\n",
                   Yref[1], fma(c1[0],ff[0],c2[1]*y2) + fma(c1[1],y1,ff[1]));
            printf("    Yref[2] approx = %.17g, cand = %.17g\n",
                   Yref[2], (fma(c1[1],ff[0],c2[2]*y2)+ff[2]) + fma(c1[0],ff[1],c1[2]*y1));
            printf("    Yref[3] approx = %.17g, cand = %.17g\n",
                   Yref[3], (fma(c1[2],ff[0],c2[3]*y2)+c1[0]*ff[2]) + (fma(c1[1],ff[1],c1[3]*y1)+ff[3]));
        }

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
    printf("Pure IIR my0=%d\n", my0);
    printf("Pure IIR my1:"); for (int i=0;i<9;i++) printf(" [%d,%d]=%d", i/3, i%3, my1[i]); printf("\n");
    printf("Pure IIR my2 min:");
    int best2 = 9999; for (int i=0;i<18;i++) if (my2[i] < best2) best2 = my2[i];
    for (int i=0;i<18;i++) if (my2[i] <= best2 + 5) printf(" [%d,%d]=%d", i/3, i%3, my2[i]); printf("\n");
    printf("Pure IIR my3 min:");
    int best3 = 9999; for (int i=0;i<36;i++) if (my3[i] < best3) best3 = my3[i];
    for (int i=0;i<36;i++) if (my3[i] <= best3 + 5) printf(" [%d,%d]=%d", i/6, i%6, my3[i]); printf("\n");
    return 0;
}
