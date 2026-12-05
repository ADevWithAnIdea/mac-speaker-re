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

// Compute the 8 setup constants exactly as discovered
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
    // 1. Check whether Y[k] ONLY depends on ff[0..3] (not raw x's mixed into IIR)!
    // Specifically, compute ff[k] = (b1*x[k-1] + b2*x[k-2]) + b0*x[k] and compare
    // vDSP_biquadD(b0,b1,b2,a1,a2, x, D) vs vDSP_biquadD(1,0,0,a1,a2, ff, {0,0,y2,y1})!
    uint64_t rng = 0x123456789abcdef0ULL;
    int ff_sep_mism[4] = {0};
    for (int t = 0; t < 500; t++) {
        double c[5], X[4], D[4], Yref[4], Yff[4];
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
    printf("Separation check (b0,b1,b2 -> ff -> pure IIR) mismatches / 500: Y0=%d Y1=%d Y2=%d Y3=%d\n",
           ff_sep_mism[0], ff_sep_mism[1], ff_sep_mism[2], ff_sep_mism[3]);

    // 2. Now test candidate FMA trees for Y[0], Y[1], Y[2], Y[3] from ff[0..3], y2, y1, c1[0..3], c2[0..3]!
    // Recall cancellation trees:
    //   Y[0]: (ff0, c2[0]*y2) + c1[0]*y1
    //   Y[1]: (c1[0]*ff0, c2[1]*y2) + (ff1, c1[1]*y1)
    //   Y[2]: ((c1[1]*ff0, c2[2]*y2), ff2) + (c1[0]*ff1, c1[2]*y1)
    //   Y[3]: ((c1[2]*ff0, c2[3]*y2), c1[0]*ff2) + ((c1[1]*ff1, c1[3]*y1), ff3)
    //
    // WAIT A SECOND! Look at the 2-term and 3-term groups:
    //   Y0_even = fma(c2[0], y2, ff0)       [we already verified FMA: ff0 -> c2[0]*y2!]
    //   Y0_odd  = c1[0] * y1
    //   Y0 = Y0_even + Y0_odd  (or fma(c1[0], y1, Y0_even)? Earlier NO FMA on -a1*y1! So ADD!)
    //
    //   Y1_even = fma(c1[0], ff0, c2[1]*y2) vs fma(c2[1], y2, c1[0]*ff0) vs add
    //   Y1_odd  = fma(c1[1], y1, ff1) vs add
    //   Y1 = Y1_even + Y1_odd
    //
    //   Y2_even = fma(c1[1], ff0, c2[2]*y2) + ff2   vs  fma(c2[2], y2, c1[1]*ff0) + ff2 ...
    //   Y2_odd  = fma(c1[0], ff1, c1[2]*y1)         vs  fma(c1[2], y1, c1[0]*ff1) ...
    //
    //   Y3_even = fma(c1[0], ff2, even2_base) ...
    //   Y3_odd  = odd2_base + ff3 ...
    // Let's exhaustively test all FMA/add variants for Y[0], Y[1], Y[2], Y[3]!

    int m_y0[4] = {0};
    int m_y1[9] = {0};
    int m_y2[18] = {0};
    int m_y3[36] = {0};

    for (int t = 0; t < 500; t++) {
        double c[5], ff[4], y2, y1, Yref[4];
        c[0] = 1.0; c[1] = 0.0; c[2] = 0.0;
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

        // Y0 variants
        double y0_v[4] = {
            fma(c2[0], y2, ff[0]) + c1[0] * y1,
            fma(c1[0], y1, fma(c2[0], y2, ff[0])),
            (ff[0] + c2[0] * y2) + c1[0] * y1,
            fma(c2[0], y2, ff[0] + c1[0] * y1)
        };
        for (int i = 0; i < 4; i++) if (dbits(Yref[0]) != dbits(y0_v[i])) m_y0[i]++;

        // Y1 variants: e in {fma(c1[0],ff0,c2[1]*y2), fma(c2[1],y2,c1[0]*ff0), add}, o in {fma(c1[1],y1,ff1), add, fma(c1[1],y1,0)+ff1}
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
                if (dbits(Yref[1]) != dbits(y1e[a] + y1o[b])) m_y1[a*3+b]++;

        // Y2 variants: e = (pair(c1[1]*ff0, c2[2]*y2) + ff2), o = pair(c1[0]*ff1, c1[2]*y1)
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
                if (dbits(Yref[2]) != dbits(y2e[a] + y2o[b])) m_y2[a*3+b]++;

        // Y3 variants: e = pair(c1[2]*ff0, c2[3]*y2) + c1[0]*ff2 (fma or add)
        //              o = pair(c1[1]*ff1, c1[3]*y1) + ff3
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
                if (dbits(Yref[3]) != dbits(y3e[a] + y3o[b])) m_y3[a*6+b]++;
    }

    printf("Y0 mism:"); for (int i=0;i<4;i++) printf(" [%d]=%d", i, m_y0[i]); printf("\n");
    printf("Y1 mism:"); for (int i=0;i<9;i++) if (m_y1[i] < 50) printf(" [%d,%d]=%d", i/3, i%3, m_y1[i]); printf("\n");
    printf("Y2 mism:"); for (int i=0;i<18;i++) if (m_y2[i] < 50) printf(" [%d,%d]=%d", i/3, i%3, m_y2[i]); printf("\n");
    printf("Y3 mism:"); for (int i=0;i<36;i++) if (m_y3[i] < 50) printf(" [%d,%d]=%d", i/6, i%6, m_y3[i]); printf("\n");
    return 0;
}
