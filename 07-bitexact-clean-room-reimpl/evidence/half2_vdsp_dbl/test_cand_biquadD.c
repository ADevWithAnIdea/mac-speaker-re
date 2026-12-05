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

typedef struct {
    double b0, b1, b2, a1, a2;
    double c1[4];
    double c2[4];
} SecD;

static void init_sec(SecD *s, const double c[5]) {
    s->b0 = c[0]; s->b1 = c[1]; s->b2 = c[2]; s->a1 = c[3]; s->a2 = c[4];
    double a1 = c[3], a2 = c[4];
    double a1_2 = a1 * a1;
    double a2_2 = a2 * a2;
    double p3 = pow(a1, 3.0);
    double p4 = pow(a1, 4.0);
    s->c1[0] = -a1;
    s->c1[1] = a1_2 - a2;
    s->c1[2] = fma(2.0 * a1, a2, -p3);
    s->c1[3] = fma(-3.0 * a1_2, a2, p4 + a2_2);
    s->c2[0] = -a2;
    s->c2[1] = a1 * a2;
    s->c2[2] = fma(-a1_2, a2, a2_2);
    s->c2[3] = fma(p3, a2, -2.0 * a1 * a2_2);
}

static inline double scalar_biquad_step(const SecD *s, double x0, double x1, double x2, double y1, double y2) {
    double y = s->b1 * x1;
    y = fma(s->b0, x0, y);
    y = fma(s->b2, x2, y);
    y = fma(-s->a1, y1, y);
    y = fma(-s->a2, y2, y);
    return y;
}

static void cand_biquadD_sec(const SecD *s,
                             double *dx2, double *dx1, double *dy2, double *dy1,
                             const double *X, ptrdiff_t IX,
                             double *Y, ptrdiff_t IY,
                             size_t N, int allow_vec) {
    double x2 = *dx2, x1 = *dx1, y2 = *dy2, y1 = *dy1;
    size_t i = 0;

    if (allow_vec && IX == 1 && IY == 1 && N >= 4) {
        if ((((uintptr_t)Y) & 15u) != 0) {
            double x0 = X[0];
            double y0 = scalar_biquad_step(s, x0, x1, x2, y1, y2);
            Y[0] = y0;
            x2 = x1; x1 = x0;
            y2 = y1; y1 = y0;
            i = 1;
        }
        const double b0 = s->b0, b1 = s->b1, b2 = s->b2;
        const double *c1 = s->c1, *c2 = s->c2;
        while (i + 4 <= N) {
            double xb0 = X[i + 0];
            double xb1 = X[i + 1];
            double xb2 = X[i + 2];
            double xb3 = X[i + 3];

            double ff0 = (b1 * x1  + b2 * x2)  + b0 * xb0;
            double ff1 = (b1 * xb0 + b2 * x1)  + b0 * xb1;
            double ff2 = (b1 * xb1 + b2 * xb0) + b0 * xb2;
            double ff3 = (b1 * xb2 + b2 * xb1) + b0 * xb3;

            double o0 = c1[0] * y1;
            double e0 = fma(c2[0], y2, ff0);
            double o1 = fma(c1[1], y1, ff1);
            double e1 = fma(c2[1], y2, c1[0] * ff0);
            double o2 = fma(c1[2], y1, c1[0] * ff1);
            double e2 = fma(c2[2], y2, c1[1] * ff0) + ff2;
            double o3 = fma(c1[3], y1, c1[1] * ff1) + ff3;
            double e3 = fma(c2[3], y2, c1[2] * ff0) + c1[0] * ff2;

            double yb0 = e0 + o0;
            double yb1 = e1 + o1;
            double yb2 = e2 + o2;
            double yb3 = e3 + o3;

            Y[i + 0] = yb0;
            Y[i + 1] = yb1;
            Y[i + 2] = yb2;
            Y[i + 3] = yb3;

            x2 = xb2; x1 = xb3;
            y2 = yb2; y1 = yb3;
            i += 4;
        }
    }

    for (; i < N; i++) {
        double x0 = X[(ptrdiff_t)i * IX];
        double y0 = scalar_biquad_step(s, x0, x1, x2, y1, y2);
        Y[(ptrdiff_t)i * IY] = y0;
        x2 = x1; x1 = x0;
        y2 = y1; y1 = y0;
    }

    *dx2 = x2; *dx1 = x1; *dy2 = y2; *dy1 = y1;
}

static void cand_biquadD(const SecD *secs, size_t M, double *D,
                         const double *X, ptrdiff_t IX,
                         double *Y, ptrdiff_t IY,
                         size_t N) {
    if (N == 0 || M == 0) return;
    // Note: D[2*m], D[2*m+1] are input delays for section m (and output delays for section m-1!).
    // Wait: section m reads D[2*m..2*m+1] (its x2,x1) and D[2*m+2..2*m+3] (its y2,y1),
    // and writes its updated x2,x1 into D[2*m..2*m+1] and updated y2,y1 into D[2*m+2..2*m+3]!
    // Wait: if section m overwrites D[2*m+2..2*m+3], then section m+1 would read section m's NEW output delays instead of its OLD input delays!
    // So we must save the old D[2*m+2..2*m+3] before overwriting, OR update D[2*m..2*m+1] at the end of section m and only write D[2*M..2*M+1] on the last section!
    // Check: for section m+1, its OLD x2,x1 ARE section m's OLD y2,y1!
    // And after section m finishes, D[2*m+2..2*m+3] SHOULD hold section m's NEW y2,y1 (which ARE section m+1's NEW x2,x1)!
    int allow_vec = (IX == 1 && IY == 1);
    double prev_y2 = D[0], prev_y1 = D[1];
    for (size_t m = 0; m < M; m++) {
        double x2 = prev_y2, x1 = prev_y1;
        double y2 = D[2 * m + 2], y1 = D[2 * m + 3];
        prev_y2 = y2; prev_y1 = y1;
        const double *src = (m == 0) ? X : Y;
        ptrdiff_t src_stride = (m == 0) ? IX : IY;
        cand_biquadD_sec(&secs[m], &x2, &x1, &y2, &y1, src, src_stride, Y, IY, N, allow_vec);
        D[2 * m + 0] = x2;
        D[2 * m + 1] = x1;
        if (m + 1 == M) {
            D[2 * m + 2] = y2;
            D[2 * m + 3] = y1;
        }
    }
}

int main(void) {
    uint64_t rng = 0xfeedface12345678ULL;
    double *Xbuf = malloc(4096 * sizeof(double));
    double *Yref = malloc(4096 * sizeof(double));
    double *Ygot = malloc(4096 * sizeof(double));
    int mism = 0, total = 0;

    int Ms[] = {1, 2, 3, 4, 5, 6};
    int Ns[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 255, 256, 513, 1024};
    int strides[][2] = {{1,1}, {-1,-1}, {1,-1}, {-1,1}, {2,1}, {1,2}, {2,2}, {3,2}};

    for (int mi = 0; mi < 6; mi++) {
        int M = Ms[mi];
        double coeffs[30];
        SecD secs[6];
        for (int s = 0; s < M; s++) {
            // Stable biquads (poles inside unit circle)
            double r = 0.5 + 0.06 * s;
            double th = 0.4 + 0.3 * s;
            coeffs[5*s+0] = 0.1 + 0.03 * s;
            coeffs[5*s+1] = -0.15 + 0.05 * s;
            coeffs[5*s+2] = 0.08 - 0.01 * s;
            coeffs[5*s+3] = -2.0 * r * cos(th);
            coeffs[5*s+4] = r * r;
            init_sec(&secs[s], coeffs + 5*s);
        }
        vDSP_biquad_SetupD st = vDSP_biquad_CreateSetupD(coeffs, (vDSP_Length)M);

        for (int ni = 0; ni < (int)(sizeof(Ns)/sizeof(Ns[0])); ni++) {
            int N = Ns[ni];
            for (int si = 0; si < 8; si++) {
                int IX = strides[si][0], IY = strides[si][1];
                if (N > 200 && si > 1) continue;
                for (int off = 0; off < 4; off++) {
                    if (N > 200 && off > 1) continue;
                    int ox = off & 1;
                    int oy = (off >> 1) & 1;
                    for (int k = 0; k < 4096; k++) {
                        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                        Xbuf[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
                    }
                    double Dref[14], Dgot[14];
                    for (int k = 0; k < 2*M + 2; k++) {
                        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                        Dref[k] = Dgot[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
                    }
                    const double *Xp = (IX > 0) ? (Xbuf + ox) : (Xbuf + 3500 + ox);
                    double *Yp_ref   = (IY > 0) ? (Yref + oy) : (Yref + 3500 + oy);
                    double *Yp_got   = (IY > 0) ? (Ygot + oy) : (Ygot + 3500 + oy);

                    vDSP_biquadD(st, Dref, Xp, IX, Yp_ref, IY, (vDSP_Length)N);
                    cand_biquadD(secs, (size_t)M, Dgot, Xp, IX, Yp_got, IY, (size_t)N);

                    int bad = 0;
                    for (int k = 0; k < N; k++) {
                        if (dbits(Yp_ref[(ptrdiff_t)k*IY]) != dbits(Yp_got[(ptrdiff_t)k*IY])) { bad = 1; break; }
                    }
                    for (int k = 0; k < 2*M + 2; k++) {
                        if (dbits(Dref[k]) != dbits(Dgot[k])) { bad = 2; break; }
                    }
                    if (bad) {
                        if (mism < 20) {
                            printf("MISM M=%d N=%d IX=%d IY=%d ox=%d oy=%d bad=%d\n",
                                   M, N, IX, IY, ox, oy, bad);
                        }
                        mism++;
                    }
                    total++;
                }
            }
        }

        // Also test IN-PLACE (X == Y) for M=1..6, N=0..100, aligned and unaligned!
        for (int N = 0; N <= 64; N++) {
            for (int oy = 0; oy < 2; oy++) {
                for (int k = 0; k < 128; k++) {
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    Yref[k] = Ygot[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
                }
                double Dref[14], Dgot[14];
                for (int k = 0; k < 2*M + 2; k++) {
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    Dref[k] = Dgot[k] = (double)(int64_t)(rng >> 11) * ldexp(1.0, -53);
                }
                vDSP_biquadD(st, Dref, Yref + oy, 1, Yref + oy, 1, (vDSP_Length)N);
                cand_biquadD(secs, (size_t)M, Dgot, Ygot + oy, 1, Ygot + oy, 1, (size_t)N);
                int bad = 0;
                for (int k = 0; k < N; k++) if (dbits(Yref[oy+k]) != dbits(Ygot[oy+k])) bad = 1;
                for (int k = 0; k < 2*M + 2; k++) if (dbits(Dref[k]) != dbits(Dgot[k])) bad = 2;
                if (bad) {
                    if (mism < 20) printf("INPLACE MISM M=%d N=%d oy=%d bad=%d\n", M, N, oy, bad);
                    mism++;
                }
                total++;
            }
        }

        vDSP_biquad_DestroySetupD(st);
    }

    printf("Total vDSP_biquadD tests: %d, mismatches: %d\n", total, mism);
    free(Xbuf); free(Yref); free(Ygot);
    return 0;
}
