#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "invpi_table.h"

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

typedef struct { double a[5]; double b; } Ineq;

static int solve_ellipsoid(int d, double *x, double *rad, const Ineq *ineqs, int n_ineq, int max_iter) {
    double P[5][5];
    memset(P, 0, sizeof(P));
    for (int i = 0; i < d; i++) P[i][i] = rad[i] * rad[i];
    for (int it = 0; it < max_iter; it++) {
        int worst = -1;
        double max_viol = 0.0;
        for (int k = 0; k < n_ineq; k++) {
            double s = 0.0;
            for (int i = 0; i < d; i++) s += ineqs[k].a[i] * x[i];
            double v = s - ineqs[k].b;
            if (v > max_viol) { max_viol = v; worst = k; }
        }
        if (worst < 0) return it;
        const double *a = ineqs[worst].a;
        double Pa[5] = {0};
        double aPa = 0.0;
        for (int i = 0; i < d; i++) {
            for (int j = 0; j < d; j++) Pa[i] += P[i][j] * a[j];
            aPa += a[i] * Pa[i];
        }
        if (aPa <= 0.0) return -1;
        double sq = sqrt(aPa);
        double alpha = max_viol / sq;
        if (alpha >= 1.0) return -1;
        double step = (1.0 + d * alpha) / (d + 1.0);
        for (int i = 0; i < d; i++) x[i] -= step * Pa[i] / sq;
        double c1 = (double)(d * d) / (double)(d * d - 1) * (1.0 - alpha * alpha);
        double c2 = 2.0 * (1.0 + d * alpha) / ((d + 1.0) * (1.0 + alpha));
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                P[i][j] = c1 * (P[i][j] - c2 * Pa[i] * Pa[j] / aPa);
    }
    return -2;
}

static const double INV_PIO2 = 0x1.45f306dc9c883p-1;
static const double PIO2_HI  = 0x1.921fb54442d18p+0;
static const double PIO2_LO  = 0x1.1a62633145c07p-54;
static const double PI_D     = 0x1.921fb54442d18p+1;

static double F_S3 = -0x1.55554526896fcp-3;
static double F_S5 =  0x1.11073afcc5e7dp-7;
static double F_S7 = -0x1.9943e0dfb6049p-13;
static double F_C2 = -0x1.ffffffcb82acap-2;
static double F_C4 =  0x1.55553c78802f1p-5;
static double F_C6 = -0x1.6c07f15eaa9e4p-10;
static double F_C8 =  0x1.99169d3406e68p-16;

static double L_S3 = -0x1.55553c1e9edb2p-3;
static double L_S5 =  0x1.110c7560525a3p-7;
static double L_S7 = -0x1.9f0850ada46f9p-13;
static double L_S9 =  0x1.5869c6d5a8eedp-19;

static float (*volatile p_sinf)(float) = sinf;
static float (*volatile p_cosf)(float) = cosf;

static inline double eval_S7(double r) { double r2=r*r; return fma(r*r2, fma(r2, fma(r2, F_S7, F_S5), F_S3), r); }
static inline double eval_C8(double r) { double r2=r*r; return fma(r2, fma(r2, fma(r2, fma(r2, F_C8, F_C6), F_C4), F_C2), 1.0); }
static inline double eval_S9(double t) { double t2=t*t; return fma(t*t2, fma(t2, fma(t2, fma(t2, L_S9, L_S7), L_S5), L_S3), t); }

typedef struct {
    uint32_t start, end;
    Ineq *fs, *fc, *ls;
    int nfs, nfc, nls, cap;
    uint64_t sd, cd;
} WArg;

static void *collect_worker(void *arg) {
    WArg *w = (WArg *)arg;
    uint64_t sd = 0, cd = 0;
    for (uint64_t u = w->start; u < w->end; u++) {
        float x = u2f((uint32_t)u);
        uint32_t ax = (uint32_t)u;
        /* sinf */
        {
            float a = p_sinf(x);
            if (ax <= 0x42f00000u) {
                double dx = (double)x;
                double qd = rint(dx * INV_PIO2);
                int64_t q = (int64_t)qd;
                double r = fma(-qd, PIO2_HI, dx);
                double res = (q & 1) ? eval_C8(r) : eval_S7(r);
                double sgn = (q & 2) ? -1.0 : 1.0;
                float mf = (float)(sgn * res);
                int is_diff = (f2u(mf) != f2u(a));
                if (is_diff) sd++;
                if (is_diff || (ax >= 0x3d000000u && (u & 0xfff) == 0)) {
                    float as = (float)(sgn * (double)a);
                    if (as > 0.0f) {
                        double hi = 0.5 * ((double)as + (double)u2f(f2u(as)+1));
                        double lo = 0.5 * ((double)as + (double)u2f(f2u(as)-1));
                        if (is_diff || res < lo + 1e-13 || res > hi - 1e-13) {
                            double r2 = r*r;
                            if ((q & 1) == 0 && r > 0.05 && w->nfs + 2 <= w->cap) {
                                double r3=r*r2, r5=r3*r2, r7=r5*r2;
                                w->fs[w->nfs++] = (Ineq){{ r3, r5, r7, 0, 0 }, hi - r};
                                w->fs[w->nfs++] = (Ineq){{ -r3, -r5, -r7, 0, 0 }, -(lo - r)};
                            } else if ((q & 1) == 1 && fabs(r) > 0.05 && w->nfc + 2 <= w->cap) {
                                double r4=r2*r2, r6=r4*r2, r8=r6*r2;
                                w->fc[w->nfc++] = (Ineq){{ r2, r4, r6, r8, 0 }, hi - 1.0};
                                w->fc[w->nfc++] = (Ineq){{ -r2, -r4, -r6, -r8, 0 }, -(lo - 1.0)};
                            }
                        }
                    }
                }
            } else {
                int e = (int)(ax >> 23) - 127;
                int idx = (e >= 25) ? ((e - 23) >> 1) : 0;
                double dx = (double)x;
                double q_hi = dx * INVPI_HI[idx];
                double q = rint(q_hi);
                double frac = fma(dx, INVPI_LO[idx], q_hi - q);
                double t = frac * PI_D;
                if (((int64_t)q) & 1) t = -t;
                double res = eval_S9(t);
                int is_diff = (f2u((float)res) != f2u(a));
                if (is_diff) sd++;
                if ((is_diff || (u & 0x3ff) == 0) && t > 0.05 && a > 0.0f && w->nls + 2 <= w->cap) {
                    double hi = 0.5 * ((double)a + (double)u2f(f2u(a)+1));
                    double lo = 0.5 * ((double)a + (double)u2f(f2u(a)-1));
                    if (is_diff || res < lo + 2e-13 || res > hi - 2e-13) {
                        double t2=t*t, t3=t*t2, t5=t3*t2, t7=t5*t2, t9=t7*t2;
                        w->ls[w->nls++] = (Ineq){{ t3, t5, t7, t9, 0 }, hi - t};
                        w->ls[w->nls++] = (Ineq){{ -t3, -t5, -t7, -t9, 0 }, -(lo - t)};
                    }
                }
            }
        }
        /* cosf */
        {
            float a = p_cosf(x);
            if (ax < 0x4c800000u) {
                double dx = (double)x;
                double qd = rint(dx * INV_PIO2);
                int64_t q = (int64_t)qd;
                double r = fma(-qd, PIO2_HI, dx);
                if (ax > 0x42f00000u) r = fma(-qd, PIO2_LO, r);
                double res = (q & 1) ? eval_S7(r) : eval_C8(r);
                double sgn = ((q + 1) & 2) ? -1.0 : 1.0;
                float mf = (float)(sgn * res);
                int is_diff = (f2u(mf) != f2u(a));
                if (is_diff) cd++;
                if (is_diff || (ax >= 0x3d000000u && (u & 0xfff) == 0)) {
                    float as = (float)(sgn * (double)a);
                    if (as > 0.0f) {
                        double hi = 0.5 * ((double)as + (double)u2f(f2u(as)+1));
                        double lo = 0.5 * ((double)as + (double)u2f(f2u(as)-1));
                        if (is_diff || res < lo + 1e-13 || res > hi - 1e-13) {
                            double r2 = r*r;
                            if ((q & 1) == 1 && r > 0.05 && w->nfs + 2 <= w->cap) {
                                double r3=r*r2, r5=r3*r2, r7=r5*r2;
                                w->fs[w->nfs++] = (Ineq){{ r3, r5, r7, 0, 0 }, hi - r};
                                w->fs[w->nfs++] = (Ineq){{ -r3, -r5, -r7, 0, 0 }, -(lo - r)};
                            } else if ((q & 1) == 0 && fabs(r) > 0.05 && w->nfc + 2 <= w->cap) {
                                double r4=r2*r2, r6=r4*r2, r8=r6*r2;
                                w->fc[w->nfc++] = (Ineq){{ r2, r4, r6, r8, 0 }, hi - 1.0};
                                w->fc[w->nfc++] = (Ineq){{ -r2, -r4, -r6, -r8, 0 }, -(lo - 1.0)};
                            }
                        }
                    }
                }
            } else {
                int e = (int)(ax >> 23) - 127;
                int idx = (e - 23) >> 1;
                double dx = (double)x;
                double q_hi = dx * INVPI_HI[idx];
                double q = rint(q_hi + 0.5);
                double frac = fma(dx, INVPI_LO[idx], (q_hi + 0.5) - q);
                double t = frac * PI_D;
                if (((int64_t)q) & 1) t = -t;
                double res = eval_S9(t);
                int is_diff = (f2u((float)res) != f2u(a));
                if (is_diff) cd++;
                if ((is_diff || (u & 0x3ff) == 0) && t > 0.05 && a > 0.0f && w->nls + 2 <= w->cap) {
                    double hi = 0.5 * ((double)a + (double)u2f(f2u(a)+1));
                    double lo = 0.5 * ((double)a + (double)u2f(f2u(a)-1));
                    if (is_diff || res < lo + 2e-13 || res > hi - 2e-13) {
                        double t2=t*t, t3=t*t2, t5=t3*t2, t7=t5*t2, t9=t7*t2;
                        w->ls[w->nls++] = (Ineq){{ t3, t5, t7, t9, 0 }, hi - t};
                        w->ls[w->nls++] = (Ineq){{ -t3, -t5, -t7, -t9, 0 }, -(lo - t)};
                    }
                }
            }
        }
    }
    w->sd = sd; w->cd = cd;
    return NULL;
}

int main(void) {
    const int NT = 8;
    const int CAP = 50000;
    pthread_t th[8];
    WArg wa[8];
    for (int i = 0; i < NT; i++) {
        wa[i].fs = malloc(CAP * sizeof(Ineq));
        wa[i].fc = malloc(CAP * sizeof(Ineq));
        wa[i].ls = malloc(CAP * sizeof(Ineq));
        wa[i].cap = CAP;
    }

    for (int round = 0; round < 3; round++) {
        uint32_t total = 0x7f800000u;
        uint32_t chunk = total / NT;
        for (int i = 0; i < NT; i++) {
            wa[i].start = i * chunk;
            wa[i].end = (i == NT - 1) ? total : (i + 1) * chunk;
            wa[i].nfs = wa[i].nfc = wa[i].nls = 0;
            pthread_create(&th[i], NULL, collect_worker, &wa[i]);
        }
        uint64_t sd = 0, cd = 0;
        int nfs = 0, nfc = 0, nls = 0;
        for (int i = 0; i < NT; i++) {
            pthread_join(th[i], NULL);
            sd += wa[i].sd; cd += wa[i].cd;
            nfs += wa[i].nfs; nfc += wa[i].nfc; nls += wa[i].nls;
        }
        printf("Round %d: sinf_diffs=%llu, cosf_diffs=%llu (collected fs=%d fc=%d ls=%d)\n",
               round, (unsigned long long)sd, (unsigned long long)cd, nfs, nfc, nls);
        if (sd == 0 && cd == 0) break;

        Ineq *all_fs = malloc((nfs + 1) * sizeof(Ineq));
        Ineq *all_fc = malloc((nfc + 1) * sizeof(Ineq));
        Ineq *all_ls = malloc((nls + 1) * sizeof(Ineq));
        int p1 = 0, p2 = 0, p3 = 0;
        for (int i = 0; i < NT; i++) {
            memcpy(all_fs + p1, wa[i].fs, wa[i].nfs * sizeof(Ineq)); p1 += wa[i].nfs;
            memcpy(all_fc + p2, wa[i].fc, wa[i].nfc * sizeof(Ineq)); p2 += wa[i].nfc;
            memcpy(all_ls + p3, wa[i].ls, wa[i].nls * sizeof(Ineq)); p3 += wa[i].nls;
        }
        double fs[5] = { F_S3, F_S5, F_S7, 0, 0 }, rfs[5] = { 1e-11, 1e-11, 1e-11, 0, 0 };
        int its = solve_ellipsoid(3, fs, rfs, all_fs, nfs, 40000);
        if (its >= 0) { F_S3 = fs[0]; F_S5 = fs[1]; F_S7 = fs[2]; }
        double fc[5] = { F_C2, F_C4, F_C6, F_C8, 0 }, rfc[5] = { 1e-11, 1e-11, 1e-11, 1e-11, 0 };
        int itc = solve_ellipsoid(4, fc, rfc, all_fc, nfc, 40000);
        if (itc >= 0) { F_C2 = fc[0]; F_C4 = fc[1]; F_C6 = fc[2]; F_C8 = fc[3]; }
        double ls[5] = { L_S3, L_S5, L_S7, L_S9, 0 }, rls[5] = { 1e-11, 1e-11, 1e-11, 1e-11, 0 };
        int itl = solve_ellipsoid(4, ls, rls, all_ls, nls, 60000);
        if (itl >= 0) { L_S3 = ls[0]; L_S5 = ls[1]; L_S7 = ls[2]; L_S9 = ls[3]; }
        printf("  LP iters: its=%d itc=%d itl=%d\n", its, itc, itl);
        printf("  F_S: %a, %a, %a\n", F_S3, F_S5, F_S7);
        printf("  F_C: %a, %a, %a, %a\n", F_C2, F_C4, F_C6, F_C8);
        printf("  L_S: %a, %a, %a, %a\n", L_S3, L_S5, L_S7, L_S9);
        free(all_fs); free(all_fc); free(all_ls);
    }
    return 0;
}
