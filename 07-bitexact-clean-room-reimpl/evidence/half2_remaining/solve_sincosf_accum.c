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
                if (f2u((float)(sgn * res)) != f2u(a)) {
                    sd++;
                    float as = (float)(sgn * (double)a);
                    if (as > 0.0f) {
                        double hi = 0.5 * ((double)as + (double)u2f(f2u(as)+1));
                        double lo = 0.5 * ((double)as + (double)u2f(f2u(as)-1));
                        double r2 = r*r;
                        if ((q & 1) == 0 && r != 0.0 && w->nfs + 2 <= w->cap) {
                            double r3=r*r2, r5=r3*r2, r7=r5*r2;
                            if (r < 0) { /* negate */ double t = -lo; lo = -hi; hi = t; r = -r; r3=-r3; r5=-r5; r7=-r7; }
                            w->fs[w->nfs++] = (Ineq){{ r3, r5, r7, 0, 0 }, hi - r};
                            w->fs[w->nfs++] = (Ineq){{ -r3, -r5, -r7, 0, 0 }, -(lo - r)};
                        } else if ((q & 1) == 1 && r != 0.0 && w->nfc + 2 <= w->cap) {
                            double r4=r2*r2, r6=r4*r2, r8=r6*r2;
                            w->fc[w->nfc++] = (Ineq){{ r2, r4, r6, r8, 0 }, hi - 1.0};
                            w->fc[w->nfc++] = (Ineq){{ -r2, -r4, -r6, -r8, 0 }, -(lo - 1.0)};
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
                if (f2u((float)res) != f2u(a)) {
                    sd++;
                    double sgn = (t < 0) ? -1.0 : 1.0;
                    double at = fabs(t);
                    float as = (float)(sgn * (double)a);
                    if (as > 0.0f && at > 0.01 && w->nls + 2 <= w->cap) {
                        double hi = 0.5 * ((double)as + (double)u2f(f2u(as)+1));
                        double lo = 0.5 * ((double)as + (double)u2f(f2u(as)-1));
                        double t2=at*at, t3=at*t2, t5=t3*t2, t7=t5*t2, t9=t7*t2;
                        w->ls[w->nls++] = (Ineq){{ t3, t5, t7, t9, 0 }, hi - at};
                        w->ls[w->nls++] = (Ineq){{ -t3, -t5, -t7, -t9, 0 }, -(lo - at)};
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
                if (f2u((float)(sgn * res)) != f2u(a)) {
                    cd++;
                    float as = (float)(sgn * (double)a);
                    if (as != 0.0f) {
                        if (as < 0.0f) { as = -as; r = -r; } /* odd S branch when r < 0 */
                        double hi = 0.5 * ((double)as + (double)u2f(f2u(as)+1));
                        double lo = 0.5 * ((double)as + (double)u2f(f2u(as)-1));
                        double r2 = r*r;
                        if ((q & 1) == 1 && r > 0.01 && w->nfs + 2 <= w->cap) {
                            double r3=r*r2, r5=r3*r2, r7=r5*r2;
                            w->fs[w->nfs++] = (Ineq){{ r3, r5, r7, 0, 0 }, hi - r};
                            w->fs[w->nfs++] = (Ineq){{ -r3, -r5, -r7, 0, 0 }, -(lo - r)};
                        } else if ((q & 1) == 0 && fabs(r) > 0.01 && w->nfc + 2 <= w->cap) {
                            double r4=r2*r2, r6=r4*r2, r8=r6*r2;
                            w->fc[w->nfc++] = (Ineq){{ r2, r4, r6, r8, 0 }, hi - 1.0};
                            w->fc[w->nfc++] = (Ineq){{ -r2, -r4, -r6, -r8, 0 }, -(lo - 1.0)};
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
                if (f2u((float)res) != f2u(a)) {
                    cd++;
                    double sgn = (t < 0) ? -1.0 : 1.0;
                    double at = fabs(t);
                    float as = (float)(sgn * (double)a);
                    if (as > 0.0f && at > 0.01 && w->nls + 2 <= w->cap) {
                        double hi = 0.5 * ((double)as + (double)u2f(f2u(as)+1));
                        double lo = 0.5 * ((double)as + (double)u2f(f2u(as)-1));
                        double t2=at*at, t3=at*t2, t5=t3*t2, t7=t5*t2, t9=t7*t2;
                        w->ls[w->nls++] = (Ineq){{ t3, t5, t7, t9, 0 }, hi - at};
                        w->ls[w->nls++] = (Ineq){{ -t3, -t5, -t7, -t9, 0 }, -(lo - at)};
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

    int ACC_CAP = 500000;
    Ineq *acc_fs = malloc(ACC_CAP * sizeof(Ineq)); int anfs = 0;
    Ineq *acc_fc = malloc(ACC_CAP * sizeof(Ineq)); int anfc = 0;
    Ineq *acc_ls = malloc(ACC_CAP * sizeof(Ineq)); int anls = 0;

    /* Seed with tight constraints from [0, pi/4] for F_S7/F_C8 and [128, 140] for L_S9 */
    for (uint32_t u = 0x3d000000u; u <= 0x3f490fdbu; u += 13) {
        float x = u2f(u); double r = (double)x, r2 = r*r;
        float sa = p_sinf(x);
        double shi = 0.5*((double)sa + (double)u2f(f2u(sa)+1)), slo = 0.5*((double)sa + (double)u2f(f2u(sa)-1));
        double sv = eval_S7(r);
        if ((sv < slo + 1e-11 || sv > shi - 1e-11) && anfs + 2 <= ACC_CAP) {
            double r3=r*r2, r5=r3*r2, r7=r5*r2;
            acc_fs[anfs++] = (Ineq){{ r3, r5, r7, 0, 0 }, shi - r};
            acc_fs[anfs++] = (Ineq){{ -r3, -r5, -r7, 0, 0 }, -(slo - r)};
        }
        float ca = p_cosf(x);
        double chi = 0.5*((double)ca + (double)u2f(f2u(ca)+1)), clo = 0.5*((double)ca + (double)u2f(f2u(ca)-1));
        double cv = eval_C8(r);
        if ((cv < clo + 1e-11 || cv > chi - 1e-11) && anfc + 2 <= ACC_CAP) {
            double r4=r2*r2, r6=r4*r2, r8=r6*r2;
            acc_fc[anfc++] = (Ineq){{ r2, r4, r6, r8, 0 }, chi - 1.0};
            acc_fc[anfc++] = (Ineq){{ -r2, -r4, -r6, -r8, 0 }, -(clo - 1.0)};
        }
    }
    for (uint32_t u = 0x43000000u; u < 0x43400000u; u += 5) {
        float x = u2f(u); double dx = (double)x;
        double q_hi = dx * INVPI_HI[0], q = rint(q_hi);
        double t = fma(dx, INVPI_LO[0], q_hi - q) * PI_D;
        if (((int64_t)q) & 1) t = -t;
        if (t <= 0.05) continue;
        float sa = p_sinf(x); if (sa <= 0) continue;
        double hi = 0.5*((double)sa + (double)u2f(f2u(sa)+1)), lo = 0.5*((double)sa + (double)u2f(f2u(sa)-1));
        double sv = eval_S9(t);
        if ((sv < lo + 1e-11 || sv > hi - 1e-11) && anls + 2 <= ACC_CAP) {
            double t2=t*t, t3=t*t2, t5=t3*t2, t7=t5*t2, t9=t7*t2;
            acc_ls[anls++] = (Ineq){{ t3, t5, t7, t9, 0 }, hi - t};
            acc_ls[anls++] = (Ineq){{ -t3, -t5, -t7, -t9, 0 }, -(lo - t)};
        }
    }
    printf("Seeded: fs=%d fc=%d ls=%d\n", anfs, anfc, anls);

    for (int round = 0; round < 6; round++) {
        uint32_t total = 0x7f800000u;
        uint32_t chunk = total / NT;
        for (int i = 0; i < NT; i++) {
            wa[i].start = i * chunk;
            wa[i].end = (i == NT - 1) ? total : (i + 1) * chunk;
            wa[i].nfs = wa[i].nfc = wa[i].nls = 0;
            pthread_create(&th[i], NULL, collect_worker, &wa[i]);
        }
        uint64_t sd = 0, cd = 0;
        for (int i = 0; i < NT; i++) {
            pthread_join(th[i], NULL);
            sd += wa[i].sd; cd += wa[i].cd;
            for (int k = 0; k < wa[i].nfs && anfs < ACC_CAP; k++) acc_fs[anfs++] = wa[i].fs[k];
            for (int k = 0; k < wa[i].nfc && anfc < ACC_CAP; k++) acc_fc[anfc++] = wa[i].fc[k];
            for (int k = 0; k < wa[i].nls && anls < ACC_CAP; k++) acc_ls[anls++] = wa[i].ls[k];
        }
        printf("Round %d: sinf_diffs=%llu, cosf_diffs=%llu (total acc: fs=%d fc=%d ls=%d)\n",
               round, (unsigned long long)sd, (unsigned long long)cd, anfs, anfc, anls);
        if (sd == 0 && cd == 0) break;

        double fs[5] = { F_S3, F_S5, F_S7, 0, 0 }, rfs[5] = { 1e-11, 1e-11, 1e-11, 0, 0 };
        int its = solve_ellipsoid(3, fs, rfs, acc_fs, anfs, 40000);
        if (its >= 0) { F_S3 = fs[0]; F_S5 = fs[1]; F_S7 = fs[2]; }
        double fc[5] = { F_C2, F_C4, F_C6, F_C8, 0 }, rfc[5] = { 1e-11, 1e-11, 1e-11, 1e-11, 0 };
        int itc = solve_ellipsoid(4, fc, rfc, acc_fc, anfc, 40000);
        if (itc >= 0) { F_C2 = fc[0]; F_C4 = fc[1]; F_C6 = fc[2]; F_C8 = fc[3]; }
        double ls[5] = { L_S3, L_S5, L_S7, L_S9, 0 }, rls[5] = { 1e-11, 1e-11, 1e-11, 1e-11, 0 };
        int itl = solve_ellipsoid(4, ls, rls, acc_ls, anls, 60000);
        if (itl >= 0) { L_S3 = ls[0]; L_S5 = ls[1]; L_S7 = ls[2]; L_S9 = ls[3]; }
        printf("  LP iters: its=%d itc=%d itl=%d\n", its, itc, itl);
        printf("  F_S: %a, %a, %a\n", F_S3, F_S5, F_S7);
        printf("  F_C: %a, %a, %a, %a\n", F_C2, F_C4, F_C6, F_C8);
        printf("  L_S: %a, %a, %a, %a\n", L_S3, L_S5, L_S7, L_S9);
        if (its < 0 && itc < 0 && itl < 0) break;
    }
    return 0;
}
