#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include "invpio2_106.h"

#pragma STDC FP_CONTRACT OFF

static inline uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
static inline uint64_t d2u(double x) { uint64_t u; memcpy(&u, &x, 8); return u; }
static inline double u2d(uint64_t u) { double x; memcpy(&x, &u, 8); return x; }
static inline double cr_rint(double x) {
    return (x >= 0.0) ? (x + 0x1.0p52) - 0x1.0p52 : (x - 0x1.0p52) + 0x1.0p52;
}

static float (*volatile apple_tanf)(float) = tanf;

static double C8[8] = {
    0x1.921fb54442d18p+0,
    0x1.4abc12b97864dp+0,
    0x1.4655cdc6310b5p+0,
    0x1.4851af30b8adbp+0,
    0x1.28cf293ee803p+0,
    0x1.025e6162657a1p+1,
    -0x1.47977c1f8797p+0,
    0x1.51d4a01074caep+2
};

static inline double eval_P8(double f, const double c[8]) {
    double f2 = f * f;
    double p = fma(f2, c[7], c[6]);
    p = fma(f2, p, c[5]);
    p = fma(f2, p, c[4]);
    p = fma(f2, p, c[3]);
    p = fma(f2, p, c[2]);
    p = fma(f2, p, c[1]);
    p = fma(f2, p, c[0]);
    return f * p;
}

typedef struct {
    double f;
    int odd;
    uint32_t ay;
    uint32_t u;
} HardPt;

#define MAX_HARD 200000
static HardPt g_hard[MAX_HARD];
static int g_nhard = 0;
static pthread_mutex_t g_mtx = PTHREAD_MUTEX_INITIALIZER;

typedef struct { uint32_t s, e; uint64_t diffs; } W;
static void *collect_hard(void *arg) {
    W *w = (W *)arg;
    uint64_t d = 0;
    for (uint32_t u = w->s; u < w->e; u++) {
        float x = u2f(u);
        double dx = (double)x;
        int e = (int)(u >> 23) - 127;
        int k = (e >= 26) ? ((e - 23) & ~1) : 0;
        double qh = dx * T2PI_HI[k];
        double qd = cr_rint(qh);
        int64_t q = (int64_t)qd;
        double frac = fma(dx, T2PI_LO[k], qh - qd);
        double v = eval_P8(frac, C8);
        if (q & 1) v = -1.0 / v;
        uint32_t ay = f2u(apple_tanf(x));
        uint32_t my = f2u((float)v);
        float fv = (float)v;
        uint32_t ufv = f2u(fv);
        double d_lo = fabs(v - 0.5 * ((double)u2f(ufv) + (double)u2f(ufv - 1)));
        double d_hi = fabs(v - 0.5 * ((double)u2f(ufv) + (double)u2f(ufv + 1)));
        double dmin = d_lo < d_hi ? d_lo : d_hi;
        if (my != ay || dmin < fabs(v) * 1e-12) {
            if (my != ay) d++;
            pthread_mutex_lock(&g_mtx);
            if (g_nhard < MAX_HARD) {
                g_hard[g_nhard].f = frac;
                g_hard[g_nhard].odd = (int)(q & 1);
                g_hard[g_nhard].ay = ay;
                g_hard[g_nhard].u = u;
                g_nhard++;
            }
            pthread_mutex_unlock(&g_mtx);
        }
    }
    w->diffs = d;
    return NULL;
}

static int count_hard_diffs(const double c[8]) {
    int d = 0;
    for (int i = 0; i < g_nhard; i++) {
        double v = eval_P8(g_hard[i].f, c);
        if (g_hard[i].odd) v = -1.0 / v;
        if (f2u((float)v) != g_hard[i].ay) d++;
    }
    return d;
}

static void *verify_all_pos(void *arg) {
    W *w = (W *)arg;
    uint64_t d = 0;
    for (uint32_t u = w->s; u < w->e; u++) {
        float x = u2f(u);
        double dx = (double)x;
        int e = (int)(u >> 23) - 127;
        int k = (e >= 26) ? ((e - 23) & ~1) : 0;
        double qh = dx * T2PI_HI[k];
        double qd = cr_rint(qh);
        int64_t q = (int64_t)qd;
        double frac = fma(dx, T2PI_LO[k], qh - qd);
        double v = eval_P8(frac, C8);
        if (q & 1) v = -1.0 / v;
        if (f2u((float)v) != f2u(apple_tanf(x))) {
            d++;
            if (d <= 5) printf("  rem diff u=%08x e=%d q=%lld frac=%a v=%a apple=%08x mine=%08x\n",
                               u, e, (long long)q, frac, v, f2u(apple_tanf(x)), f2u((float)v));
        }
    }
    w->diffs = d;
    return NULL;
}

int main(void) {
    uint32_t start = 0x3f490fdcu, end = 0x7f800000u;
    uint32_t span = (end - start) / 8;
    pthread_t th[8]; W w[8];
    for (int i = 0; i < 8; i++) {
        w[i].s = start + i * span;
        w[i].e = (i == 7) ? end : start + (i + 1) * span;
        pthread_create(&th[i], NULL, collect_hard, &w[i]);
    }
    uint64_t tot = 0;
    for (int i = 0; i < 8; i++) { pthread_join(th[i], NULL); tot += w[i].diffs; }
    printf("Collected %d hard points (initial pos_diffs=%llu)\n", g_nhard, (unsigned long long)tot);

    /* Ellipsoid with tight radius 1e-22 */
    int N = 8;
    double c[8]; memcpy(c, C8, sizeof(c));
    double P[8][8];
    memset(P, 0, sizeof(P));
    for (int i = 0; i < N; i++) P[i][i] = 1e-22;

    double *lo_arr = (double *)malloc((size_t)g_nhard * sizeof(double));
    double *hi_arr = (double *)malloc((size_t)g_nhard * sizeof(double));
    for (int i = 0; i < g_nhard; i++) {
        uint32_t ay = g_hard[i].ay;
        float fy = u2f(ay);
        double ylo, yhi;
        if (ay & 0x80000000u) {
            ylo = 0.5 * ((double)fy + (double)u2f(ay + 1));
            yhi = 0.5 * ((double)fy + (double)u2f(ay - 1));
        } else {
            ylo = 0.5 * ((double)fy + (double)u2f(ay - 1));
            yhi = 0.5 * ((double)fy + (double)u2f(ay + 1));
        }
        double eps = fabs((double)fy) * 1e-15;
        ylo += eps;
        yhi -= eps;
        if (g_hard[i].odd) {
            double t1 = -1.0 / ylo;
            double t2 = -1.0 / yhi;
            lo_arr[i] = t1 < t2 ? t1 : t2;
            hi_arr[i] = t1 > t2 ? t1 : t2;
        } else {
            lo_arr[i] = ylo;
            hi_arr[i] = yhi;
        }
    }

    int best_d = count_hard_diffs(c);
    double best_c[8]; memcpy(best_c, c, sizeof(c));
    printf("Initial hard diffs: %d\n", best_d);

    for (int it = 0; it < 2000; it++) {
        int worst_i = -1;
        double worst_v = 0.0;
        int sign = 0;
        for (int i = 0; i < g_nhard; i++) {
            double val = eval_P8(g_hard[i].f, c);
            if (val < lo_arr[i] && (lo_arr[i] - val) > worst_v) {
                worst_v = lo_arr[i] - val; worst_i = i; sign = -1;
            }
            if (val > hi_arr[i] && (val - hi_arr[i]) > worst_v) {
                worst_v = val - hi_arr[i]; worst_i = i; sign = +1;
            }
        }
        if (worst_i < 0) {
            printf("Converged strictly at it=%d!\n", it);
            int cd = count_hard_diffs(c);
            if (cd < best_d) { best_d = cd; memcpy(best_c, c, sizeof(c)); }
            break;
        }
        double f = g_hard[worst_i].f;
        double f2 = f * f;
        double a[8];
        double p = f;
        for (int j = 0; j < N; j++) { a[j] = sign * p; p *= f2; }
        double Pa[8] = {0};
        for (int j = 0; j < N; j++)
            for (int l = 0; l < N; l++) Pa[j] += P[j][l] * a[l];
        double aPa = 0.0;
        for (int j = 0; j < N; j++) aPa += a[j] * Pa[j];
        if (aPa <= 0.0) break;
        double s = sqrt(aPa);
        double alpha = worst_v / s;
        if (alpha >= 1.0) {
            for (int j = 0; j < N; j++)
                for (int l = 0; l < N; l++) P[j][l] *= 16.0;
            continue;
        }
        double step = (1.0 + N * alpha) / (N + 1.0);
        double scaleP = (double)(N * N) / (double)(N * N - 1) * (1.0 - alpha * alpha);
        double factor = 2.0 * (1.0 + N * alpha) / ((N + 1.0) * (1.0 + alpha));
        for (int j = 0; j < N; j++) c[j] -= step * Pa[j] / s;
        for (int j = 0; j < N; j++)
            for (int l = 0; l < N; l++)
                P[j][l] = scaleP * (P[j][l] - factor * (Pa[j] * Pa[l]) / aPa);
        int cd = count_hard_diffs(c);
        if (cd < best_d) {
            best_d = cd;
            memcpy(best_c, c, sizeof(c));
            printf("  it=%d: hard_diffs=%d\n", it, best_d);
            if (best_d == 0) break;
        }
    }

    /* ULP coordinate polish around best_c */
    if (best_d > 0) {
        memcpy(c, best_c, sizeof(c));
        for (int pass = 0; pass < 4 && best_d > 0; pass++) {
            for (int j = 0; j < 8 && best_d > 0; j++) {
                uint64_t orig = d2u(c[j]);
                for (int delta = -64; delta <= 64; delta++) {
                    if (delta == 0) continue;
                    c[j] = u2d(orig + (uint64_t)(int64_t)delta);
                    int cd = count_hard_diffs(c);
                    if (cd < best_d) {
                        best_d = cd;
                        memcpy(best_c, c, sizeof(c));
                        printf("  coord j=%d delta=%+d -> hard_diffs=%d\n", j, delta, best_d);
                        orig = d2u(c[j]);
                        if (best_d == 0) break;
                    } else {
                        c[j] = u2d(orig);
                    }
                }
            }
        }
    }

    memcpy(C8, best_c, sizeof(C8));
    printf("Best hard_diffs=%d\n", best_d);
    for (int i = 0; i < 8; i++) printf("  C8[%d] = %a\n", i, C8[i]);

    for (int i = 0; i < 8; i++) {
        w[i].s = start + i * span;
        w[i].e = (i == 7) ? end : start + (i + 1) * span;
        pthread_create(&th[i], NULL, verify_all_pos, &w[i]);
    }
    tot = 0;
    for (int i = 0; i < 8; i++) { pthread_join(th[i], NULL); tot += w[i].diffs; }
    printf("FULL [pi/4, +Inf) P8 pos_diffs = %llu / 1,077,342,244\n", (unsigned long long)tot);
    return 0;
}
