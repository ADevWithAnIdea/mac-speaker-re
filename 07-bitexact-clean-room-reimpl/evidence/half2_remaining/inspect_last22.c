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

static const double PI_D = 0x1.921fb54442d18p+1;
static const double L_S3 = -0x1.55553c1e9ecf3p-3;
static const double L_S5 =  0x1.110c75604d269p-7;
static const double L_S7 = -0x1.9f0850ac247fep-13;
static const double L_S9 =  0x1.5869c6ba70fbcp-19;

/* Also test F_S7 nudged by 1-2 double ULPs to kill the 2 fast-path tie diffs */
static const double INV_PIO2 = 0x1.45f306dc9c883p-1;
static const double PIO2_HI  = 0x1.921fb54442d18p+0;
static const double PIO2_LO  = 0x1.1a62633145c07p-54;
static const double F_S3 = -0x1.555545268a243p-3;
static const double F_S5 =  0x1.11073afd1f1dp-7;
static const double F_S7 = -0x1.9943e0ff37086p-13;
static const double F_C2 = -0x1.ffffffcb82e3p-2;
static const double F_C4 =  0x1.55553c78983f6p-5;
static const double F_C6 = -0x1.6c07f16911077p-10;
static const double F_C8 =  0x1.99169fcb075bdp-16;

static float (*volatile p_sinf)(float) = sinf;
static float (*volatile p_cosf)(float) = cosf;

typedef struct {
    uint32_t start, end;
    uint32_t su[64], cu[64];
    int ns, nc;
    uint64_t sd, cd;
} TArg;

static void *worker(void *arg) {
    TArg *a = (TArg *)arg;
    uint64_t sd = 0, cd = 0;
    for (uint64_t u = a->start; u < a->end; u++) {
        uint32_t ax = (uint32_t)u;
        float x = u2f(ax);
        if (ax > 0x42f00000u) {
            int e = (int)(ax >> 23) - 127;
            int idx = (e >= 25) ? ((e - 23) >> 1) : 0;
            double dx = (double)x, q_hi = dx * INVPI_HI[idx], q = rint(q_hi);
            double t = fma(dx, INVPI_LO[idx], q_hi - q) * PI_D;
            if (((int64_t)q) & 1) t = -t;
            double t2 = t * t;
            double res = fma(t*t2, fma(t2, fma(t2, fma(t2, L_S9, L_S7), L_S5), L_S3), t);
            if (f2u((float)res) != f2u(p_sinf(x))) { sd++; if (a->ns < 64) a->su[a->ns++] = ax; }
        }
        if (ax >= 0x4c800000u) {
            int e = (int)(ax >> 23) - 127;
            int idx = (e - 23) >> 1;
            double dx = (double)x, q_hi = dx * INVPI_HI[idx], q = rint(q_hi + 0.5);
            double t = fma(dx, INVPI_LO[idx], (q_hi + 0.5) - q) * PI_D;
            if (((int64_t)q) & 1) t = -t;
            double t2 = t * t;
            double res = fma(t*t2, fma(t2, fma(t2, fma(t2, L_S9, L_S7), L_S5), L_S3), t);
            if (f2u((float)res) != f2u(p_cosf(x))) { cd++; if (a->nc < 64) a->cu[a->nc++] = ax; }
        }
    }
    a->sd = sd; a->cd = cd;
    return NULL;
}

int main(void) {
    pthread_t th[8]; TArg ta[8];
    uint32_t start = 0x42f00001u, end = 0x7f800000u, chunk = (end - start) / 8;
    for (int i = 0; i < 8; i++) {
        ta[i].start = start + i * chunk; ta[i].end = (i == 7) ? end : start + (i + 1) * chunk;
        ta[i].ns = ta[i].nc = 0;
        pthread_create(&th[i], NULL, worker, &ta[i]);
    }
    uint64_t sd = 0, cd = 0;
    for (int i = 0; i < 8; i++) { pthread_join(th[i], NULL); sd += ta[i].sd; cd += ta[i].cd; }
    printf("Large-path Round-2 coeffs: sinf=%llu, cosf=%llu\n", (unsigned long long)sd, (unsigned long long)cd);

    /* Print ALL diffs and test Estrin / P(f) / no-fma / PI_LO on each! */
    const double P1 = PI_D;
    const double P3 = L_S3 * pow(PI_D, 3);
    const double P5 = L_S5 * pow(PI_D, 5);
    const double P7 = L_S7 * pow(PI_D, 7);
    const double P9 = L_S9 * pow(PI_D, 9);
    const double PI_LO = 0x1.1a62633145c07p-53;

    int fix_est = 0, fix_pf = 0, fix_pilo = 0, fix_nofma = 0, fix_add = 0, tot = 0;
    for (int i = 0; i < 8; i++) {
        for (int pass = 0; pass < 2; pass++) {
            int n = (pass == 0) ? ta[i].ns : ta[i].nc;
            uint32_t *arr = (pass == 0) ? ta[i].su : ta[i].cu;
            for (int j = 0; j < n; j++) {
                uint32_t ax = arr[j];
                float x = u2f(ax);
                int e = (int)(ax >> 23) - 127;
                int idx = (e >= 25) ? ((e - 23) >> 1) : 0;
                double dx = (double)x, q_hi = dx * INVPI_HI[idx];
                double q = (pass == 0) ? rint(q_hi) : rint(q_hi + 0.5);
                double rem = (pass == 0) ? (q_hi - q) : ((q_hi + 0.5) - q);
                double f_fma = fma(dx, INVPI_LO[idx], rem);
                double f_add = rem + dx * INVPI_LO[idx];
                int neg = (int)(((int64_t)q) & 1);
                if (neg) { f_fma = -f_fma; f_add = -f_add; }
                double t = f_fma * PI_D, t2 = t*t, t4 = t2*t2;
                double t_pilo = fma(f_fma, PI_LO, t), tp2 = t_pilo * t_pilo;
                double t_add = f_add * PI_D, ta2 = t_add * t_add;
                double f2 = f_fma * f_fma;

                double r_base  = fma(t*t2, fma(t2, fma(t2, fma(t2, L_S9, L_S7), L_S5), L_S3), t);
                double r_est   = fma(t*t2, fma(t4, fma(t2, L_S9, L_S7), fma(t2, L_S5, L_S3)), t);
                double r_pf    = f_fma * fma(f2, fma(f2, fma(f2, fma(f2, P9, P7), P5), P3), P1);
                double r_pilo  = fma(t_pilo*tp2, fma(tp2, fma(tp2, fma(tp2, L_S9, L_S7), L_S5), L_S3), t_pilo);
                double r_nofma = t + (t*t2)*(L_S3 + t2*(L_S5 + t2*(L_S7 + t2*L_S9)));
                double r_add   = fma(t_add*ta2, fma(ta2, fma(ta2, fma(ta2, L_S9, L_S7), L_S5), L_S3), t_add);

                float a = (pass == 0) ? p_sinf(x) : p_cosf(x);
                uint32_t ua = f2u(a);
                double mid = 0.5 * ((double)a + (double)(float)r_base);
                tot++;
                if (f2u((float)r_est) == ua) fix_est++;
                if (f2u((float)r_pf) == ua) fix_pf++;
                if (f2u((float)r_pilo) == ua) fix_pilo++;
                if (f2u((float)r_nofma) == ua) fix_nofma++;
                if (f2u((float)r_add) == ua) fix_add++;
                printf("  %s u=%08x e=%3d t=%+.12f r-mid=%+.3e | est=%d pf=%d pilo=%d nofma=%d add=%d\n",
                       pass?"COS":"SIN", ax, e, t, r_base - mid,
                       f2u((float)r_est)==ua, f2u((float)r_pf)==ua, f2u((float)r_pilo)==ua,
                       f2u((float)r_nofma)==ua, f2u((float)r_add)==ua);
            }
        }
    }
    printf("Fixed out of %d: est=%d pf=%d pilo=%d nofma=%d add=%d\n",
           tot, fix_est, fix_pf, fix_pilo, fix_nofma, fix_add);
    return 0;
}
