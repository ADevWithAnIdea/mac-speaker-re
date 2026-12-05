#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#pragma STDC FP_CONTRACT OFF

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static inline double u2d(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }

static double EXP2_TAB[128];

static void init_tab(void) {
    for (int j = 0; j < 128; j++) {
        EXP2_TAB[j] = exp2((double)j / 128.0);
    }
}

static inline double cr_expf_kernel_d(double xd) {
    const double INV_LN2_128 = 184.66496523378731644887011641986;
    const double LN2_128_HI  = 0.00541521234812457272982212594889;
    const double LN2_128_LO  = 1.81247656561614483584967474e-19;
    const double C1          = 1.0000009160801864;

    double kd = rint(xd * INV_LN2_128);
    int64_t k = (int64_t)kd;
    double r = fma(-kd, LN2_128_LO, fma(-kd, LN2_128_HI, xd));

    int j = (int)(k & 127);
    int64_t m = k >> 7;
    uint64_t tu = d2u(EXP2_TAB[j]) + ((uint64_t)m << 52);
    double s = u2d(tu);
    double poly = fma(r, fma(r, 0.5, C1), 1.0);
    return s * poly;
}

static inline float cr_expf(float x) {
    uint32_t ux = f2u(x);
    uint32_t ax = ux & 0x7fffffffu;
    if (ax >= 0x7f800000u) {
        if (ax > 0x7f800000u) return x + x; // quiet NaN preserving payload
        return (ux & 0x80000000u) ? 0.0f : INFINITY;
    }
    if (x > 88.72283172607421875f) return INFINITY;
    if (x < -103.972076416015625f) return 0.0f;
    return (float)cr_expf_kernel_d((double)x);
}

typedef struct {
    uint64_t start;
    uint64_t end;
    uint64_t diffs;
    uint32_t first_u[5];
    uint32_t first_got[5];
    uint32_t first_ref[5];
    int n_first;
} ExpTask;

static void *exp_worker(void *arg) {
    ExpTask *t = (ExpTask *)arg;
    uint64_t diffs = 0;
    int nf = 0;
    for (uint64_t u = t->start; u < t->end; u++) {
        float x = u2f((uint32_t)u);
        float got = cr_expf(x);
        float ref = expf(x);
        uint32_t ug = f2u(got), ur = f2u(ref);
        if (ug != ur) {
            diffs++;
            if (nf < 5) {
                t->first_u[nf] = (uint32_t)u;
                t->first_got[nf] = ug;
                t->first_ref[nf] = ur;
                nf++;
            }
        }
    }
    t->diffs = diffs;
    t->n_first = nf;
    return NULL;
}

int main(void) {
    init_tab();

    // 1. Exhaustive 2^32 test of cr_expf!
    const int NT = 8;
    pthread_t th[8];
    ExpTask tasks[8];
    uint64_t span = (1ULL << 32) / NT;
    for (int i = 0; i < NT; i++) {
        tasks[i].start = i * span;
        tasks[i].end = (i == NT - 1) ? (1ULL << 32) : (i + 1) * span;
        pthread_create(&th[i], NULL, exp_worker, &tasks[i]);
    }
    uint64_t total_diffs = 0;
    for (int i = 0; i < NT; i++) {
        pthread_join(th[i], NULL);
        total_diffs += tasks[i].diffs;
        for (int j = 0; j < tasks[i].n_first; j++) {
            printf("  EXPF DIFF x=0x%08x: got=0x%08x ref=0x%08x\n",
                   tasks[i].first_u[j], tasks[i].first_got[j], tasks[i].first_ref[j]);
        }
    }
    printf("EXPF EXHAUSTIVE ALL 2^32 (4,294,967,296) FLOAT32 INPUTS: diffs = %llu\n\n", total_diffs);

    // 2. Test tanhf for x in [0.75f, 10.0f] using cr_expf_kernel_d!
    uint32_t u_start = f2u(0.75f);
    uint32_t u_end = f2u(10.0f);
    uint64_t dA = 0, dB = 0, dC = 0, dD = 0;
    uint64_t cnt = 0;
    int sA = 0, sB = 0;
    for (uint32_t u = u_start; u <= u_end; u++) {
        float x = u2f(u);
        float ref = tanhf(x);
        uint32_t ur = f2u(ref);
        double e = cr_expf_kernel_d(2.0 * (double)x);
        double em = cr_expf_kernel_d(-2.0 * (double)x);
        float yA = (float)(1.0 - 2.0 / (e + 1.0));
        float yB = (float)((e - 1.0) / (e + 1.0));
        float yC = (float)((1.0 - em) / (1.0 + em));
        float yD = (float)(1.0 - 2.0 * em / (1.0 + em));
        if (f2u(yA) != ur) {
            dA++;
            if (sA < 5) { printf("  [A] miss x=0x%08x (%.9g): got=0x%08x ref=0x%08x\n", u, x, f2u(yA), ur); sA++; }
        }
        if (f2u(yB) != ur) {
            dB++;
            if (sB < 5) { printf("  [B] miss x=0x%08x (%.9g): got=0x%08x ref=0x%08x\n", u, x, f2u(yB), ur); sB++; }
        }
        if (f2u(yC) != ur) dC++;
        if (f2u(yD) != ur) dD++;
        cnt++;
    }
    printf("TANHF [0.75, 10.0] (%llu values):\n", cnt);
    printf("  A: 1 - 2/(e+1)         diffs = %llu\n", dA);
    printf("  B: (e-1)/(e+1)         diffs = %llu\n", dB);
    printf("  C: (1-e^-2x)/(1+e^-2x) diffs = %llu\n", dC);
    printf("  D: 1 - 2*e^-2x/(1+...) diffs = %llu\n", dD);
    return 0;
}
