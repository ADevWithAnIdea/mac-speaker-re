#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static double EXP2_T[128], INVC[128], LOG2_T[128];

static const double E1 =  0x1.62e4453e10400p-1;
static const double E2 =  0x1.ebfbdff280000p-3;

static const double L1 =  0x1.71547652aef3bp+0;
static const double L2 = -0x1.71547652957cdp-1;
static const double L3 =  0x1.ec71c7d154ac4p-2;
static const double L4 = -0x1.71567a81a6456p-2;

/* Check whether finite float y is an integer, and if so, whether odd (returns 0=not int, 1=odd int, 2=even int) */
static inline int classify_int(float y) {
    uint32_t uy = f2u(y) & 0x7fffffffu;
    if (uy == 0) return 2; /* 0 is even integer */
    int e = (int)(uy >> 23) - 127;
    if (e < 0) return 0; /* |y| < 1, non-integer */
    if (e >= 24) return 2; /* |y| >= 2^24, always even integer */
    uint32_t frac_mask = (1u << (23 - e)) - 1u;
    if (uy & frac_mask) return 0; /* has fractional bits */
    /* LSB of integer part is bit (23 - e) */
    uint32_t mant = (uy & 0x7fffffu) | 0x800000u;
    return ((mant >> (23 - e)) & 1u) ? 1 : 2;
}

static inline float cr_powf(float x, float y) {
    uint32_t ux = f2u(x), uy = f2u(y);
    uint32_t ax = ux & 0x7fffffffu, ay = uy & 0x7fffffffu;

    /* x == +1.0f or y == +-0.0f -> +1.0f (even if the other is NaN/Inf!) */
    if (ux == 0x3f800000u || ay == 0) return 1.0f;

    /* NaN propagation: y wins if both NaN */
    if (ay > 0x7f800000u) return y + y;
    if (ax > 0x7f800000u) return x + x;

    /* y == +1.0f -> x */
    if (uy == 0x3f800000u) return x;

    /* y == +-Inf */
    if (ay == 0x7f800000u) {
        if (ax == 0x3f800000u) return 1.0f; /* (-1)^+-Inf == 1 */
        int gt1 = (ax > 0x3f800000u);
        int yneg = (uy >> 31);
        return (gt1 ^ yneg) ? u2f(0x7f800000u) : 0.0f;
    }

    /* x == +-0.0f */
    if (ax == 0) {
        int odd = (classify_int(y) == 1);
        int neg_res = (ux >> 31) && odd;
        if (uy >> 31) return neg_res ? u2f(0xff800000u) : u2f(0x7f800000u);
        else          return neg_res ? u2f(0x80000000u) : 0.0f;
    }

    /* x == +-Inf */
    if (ax == 0x7f800000u) {
        int odd = (classify_int(y) == 1);
        int neg_res = (ux >> 31) && odd;
        if (uy >> 31) return neg_res ? u2f(0x80000000u) : 0.0f;
        else          return neg_res ? u2f(0xff800000u) : u2f(0x7f800000u);
    }

    /* Negative finite x */
    double res_sign = 1.0;
    if (ux >> 31) {
        int cls = classify_int(y);
        if (cls == 0) return u2f(0x7fc00000u); /* negative^non-integer -> qNaN */
        if (cls == 1) res_sign = -1.0;
    }

    /* Compute log2(|x|) */
    int e = 0;
    uint32_t u = ax;
    if (u < 0x00800000u) {
        float xs = u2f(u) * 0x1.0p+24f;
        u = f2u(xs);
        e = -24;
    }
    e += (int)(u >> 23) - 127;
    uint32_t mant = u & 0x7fffffu;
    int j = (int)((mant + 0x8000u) >> 16);
    double m = (double)u2f(0x3f800000u | mant);
    if (j == 128) { j = 0; e += 1; m *= 0.5; }
    double c = 1.0 + (double)j * (1.0 / 128.0);
    double r = (m - c) * INVC[j];
    double l2x = (double)e + (LOG2_T[j] + r * fma(r, fma(r, fma(r, L4, L3), L2), L1));

    double t = (double)y * l2x;

    /* Overflow / underflow guard before exp2 */
    if (t >= 128.0) return (res_sign < 0.0) ? u2f(0xff800000u) : u2f(0x7f800000u);
    if (t <= -150.0) return (res_sign < 0.0) ? u2f(0x80000000u) : 0.0f;

    double kd = round(t * 128.0);
    int64_t k = (int64_t)kd;
    double re = t - kd * (1.0 / 128.0);
    int je = (int)(k & 127);
    int ee = (int)(k >> 7);
    /* Scale 2^ee into EXP2_T[je] via IEEE-754 double bit addition (zero libm ldexp!) */
    uint64_t tb;
    memcpy(&tb, &EXP2_T[je], 8);
    tb += (uint64_t)((int64_t)ee << 52);
    double scale;
    memcpy(&scale, &tb, 8);
    double v = (res_sign * scale) * fma(re, fma(re, E2, E1), 1.0);
    return (float)v;
}

static float (*volatile p_powf)(float, float) = powf;

typedef struct {
    uint64_t start, end;
    uint64_t d2, d10;
    uint32_t ex2[8], ex10[8];
    int n2, n10;
} W;

static void *worker(void *arg) {
    W *w = (W *)arg;
    uint64_t d2 = 0, d10 = 0;
    for (uint64_t u = w->start; u < w->end; u++) {
        float y = u2f((uint32_t)u);
        if (f2u(cr_powf(2.0f, y)) != f2u(p_powf(2.0f, y))) { d2++; if (w->n2 < 8) w->ex2[w->n2++] = (uint32_t)u; }
        if (f2u(cr_powf(10.0f, y)) != f2u(p_powf(10.0f, y))) { d10++; if (w->n10 < 8) w->ex10[w->n10++] = (uint32_t)u; }
    }
    w->d2 = d2; w->d10 = d10;
    return NULL;
}

static uint64_t rng_s = 0xabcdef1234567891ULL;
static inline uint32_t xorshift32(void) {
    uint64_t x = rng_s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; rng_s = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}

int main(void) {
    double (*volatile p_exp2)(double) = exp2;
    double (*volatile p_log2)(double) = log2;
    for (int j = 0; j < 128; j++) {
        EXP2_T[j] = p_exp2((double)j / 128.0);
        double c = 1.0 + (double)j / 128.0;
        INVC[j] = 1.0 / c;
        LOG2_T[j] = p_log2(c);
    }

    /* 1. Full special-case matrix check */
    uint32_t sv[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007fffffu, 0x807fffffu,
        0x3f000000u, 0xbf000000u, 0x3f800000u, 0xbf800000u, 0x3fc00000u, 0xbfc00000u,
        0x40000000u, 0xc0000000u, 0x40400000u, 0xc0400000u, 0x4b000000u, 0x4b000001u,
        0x4b800000u, 0xcb000001u, 0x7f7fffffu, 0xff7fffffu,
        0x7f800000u, 0xff800000u, 0x7fc12345u, 0xffc12345u, 0x7fa12345u, 0xffa12345u,
    };
    int nsv = (int)(sizeof(sv)/4), d_spec = 0;
    for (int i = 0; i < nsv; i++) {
        for (int j = 0; j < nsv; j++) {
            float x = u2f(sv[i]), y = u2f(sv[j]);
            uint32_t a = f2u(p_powf(x, y)), m = f2u(cr_powf(x, y));
            if (a != m) {
                d_spec++;
                if (d_spec <= 15)
                    printf("SPEC DIFF: powf(%08x=%.4g, %08x=%.4g): apple=%08x mine=%08x\n",
                           sv[i], x, sv[j], y, a, m);
            }
        }
    }
    printf("Special matrix (%d pairs): diffs = %d\n", nsv * nsv, d_spec);

    /* 2. 10M random general (x, y) incl. subnormals, negatives, integers, overflows, underflows */
    int d_rand = 0;
    for (int i = 0; i < 10000000; i++) {
        uint32_t ux = xorshift32();
        if ((i & 3) != 0) ux &= 0x7fffffffu; /* 75% positive, 25% negative */
        if ((ux & 0x7f800000u) == 0x7f800000u) ux ^= 0x10000000u;
        float x = u2f(ux);
        float y;
        if (ux >> 31) {
            /* negative x: mix integers and non-integers */
            int k = (int)(xorshift32() % 200u) - 100;
            y = ((i & 7) == 0) ? ((float)k + 0.5f) : (float)k;
        } else {
            double lx = p_log2(fabs((double)x) + 1e-45);
            double ymax = 160.0 / (fabs(lx) + 0.05);
            if (ymax > 1000.0) ymax = 1000.0;
            y = (float)((((double)xorshift32() / 4294967296.0) * 2.0 - 1.0) * ymax);
        }
        uint32_t a = f2u(p_powf(x, y)), m = f2u(cr_powf(x, y));
        if (a != m) {
            d_rand++;
            if (d_rand <= 10)
                printf("RAND DIFF: x=%08x (%.6g) y=%08x (%.6g): apple=%08x mine=%08x\n",
                       ux, x, f2u(y), y, a, m);
        }
    }
    printf("10M random general powf(x, y): diffs = %d / 10,000,000\n", d_rand);

    /* 3. EXHAUSTIVE 2^32 for BOTH powf(2.0f, y) AND powf(10.0f, y) */
    pthread_t th[8]; W w[8];
    uint64_t total = 1ULL << 32, chunk = total / 8;
    for (int i = 0; i < 8; i++) {
        w[i].start = i * chunk; w[i].end = (i + 1) * chunk;
        w[i].n2 = w[i].n10 = 0;
        pthread_create(&th[i], NULL, worker, &w[i]);
    }
    uint64_t d2 = 0, d10 = 0;
    for (int i = 0; i < 8; i++) { pthread_join(th[i], NULL); d2 += w[i].d2; d10 += w[i].d10; }
    printf("EXHAUSTIVE 2^32 powf(2.0f, y):  diffs = %llu / 4,294,967,296\n", (unsigned long long)d2);
    printf("EXHAUSTIVE 2^32 powf(10.0f, y): diffs = %llu / 4,294,967,296\n", (unsigned long long)d10);
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < w[i].n2; j++) printf("  p2 diff: y=%08x a=%08x m=%08x\n", w[i].ex2[j], f2u(p_powf(2.0f, u2f(w[i].ex2[j]))), f2u(cr_powf(2.0f, u2f(w[i].ex2[j]))));
        for (int j = 0; j < w[i].n10; j++) printf("  p10 diff: y=%08x a=%08x m=%08x\n", w[i].ex10[j], f2u(p_powf(10.0f, u2f(w[i].ex10[j]))), f2u(cr_powf(10.0f, u2f(w[i].ex10[j]))));
    }
    return 0;
}
