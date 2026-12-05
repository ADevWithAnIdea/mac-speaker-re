#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

static inline double eval_S(double r) {
    double r2 = r * r;
    const double s3 = -0x1.55554526896fcp-3;
    const double s5 =  0x1.11073afcc5e7dp-7;
    const double s7 = -0x1.9943e0dfb6049p-13;
    return fma(r * r2, fma(r2, fma(r2, s7, s5), s3), r);
}

static inline double eval_C(double r) {
    double r2 = r * r;
    const double c2 = -0x1.ffffffcb821fcp-2;
    const double c4 =  0x1.55553c786501dp-5;
    const double c6 = -0x1.6c07f15ea2eebp-10;
    const double c8 =  0x1.99169ef92cbb4p-16;
    return fma(r2, fma(r2, fma(r2, fma(r2, c8, c6), c4), c2), 1.0);
}

/* Exact Payne-Hanek reduction for ANY finite float x > 0:
 * Computes q = k mod 4 and r = x - k*(pi/2) to > 60 bits of precision!
 * Uses 2/pi stored in 32-bit chunks (enough for exponent up to 127 -> 127 + 64 + 32 = 224 bits = 7 uint32 words). */
static const uint32_t INV_PIO2_WORDS[9] = {
    /* 2/pi = 0.63661977236758134307553505349005744813783858296182579499...
     * Generated in hex: 0x0.a2f9836e 4e441529 fc2757d1 f534ddc0 db629599 3c439041 fe5163ab debbc561 b7246e3a */
    0xa2f9836eu, 0x4e441529u, 0xfc2757d1u, 0xf534ddc0u,
    0xdb629599u, 0x3c439041u, 0xfe5163abu, 0xdebbc561u, 0xb7246e3au
};

static inline void payne_hanek(float x, int *q_out, double *r_out) {
    uint32_t ux = f2u(x);
    int e = (int)((ux >> 23) & 0xff) - 127 - 23; /* x = mant * 2^e, mant in [2^23, 2^24) */
    uint64_t mant = (ux & 0x007fffffu) | 0x00800000u;

    /* We want (mant * 2^e) * (2/pi) mod 4, i.e., bits at weight 2^1, 2^0, 2^-1, ..., 2^-62.
     * Word w has weight 2^(-32*(w+1)).
     * mant * word[w] * 2^e has bit 0 at weight 2^(e - 32*(w+1)).
     * We want the 96-bit window covering weights 2^1 down to 2^-94. */
    /* Simpler: compute exact 128-bit accumulator of mant * (2/pi) shifted by e!
     * Let shift s = e (can be -150..+104).
     * For each word w = 0..8, its LSB is at bit pos p = e - 32*(w+1).
     * We only care about bits with weight <= 2^1 (mod 4!).
     * Store accumulator as 96-bit integer with bit 95 at weight 2^1, bit 94 at 2^0, bit 93 at 2^-1, ..., bit 0 at 2^-94!
     * So bit weight k corresponds to accumulator bit (k + 94). */
    __uint128_t acc = 0;
    for (int w = 0; w < 9; w++) {
        int bit_pos = e - 32 * (w + 1) + 94; /* position of LSB of (mant * word[w]) in acc */
        if (bit_pos >= 96) continue; /* entirely >= 2^2 (multiple of 4, drops mod 4!) */
        if (bit_pos <= -64) break;   /* entirely < 2^-94 */
        __uint128_t prod = (__uint128_t)mant * (__uint128_t)INV_PIO2_WORDS[w];
        if (bit_pos >= 0) {
            acc += prod << bit_pos;
        } else {
            acc += prod >> (-bit_pos);
        }
    }
    /* Mask to bottom 96 bits (mod 4: top 2 bits [95:94] are integer part mod 4, bits [93:0] are fractional part!) */
    acc &= (((__uint128_t)1 << 96) - 1);
    /* Round to nearest integer: add 2^93 (0.5)! */
    __uint128_t rounded = acc + ((__uint128_t)1 << 93);
    int q = (int)((rounded >> 94) & 3);
    /* Signed fractional part in [-0.5, +0.5): diff = acc - (q << 94) as signed 96-bit! */
    int64_t hi_signed = (int64_t)((uint64_t)(acc >> 32) - ((uint64_t)q << 62));
    uint32_t lo_u = (uint32_t)acc;
    /* Note: if hi_signed is near 0, combine hi_signed * 2^-62 + lo_u * 2^-94 */
    /* Wait: handle wraparound when q == 0 and acc is near 4 (i.e. >= 3.5)! */
    if (q == 0 && (acc >> 94) == 3) {
        /* acc - 4 */
        __uint128_t neg = ((__uint128_t)1 << 96) - acc;
        hi_signed = -(int64_t)(uint64_t)(neg >> 32);
        double frac = (double)hi_signed * 0x1.0p-62 - (double)(uint32_t)neg * 0x1.0p-94;
        const double PIO2_HI = 0x1.921fb54442d18p+0;
        const double PIO2_LO = 0x1.1a62633145c07p-54;
        *q_out = 0;
        *r_out = fma(frac, PIO2_LO, frac * PIO2_HI);
        return;
    }
    double frac = (double)hi_signed * 0x1.0p-62 + (double)lo_u * 0x1.0p-94;
    const double PIO2_HI = 0x1.921fb54442d18p+0;
    const double PIO2_LO = 0x1.1a62633145c07p-54;
    *q_out = q;
    *r_out = fma(frac, PIO2_LO, frac * PIO2_HI);
}

int main(void) {
    /* 1. Test 2-term Cody-Waite, 3-term Cody-Waite, and Payne-Hanek across [pi/4, 2*pi] (ALL floats!) */
    const double INV_PIO2 = 0x1.45f306dc9c883p-1;
    const double PIO2_HI  = 0x1.921fb54442d18p+0;
    const double PIO2_LO  = 0x1.1a62633145c07p-54;

    uint32_t u0 = f2u((float)(M_PI / 4.0));
    uint32_t u1 = f2u((float)(2.0 * M_PI));
    int ds_cw2 = 0, dc_cw2 = 0, ds_ph = 0, dc_ph = 0;
    for (uint32_t u = u0; u < u1; u++) {
        float x = u2f(u);
        double xd = (double)x;
        /* CW2 */
        double kd = rint(xd * INV_PIO2);
        int q = ((int64_t)kd) & 3;
        double r = fma(-kd, PIO2_LO, fma(-kd, PIO2_HI, xd));
        double sv = (q & 1) ? eval_C(r) : eval_S(r);
        if (q & 2) sv = -sv;
        double cv = (q & 1) ? -eval_S(r) : eval_C(r);
        if (q & 2) cv = -cv;
        if (f2u((float)sv) != f2u(sinf(x))) {
            if (ds_cw2 < 5) printf("  CW2 sinf DIFF 0x%08x (x=%a q=%d): ref=0x%08x pred=0x%08x\n", u, x, q, f2u(sinf(x)), f2u((float)sv));
            ds_cw2++;
        }
        if (f2u((float)cv) != f2u(cosf(x))) {
            if (dc_cw2 < 5) printf("  CW2 cosf DIFF 0x%08x (x=%a q=%d): ref=0x%08x pred=0x%08x\n", u, x, q, f2u(cosf(x)), f2u((float)cv));
            dc_cw2++;
        }

        /* PH */
        int qp; double rp;
        payne_hanek(x, &qp, &rp);
        double sp = (qp & 1) ? eval_C(rp) : eval_S(rp);
        if (qp & 2) sp = -sp;
        double cp = (qp & 1) ? -eval_S(rp) : eval_C(rp);
        if (qp & 2) cp = -cp;
        if (f2u((float)sp) != f2u(sinf(x))) ds_ph++;
        if (f2u((float)cp) != f2u(cosf(x))) dc_ph++;
    }
    printf("ALL %u floats in [pi/4, 2*pi]: CW2 sin=%d cos=%d | PH sin=%d cos=%d\n",
           u1 - u0, ds_cw2, dc_cw2, ds_ph, dc_ph);

    /* 2. Test across EVERY exponent from 2^3 up to 2^127 (100,000 samples per exponent)! */
    printf("\nCheck across all exponents 2^3 .. 2^127 (100k floats per exp):\n");
    for (int exp = 3; exp <= 127; exp += (exp < 30 ? 1 : 8)) {
        uint32_t base = (uint32_t)(exp + 127) << 23;
        int ds2 = 0, dc2 = 0, dsp = 0, dcp = 0;
        for (int i = 0; i < 100000; i++) {
            float x = u2f(base + (uint32_t)i * 83u);
            double xd = (double)x;
            float ys = sinf(x), yc = cosf(x);

            if (exp < 50) {
                double kd = rint(xd * INV_PIO2);
                int q = ((int64_t)kd) & 3;
                double r = fma(-kd, PIO2_LO, fma(-kd, PIO2_HI, xd));
                double sv = (q & 1) ? eval_C(r) : eval_S(r); if (q & 2) sv = -sv;
                double cv = (q & 1) ? -eval_S(r) : eval_C(r); if (q & 2) cv = -cv;
                if (f2u((float)sv) != f2u(ys)) ds2++;
                if (f2u((float)cv) != f2u(yc)) dc2++;
            }
            int qp; double rp;
            payne_hanek(x, &qp, &rp);
            double sp = (qp & 1) ? eval_C(rp) : eval_S(rp); if (qp & 2) sp = -sp;
            double cp = (qp & 1) ? -eval_S(rp) : eval_C(rp); if (qp & 2) cp = -cp;
            if (f2u((float)sp) != f2u(ys)) dsp++;
            if (f2u((float)cp) != f2u(yc)) dcp++;
        }
        if (ds2 || dc2 || dsp || dcp)
            printf("  exp=%3d: CW2(s=%5d,c=%5d)  PH(s=%5d,c=%5d)\n", exp, ds2, dc2, dsp, dcp);
        else
            printf("  exp=%3d: ALL ZERO!\n", exp);
    }
    return 0;
}
