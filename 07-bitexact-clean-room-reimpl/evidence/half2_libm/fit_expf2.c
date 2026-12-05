#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static inline double u2d(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }

// Step 1: exact feasible range of c1 (with c0=1, c2=0.5) on ALL k=0 points!
static double find_exact_c1_range(void) {
    const double LN2 = 0.693147180559945309417232121458176568;
    const double H = LN2 / 256.0;
    uint32_t upos_lo = 0x34000000u; // ~2^-23
    uint32_t upos_hi = f2u((float)(0.999 * H));
    uint32_t uneg_lo = 0xb4000000u;
    uint32_t uneg_hi = f2u((float)(-0.999 * H));

    // Exact interval [c1_lo, c1_hi] implied by:
    // For r > 0: y_got == round_nearest_even(1 + r*(c1 + 0.5*r))
    // => (mid_dn - 1)/r - 0.5*r <= c1 <= (mid_up - 1)/r - 0.5*r
    double c1_lo = 1.0, c1_hi = 1.000002;
    for (int sgn = 0; sgn < 2; sgn++) {
        uint32_t a = (sgn == 0) ? upos_lo : uneg_lo;
        uint32_t b = (sgn == 0) ? upos_hi : uneg_hi;
        for (uint32_t u = a; u <= b; u++) {
            float x = u2f(u);
            double r = (double)x;
            float y = expf(x);
            uint32_t uy = f2u(y);
            int ebits = (int)((uy >> 23) & 0xff);
            double ulp = ldexp(1.0, ebits - 127 - 23);
            double ulp_dn = ((uy & 0x7fffffu) == 0) ? (ulp * 0.5) : ulp;
            double lo_y = (double)y - 0.5 * ulp_dn;
            double hi_y = (double)y + 0.5 * ulp;
            // lo_y <= 1 + c1*r + 0.5*r^2 <= hi_y
            double b1 = (lo_y - 1.0 - 0.5 * r * r) / r;
            double b2 = (hi_y - 1.0 - 0.5 * r * r) / r;
            double lo_c1 = (r > 0) ? b1 : b2;
            double hi_c1 = (r > 0) ? b2 : b1;
            if (lo_c1 > c1_lo) c1_lo = lo_c1;
            if (hi_c1 < c1_hi) c1_hi = hi_c1;
        }
    }
    printf("EXACT c1 feasible interval on k=0 (assuming c0=1, c2=0.5):\n");
    printf("  c1_lo = %.17g (0x%016llx)\n", c1_lo, d2u(c1_lo));
    printf("  c1_hi = %.17g (0x%016llx)\n", c1_hi, d2u(c1_hi));
    printf("  width = %.3e (c1_lo <= c1_hi? %d)\n", c1_hi - c1_lo, c1_lo <= c1_hi);
    // Also check float32 representation of (c1 - 1)!
    double c1_mid = 0.5 * (c1_lo + c1_hi);
    printf("  c1_mid = %.17g (0x%016llx)\n", c1_mid, d2u(c1_mid));
    printf("  c1_mid - 1 = %.17g\n", c1_mid - 1.0);
    // Check base-2 equivalent: c1_mid * LN2 and 0.5 * LN2^2
    printf("  c1_mid * LN2 = %.17g (0x%016llx)\n", c1_mid * LN2, d2u(c1_mid * LN2));
    printf("  (c1_mid - 1) / (H^2/8) = %.12f\n", (c1_mid - 1.0) / (H*H/8.0));
    return c1_mid;
}

// Step 2: Test candidate full expf across ALL [-104, +89] float32!
static double EXP2_TAB[128];

static void init_tab(void) {
    for (int j = 0; j < 128; j++) {
        EXP2_TAB[j] = exp2((double)j / 128.0);
    }
}

static inline float cand_expf(float x, double c1, int mode) {
    // mode 0: r = x - k * LN2_128_HI - k * LN2_128_LO, P = 1 + r*(c1 + 0.5*r)
    // mode 1: r = fma(-k, LN2_128_HI, x) (single double LN2/128!)
    // mode 2: base-2: z = x * INV_LN2_128, k = rint(z), u = z - k, P = 1 + u*(d1 + d2*u)
    const double INV_LN2_128 = 184.66496523378731644887011641986; // 128 / ln(2)
    const double LN2_128_HI  = 0.00541521234812457272982212594889; // (double)(ln(2)/128)
    const double LN2_128_LO  = 1.81247656561614483584967474e-19;   // tail of ln(2)/128
    const double LN2_128_B   = 0.00541521234812457272982212594889;

    if (x > 88.72283172607421875f) return INFINITY;
    if (x < -103.972076416015625f) return 0.0f;

    double xd = (double)x;
    double z = xd * INV_LN2_128;
    double kd = rint(z);
    int64_t k = (int64_t)kd;
    double r;
    if (mode == 0) {
        r = fma(-kd, LN2_128_LO, fma(-kd, LN2_128_HI, xd));
    } else if (mode == 1) {
        r = fma(-kd, LN2_128_B, xd);
    } else {
        double u = z - kd;
        const double LN2_128 = 0.693147180559945309417232121458176568 / 128.0;
        r = u * LN2_128;
    }

    int j = (int)(k & 127);
    int64_t m = k >> 7; // arithmetic shift right!
    double t = EXP2_TAB[j];
    // Scale by 2^m via IEEE-754 exponent addition (exact for normal double!)
    uint64_t tu = d2u(t);
    tu += (uint64_t)(m << 52);
    double s = u2d(tu);

    double poly = fma(r, fma(r, 0.5, c1), 1.0);
    return (float)(s * poly);
}

int main(void) {
    init_tab();
    double c1 = find_exact_c1_range();

    for (int mode = 0; mode < 3; mode++) {
        uint64_t total = 0, diffs = 0;
        int shown = 0;
        // Test positive [0x34000000, 0x42b17218] and negative [0xb4000000, 0xc2cff1b5]
        for (int sgn = 0; sgn < 2; sgn++) {
            uint32_t a = (sgn == 0) ? 0x34000000u : 0xb4000000u;
            uint32_t b = (sgn == 0) ? 0x42b17218u : 0xc2cff1b5u;
            for (uint32_t u = a; u <= b; u++) {
                float x = u2f(u);
                float got = cand_expf(x, c1, mode);
                float ref = expf(x);
                total++;
                if (f2u(got) != f2u(ref)) {
                    diffs++;
                    if (shown < 12) {
                        double kd = rint((double)x * 184.66496523378731645);
                        printf("  [mode %d] miss x=0x%08x (%.9g) k=%.0f j=%d: got=0x%08x ref=0x%08x (diff=%+d)\n",
                               mode, u, x, kd, ((int64_t)kd) & 127, f2u(got), f2u(ref), (int32_t)f2u(got) - (int32_t)f2u(ref));
                        shown++;
                    }
                }
            }
        }
        printf("FULL EXPF SCAN mode %d: diffs = %llu / %llu (%.8f%%)\n\n",
               mode, diffs, total, 100.0 * diffs / total);
    }
    return 0;
}
