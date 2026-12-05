#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// Measure rel_err = (approx(x) - exp(x)) / exp(x) on [xa, xb] via Vernier caliper.
// Returns bracket [lo, hi] for rel_err.
static void measure_rel_err(double xa, double xb, double *out_lo, double *out_hi, uint64_t *out_cnt, uint64_t *out_up, uint64_t *out_dn) {
    uint32_t ua = f2u((float)xa);
    uint32_t ub = f2u((float)xb);
    int neg = (xa < 0 && xb <= 0);
    if (neg) { uint32_t t = ua; ua = ub; ub = t; }
    double lo = -1.0, hi = 1.0;
    uint64_t cnt = 0, up = 0, dn = 0;
    for (uint32_t u = ua; u <= ub; u++) {
        float x = u2f(u);
        if ((double)x < xa || (double)x > xb) continue;
        float y = expf(x);
        double ref = exp((double)x);
        float rf = (float)ref;
        uint32_t urf = f2u(rf);
        int ebits = (int)((urf >> 23) & 0xff);
        double ulp_up = ldexp(1.0, ebits - 127 - 23);
        double ulp_dn = ((urf & 0x7fffffu) == 0) ? (ulp_up * 0.5) : ulp_up;
        double d = ref - (double)rf;
        double dist_up = (0.5 * ulp_up - d) / ref;
        double dist_dn = (0.5 * ulp_dn + d) / ref;
        if (f2u(y) > urf) {
            if (dist_up > lo) lo = dist_up;
            up++;
        } else if (f2u(y) < urf) {
            if (-dist_dn < hi) hi = -dist_dn;
            dn++;
        } else {
            if (dist_up < hi) hi = dist_up;
            if (-dist_dn > lo) lo = -dist_dn;
        }
        cnt++;
    }
    *out_lo = lo; *out_hi = hi; *out_cnt = cnt; *out_up = up; *out_dn = dn;
}

int main(void) {
    const double LN2 = 0.693147180559945309417232121458176568;
    const double H = LN2 / 256.0; // 0.00270760617406228636

    printf("=== 1. EXPF POLYNOMIAL SHAPE ON k=0: r in [0.0001, H] ===\n");
    int N = 27;
    for (int i = 0; i < N; i++) {
        double ra = 0.0001 + (H - 0.0001) * i / N;
        double rb = 0.0001 + (H - 0.0001) * (i + 1) / N;
        double lo, hi; uint64_t cnt, up, dn;
        measure_rel_err(ra, rb, &lo, &hi, &cnt, &up, &dn);
        double r = 0.5 * (ra + rb);
        // Compare to c1_err * r - r^3/6
        // Wait: (approx - exp(r))/exp(r) ≈ (P(r) - exp(r))/exp(r)
        // Compute (mid + r^3/6) / r to see c1 - 1!
        double mid = 0.5 * (lo + hi);
        double c1_minus_1_est = (mid * exp(r) + r*r*r/6.0 + r*r*r*r/24.0) / r;
        printf("  r=%.6f (r/H=%.3f): up=%5llu dn=%5llu rel_err=[%+.4e, %+.4e] (lo<=hi? %d) c1_shift_est=%.10e\n",
               r, r/H, up, dn, lo, hi, lo <= hi, c1_minus_1_est);
    }

    printf("\n=== 2. EXPF NEGATIVE k=0: r in [-H, -0.0001] ===\n");
    for (int i = 0; i < 14; i++) {
        double ra = -H + (H - 0.0001) * i / 14;
        double rb = -H + (H - 0.0001) * (i + 1) / 14;
        double lo, hi; uint64_t cnt, up, dn;
        measure_rel_err(ra, rb, &lo, &hi, &cnt, &up, &dn);
        double r = 0.5 * (ra + rb);
        double mid = 0.5 * (lo + hi);
        double c1_minus_1_est = (mid * exp(r) + r*r*r/6.0 + r*r*r*r/24.0) / r;
        printf("  r=%+.6f (r/H=%+.3f): up=%5llu dn=%5llu rel_err=[%+.4e, %+.4e] c1_shift_est=%.10e\n",
               r, r/H, up, dn, lo, hi, c1_minus_1_est);
    }

    printf("\n=== 3. EXACT BREAKPOINT NEAR r = +H (k=0 -> k=1) ===\n");
    // Binary search / scan around H = 0.00270760617406228636
    uint32_t u_h = f2u((float)H);
    for (int32_t d = -30; d <= 30; d++) {
        uint32_t u = u_h + d;
        float x = u2f(u);
        float y = expf(x);
        double ref = exp((double)x);
        float rf = (float)ref;
        if (f2u(y) != f2u(rf)) {
            int dir = (f2u(y) > f2u(rf)) ? +1 : -1;
            printf("  u=0x%08x (d=%+3d) x=%.10f (x*128/ln2=%.10f): FLIP %+d\n",
                   u, d, x, (double)x * 128.0 / LN2, dir);
        }
    }

    printf("\n=== 4. CHECK SHIFT ACROSS LARGE k (x near 0, 10, 40, 80, -40, -80) ===\n");
    double centers[] = {0.0, 1.0, 10.0, 40.0, 80.0, -10.0, -40.0, -80.0};
    for (int ci = 0; ci < 8; ci++) {
        double c = centers[ci];
        int k = (int)llround(c * 128.0 / LN2);
        double x0 = k * (LN2 / 128.0);
        // Measure on [x0 + 0.3*H, x0 + 0.7*H] (peak positive) and [x0 - 0.7*H, x0 - 0.3*H] (peak negative)
        double lo1, hi1, lo2, hi2; uint64_t cnt1, up1, dn1, cnt2, up2, dn2;
        measure_rel_err(x0 + 0.3*H, x0 + 0.7*H, &lo1, &hi1, &cnt1, &up1, &dn1);
        measure_rel_err(x0 - 0.7*H, x0 - 0.3*H, &lo2, &hi2, &cnt2, &up2, &dn2);
        printf("  k=%+6d (x0=%+9.4f): +peak[%+.4e,%+.4e](u=%llu,d=%llu) -peak[%+.4e,%+.4e](u=%llu,d=%llu)\n",
               k, x0, lo1, hi1, up1, dn1, lo2, hi2, up2, dn2);
    }

    printf("\n=== 5. CHECK TABLE VALUES j=0..15 AT r ≈ 0 (window +-0.05*H) ===\n");
    for (int j = 0; j < 16; j++) {
        double x0 = (j == 0 ? 128 : j) * (LN2 / 128.0);
        double lo, hi; uint64_t cnt, up, dn;
        measure_rel_err(x0 - 0.05*H, x0 + 0.05*H, &lo, &hi, &cnt, &up, &dn);
        printf("  j=%2d x0=%.6f: up=%4llu dn=%4llu rel_err=[%+.4e, %+.4e]\n", j, x0, up, dn, lo, hi);
    }

    printf("\n=== 6. CHECK SUBNORMAL / EDGE CASES OF EXPF ===\n");
    uint32_t edge_u[] = {
        0x00000000, 0x80000000, 0x00000001, 0x80000001,
        0x7f800000, 0xff800000, 0x7fc00000, 0x7fc00001, 0x7f800001, 0xffc00001
    };
    for (size_t i = 0; i < sizeof(edge_u)/sizeof(edge_u[0]); i++) {
        float x = u2f(edge_u[i]);
        float y = expf(x);
        printf("  x=0x%08x (%g) -> expf=0x%08x (%g)\n", edge_u[i], x, f2u(y), y);
    }
    return 0;
}
