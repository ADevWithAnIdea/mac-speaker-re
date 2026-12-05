#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// Midpoint Vernier Caliper:
// For each float32 input x, let ref = exact(x), rf = (float)ref.
// Let mid = halfway between rf and its neighbor in direction of (ref - rf),
// or more simply: let d_ulp = (ref - (double)rf) / ulp(rf), which is in [-0.5, +0.5].
// Suppose got = oracle(x) = round_to_float(ref + delta(x)).
// If got > rf (i.e. +1 ULP): then ref + delta(x) >= mid_up, so delta(x) >= +0.5*ulp - (ref - rf) = (0.5 - d_ulp)*ulp.
// Wait: if rf is just below mid (d_ulp in (0, 0.5)), then dist_to_mid = (0.5 - d_ulp) > 0, and a +1 ULP flip implies delta_ulp >= +(0.5 - d_ulp).
// If NO +1 ULP flip occurs at a point with d_ulp in (0, 0.5), then delta_ulp <= +(0.5 - d_ulp).
// Similarly, if got < rf (-1 ULP) when d_ulp in (-0.5, 0), dist = (0.5 + d_ulp) > 0, implies delta_ulp <= -(0.5 + d_ulp).
// Thus on any tiny bin of inputs x, we get an EXACT tight bracket [lo, hi] for delta(x) / ref (relative error) or delta(x) / ulp!!

static void vernier_expf(double x_start, double x_end, int nbins, const char *label) {
    printf("\n=== EXPF VERNIER [%g, %g] (%s) ===\n", x_start, x_end, label);
    double step = (x_end - x_start) / nbins;
    for (int b = 0; b < nbins; b++) {
        double xa = x_start + b * step;
        double xb = xa + step;
        uint32_t ua = f2u((float)xa);
        uint32_t ub = f2u((float)xb);
        if (xa < 0 && xb <= 0) {
            uint32_t tmp = ua; ua = ub; ub = tmp; // negative floats decrease as u increases
        }
        double lo = -1.0, hi = 1.0; // relative error in units of 2^-23 (i.e., (approx - ref) / (ref * 2^-23))
        uint64_t cnt = 0, up = 0, dn = 0;
        for (uint32_t u = ua; u <= ub; u++) {
            float x = u2f(u);
            if ((double)x < xa || (double)x > xb) continue;
            float y = expf(x);
            double ref = exp((double)x);
            float rf = (float)ref;
            uint32_t urf = f2u(rf);
            int ebits = (int)((urf >> 23) & 0xff);
            double ulp = ldexp(1.0, ebits - 127 - 23);
            double scale = ref * ldexp(1.0, -23); // 1 unit = 2^-23 * ref
            // Find exact midpoint above rf and below rf
            // Wait: if rf is a power of 2, ulp below is ulp/2!
            double ulp_up = ulp;
            double ulp_dn = ((urf & 0x7fffffu) == 0) ? (ulp * 0.5) : ulp;
            double d = ref - (double)rf; // exact offset from rf
            // Distance to upper midpoint: (rf + 0.5*ulp_up) - ref = 0.5*ulp_up - d
            double dist_up = (0.5 * ulp_up - d) / scale;
            // Distance to lower midpoint: ref - (rf - 0.5*ulp_dn) = 0.5*ulp_dn + d
            double dist_dn = (0.5 * ulp_dn + d) / scale;
            if (f2u(y) > urf) {
                // approx >= rf + 0.5*ulp_up => delta >= dist_up
                if (dist_up > lo) lo = dist_up;
                up++;
            } else if (f2u(y) < urf) {
                // approx <= rf - 0.5*ulp_dn => delta <= -dist_dn
                if (-dist_dn < hi) hi = -dist_dn;
                dn++;
            } else {
                // approx in [rf - 0.5*ulp_dn, rf + 0.5*ulp_up]
                if (dist_up < hi) hi = dist_up;
                if (-dist_dn > lo) lo = -dist_dn;
            }
            cnt++;
        }
        printf("  bin %3d x=[%+.6f,%+.6f] (x/ln2=%+.5f): cnt=%6llu up=%4llu dn=%4llu rel_err/(2^-23) in [%+.6f, %+.6f]\n",
               b, xa, xb, 0.5*(xa+xb)/0.6931471805599453, cnt, up, dn, lo, hi);
    }
}

static void vernier_tanhf(double x_start, double x_end, int nbins, const char *label) {
    printf("\n=== TANHF VERNIER [%g, %g] (%s) ===\n", x_start, x_end, label);
    double step = (x_end - x_start) / nbins;
    for (int b = 0; b < nbins; b++) {
        double xa = x_start + b * step;
        double xb = xa + step;
        uint32_t ua = f2u((float)xa);
        uint32_t ub = f2u((float)xb);
        double lo = -10.0, hi = 10.0; // error in ULP units
        uint64_t cnt = 0, up = 0, dn = 0;
        for (uint32_t u = ua; u <= ub; u++) {
            float x = u2f(u);
            if ((double)x < xa || (double)x > xb) continue;
            float y = tanhf(x);
            double ref = tanh((double)x);
            float rf = (float)ref;
            uint32_t urf = f2u(rf);
            int ebits = (int)((urf >> 23) & 0xff);
            double ulp = ldexp(1.0, ebits - 127 - 23);
            double ulp_up = ulp;
            double ulp_dn = ((urf & 0x7fffffu) == 0) ? (ulp * 0.5) : ulp;
            double d = ref - (double)rf;
            double dist_up = (0.5 * ulp_up - d) / ulp;
            double dist_dn = (0.5 * ulp_dn + d) / ulp;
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
        printf("  bin %3d x=[%.6f,%.6f]: cnt=%7llu up=%5llu dn=%5llu err_ulp in [%+.5f, %+.5f]\n",
               b, xa, xb, cnt, up, dn, lo, hi);
    }
}

int main(void) {
    const double LN2 = 0.693147180559945309417232121458176568;
    // Zoom into expf on [0, LN2/8] in 64 bins! (to see if N=32, 64, 128, 256!)
    vernier_expf(0.001, LN2 / 8.0, 64, "zoom [0.001, ln2/8]");
    // Also check expf across [0, LN2] in 64 bins
    vernier_expf(0.001, LN2, 64, "full [0.001, ln2]");
    // Check tanhf across [0.001, 1.0] in 64 bins
    vernier_tanhf(0.01, 1.0, 66, "full [0.01, 1.0]");
    // Zoom into tanhf around the 0.7..0.85 cliff!
    vernier_tanhf(0.70, 0.85, 30, "cliff [0.70, 0.85]");
    return 0;
}
