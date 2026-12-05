#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// Plot mean error AND Vernier spread on [0.0005, 0.76]
static void scan_tanhf_profile(double xa, double xb, int nbins, const char *title) {
    printf("\n=== %s ===\n", title);
    double step = (xb - xa) / nbins;
    for (int b = 0; b < nbins; b++) {
        double x0 = xa + b * step;
        double x1 = x0 + step;
        uint32_t u0 = f2u((float)x0);
        uint32_t u1 = f2u((float)x1);
        double sum_e = 0.0, max_up = 0.0, max_dn = 0.0;
        uint64_t cnt = 0, up = 0, dn = 0;
        for (uint32_t u = u0; u < u1; u++) {
            float x = u2f(u);
            float y = tanhf(x);
            double ref = tanh((double)x);
            float rf = (float)ref;
            uint32_t urf = f2u(rf);
            int eb = (int)((urf >> 23) & 0xff);
            double ulp = ldexp(1.0, eb - 127 - 23);
            double ulp_dn = ((urf & 0x7fffffu) == 0) ? (ulp * 0.5) : ulp;
            double e = ((double)y - ref) / ulp;
            sum_e += e;
            double d = ref - (double)rf;
            if (f2u(y) > urf) {
                double du = (0.5 * ulp - d) / ulp;
                if (du > max_up) max_up = du;
                up++;
            } else if (f2u(y) < urf) {
                double dd = (0.5 * ulp_dn + d) / ulp;
                if (dd > max_dn) max_dn = dd;
                dn++;
            }
            cnt++;
        }
        if (cnt > 0) {
            printf("  [%7.4f,%7.4f]: cnt=%7llu mean=%+7.4f up=%5llu(%5.2f%%) dn=%5llu(%5.2f%%) max_up=%+.4f max_dn=%-.4f\n",
                   x0, x1, cnt, sum_e / cnt, up, 100.0*up/cnt, dn, 100.0*dn/cnt, max_up, -max_dn);
        }
    }
}

// Find exact bit where breakpoint occurs around target x
static void find_exact_breakpoint(float x_lo, float x_hi, const char *name) {
    printf("\n=== BREAKPOINT SCAN %s around [%.7f, %.7f] ===\n", name, x_lo, x_hi);
    uint32_t u0 = f2u(x_lo), u1 = f2u(x_hi);
    // Print every flip with its distance to midpoint
    uint32_t step = (u1 - u0) / 40;
    if (step < 1) step = 1;
    for (uint32_t u = u0; u < u1; u += step) {
        uint32_t ue = (u + step < u1) ? (u + step) : u1;
        uint64_t up = 0, dn = 0;
        double max_up = 0, max_dn = 0;
        for (uint32_t v = u; v < ue; v++) {
            float x = u2f(v);
            float y = tanhf(x);
            double ref = tanh((double)x);
            float rf = (float)ref;
            uint32_t urf = f2u(rf);
            int eb = (int)((urf >> 23) & 0xff);
            double ulp = ldexp(1.0, eb - 127 - 23);
            double ulp_dn = ((urf & 0x7fffffu) == 0) ? (ulp * 0.5) : ulp;
            double d = ref - (double)rf;
            if (f2u(y) > urf) { double du = (0.5*ulp - d)/ulp; if (du > max_up) max_up = du; up++; }
            else if (f2u(y) < urf) { double dd = (0.5*ulp_dn + d)/ulp; if (dd > max_dn) max_dn = dd; dn++; }
        }
        printf("  [0x%08x %.7f .. 0x%08x %.7f]: up=%4llu(max %+.4f) dn=%4llu(max %-.4f)\n",
               u, u2f(u), ue, u2f(ue), up, max_up, dn, -max_dn);
    }
}

int main(void) {
    // 1. Fine profile of [0.005, 0.135]
    scan_tanhf_profile(0.005, 0.135, 26, "TANHF [0.005, 0.135]");
    // 2. Fine profile of [0.125, 0.760]
    scan_tanhf_profile(0.125, 0.760, 64, "TANHF [0.125, 0.760]");
    // 3. Exact breakpoint around 0.125
    find_exact_breakpoint(0.124f, 0.126f, "0.125");
    // 4. Exact breakpoint around 0.75
    find_exact_breakpoint(0.749f, 0.751f, "0.75");
    // 5. Check tiny x / edge cases of tanhf
    printf("\n=== TANHF EDGE CASES ===\n");
    uint32_t edges[] = {
        0x00000000, 0x80000000, 0x00000001, 0x80000001,
        0x7f800000, 0xff800000, 0x7fc00000, 0x7fc00001, 0x7f800001, 0xffc00001
    };
    for (size_t i = 0; i < sizeof(edges)/sizeof(edges[0]); i++) {
        float x = u2f(edges[i]);
        float y = tanhf(x);
        printf("  x=0x%08x (%g) -> tanhf=0x%08x (%g)\n", edges[i], x, f2u(y), y);
    }
    return 0;
}
