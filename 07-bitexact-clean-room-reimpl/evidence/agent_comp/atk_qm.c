
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#pragma STDC FP_CONTRACT OFF
static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
void check_qm(const float *gf, const float *gs, const float *g_ref, int N) {
    for (int qm = 0; qm < 14; qm++) {
        int d1 = 0, d2 = 0, d3 = 0, mx = 0;
        for (int i = 2048; i < N; i++) {
            float f = gf[i], s = gs[i], g;
            if (f < s) {
                float r = f / s, r2 = r * r;
                if (qm == 0) g = fmaf(r2, s - f, f);
                else if (qm == 1) g = f + r2 * (s - f);
                else if (qm == 2) g = (1.0f - r2) * f + r2 * s;
                else if (qm == 3) g = fmaf(r2, s, (1.0f - r2) * f);
                else if (qm == 4) g = fmaf(1.0f - r2, f, r2 * s);
                else if (qm == 5) g = s - (1.0f - r2) * (s - f);
                else if (qm == 6) g = fmaf(-(1.0f - r2), s - f, s);
                else if (qm == 7) g = fmaf(r2, s, fmaf(-r2, f, f));
                else if (qm == 8) { float q = f * (1.0f / s); float q2 = q * q; g = fmaf(q2, s - f, f); }
                else if (qm == 9) { float q = f * (1.0f / s); float q2 = q * q; g = (1.0f - q2) * f + q2 * s; }
                else if (qm == 10) { float q = f / s; float q2 = q * q; g = q2 * s + (1.0f - q2) * f; }
                else if (qm == 11) { float q = (f * f) / (s * s); g = (1.0f - q) * f + q * s; }
                else if (qm == 12) { float q = (f * f) / (s * s); g = fmaf(q, s, (1.0f - q) * f); }
                else { float q = (f * f) / s; g = fmaf(q, 1.0f - f / s, f); } // f + (f^2/s) - (f^3/s^2)
            } else g = s;
            int du = (int)(f2u(g) - f2u(g_ref[i]));
            if (du != 0) {
                int ad = du < 0 ? -du : du;
                if (ad > mx) mx = ad;
                if (i < 2096) d1++;
                else if (i < 3500) d2++;
                else d3++;
            }
        }
        printf("qm=%2d: total=%4d [fir=%3d, decay=%4d, tail=%4d] max_ulp=%d\n", qm, d1+d2+d3, d1, d2, d3, mx);
    }
    // Print first 15 diffs of qm=2
    printf("\nFirst 15 diffs for qm=2:\n");
    int shown = 0;
    for (int i = 2048; i < N && shown < 15; i++) {
        float f = gf[i], s = gs[i];
        float r = f / s, r2 = r * r;
        float g = (f < s) ? ((1.0f - r2) * f + r2 * s) : s;
        int du = (int)(f2u(g) - f2u(g_ref[i]));
        if (du != 0) {
            printf("  i=%4d f=%.8f s=%.8f g_ref=%.8f g=%.8f du=%+d\n", i, f, s, g_ref[i], g, du);
            shown++;
        }
    }
}
