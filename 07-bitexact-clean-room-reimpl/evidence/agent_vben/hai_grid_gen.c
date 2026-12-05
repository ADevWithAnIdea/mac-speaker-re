
#include <stdint.h>
#include <string.h>
#include <math.h>
static inline uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
static void run_bs1(const float *sos20, const float *x, float *y, int n) {
    float b0a[1024], b1a[1024];
    const float *src = x;
    for (int s = 0; s < 4; s++) {
        float *dst = (s == 3) ? y : ((s & 1) ? b1a : b0a);
        float b0 = sos20[s*5+0], b1 = sos20[s*5+1], b2 = sos20[s*5+2];
        float a1 = sos20[s*5+3], a2 = sos20[s*5+4];
        float z1 = 0.0f, z2 = 0.0f;
        for (int i = 0; i < n; i++) {
            float xi = src[i];
            float yi = fmaf(b0, xi, z1);
            z1 = fmaf(-a1, yi, fmaf(b1, xi, z2));
            z2 = fmaf(-a2, yi, b2 * xi);
            dst[i] = yi;
        }
        src = dst;
    }
}
void grid_gen(const float *base20, int gpos, int p1, int p2, int p3, int post6,
              const float *up, const float *ora, int n, int r,
              double *best_snr, int *best_ex, int *bd) {
    double se = 0.0;
    for (int i = 0; i < n; i++) se += (double)ora[i] * (double)ora[i];
    double be = 1e300; int bex = -1;
    float sos[20], y[1024];
    uint32_t ug = f2u(base20[gpos*5+0]);
    uint32_t u1 = f2u(base20[p1*5+1]), u2 = f2u(base20[p2*5+1]), u3 = f2u(base20[p3*5+1]);
    int is_1st = (base20[gpos*5+2] == 0.0f);
    for (int dg = -r; dg <= r; dg++) {
        for (int d1 = -r; d1 <= r; d1++) {
            for (int d2 = -r; d2 <= r; d2++) {
                for (int d3 = -r; d3 <= r; d3++) {
                    memcpy(sos, base20, sizeof(sos));
                    float g = u2f(ug + (uint32_t)dg);
                    sos[gpos*5+0] = g;
                    if (is_1st) sos[gpos*5+1] = g;
                    else sos[gpos*5+2] = g;
                    sos[p1*5+1] = u2f(u1 + (uint32_t)d1);
                    sos[p2*5+1] = u2f(u2 + (uint32_t)d2);
                    sos[p3*5+1] = u2f(u3 + (uint32_t)d3);
                    run_bs1(sos, up, y, n);
                    if (post6) for (int i = 0; i < n; i++) y[i] *= 6.0f;
                    double err = 0.0; int ex = 0;
                    for (int i = 0; i < n; i++) {
                        double d = (double)y[i] - (double)ora[i];
                        err += d * d;
                        if (f2u(y[i]) == f2u(ora[i])) ex++;
                    }
                    if (err < be) { be = err; bex = ex; bd[0]=dg; bd[1]=d1; bd[2]=d2; bd[3]=d3; }
                }
            }
        }
    }
    *best_snr = (be == 0.0) ? 999.0 : 10.0 * log10(se / be);
    *best_ex = bex;
}
