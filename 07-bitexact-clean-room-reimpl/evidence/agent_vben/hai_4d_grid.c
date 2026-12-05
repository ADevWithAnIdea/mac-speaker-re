
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <Accelerate/Accelerate.h>

static inline uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

// Fast scalar TDF-II (exact bs=1 vDSP_biquadm) for 4 sections
static void run_bs1_4sec(const float *sos20, const float *x, float *y, int n) {
    float buf0[2048], buf1[2048];
    const float *src = x;
    for (int s = 0; s < 4; s++) {
        float *dst = (s == 3) ? y : ((s & 1) ? buf1 : buf0);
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

// 4D grid search over (d_g, d_b1_s1, d_b1_s2, d_b1_s3) in [-r, +r]^4
// Returns best MSE and exact match count on N samples!
void grid_4d_bs1(
    const float *base_sos20, // ordered as [secA, secB, secC, secD]
    int idx_s0, int idx_s1, int idx_s2, int idx_s3,
    int post6,
    const float *up, const float *ora, int n,
    int r_g, int r_b,
    double *out_best_snr, int *out_best_exact, int *out_best_d // [4]
) {
    double sig_e = 0.0;
    for (int i = 0; i < n; i++) sig_e += (double)ora[i] * (double)ora[i];

    double best_err = 1e300;
    int best_ex = -1;
    int bd[4] = {0, 0, 0, 0};

    float sos[20];
    float y[2048];
    uint32_t u_g  = f2u(base_sos20[idx_s0 * 5 + 0]);
    uint32_t u_b1 = f2u(base_sos20[idx_s1 * 5 + 1]);
    uint32_t u_b2 = f2u(base_sos20[idx_s2 * 5 + 1]);
    uint32_t u_b3 = f2u(base_sos20[idx_s3 * 5 + 1]);

    for (int dg = -r_g; dg <= r_g; dg++) {
        for (int d1 = -r_b; d1 <= r_b; d1++) {
            for (int d2 = -r_b; d2 <= r_b; d2++) {
                for (int d3 = -r_b; d3 <= r_b; d3++) {
                    memcpy(sos, base_sos20, sizeof(sos));
                    float g = u2f(u_g + (uint32_t)dg);
                    sos[idx_s0 * 5 + 0] = g;
                    sos[idx_s0 * 5 + 1] = g;
                    sos[idx_s1 * 5 + 1] = u2f(u_b1 + (uint32_t)d1);
                    sos[idx_s2 * 5 + 1] = u2f(u_b2 + (uint32_t)d2);
                    sos[idx_s3 * 5 + 1] = u2f(u_b3 + (uint32_t)d3);

                    run_bs1_4sec(sos, up, y, n);
                    if (post6) {
                        for (int i = 0; i < n; i++) y[i] *= 6.0f;
                    }
                    double err = 0.0;
                    int ex = 0;
                    for (int i = 0; i < n; i++) {
                        double d = (double)y[i] - (double)ora[i];
                        err += d * d;
                        if (f2u(y[i]) == f2u(ora[i])) ex++;
                    }
                    if (err < best_err) {
                        best_err = err;
                        best_ex = ex;
                        bd[0] = dg; bd[1] = d1; bd[2] = d2; bd[3] = d3;
                    }
                }
            }
        }
    }
    *out_best_snr = (best_err == 0.0) ? 999.0 : 10.0 * log10(sig_e / best_err);
    *out_best_exact = best_ex;
    for (int k = 0; k < 4; k++) out_best_d[k] = bd[k];
}
