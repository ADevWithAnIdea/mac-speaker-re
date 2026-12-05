
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

/* External symbols from our own read-only stages/stage10a_lsm_poff.c (compiled into libstage10a.dylib) */
typedef struct {
    float b0, b1, b2, a1, a2;
    float s1, s2;
    float M[8][8];
    float K1[8], K2[8];
    float S1_8[8], S2_8[8];
    float S1_4[4], S2_4[4];
} LsmBiquad;

/* Check exact struct layout from stage10a_lsm_poff.c instead of guessing — use opaque 1024-byte buffer! */
extern void lsm_biquad_init(void *q, float b0, float b1, float b2, float a1, float a2);
extern void lsm_biquad_process_block(void *q, const float *in, float *out, size_t n);

static inline float eval_bspline(const float knots[11], float pk) {
    float db = (pk > 1e-5f) ? (20.0f * log10f(pk)) : -100.0f;
    if (db < -100.0f) db = -100.0f;
    if (db > 20.0f) db = 20.0f;
    float t = (db + 100.0f) / 12.0f;
    int k = (int)floorf(t);
    if (k >= 10) k = 9;
    float u = t - (float)k;
    int i0 = k - 1; if (i0 < 0) i0 = 0;
    int i1 = k;
    int i2 = k + 1;
    int i3 = k + 2; if (i3 > 10) i3 = 10;
    float om = 1.0f - u;
    float B0 = (om * om * om) * (1.0f / 6.0f);
    float B1 = (3.0f * u * u * u - 6.0f * u * u + 4.0f) * (1.0f / 6.0f);
    float B2 = (-3.0f * u * u * u + 3.0f * u * u + 3.0f * u + 1.0f) * (1.0f / 6.0f);
    float B3 = (u * u * u) * (1.0f / 6.0f);
    return B0 * knots[i0] + B1 * knots[i1] + B2 * knots[i2] + B3 * knots[i3];
}

void run_wire_vec(int band_idx, double thresh, double ratio, double gr, double mk_db, double rt_ms,
                  int use_vdsp_fir, int chunk_size, int use_f64_rel,
                  const float *in2, float *out2, size_t n) {
    const double fs = 48000.0;
    const int strides[4] = {1, 2, 4, 4};
    const int holds[4]   = {480, 384, 96, 48};
    int s = strides[band_idx];
    int H = holds[band_idx] / s + 1;
    float knots[11];
    double slope = 1.0 - 1.0 / ratio;
    double mk_lin = pow(10.0, mk_db / 20.0);
    for (int j = 0; j < 11; j++) {
        double x = -100.0 + 12.0 * j;
        double gdb = (x > thresh) ? fmax(gr, -slope * (x - thresh)) : 0.0;
        knots[j] = (float)(pow(10.0, gdb / 20.0) * mk_lin);
    }
    double tau = (rt_ms > 0.0) ? ((rt_ms * 0.001 * fs) / (double)s) : 0.0;
    double d_alpha = (rt_ms > 0.0) ? exp(-1.0 / tau) : 0.0;
    float f_beta = (rt_ms > 0.0) ? (float)(-expm1(-1.0 / tau)) : 1.0f;

    float w48[48];
    double sw = 0.0, wtmp[48];
    for (int i = 0; i < 48; i++) { wtmp[i] = sin(M_PI * (i + 1) / 49.0); sw += wtmp[i]; }
    for (int i = 0; i < 48; i++) w48[i] = (float)(wtmp[i] / sw);
    float w48_rev[48];
    for (int i = 0; i < 48; i++) w48_rev[i] = w48[47 - i];

    double k50 = tan(M_PI * 50.0 / fs);
    float b0_50 = (float)(k50 / (1.0 + k50));
    float a1_50 = (float)((k50 - 1.0) / (1.0 + k50));
    __attribute__((aligned(16))) char bq50[2048];
    lsm_biquad_init(bq50, b0_50, b0_50, 0.0f, a1_50, 0.0f);

    float *pk_ring = (float *)calloc((size_t)H, sizeof(float));
    int ring_pos = 0;
    double d_g_rel = 1.0;
    float g_rel = 1.0f, g_rel_prev = 1.0f;

    /* FIR delay buffer: 47 history + chunk_size */
    float *g_in_buf = (float *)malloc((size_t)(47 + chunk_size) * sizeof(float));
    float *gf_buf   = (float *)malloc((size_t)chunk_size * sizeof(float));
    float *gs_buf   = (float *)malloc((size_t)chunk_size * sizeof(float));
    for (int i = 0; i < 47; i++) g_in_buf[i] = 1.0f;

    for (size_t off = 0; off < n; off += (size_t)chunk_size) {
        size_t len = (off + (size_t)chunk_size <= n) ? (size_t)chunk_size : (n - off);
        for (size_t i = 0; i < len; i++) {
            size_t gi = off + i;
            int sub = (int)(gi % (size_t)s);
            if (sub == 0) {
                float pk = fmaxf(fabsf(in2[2*gi]), fabsf(in2[2*gi+1]));
                pk_ring[ring_pos] = pk;
                ring_pos = (ring_pos + 1 == H) ? 0 : ring_pos + 1;
                float mpk = 0.0f;
                for (int j = 0; j < H; j++) if (pk_ring[j] > mpk) mpk = pk_ring[j];
                float gt = eval_bspline(knots, mpk);
                g_rel_prev = g_rel;
                if (gt < g_rel) {
                    g_rel = gt;
                    d_g_rel = gt;
                } else if (rt_ms <= 0.0) {
                    g_rel = gt;
                    d_g_rel = gt;
                } else if (use_f64_rel) {
                    d_g_rel = d_alpha * d_g_rel + (1.0 - d_alpha) * (double)gt;
                    g_rel = (float)d_g_rel;
                } else {
                    g_rel = g_rel + f_beta * (gt - g_rel);
                }
            }
            float frac = (float)(sub + 1) / (float)s;
            g_in_buf[47 + i] = g_rel_prev + frac * (g_rel - g_rel_prev);
        }
        if (use_vdsp_fir) {
            /* vDSP_conv correlates g_in_buf[0..47+len-1] with w48_rev[0..47] */
            vDSP_conv(g_in_buf, 1, w48_rev, 1, gf_buf, 1, len, 48);
        } else {
            for (size_t i = 0; i < len; i++) {
                float acc = 0.0f;
                for (int k = 0; k < 48; k++) acc += w48[k] * g_in_buf[47 + i - k];
                gf_buf[i] = acc;
            }
        }
        memmove(g_in_buf, g_in_buf + len, 47 * sizeof(float));
        lsm_biquad_process_block(bq50, gf_buf, gs_buf, len);
        for (size_t i = 0; i < len; i++) {
            float gf = gf_buf[i], gs = gs_buf[i];
            float g_out = (gf < gs && gs > 1e-20f) ? (gf + (gf/gs)*(gf/gs)*(gs - gf)) : gs;
            out2[2*(off+i)]   = in2[2*(off+i)]   * g_out;
            out2[2*(off+i)+1] = in2[2*(off+i)+1] * g_out;
        }
    }
    free(pk_ring); free(g_in_buf); free(gf_buf); free(gs_buf);
}
