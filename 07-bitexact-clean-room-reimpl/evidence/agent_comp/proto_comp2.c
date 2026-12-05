#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#pragma STDC FP_CONTRACT OFF

typedef struct {
    float b0, b1, b2, a1, a2;
    float z1, z2;
} Bq;

static inline float bq_step(Bq *q, float x) {
    float y = fmaf(q->b0, x, q->z1);
    q->z1 = fmaf(-q->a1, y, fmaf(q->b1, x, q->z2));
    q->z2 = fmaf(-q->a2, y, q->b2 * x);
    return y;
}

static void bq_process(Bq *q, const float *x, float *y, size_t n) {
    float b0 = q->b0, b1 = q->b1, b2 = q->b2, a1 = q->a1, a2 = q->a2;
    float z1 = q->z1, z2 = q->z2;
    for (size_t i = 0; i < n; i++) {
        float xi = x[i];
        float yi = fmaf(b0, xi, z1);
        z1 = fmaf(-a1, yi, fmaf(b1, xi, z2));
        z2 = fmaf(-a2, yi, b2 * xi);
        y[i] = yi;
    }
    q->z1 = z1; q->z2 = z2;
}

/* Single-band dynamics test kernel (for testing wire and 4-band) */
typedef struct {
    int stride;
    int hold_dec;
    float bw_gain;
    float knots[11]; /* linear hard-knee gain * makeup at -100, -88, ..., +20 dB */
    float alpha_rel; /* release coeff at decimated rate */
    float w48[48];
    float b0_50, a1_50;
    /* state */
    float *pk_ring;
    int ring_pos;
    float g_rel;
    float g_rel_prev;
    float fir_hist[48];
    int fir_pos;
    float z50;
    /* optional peaking EQs for overshoot comp (up to 2 per channel) */
    int n_ovs;
    Bq ovs_bq[2][2]; /* [ch][idx] */
    int use_sat;
    int sat_after_comp;
} BandDyn;

static void make_peaking_rbj(Bq *q, double f0, double Qp, double G, double fs) {
    /* |H(ju)|^2 = ((u0^2-u^2)^2 + (G*u*u0/Qp)^2) / ((u0^2-u^2)^2 + (u*u0/Qp)^2)
     * Analog: H(s) = (s^2 + s*(w0*G/Qp) + w0^2) / (s^2 + s*(w0/Qp) + w0^2)
     * Bilinear with prewarping k = tan(pi*f0/fs):
     *   num = k^2 + k*G/Qp + 1, 2*(k^2-1), k^2 - k*G/Qp + 1
     *   den = k^2 + k/Qp + 1,   2*(k^2-1), k^2 - k/Qp + 1
     */
    double k = tan(M_PI * f0 / fs);
    double k2 = k * k;
    double a0 = 1.0 + k / Qp + k2;
    q->b0 = (float)((1.0 + k * G / Qp + k2) / a0);
    q->b1 = (float)((2.0 * (k2 - 1.0)) / a0);
    q->b2 = (float)((1.0 - k * G / Qp + k2) / a0);
    q->a1 = (float)((2.0 * (k2 - 1.0)) / a0);
    q->a2 = (float)((1.0 - k / Qp + k2) / a0);
    q->z1 = 0.0f; q->z2 = 0.0f;
}

static void band_init(BandDyn *bd, int band_idx, double thresh, double ratio, double gr, double mk_db,
                      double rt_ms, double bw_gain, int use_ovs, double f_lo_ovs, double f_hi_ovs,
                      int use_sat, int sat_after_comp, double fs) {
    memset(bd, 0, sizeof(*bd));
    const int strides[4] = {1, 2, 4, 4};
    const int holds[4]   = {480, 384, 96, 48};
    bd->stride = strides[band_idx];
    bd->hold_dec = holds[band_idx] / bd->stride + 1;
    bd->bw_gain = (float)bw_gain;
    double slope = 1.0 - 1.0 / ratio;
    double mk_lin = pow(10.0, mk_db / 20.0);
    for (int j = 0; j < 11; j++) {
        double x = -100.0 + 12.0 * j;
        double gdb = 0.0;
        if (x > thresh) {
            gdb = -slope * (x - thresh);
            if (gdb < gr) gdb = gr;
        }
        bd->knots[j] = (float)(pow(10.0, gdb / 20.0) * mk_lin);
    }
    if (rt_ms <= 0.0) {
        bd->alpha_rel = 0.0f;
    } else {
        double tau_dec = (rt_ms * 0.001 * fs) / (double)bd->stride;
        bd->alpha_rel = (float)exp(-1.0 / tau_dec);
    }
    double sw = 0.0;
    double wtmp[48];
    for (int i = 0; i < 48; i++) {
        wtmp[i] = sin(M_PI * (i + 1) / 49.0);
        sw += wtmp[i];
    }
    for (int i = 0; i < 48; i++) bd->w48[i] = (float)(wtmp[i] / sw);
    double k50 = tan(M_PI * 50.0 / fs);
    bd->b0_50 = (float)(k50 / (1.0 + k50));
    bd->a1_50 = (float)((k50 - 1.0) / (1.0 + k50));

    bd->pk_ring = (float *)calloc((size_t)bd->hold_dec, sizeof(float));
    bd->ring_pos = 0;
    bd->g_rel = 1.0f;
    bd->g_rel_prev = 1.0f;
    for (int i = 0; i < 48; i++) bd->fir_hist[i] = 1.0f;
    bd->fir_pos = 0;
    bd->z50 = 0.0f;

    bd->n_ovs = 0;
    if (use_ovs) {
        if (f_lo_ovs > 0.0) {
            make_peaking_rbj(&bd->ovs_bq[0][bd->n_ovs], f_lo_ovs / 0.80377, 1.19002, 1.49277, fs);
            make_peaking_rbj(&bd->ovs_bq[1][bd->n_ovs], f_lo_ovs / 0.80377, 1.19002, 1.49277, fs);
            bd->n_ovs++;
        }
        if (f_hi_ovs > 0.0) {
            make_peaking_rbj(&bd->ovs_bq[0][bd->n_ovs], f_hi_ovs * 0.80377, 1.19002, 1.49277, fs);
            make_peaking_rbj(&bd->ovs_bq[1][bd->n_ovs], f_hi_ovs * 0.80377, 1.19002, 1.49277, fs);
            bd->n_ovs++;
        }
    }
    bd->use_sat = use_sat;
    bd->sat_after_comp = sat_after_comp;
}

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

static inline float sat_f1(float x) {
    const float c1 = 1.0117267370223999f; /* 0x3f818043 */
    const float c3 = 0.15342140197753906f; /* 0x3e1d1a80 */
    return x * (c1 - c3 * (x * x));
}

static void band_process_stereo(BandDyn *bd, float *xL, float *xR, size_t n) {
    const int s = bd->stride;
    const int H = bd->hold_dec;
    for (size_t i = 0; i < n; i++) {
        float dL = xL[i], dR = xR[i];
        if (bd->use_sat && !bd->sat_after_comp) {
            xL[i] = sat_f1(xL[i]);
            xR[i] = sat_f1(xR[i]);
            dL = xL[i]; dR = xR[i];
        }
        for (int e = 0; e < bd->n_ovs; e++) {
            dL = bq_step(&bd->ovs_bq[0][e], dL);
            dR = bq_step(&bd->ovs_bq[1][e], dR);
        }
        int sub = (int)(i % (size_t)s);
        if (sub == 0) {
            float pk = fabsf(dL);
            float pr = fabsf(dR);
            if (pr > pk) pk = pr;
            bd->pk_ring[bd->ring_pos] = pk;
            bd->ring_pos++;
            if (bd->ring_pos == H) bd->ring_pos = 0;
            float mpk = 0.0f;
            for (int j = 0; j < H; j++) {
                if (bd->pk_ring[j] > mpk) mpk = bd->pk_ring[j];
            }
            float gt = eval_bspline(bd->knots, mpk * bd->bw_gain);
            bd->g_rel_prev = bd->g_rel;
            if (gt < bd->g_rel) {
                bd->g_rel = gt;
            } else {
                bd->g_rel = bd->alpha_rel * bd->g_rel + (1.0f - bd->alpha_rel) * gt;
            }
        }
        /* Linear interp from g_rel_prev to g_rel over s samples (sub = 0..s-1 -> frac = (sub+1)/s) */
        float frac = (float)(sub + 1) / (float)s;
        float g_in = bd->g_rel_prev + frac * (bd->g_rel - bd->g_rel_prev);

        bd->fir_hist[bd->fir_pos] = g_in;
        float gf = 0.0f;
        int idx = bd->fir_pos;
        for (int k = 0; k < 48; k++) {
            gf += bd->w48[k] * bd->fir_hist[idx];
            idx = (idx == 0) ? 47 : (idx - 1);
        }
        bd->fir_pos++;
        if (bd->fir_pos == 48) bd->fir_pos = 0;

        float gs = fmaf(bd->b0_50, gf, bd->z50);
        bd->z50 = fmaf(-bd->a1_50, gs, bd->b0_50 * gf);

        float g_out;
        if (gf < gs && gs > 1e-20f) {
            float r = gf / gs;
            g_out = gf + (r * r) * (gs - gf);
        } else {
            g_out = gs;
        }
        xL[i] *= g_out;
        xR[i] *= g_out;
        if (bd->use_sat && bd->sat_after_comp) {
            xL[i] = sat_f1(xL[i]);
            xR[i] = sat_f1(xR[i]);
        }
    }
}

void run_wire_band(int band_idx, double thresh, double ratio, double gr, double mk_db, double rt_ms,
                   int use_sat, int sat_after_comp,
                   const float *in2, float *out2, size_t n) {
    BandDyn bd;
    band_init(&bd, band_idx, thresh, ratio, gr, mk_db, rt_ms, 1.0, 0, 0, 0, use_sat, sat_after_comp, 48000.0);
    float *xL = (float *)malloc(n * sizeof(float));
    float *xR = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) { xL[i] = in2[2*i]; xR[i] = in2[2*i+1]; }
    band_process_stereo(&bd, xL, xR, n);
    for (size_t i = 0; i < n; i++) { out2[2*i] = xL[i]; out2[2*i+1] = xR[i]; }
    free(bd.pk_ring); free(xL); free(xR);
}

static Bq make_xover_bq(uint32_t b0_hex, int sign_b1, uint32_t a1_hex, uint32_t a2_hex, float gain) {
    union { uint32_t u; float f; } u0 = {b0_hex}, u1 = {a1_hex}, u2 = {a2_hex};
    Bq q;
    q.b0 = u0.f * gain;
    q.b1 = (sign_b1 * 2.0f * u0.f) * gain;
    q.b2 = u0.f * gain;
    q.a1 = u1.f;
    q.a2 = u2.f;
    q.z1 = 0.0f; q.z2 = 0.0f;
    return q;
}

static Bq make_ap_bq(uint32_t a1_hex, uint32_t a2_hex) {
    union { uint32_t u; float f; } u1 = {a1_hex}, u2 = {a2_hex};
    Bq q;
    q.b0 = u2.f; q.b1 = u1.f; q.b2 = 1.0f;
    q.a1 = u1.f; q.a2 = u2.f;
    q.z1 = 0.0f; q.z2 = 0.0f;
    return q;
}

void run_4band_aid37(int use_bwc, int use_ovs, int use_sat, int sat_after_comp,
                     const float *in2, float *out2, size_t n) {
    const double fs = 48000.0;
    const double f0 = 200.00006103515625;
    const double f1 = 1102.7935791015625;
    const double f2 = 7982.1142578125;
    float in_g  = (float)pow(10.0, -10.0 / 20.0);
    float out_g = (float)pow(10.0,  14.5 / 20.0);
    float bg[4] = {
        (float)pow(10.0,  0.0 / 20.0),
        (float)pow(10.0, -0.5 / 20.0),
        (float)pow(10.0, -0.20000000298023224 / 20.0),
        (float)pow(10.0, -1.5 / 20.0),
    };
    double bwc[4] = {
        use_bwc ? (100.0 / f0) : 1.0,
        use_bwc ? (900.0 / (f1 - f0)) : 1.0,
        use_bwc ? (9000.0 / (f2 - f1)) : 1.0,
        use_bwc ? (10000.0 / (20000.0 - f2)) : 1.0,
    };
    BandDyn bd[4];
    band_init(&bd[0], 0, -34.837528228759766, 4.5,               -20.546785354614258, 2.200002670288086,  50.0, bwc[0], use_ovs, 0.0, f0,  use_sat, sat_after_comp, fs);
    band_init(&bd[1], 1, -24.99478530883789,  4.699999809265137, -20.54106330871582,  2.049999237060547,  50.0, bwc[1], use_ovs, f0,  f1,  use_sat, sat_after_comp, fs);
    band_init(&bd[2], 2, -19.35447883605957,  3.299999952316284, -19.826005935668945, 0.6999993324279785, 50.0, bwc[2], use_ovs, f1,  f2,  use_sat, sat_after_comp, fs);
    band_init(&bd[3], 3, -28.391326904296875, 2.299999952316284, -17.725563049316406, 0.0,                50.0, bwc[3], use_ovs, f2,  0.0, use_sat, sat_after_comp, fs);

    float *x[2], *lo[2], *hi[2], *b[4][2], *r[4][2], *s01[2], *s23[2];
    for (int c = 0; c < 2; c++) {
        x[c] = (float *)malloc(n * sizeof(float));
        lo[c] = (float *)malloc(n * sizeof(float));
        hi[c] = (float *)malloc(n * sizeof(float));
        s01[c] = (float *)malloc(n * sizeof(float));
        s23[c] = (float *)malloc(n * sizeof(float));
        for (int k = 0; k < 4; k++) {
            b[k][c] = (float *)malloc(n * sizeof(float));
            r[k][c] = (float *)malloc(n * sizeof(float));
        }
        for (size_t i = 0; i < n; i++) x[c][i] = in2[2*i + c] * in_g;
    }

    for (int c = 0; c < 2; c++) {
        Bq lp1 = make_xover_bq(0x3b9aad80, +1, 0xbfe5f26e, 0x3f50ba49, 1.0f);
        Bq hp1 = make_xover_bq(0x3f6727c9, -1, 0xbfe5f26e, 0x3f50ba49, 1.0f);
        Bq lp0 = make_xover_bq(0x39306800, +1, 0xbffb42ee, 0x3f76b1f6, bg[0]);
        Bq hp0 = make_xover_bq(0x3f7b4df3, -1, 0xbffb42ee, 0x3f76b1f6, bg[1]);
        Bq lp2 = make_xover_bq(0x3e1e35d2, +1, 0xbf1f7f6a, 0x3e76d4ed, bg[2]);
        Bq hp2 = make_xover_bq(0x3eee9a52, -1, 0xbf1f7f6a, 0x3e76d4ed, bg[3]);
        bq_process(&lp1, x[c], lo[c], n);
        bq_process(&hp1, x[c], hi[c], n);
        bq_process(&lp0, lo[c], b[0][c], n);
        bq_process(&hp0, lo[c], b[1][c], n);
        bq_process(&lp2, hi[c], b[2][c], n);
        bq_process(&hp2, hi[c], b[3][c], n);
    }

    for (int k = 0; k < 4; k++) {
        band_process_stereo(&bd[k], b[k][0], b[k][1], n);
    }

    for (int c = 0; c < 2; c++) {
        Bq lp0 = make_xover_bq(0x39306800, +1, 0xbffb42ee, 0x3f76b1f6, 1.0f);
        Bq hp0 = make_xover_bq(0x3f7b4df3, -1, 0xbffb42ee, 0x3f76b1f6, 1.0f);
        Bq lp2 = make_xover_bq(0x3e1e35d2, +1, 0xbf1f7f6a, 0x3e76d4ed, 1.0f);
        Bq hp2 = make_xover_bq(0x3eee9a52, -1, 0xbf1f7f6a, 0x3e76d4ed, 1.0f);
        Bq lp1 = make_xover_bq(0x3b9aad80, +1, 0xbfe5f26e, 0x3f50ba49, 1.0f);
        Bq hp1 = make_xover_bq(0x3f6727c9, -1, 0xbfe5f26e, 0x3f50ba49, 1.0f);
        Bq ap0 = make_ap_bq(0xbffb42ee, 0x3f76b1f6);
        Bq ap2 = make_ap_bq(0xbf1f7f6a, 0x3e76d4ed);
        bq_process(&lp0, b[0][c], r[0][c], n);
        bq_process(&hp0, b[1][c], r[1][c], n);
        bq_process(&lp2, b[2][c], r[2][c], n);
        bq_process(&hp2, b[3][c], r[3][c], n);
        for (size_t i = 0; i < n; i++) {
            s01[c][i] = r[0][c][i] + r[1][c][i];
            s23[c][i] = r[2][c][i] + r[3][c][i];
        }
        bq_process(&lp1, s01[c], s01[c], n);
        bq_process(&ap2, s01[c], s01[c], n);
        bq_process(&hp1, s23[c], s23[c], n);
        bq_process(&ap0, s23[c], s23[c], n);
        for (size_t i = 0; i < n; i++) {
            out2[2*i + c] = (s01[c][i] + s23[c][i]) * out_g;
        }
    }

    for (int k = 0; k < 4; k++) free(bd[k].pk_ring);
    for (int c = 0; c < 2; c++) {
        free(x[c]); free(lo[c]); free(hi[c]); free(s01[c]); free(s23[c]);
        for (int k = 0; k < 4; k++) { free(b[k][c]); free(r[k][c]); }
    }
}
