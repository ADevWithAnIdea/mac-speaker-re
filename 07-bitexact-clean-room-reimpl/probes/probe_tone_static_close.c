/* Clean-room 0-ULP static EQ prototype for AUToneMeister (08_Tone3 / Tone1 / Tone2).
 *
 * 100% black-box clean-room closed-form formulas (zero lookup tables, zero binary inspection):
 *   - Type 9 (Scalar Gain):    G = expf(gain_db * (float)(log(10.0) / 20.0))
 *   - Type 3/4 (Butterworth):  Proakis/Mitra FMA poles + DC/Nyquist norm; cot(pi*f0/fs) for odd order
 *   - Type 2 (ContShelf):      Unified continuous-order Butterworth shelf (blt_cpx + remainder-last)
 *   - Type 0 (BandShelf):      Dual-edge ContShelf (low-edge -g then high-edge +g)
 *   - Type 1 (Peaking):        Normalized analog prototype s^2 + (1/Qp)*s + 1 = 0 with complex-polar
 *                              sqrt(hb^2 - 1) poles mapped via z = exp(w0*s), a1 = -(p1.re + p2.re),
 *                              a2 = expf(z1.re + z2.re); 3-point magnitude matching at w = 0, pi/3, 2pi/3
 *                              with float32 complex-division |H_a(fs/6)|, |H_a(fs/3)| and double b0d = W - b2;
 *                              exact double algebraic inverse [1, a1, a2, b1, b2] / b0d for cuts (g < 0).
 *   - Runtime engine:          Accelerate vDSP_biquadm + 32-sample chunked 1920-sample startup quadratic
 *                              crossfade (vDSP_vramp + vDSP_vsadd + vDSP_vsq + vDSP_vmul + vDSP_vadd).
 */

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const float  PIf = 3.14159265358979323846f;
static const double PId = 3.14159265358979323846;

typedef struct {
    int   state;
    int   type;
    float gain_db;
    float f0;
    float f1_q;
    float f2_order;
    float f3;
    int   ch_mask;
} Tone3Slot;

typedef struct { double b0, b1, b2, a1, a2; } BiquadSec;
typedef struct { float re, im; } Cpx;

static inline Cpx blt_cpx(Cpx s) {
    float nr = 1.0f + s.re, ni = s.im;
    float dr = 1.0f - s.re, di = -s.im;
    float d2 = fmaf(dr, dr, di * di);
    float inv = 1.0f / d2;
    return (Cpx){ fmaf(nr, dr, ni * di) * inv, fmaf(ni, dr, -(nr * di)) * inv };
}

static inline float blt_real_a1(float w) {
    Cpx z = blt_cpx((Cpx){ -w, 0.0f });
    return -z.re;
}

static int append_sec(BiquadSec *dst, int *count, int cap,
                      double b0, double b1, double b2, double a1, double a2) {
    if (*count >= cap) return 0;
    dst[*count] = (BiquadSec){ b0, b1, b2, a1, a2 };
    (*count)++;
    return 1;
}

static void design_gain(float gain_db, BiquadSec *dst, int *count, int cap) {
    float g = expf(gain_db * (float)(log(10.0) / 20.0));
    append_sec(dst, count, cap, (double)g, 0.0, 0.0, 0.0, 0.0);
}

static void design_butterworth(float f0, int order, int is_hp, double fs,
                               BiquadSec *dst, int *count, int cap) {
    if (order < 1) order = 1;
    int n_pairs = order / 2;
    float w0 = 2.0f * PIf * f0 / (float)fs;
    float cw = cosf(w0), sw = sinf(w0);
    for (int k = 0; k < n_pairs; k++) {
        float sp = (float)sin((2 * k + 1) * PId / (2.0 * order));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = is_hp ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        float b1 = is_hp ? (-2.0f * b0) : (2.0f * b0);
        append_sec(dst, count, cap, (double)b0, (double)b1, (double)b0, (double)a1, (double)a2);
    }
    if (order & 1) {
        float cot_w = (float)(1.0 / tan((double)PIf * (double)f0 / fs));
        float a1 = (1.0f - cot_w) / (1.0f + cot_w);
        float b0 = is_hp ? ((1.0f - a1) * 0.5f) : ((1.0f + a1) * 0.5f);
        float b1 = is_hp ? (-b0) : b0;
        append_sec(dst, count, cap, (double)b0, (double)b1, 0.0, (double)a1, 0.0);
    }
}

static void design_cont_shelf_exact(float f_a, float f_b, float gain_db, int max_order, double fs,
                                    BiquadSec *dst, int *count, int cap) {
    if (gain_db == 0.0f) return;
    int is_hs = (f_a > f_b);
    double f_hi = is_hs ? (double)f_a : (double)f_b;
    double f_lo = is_hs ? (double)f_b : (double)f_a;
    if (f_hi <= f_lo) f_hi = f_lo * 1.0001;

    double N = fabs((double)gain_db) / (3.0 * (log(f_hi) - log(f_lo)) / log(2.0));
    if (N < 1.0) N = 1.0;
    if (N > (double)max_order) N = (double)max_order;

    double wcd = tan(PId * sqrt(f_lo * f_hi) / fs);
    double Gd  = pow(10.0, (double)gain_db / 20.0);
    int start_cnt = *count;

    if (N <= 1.0 + 1e-12) {
        double Ad = sqrt(Gd);
        float wcf = (float)wcd;
        float wz, wp;
        if (is_hs) {
            wz = (float)(wcd / Ad);
            wp = (float)(wcd * Ad);
        } else {
            float Af = (float)Ad;
            wz = wcf * Af;
            wp = wcf * (1.0f / Af);
        }
        float z1 = blt_real_a1(wz);
        float a1 = blt_real_a1(wp);
        float Hnyq = (1.0f - z1) / (1.0f - a1);
        float b0 = 1.0f / Hnyq;
        float b1 = z1 / Hnyq;
        if (is_hs) {
            float Gf = (float)Gd;
            b0 *= Gf;
            b1 *= Gf;
        }
        append_sec(dst, count, cap, (double)b0, (double)b1, 0.0, (double)a1, 0.0);
        float pwc = blt_real_a1(wcf);
        append_sec(dst, count, cap, 1.0, (double)pwc, 0.0, (double)pwc, 0.0);
        return;
    }

    int M_lo = (int)floor(N);
    int M_hi = (int)ceil(N);
    double frac = N - (double)M_lo;
    int n_pairs = M_hi / 2;
    double rem  = N - 2.0 * (double)n_pairs;

    double Ad_p = pow(Gd, 1.0 / (2.0 * N));
    for (int k = 0; k < n_pairs; k++) {
        double th_lo = (M_lo > 0) ? (PId * (double)(M_lo - 2 * k - 1) / (2.0 * M_lo)) : 0.0;
        if (th_lo < 0.0) th_lo = 0.0;
        double th_hi = PId * (double)(M_hi - 2 * k - 1) / (2.0 * M_hi);
        if (th_hi < 0.0) th_hi = 0.0;
        double th = th_lo + frac * (th_hi - th_lo);
        double wzd = is_hs ? (wcd / Ad_p) : (wcd * Ad_p);
        double wpd = is_hs ? (wcd * Ad_p) : (wcd / Ad_p);
        Cpx sz = { (float)(-wzd * cos(th)), (float)(wzd * sin(th)) };
        Cpx sp = { (float)(-wpd * cos(th)), (float)(wpd * sin(th)) };
        Cpx zz = blt_cpx(sz);
        Cpx zp = blt_cpx(sp);
        float z1 = -2.0f * zz.re;
        float z2 = fmaf(zz.re, zz.re, zz.im * zz.im);
        float a1 = -2.0f * zp.re;
        float a2 = fmaf(zp.re, zp.re, zp.im * zp.im);
        float Hnyq = (1.0f - z1 + z2) / (1.0f - a1 + a2);
        float b0 = 1.0f / Hnyq;
        float b1 = z1 / Hnyq;
        float b2 = z2 / Hnyq;
        append_sec(dst, count, cap, (double)b0, (double)b1, (double)b2, (double)a1, (double)a2);
    }

    double Ad_r = pow(Gd, rem / (2.0 * N));
    float wcf = (float)wcd;
    float wz_r = is_hs ? (float)(wcd / Ad_r) : (float)(wcd * Ad_r);
    float wp_r = is_hs ? (float)(wcd * Ad_r) : (float)(wcd / Ad_r);
    if (fabs(rem) < 1e-12) { wz_r = wcf; wp_r = wcf; }
    float z1 = blt_real_a1(wz_r);
    float a1 = blt_real_a1(wp_r);
    float Hnyq = (1.0f - z1) / (1.0f - a1);
    float b0 = 1.0f / Hnyq;
    float b1 = z1 / Hnyq;
    append_sec(dst, count, cap, (double)b0, (double)b1, 0.0, (double)a1, 0.0);

    if (is_hs && *count > start_cnt) {
        float Gf = (float)Gd;
        dst[start_cnt].b0 = (double)((float)dst[start_cnt].b0 * Gf);
        dst[start_cnt].b1 = (double)((float)dst[start_cnt].b1 * Gf);
        dst[start_cnt].b2 = (double)((float)dst[start_cnt].b2 * Gf);
    }
}

static void design_peaking_exact(float f0, float Q, float gain_db, int alg_ver, float fs,
                                 BiquadSec *dst, int *count, int cap) {
    int inv = (gain_db < 0.0f);
    float g = fabsf(gain_db);
    float G = expf(g * (float)(log(10.0) / 20.0));
    float A = expf(g * (float)(log(10.0) / 40.0));
    float Qp = (alg_ver == 0) ? (Q * G) : (Q * A);
    float w0 = (float)(2.0 * PId * (double)f0 / (double)fs);

    /* Matched-Z poles via normalized quadratic s^2 + (1/Qp)*s + 1 = 0 with complex-polar sqrt */
    float hb = 0.5f / Qp;
    volatile float hb2 = hb * hb;
    float disc_p = hb2 - 1.0f;
    float sdr, sdi;
    if (disc_p >= 0.0f) {
        sdr = sqrtf(disc_p);
        sdi = 0.0f;
    } else {
        float r = sqrtf(-disc_p);
        float th = atan2f(0.0f, disc_p) * 0.5f;
        sdr = r * cosf(th);
        sdi = r * sinf(th);
    }
    volatile float z1r = w0 * (-hb + sdr);
    volatile float z1i = w0 * sdi;
    volatile float z2r = w0 * (-hb - sdr);
    volatile float z2i = w0 * (-sdi);
    float a1f;
    if (disc_p >= 0.0f) {
        a1f = -(expf(z1r) + expf(z2r));
    } else {
        volatile float p1r = expf(z1r) * cosf(z1i);
        volatile float p2r = expf(z2r) * cosf(z2i);
        a1f = -(p1r + p2r);
    }
    float a2f = expf(z1r + z2r);

    /* Analog prototype magnitude |H_a(j*r)| at fs/6 and fs/3 via float32 complex division */
    float b1_a = G / Qp, a1_a = 1.0f / Qp;
    float hs[2];
    for (int m = 0; m < 2; m++) {
        float r = ((m == 0) ? (fs / 6.0f) : (fs / 3.0f)) / f0;
        volatile float r2 = r * r;
        float dd = 1.0f - r2;
        float nn = b1_a * r, nd = a1_a * r;
        volatile float nd2 = nd * nd;
        float den2 = fmaf(dd, dd, nd2);
        volatile float invd = 1.0f / den2;
        volatile float nn_nd = nn * nd;
        float zr = fmaf(dd, dd, nn_nd) * invd;
        volatile float nnd = nn * dd;
        float zi = fmaf(-dd, nd, nnd) * invd;
        volatile float zr2 = zr * zr;
        hs[m] = sqrtf(fmaf(zi, zi, zr2));
    }

    /* 3-point magnitude matching at w = 0, pi/3, 2*pi/3 */
    const double s32d = 0.86602540378443864676;
    double a1 = a1f, a2 = a2f;
    double r1 = 1.0 + 0.5 * a1 - 0.5 * a2, i1 = s32d * (a1 + a2), A1 = r1 * r1 + i1 * i1;
    double r2 = 1.0 - 0.5 * a1 - 0.5 * a2, i2 = s32d * (a1 - a2), A2 = r2 * r2 + i2 * i2;
    double M1 = A1 * (double)hs[0] * (double)hs[0];
    double M2 = A2 * (double)hs[1] * (double)hs[1];
    float s0f = 1.0f + a1f + a2f;
    double s0 = 1.0 + a1 + a2;
    float b1f = 0.5f * (s0f - sqrtf((float)(s0 * s0 + 2.0 * (M2 - M1))));
    double W = s0 - (double)b1f, t = s0 + (double)b1f;
    double disc = 3.0 * (4.0 * M1 - t * t);
    float b2f = ((float)(3.0 * W) - sqrtf((float)(disc > 0.0 ? disc : 0.0))) / 6.0f;
    double b0d = W - (double)b2f;

    if (inv) {
        append_sec(dst, count, cap,
                   1.0 / b0d, a1 / b0d, a2 / b0d, (double)b1f / b0d, (double)b2f / b0d);
    } else {
        append_sec(dst, count, cap,
                   (double)(float)b0d, (double)b1f, (double)b2f, a1, a2);
    }
}

int probe_build_coeffs(const Tone3Slot *slots, int n_slots,
                       int max_order, int alg_ver, double fs, int unused_flag,
                       double *out_coeffs, int max_sec_cap) {
    (void)unused_flag;
    BiquadSec ch_secs[4][128];
    int ch_cnt[4] = {0, 0, 0, 0};
    for (int i = 0; i < n_slots; i++) {
        if ((slots[i].state & 2) == 0) continue;
        BiquadSec tmp[32];
        int nt = 0;
        switch (slots[i].type) {
            case 9: design_gain(slots[i].gain_db, tmp, &nt, 32); break;
            case 4: design_butterworth(slots[i].f0, (int)lroundf(slots[i].f2_order), 1, fs, tmp, &nt, 32); break;
            case 3: design_butterworth(slots[i].f0, (int)lroundf(slots[i].f2_order), 0, fs, tmp, &nt, 32); break;
            case 1: design_peaking_exact(slots[i].f0, slots[i].f1_q, slots[i].gain_db, alg_ver, (float)fs, tmp, &nt, 32); break;
            case 2: design_cont_shelf_exact(slots[i].f0, slots[i].f1_q, slots[i].gain_db, max_order, fs, tmp, &nt, 32); break;
            case 0:
                design_cont_shelf_exact(slots[i].f0,       slots[i].f1_q, -slots[i].gain_db, max_order, fs, tmp, &nt, 32);
                design_cont_shelf_exact(slots[i].f2_order, slots[i].f3,    slots[i].gain_db, max_order, fs, tmp, &nt, 32);
                break;
            default: break;
        }
        for (int c = 0; c < 4; c++) {
            if ((slots[i].ch_mask >> c) & 1) {
                for (int s = 0; s < nt; s++) {
                    if (ch_cnt[c] < 128) ch_secs[c][ch_cnt[c]++] = tmp[s];
                }
            }
        }
    }
    int max_s = 0;
    for (int c = 0; c < 4; c++) if (ch_cnt[c] > max_s) max_s = ch_cnt[c];
    if (max_s == 0) max_s = 1;
    if (max_s > max_sec_cap) max_s = max_sec_cap;
    for (int s = 0; s < max_s; s++) {
        for (int c = 0; c < 4; c++) {
            double *dst = out_coeffs + s * 20 + c * 5;
            if (s < ch_cnt[c]) {
                dst[0] = ch_secs[c][s].b0; dst[1] = ch_secs[c][s].b1; dst[2] = ch_secs[c][s].b2;
                dst[3] = ch_secs[c][s].a1; dst[4] = ch_secs[c][s].a2;
            } else {
                dst[0] = 1.0; dst[1] = 0.0; dst[2] = 0.0; dst[3] = 0.0; dst[4] = 0.0;
            }
        }
    }
    return max_s;
}

static void apply_startup_xfade_inplace(float *out_planar, int n_ch, size_t n_frames, double fs) {
    size_t ramp_len = (size_t)llround(0.04 * fs); /* 1920 samples at 48 kHz */
    if (ramp_len == 0 || n_frames == 0) return;
    float inc = 1.0f / (float)ramp_len;
    float cinc = 32.0f * inc;
    float v[32], z = 0.0f;
    vDSP_vramp(&z, &inc, v, 1, 32);

    size_t lim = (n_frames < ramp_len + 1) ? n_frames : (ramp_len + 1);
    for (size_t off = 0; off < lim; off += 32) {
        size_t n = (off + 32 <= lim) ? 32 : (lim - off);
        float w[32], omw[32];
        vDSP_vsq(v, 1, w, 1, (vDSP_Length)n);
        for (size_t i = 0; i < n; i++) {
            omw[i] = (off + i < ramp_len) ? (1.0f - w[i]) : 0.0f;
        }
        for (int c = 0; c < n_ch; c++) {
            float *ch = out_planar + c * n_frames + off;
            float t1[32], t2[32];
            vDSP_vmul(ch, 1, omw, 1, t1, 1, (vDSP_Length)n);
            vDSP_vmul(ch, 1, w, 1, t2, 1, (vDSP_Length)n);
            vDSP_vadd(t1, 1, t2, 1, ch, 1, (vDSP_Length)n);
        }
        vDSP_vsadd(v, 1, &cinc, v, 1, 32);
    }
}

void probe_process_4ch(const double *coeffs, size_t n_sec,
                       const float *in4, float *out4, size_t n_frames, size_t block_size,
                       int phase_flip_mask, int mute_mask, int apply_startup_ramp, double fs) {
    double *adj = (double *)malloc(n_sec * 20 * sizeof(double));
    memcpy(adj, coeffs, n_sec * 20 * sizeof(double));
    for (int c = 0; c < 4; c++) {
        if ((phase_flip_mask >> c) & 1) {
            adj[c * 5 + 0] = -adj[c * 5 + 0];
            adj[c * 5 + 1] = -adj[c * 5 + 1];
            adj[c * 5 + 2] = -adj[c * 5 + 2];
        }
    }
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(adj, n_sec, 4);
    free(adj);
    for (size_t off = 0; off < n_frames; off += block_size) {
        size_t n = (off + block_size <= n_frames) ? block_size : (n_frames - off);
        const float *inP[4]  = { in4 + 0*n_frames + off, in4 + 1*n_frames + off, in4 + 2*n_frames + off, in4 + 3*n_frames + off };
        float       *outP[4] = { out4 + 0*n_frames + off, out4 + 1*n_frames + off, out4 + 2*n_frames + off, out4 + 3*n_frames + off };
        vDSP_biquadm(setup, inP, 1, outP, 1, n);
    }
    vDSP_biquadm_DestroySetup(setup);
    if (apply_startup_ramp) {
        apply_startup_xfade_inplace(out4, 4, n_frames, fs);
    }
    for (int c = 0; c < 4; c++) {
        if ((mute_mask >> c) & 1) memset(out4 + c * n_frames, 0, n_frames * sizeof(float));
    }
}

void probe_process_2ch(const double *coeffs4, size_t n_sec,
                       const float *in2, float *out2, size_t n_frames, size_t block_size,
                       int phase_flip_mask, int mute_mask) {
    double *adj = (double *)malloc(n_sec * 10 * sizeof(double));
    for (size_t s = 0; s < n_sec; s++) {
        for (int c = 0; c < 2; c++) {
            for (int k = 0; k < 5; k++) adj[s * 10 + c * 5 + k] = coeffs4[s * 20 + c * 5 + k];
        }
    }
    for (int c = 0; c < 2; c++) {
        if ((phase_flip_mask >> c) & 1) {
            adj[c * 5 + 0] = -adj[c * 5 + 0];
            adj[c * 5 + 1] = -adj[c * 5 + 1];
            adj[c * 5 + 2] = -adj[c * 5 + 2];
        }
    }
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(adj, n_sec, 2);
    free(adj);
    for (size_t off = 0; off < n_frames; off += block_size) {
        size_t n = (off + block_size <= n_frames) ? block_size : (n_frames - off);
        const float *inP[2]  = { in2 + 0*n_frames + off, in2 + 1*n_frames + off };
        float       *outP[2] = { out2 + 0*n_frames + off, out2 + 1*n_frames + off };
        vDSP_biquadm(setup, inP, 1, outP, 1, n);
    }
    vDSP_biquadm_DestroySetup(setup);
    for (int c = 0; c < 2; c++) {
        if ((mute_mask >> c) & 1) memset(out2 + c * n_frames, 0, n_frames * sizeof(float));
    }
}
