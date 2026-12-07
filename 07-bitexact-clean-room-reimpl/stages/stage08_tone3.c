/* Clean-room native C implementation of macOS AID37 AUToneMeister (tmst) stages:
 *   - Stage 3: 03_Tone1 (2-ch static HP3 + dynamic peaking type=15)
 *   - Stage 5: 05_Tone2 (2-ch mvsc/Aux morphed static EQ + 5x type=15 + 1x type=17 dynamic low-shelf)
 *   - Stage 8: 08_Tone3 (4-ch static 60-slot EQ)
 *
 * Strictly derived from black-box probing via universal_host and public Apple Accelerate APIs.
 * Uses native 2-channel / 4-channel vDSP_biquadm for all static slots FIRST (in strict slot order),
 * followed by dynamic slots (type=15, type=17) in strict slot order with per-dynamic-slot AR triplets.
 *
 * Supported filter types (analytical closed-form from public AU parameters):
 *   type  0: Continuous-order Butterworth BandShelf (low-edge HS + high-edge HS)
 *   type  1: Peaking EQ (AlgorithmVersion 1 & 0): float32 impulse-invariant poles +
 *            3-point magnitude matching at w = 0, pi/3, 2*pi/3 + exact inverse 1/H_boost for cuts
 *   type  2: Continuous-order Butterworth Shelf (HighShelf if f0 > f1, LowShelf if f0 < f1;
 *            N = clamp(|g| / (3 * log2(f_hi / f_lo)), 1, MaxAllowedFilterOrder);
 *            1st-order N=1 factored into 2 cascaded 1st-order sections at wc)
 *   type  3: Butterworth LPF (bilinear poles, high-Q first, float32 DC normalization ((1+a2)+a1)/4)
 *   type  4: Butterworth HPF (bilinear poles, high-Q first, float32 Nyquist normalization ((1+a2)-a1)/4)
 *   type  9: Pure Gain ([f32(10^(g/20)), 0, 0, 0, 0] in-order inside vDSP_biquadm)
 *   type 15: Dynamic Peaking EQ (parallel fixed BP(f0, Q), mono L+R BP sidechain,
 *            block-RMS + exp(-dt/tau) AR envelope when en_AR=1 or full-rate 48 kHz
 *            2+2 elliptic Hilbert envelope (hop=16 ZOH) when en_AR=0, exact 44-knot
 *            [-100, 0] dB (step = 100/43 dB) Uniform Cubic B-Spline gain-transfer LUT,
 *            and 20 Hz 3-tier vectorized float32 TDF-II linear-G smoother reproducing
 *            bs=1/4/8 quantization)
 *   type 17: Dynamic Low-Shelf Boost (upward boost below T: clamp((1-1/R)*(T-L), 0, g_max)
 *            through the same 44-knot [-100, 0] dB Cubic B-Spline LUT, mono L+R LP2(f0)
 *            sidechain + full-rate 2+2 elliptic Hilbert centered at f0/sqrt(20) with hop=16,
 *            20 Hz 3-tier float32 linear-G smoother, parallel 1st-order TDF-II LP with
 *            K=2*pi*f0/fs, 1024-sample boxcar pole target K_p=K/mean(G), and 961-sample
 *            quadratic crossfade)
 *
 * Compile:
 *   clang -O2 -ffp-contract=off -shared -fPIC -framework Accelerate \
 *     -o stages/libstage08.dylib stages/stage08_tone3.c -lm
 */

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const double PId = 3.14159265358979323846;

typedef struct {
    int   state;       /* 3 = active, 1 = inactive/bypassed */
    int   type;        /* 0=BandShelf, 1=Peaking, 2=Shelf, 3=LPF, 4=HPF, 9=Gain */
    float gain_db;
    float f0;
    float f1_q;        /* f1 for shelves, Q for peaking */
    float f2_order;    /* f2 for BandShelf, order for LPF/HPF */
    float f3;          /* f3 for BandShelf */
    int   ch_mask;     /* 4-bit channel mask (bit c => channel c) */
} Tone3Slot;

typedef struct {
    double b0, b1, b2, a1, a2;
} BiquadSec;

typedef struct {
    float re, im;
} Cpx;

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
    dst[*count].b0 = b0;
    dst[*count].b1 = b1;
    dst[*count].b2 = b2;
    dst[*count].a1 = a1;
    dst[*count].a2 = a2;
    (*count)++;
    return 1;
}

/* Type 9: Pure Gain section (0 ULP: expf(g * ln10/20)) */
static void design_gain(float gain_db, BiquadSec *dst, int *count, int cap) {
    float g = expf(gain_db * (float)(log(10.0) / 20.0));
    append_sec(dst, count, cap, (double)g, 0.0, 0.0, 0.0, 0.0);
}

/* Types 3 & 4: Butterworth LPF (is_hp=0) and HPF (is_hp=1), arbitrary order >= 1
 * 2nd-order sections use the Proakis/Mitra beta/gamma FMA formula (0 ULP across
 * LP2/HP3/LP4/HP4 100 Hz .. 16 kHz, including 0/512 on Tone3 Slot 2 & Slot 5).
 */
static void design_butterworth(float f0, int order, int is_hp, double fs,
                               BiquadSec *dst, int *count, int cap) {
    if (order < 1) order = 1;
    int n_pairs = order / 2;
    float w0 = (float)(2.0 * PId * (double)f0 / fs);
    float cw = cosf(w0);
    float sw = sinf(w0);
    for (int k = 0; k < n_pairs; k++) {
        /* Higher-Q section first: sp_k = sin((2*k + 1) * pi / (2*N)) */
        float sp = (float)sin((2 * k + 1) * PId / (2.0 * order));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = ((1.0f + a2) + a1) * 0.25f;
        float b1;
        if (is_hp) {
            float gain = ((1.0f - a1) + a2) / (4.0f * b0);
            b0 = b0 * gain;
            b1 = -2.0f * b0;
        } else {
            b1 = 2.0f * b0;
        }
        append_sec(dst, count, cap, (double)b0, (double)b1, (double)b0, (double)a1, (double)a2);
    }
    if (order & 1) {
        /* 1st-order real section: cot(w0/2) from float w0, DC-norm LP1, Nyquist-renorm HP1 */
        float cot_w = (float)(1.0 / tan((double)w0 * 0.5));
        float a1 = (1.0f - cot_w) / (1.0f + cot_w);
        float b0 = 1.0f / (2.0f / (1.0f + a1));
        float b1;
        if (is_hp) {
            float gain = (1.0f - a1) / (2.0f * b0);
            b0 = b0 * gain;
            b1 = -b0;
        } else {
            b1 = b0;
        }
        append_sec(dst, count, cap, (double)b0, (double)b1, 0.0, (double)a1, 0.0);
    }
}

/* Type 1: Peaking EQ (0 ULP: normalized prototype + complex-polar sqrt + float32 complex-div |H_a| + double b0d) */
static void design_peaking(float f0, float Q, float gain_db, int alg_ver, float fs,
                           BiquadSec *dst, int *count, int cap) {
    int inv = (gain_db < 0.0f);
    float G = expf(gain_db * (float)(log(10.0) / 20.0));
    float A = expf(gain_db * (float)(log(10.0) / 40.0));
    float Qp, b1_a, a1_a;
    if (alg_ver == 0) {
        Qp = inv ? (Q / G) : (Q * G);
        a1_a = 1.0f / Qp;
        b1_a = inv ? (a1_a / G) : (G / Qp);
    } else {
        Qp = Q * A;
        if (inv) {
            a1_a = G / Qp;
            b1_a = a1_a / G;
        } else {
            b1_a = G / Qp;
            a1_a = 1.0f / Qp;
        }
    }
    float w0 = (float)(2.0 * PId * (double)f0 / (double)fs);

    float hb = 0.5f * a1_a;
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

    const double s32d = 0.86602540378443864676;
    double a1 = a1f, a2 = a2f;
    double r1 = 1.0 + 0.5 * a1 - 0.5 * a2, i1 = s32d * (a1 + a2), A1 = r1 * r1 + i1 * i1;
    double r2 = 1.0 - 0.5 * a1 - 0.5 * a2, i2 = s32d * (a1 - a2), A2 = r2 * r2 + i2 * i2;
    double M1 = A1 * (double)hs[0] * (double)hs[0];
    double M2 = A2 * (double)hs[1] * (double)hs[1];
    double s0 = 1.0 + a1 + a2;
    float b1f = 0.5f * ((float)s0 - sqrtf((float)(s0 * s0 + 2.0 * (M2 - M1))));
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

/* Type 2 & Type 0: Unified 0-ULP Continuous-Order Butterworth Shelf (blt_cpx + remainder-last) */
static void design_cont_shelf(float f_a, float f_b, float gain_db, int max_order, double fs,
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

/* Build 4-channel vDSP_biquadm coefficient table from Tone3 slots in strict slot index order.
 * Returns max_sections across the 4 channels, and writes (max_sections * 4 * 5) doubles into out_coeffs.
 */
int tone3_build_coeffs(const Tone3Slot *slots, int n_slots,
                       int max_order, int alg_ver, double fs,
                       double *out_coeffs, int max_sec_cap) {
    BiquadSec ch_secs[4][128];
    int ch_cnt[4] = {0, 0, 0, 0};

    for (int i = 0; i < n_slots; i++) {
        if ((slots[i].state & 2) == 0) continue;
        BiquadSec tmp[32];
        int nt = 0;
        switch (slots[i].type) {
            case 9:
                design_gain(slots[i].gain_db, tmp, &nt, 32);
                break;
            case 4:
                design_butterworth(slots[i].f0, (int)lroundf(slots[i].f2_order), 1, fs, tmp, &nt, 32);
                break;
            case 3:
                design_butterworth(slots[i].f0, (int)lroundf(slots[i].f2_order), 0, fs, tmp, &nt, 32);
                break;
            case 1:
                design_peaking(slots[i].f0, slots[i].f1_q, slots[i].gain_db, alg_ver, (float)fs, tmp, &nt, 32);
                break;
            case 2:
                design_cont_shelf(slots[i].f0, slots[i].f1_q, slots[i].gain_db, max_order, fs, tmp, &nt, 32);
                break;
            case 0:
                /* BandShelf: low-edge (f0, f1, -g) FIRST, high-edge (f2, f3, +g) SECOND */
                design_cont_shelf(slots[i].f0,       slots[i].f1_q, -slots[i].gain_db, max_order, fs, tmp, &nt, 32);
                design_cont_shelf(slots[i].f2_order, slots[i].f3,    slots[i].gain_db, max_order, fs, tmp, &nt, 32);
                break;
            default:
                break;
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
    for (int c = 0; c < 4; c++) {
        if (ch_cnt[c] > max_s) max_s = ch_cnt[c];
    }
    if (max_s == 0) max_s = 1;
    if (max_s > max_sec_cap) max_s = max_sec_cap;

    for (int s = 0; s < max_s; s++) {
        for (int c = 0; c < 4; c++) {
            double *dst = out_coeffs + s * 20 + c * 5;
            if (s < ch_cnt[c]) {
                dst[0] = ch_secs[c][s].b0;
                dst[1] = ch_secs[c][s].b1;
                dst[2] = ch_secs[c][s].b2;
                dst[3] = ch_secs[c][s].a1;
                dst[4] = ch_secs[c][s].a2;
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
    __attribute__((aligned(16))) float v[32];
    float z = 0.0f;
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

static void apply_startup_xfade_two(const float *old_planar, size_t old_stride,
                                    float *new_planar, size_t new_stride,
                                    int n_ch, double fs) {
    size_t ramp_len = (size_t)llround(0.04 * fs);
    size_t lim = (new_stride < ramp_len + 1) ? new_stride : (ramp_len + 1);
    if (lim == 0 || ramp_len == 0) return;
    float inc  = 1.0f / (float)ramp_len;
    float cinc = 32.0f * inc;
    __attribute__((aligned(16))) float v[32];
    float z0 = 0.0f;
    vDSP_vramp(&z0, &inc, v, 1, 32);
    for (size_t off = 0; off < lim; off += 32) {
        size_t n = (off + 32 <= lim) ? 32 : (lim - off);
        float w[32], omw[32];
        vDSP_vsq(v, 1, w, 1, (vDSP_Length)n);
        for (size_t i = 0; i < n; i++) {
            omw[i] = (off + i < ramp_len) ? (1.0f - w[i]) : 0.0f;
        }
        for (int c = 0; c < n_ch; c++) {
            const float *och = old_planar + c * old_stride + off;
            float       *nch = new_planar + c * new_stride + off;
            float t1[32], t2[32];
            vDSP_vmul(och, 1, omw, 1, t1, 1, (vDSP_Length)n);
            vDSP_vmul(nch, 1, w,   1, t2, 1, (vDSP_Length)n);
            vDSP_vadd(t1, 1, t2, 1, nch, 1, (vDSP_Length)n);
        }
        vDSP_vsadd(v, 1, &cinc, v, 1, 32);
    }
}

/* Process planar 4-channel audio through 4-channel vDSP_biquadm + startup xfade + PhaseFlip + Input/OutputGain + Mute.
 * in4 / out4 layout: channel c at offset [c * n_frames .. (c + 1) * n_frames - 1].
 */
void tone3_process_4ch(const double *coeffs, size_t n_sec,
                       const float *in4, float *out4, size_t n_frames, size_t block_size,
                       int phase_flip_mask, int mute_mask,
                       float input_gain_db, float output_gain_db) {
    /* Fold PhaseFlipChannels into section 0 numerator so zero samples keep +0.0f sign bit */
    double *adj_coeffs = NULL;
    const double *use_coeffs = coeffs;
    if (phase_flip_mask && n_sec > 0) {
        adj_coeffs = (double *)malloc(n_sec * 20 * sizeof(double));
        memcpy(adj_coeffs, coeffs, n_sec * 20 * sizeof(double));
        for (int c = 0; c < 4; c++) {
            if ((phase_flip_mask >> c) & 1) {
                adj_coeffs[c * 5 + 0] = -adj_coeffs[c * 5 + 0];
                adj_coeffs[c * 5 + 1] = -adj_coeffs[c * 5 + 1];
                adj_coeffs[c * 5 + 2] = -adj_coeffs[c * 5 + 2];
            }
        }
        use_coeffs = adj_coeffs;
    }
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(use_coeffs, (vDSP_Length)n_sec, 4);
    if (adj_coeffs) free(adj_coeffs);

    float in_g  = (input_gain_db  != 0.0f) ? expf(input_gain_db  * (float)(log(10.0) / 20.0)) : 1.0f;
    float out_g = (output_gain_db != 0.0f) ? expf(output_gain_db * (float)(log(10.0) / 20.0)) : 1.0f;

    float *tmp_in = NULL;
    const float *src = in4;
    if (in_g != 1.0f) {
        tmp_in = (float *)malloc(4 * n_frames * sizeof(float));
        vDSP_vsmul(in4, 1, &in_g, tmp_in, 1, (vDSP_Length)(4 * n_frames));
        src = tmp_in;
    }

    if (block_size == 0) block_size = n_frames;
    for (size_t pos = 0; pos < n_frames; pos += block_size) {
        size_t m = (pos + block_size <= n_frames) ? block_size : (n_frames - pos);
        const float *ins[4] = {
            src + 0 * n_frames + pos,
            src + 1 * n_frames + pos,
            src + 2 * n_frames + pos,
            src + 3 * n_frames + pos
        };
        float *outs[4] = {
            out4 + 0 * n_frames + pos,
            out4 + 1 * n_frames + pos,
            out4 + 2 * n_frames + pos,
            out4 + 3 * n_frames + pos
        };
        vDSP_biquadm(setup, ins, 1, outs, 1, (vDSP_Length)m);
    }

    vDSP_biquadm_DestroySetup(setup);
    if (tmp_in) free(tmp_in);

    apply_startup_xfade_inplace(out4, 4, n_frames, 48000.0);

    for (int c = 0; c < 4; c++) {
        float *ch = out4 + c * n_frames;
        if ((mute_mask >> c) & 1) {
            memset(ch, 0, n_frames * sizeof(float));
        } else if (out_g != 1.0f) {
            vDSP_vsmul(ch, 1, &out_g, ch, 1, (vDSP_Length)n_frames);
        }
    }
}

/* ============================================================================
 * 2-Channel AUToneMeister (tmst) Engine for 03_Tone1 and 05_Tone2
 * ============================================================================ */

typedef struct {
    int   target_slot;
    int   state;       /* bit 1 (state & 2) => enabled */
    float pt_a;
    float pt_b;
    float b_gain;
    float b_freq;
    int   m_enable;
    float pt_m;
    float m_gain;
    float m_freq;
} ToneAuxRec;

typedef struct {
    float attack_ms;
    float release_ms;
    int   enable_ar;
} ToneARTriplet;

/* Bilinear BP(f0, Q) coefficients [b0, b1, b2, a1, a2] */
static void bp_coeffs_bilinear(double f0, double Q, double fs, double c[5]) {
    double K = tan(PId * f0 / fs);
    double d = 1.0 + K / Q + K * K;
    double b0 = (K / Q) / d;
    c[0] = b0;
    c[1] = 0.0;
    c[2] = -b0;
    c[3] = 2.0 * (K * K - 1.0) / d;
    c[4] = (1.0 - K / Q + K * K) / d;
}

/* Bilinear Butterworth LP2(f0, 1/sqrt(2)) coefficients [b0, b1, b2, a1, a2] */
static void lp2_coeffs_bilinear(double f0, double fs, double c[5]) {
    const double Q = 0.7071067811865476;
    double K = tan(PId * f0 / fs);
    double d = 1.0 + K / Q + K * K;
    double b0 = (K * K) / d;
    c[0] = b0;
    c[1] = 2.0 * b0;
    c[2] = b0;
    c[3] = 2.0 * (K * K - 1.0) / d;
    c[4] = (1.0 - K / Q + K * K) / d;
}

/* Exact 20 Hz AUToneMeister linear-gain smoother:
 * RBJ type=13 LP2 (alpha = sin(w0) * sinh(0.5 / 0.707)) at fc = 20.0 Hz, Q = 0.707,
 * float32-truncated coeffs (SetCoefficientsSingle) into 3-tier float32 TDF-II,
 * initialized to exact unity TDF-II steady state (no pre-settling loop).
 */
typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float z1, z2;
} DynBq3;

static void dynbq3_init_smoother_20hz(DynBq3 *q, double fs, float init_val) {
    double w0 = 2.0 * PId * 20.0 / fs;
    double cw = cos(w0), sw = sin(w0);
    double al = sw * sinh(0.5 / 0.707);
    double d  = 1.0 + al;
    double b0d = (1.0 - cw) / (2.0 * d);
    double b1d = 2.0 * b0d;
    double b2d = b0d;
    double a1d = -2.0 * cw / d;
    double a2d = (1.0 - al) / d;
    float b0 = (float)b0d, b1 = (float)b1d, b2 = (float)b2d, a1 = (float)a1d, a2 = (float)a2d;
    q->b0 = b0; q->b1 = b1; q->b2 = b2; q->a1 = a1; q->a2 = a2;
    double bd0 = b0, bd1 = b1, bd2 = b2, ad1 = a1, ad2 = a2, z1 = 0.0, z2 = 0.0;
    for (int k = 0; k < 8; k++) {
        double x = (k == 0) ? 1.0 : 0.0;
        double y = bd0 * x + z1;
        z1 = bd1 * x - ad1 * y + z2;
        z2 = bd2 * x - ad2 * y;
        q->H[k] = (float)y;
    }
    z1 = 1.0; z2 = 0.0;
    for (int k = 0; k < 8; k++) {
        double y = z1; z1 = -ad1 * y + z2; z2 = -ad2 * y;
        q->C1[k] = (float)y;
    }
    z1 = 0.0; z2 = 1.0;
    for (int k = 0; k < 8; k++) {
        double y = z1; z1 = -ad1 * y + z2; z2 = -ad2 * y;
        q->C2[k] = (float)y;
    }
    q->z1 = (float)((double)init_val * (bd1 + bd2 - ad1 - ad2));
    q->z2 = (float)((double)init_val * (bd2 - ad2));
}

static void dynbq3_process(DynBq3 *q, const float *in, float *out, size_t n) {
    float z1 = q->z1, z2 = q->z2;
    size_t i = 0;
    while (i + 8 <= n) {
        const float *x = in + i;
        float *y = out + i;
        for (int k = 0; k < 4; k++) {
            float acc = q->H[k] * x[0];
            for (int j = 1; j <= k; j++) acc = fmaf(q->H[k - j], x[j], acc);
            y[k] = fmaf(q->C2[k], z2, fmaf(q->C1[k], z1, acc));
        }
        for (int k = 4; k < 8; k++) {
            float A = fmaf(q->C1[k], z1, fmaf(q->H[k - 3], x[3], fmaf(q->H[k - 2], x[2], fmaf(q->H[k - 1], x[1], q->H[k] * x[0]))));
            float B = fmaf(q->C2[k], z2, q->H[k - 4] * x[4]);
            for (int j = 5; j <= k; j++) B = fmaf(q->H[k - j], x[j], B);
            y[k] = A + B;
        }
        z1 = fmaf(-q->a1, y[7], fmaf(-q->a2, y[6], fmaf(q->b1, x[7], q->b2 * x[6])));
        z2 = fmaf(-q->a2, y[7], q->b2 * x[7]);
        i += 8;
    }
    while (i + 4 <= n) {
        const float *x = in + i;
        float *y = out + i;
        for (int k = 0; k < 4; k++) {
            float acc = q->H[k] * x[0];
            for (int j = 1; j <= k; j++) acc = fmaf(q->H[k - j], x[j], acc);
            y[k] = fmaf(q->C2[k], z2, fmaf(q->C1[k], z1, acc));
        }
        z1 = fmaf(-q->a1, y[3], fmaf(-q->a2, y[2], fmaf(q->b1, x[3], q->b2 * x[2])));
        z2 = fmaf(-q->a2, y[3], q->b2 * x[3]);
        i += 4;
    }
    while (i < n) {
        float xv = in[i];
        float yv = fmaf(q->b0, xv, z1);
        z1 = fmaf(-q->a1, yv, fmaf(q->b1, xv, z2));
        z2 = fmaf(q->b2, xv, -q->a2 * yv);
        out[i++] = yv;
    }
    q->z1 = z1;
    q->z2 = z2;
}

/* Apply Aux set-point morphing (float32 piecewise-linear in dB, piecewise-log f0*expf(t*logf(f1/f0)) in Hz across A -> M -> B) */
void tone_apply_aux_morph(Tone3Slot *slots, int n_slots,
                          const ToneAuxRec *aux, int n_aux, float mvsc) {
    for (int i = 0; i < n_aux; i++) {
        if ((aux[i].state & 2) == 0) continue;
        int idx = aux[i].target_slot;
        if (idx < 0 || idx >= n_slots) continue;

        float a  = aux[i].pt_a;
        float b  = aux[i].pt_b;
        float g0 = slots[idx].gain_db;
        float f0 = slots[idx].f0;

        if (aux[i].m_enable) {
            float m = aux[i].pt_m;
            if (mvsc <= a) {
                /* keep base */
            } else if (mvsc <= m) {
                float t = (m > a) ? ((mvsc - a) / (m - a)) : 0.0f;
                slots[idx].gain_db = g0 + t * (aux[i].m_gain - g0);
                if (f0 > 0.0f && aux[i].m_freq > 0.0f)
                    slots[idx].f0 = f0 * expf(t * logf(aux[i].m_freq / f0));
                else
                    slots[idx].f0 = f0 + t * (aux[i].m_freq - f0);
            } else if (mvsc < b) {
                float t = (b > m) ? ((mvsc - m) / (b - m)) : 0.0f;
                slots[idx].gain_db = aux[i].m_gain + t * (aux[i].b_gain - aux[i].m_gain);
                if (aux[i].m_freq > 0.0f && aux[i].b_freq > 0.0f)
                    slots[idx].f0 = aux[i].m_freq * expf(t * logf(aux[i].b_freq / aux[i].m_freq));
                else
                    slots[idx].f0 = aux[i].m_freq + t * (aux[i].b_freq - aux[i].m_freq);
            } else {
                slots[idx].gain_db = aux[i].b_gain;
                slots[idx].f0      = aux[i].b_freq;
            }
        } else {
            if (mvsc <= a) {
                /* keep base */
            } else if (mvsc < b) {
                float t = (b > a) ? ((mvsc - a) / (b - a)) : 0.0f;
                slots[idx].gain_db = g0 + t * (aux[i].b_gain - g0);
                if (f0 > 0.0f && aux[i].b_freq > 0.0f)
                    slots[idx].f0 = f0 * expf(t * logf(aux[i].b_freq / f0));
                else
                    slots[idx].f0 = f0 + t * (aux[i].b_freq - f0);
            } else {
                slots[idx].gain_db = aux[i].b_gain;
                slots[idx].f0      = aux[i].b_freq;
            }
        }
    }
}

/* Build 2-channel vDSP_biquadm coefficient table for all STATIC slots (types 0,1,2,3,4,9).
 * Output layout: (max_sections * 2 * 5) doubles. Returns max_sections (0 if no static slots).
 */
int tone_build_coeffs_2ch(const Tone3Slot *slots, int n_slots,
                          int max_order, int alg_ver, double fs,
                          double *out_coeffs, int max_sec_cap) {
    BiquadSec ch_secs[2][128];
    int ch_cnt[2] = {0, 0};

    for (int i = 0; i < n_slots; i++) {
        if ((slots[i].state & 2) == 0) continue;
        if (slots[i].type == 15 || slots[i].type == 17) continue;
        BiquadSec tmp[32];
        int nt = 0;
        switch (slots[i].type) {
            case 9:
                design_gain(slots[i].gain_db, tmp, &nt, 32);
                break;
            case 4:
                design_butterworth(slots[i].f0, (int)lroundf(slots[i].f2_order), 1, fs, tmp, &nt, 32);
                break;
            case 3:
                design_butterworth(slots[i].f0, (int)lroundf(slots[i].f2_order), 0, fs, tmp, &nt, 32);
                break;
            case 1:
                design_peaking(slots[i].f0, slots[i].f1_q, slots[i].gain_db, alg_ver, (float)fs, tmp, &nt, 32);
                break;
            case 2:
                design_cont_shelf(slots[i].f0, slots[i].f1_q, slots[i].gain_db, max_order, fs, tmp, &nt, 32);
                break;
            case 0:
                design_cont_shelf(slots[i].f0,       slots[i].f1_q, -slots[i].gain_db, max_order, fs, tmp, &nt, 32);
                design_cont_shelf(slots[i].f2_order, slots[i].f3,    slots[i].gain_db, max_order, fs, tmp, &nt, 32);
                break;
            default:
                break;
        }
        for (int c = 0; c < 2; c++) {
            if ((slots[i].ch_mask >> c) & 1) {
                for (int s = 0; s < nt; s++) {
                    if (ch_cnt[c] < 128) ch_secs[c][ch_cnt[c]++] = tmp[s];
                }
            }
        }
    }

    int max_s = (ch_cnt[0] > ch_cnt[1]) ? ch_cnt[0] : ch_cnt[1];
    if (max_s > max_sec_cap) max_s = max_sec_cap;

    for (int s = 0; s < max_s; s++) {
        for (int c = 0; c < 2; c++) {
            double *dst = out_coeffs + s * 10 + c * 5;
            if (s < ch_cnt[c]) {
                dst[0] = ch_secs[c][s].b0;
                dst[1] = ch_secs[c][s].b1;
                dst[2] = ch_secs[c][s].b2;
                dst[3] = ch_secs[c][s].a1;
                dst[4] = ch_secs[c][s].a2;
            } else {
                dst[0] = 1.0; dst[1] = 0.0; dst[2] = 0.0; dst[3] = 0.0; dst[4] = 0.0;
            }
        }
    }
    return max_s;
}

/* Exact 2+2 RBJ Allpass Hilbert quadrature detector (alpha = sin(w0) * sinh(0.5 / 0.37))
 * running in 2-channel vDSP_biquadm at fA = 0.5*fh, fB = 2.0*fh.
 */
static void ap2_coeffs_sinh(double fc, double Q_sinh, double fs, double c[5]) {
    double w0 = 2.0 * PId * fc / fs;
    double cw = cos(w0), sw = sin(w0);
    double al = sw * sinh(0.5 / Q_sinh);
    double d  = 1.0 + al;
    double b0 = (1.0 - al) / d;
    double b1 = -2.0 * cw / d;
    c[0] = b0;
    c[1] = b1;
    c[2] = 1.0;
    c[3] = b1;
    c[4] = b0;
}

static vDSP_biquadm_Setup make_hilbert_ap2(double f_hilb, double fs) {
    double fh = (f_hilb > 10000.0) ? 10000.0 : f_hilb;
    if (fh < 5.0) fh = 5.0;
    double cA[5], cB[5], cAB[10];
    ap2_coeffs_sinh(0.5 * fh, (double)0.37f, fs, cA);
    ap2_coeffs_sinh(2.0 * fh, (double)0.37f, fs, cB);
    for (int j = 0; j < 5; j++) {
        cAB[j]     = cA[j];
        cAB[5 + j] = cB[j];
    }
    return vDSP_biquadm_CreateSetup(cAB, 1, 2);
}

/* Precompute float32 44-knot [-100, 0] dB uniform cubic B-spline polynomial coefficients (Af..Df)
 * in linear gain, matching AUToneMeister's exact FMA basis contraction and Horner evaluation (0 ULP).
 */
static void build_dyn_bsp_coeffs(float gain_db, float ratio, float thresh_db, int is_up,
                                 float Af[44], float Bf[44], float Cf[44], float Df[44]) {
    float cf[44];
    float L = -100.0f;
    const float st = 100.0f / 43.0f;
    float slope = (ratio > 0.0f) ? (1.0f - 1.0f / ratio) : 0.0f;
    float g_max = fabsf(gain_db);
    const float ln10_20 = (float)(log(10.0) / 20.0);
    for (int i = 0; i < 44; i++) {
        float gdb = 0.0f;
        if (is_up) {
            if (L < thresh_db) {
                float b = slope * (thresh_db - L);
                if (b > g_max) b = g_max;
                gdb = b;
            }
        } else {
            if (L > thresh_db) {
                float cut = (ratio >= 10.0f) ? (L - thresh_db) : (slope * (L - thresh_db));
                if (cut > g_max) cut = g_max;
                gdb = -cut;
            }
        }
        cf[i] = expf(gdb * ln10_20);
        L += st;
    }
    const float inv6 = 1.0f / 6.0f;
    const float two3 = 2.0f / 3.0f;
    for (int k = 0; k < 44; k++) {
        float c0 = cf[(k > 0) ? (k - 1) : 0];
        float c1 = cf[k];
        float c2 = cf[(k + 1 < 44) ? (k + 1) : 43];
        float c3 = cf[(k + 2 < 44) ? (k + 2) : 43];
        Af[k] = fmaf(inv6, c3, fmaf(-0.5f, c2, fmaf(0.5f, c1, (-inv6) * c0)));
        Bf[k] = fmaf(0.5f, c2, fmaf(-1.0f, c1, 0.5f * c0));
        Cf[k] = fmaf(0.5f, c2, -0.5f * c0);
        Df[k] = fmaf(inv6, c2, fmaf(inv6, c0, two3 * c1));
    }
}

static inline float eval_dyn_bsp(float lv, const float Af[44], const float Bf[44],
                                 const float Cf[44], const float Df[44]) {
    if (!(lv > -100.0f)) lv = -100.0f;
    float p = (lv + 100.0f) * 0.43f;
    if (p < 0.0f) p = 0.0f;
    if (p > 43.0f) p = 43.0f;
    int ki = (int)floorf(p);
    float t = p - (float)ki;
    return fmaf(fmaf(fmaf(Af[ki], t, Bf[ki]), t, Cf[ki]), t, Df[ki]);
}

/* Type 15: Dynamic Peaking EQ (parallel fixed BP(f0, Q), mono L+R sidechain, 0-ULP float32/vDSP) */
static void run_dyn15_2ch(float *L, float *R, size_t n_frames, size_t bs, double fs,
                          float f0, float Q, float gain_db, float ratio, float thresh_db,
                          int ch_mask, float att_ms, float rel_ms, int ar_en) {
    if (gain_db == 0.0f || n_frames == 0) return;
    int do_L = (ch_mask & 1) != 0;
    int do_R = (ch_mask & 2) != 0;
    if (!do_L && !do_R) return;

    int is_up = (gain_db > 0.0f);
    double c_bp[5];
    bp_coeffs_bilinear((double)f0, (double)Q, fs, c_bp);
    float c_bpf[5] = { (float)c_bp[0], (float)c_bp[1], (float)c_bp[2], (float)c_bp[3], (float)c_bp[4] };
    vDSP_biquadm_Setup bp_sc = vDSP_biquadm_CreateSetup(c_bp, 1, 1);
    vDSP_biquadm_SetCoefficientsSingle(bp_sc, c_bpf, 0, 0, 1, 1);

    double c_bp2[10];
    for (int j = 0; j < 5; j++) { c_bp2[j] = c_bp[j]; c_bp2[5 + j] = c_bp[j]; }
    vDSP_biquadm_Setup bp_au = vDSP_biquadm_CreateSetup(c_bp2, 1, 2);

    vDSP_biquadm_Setup ap_hb = ar_en ? NULL : make_hilbert_ap2((double)f0, fs);

    float Af[44], Bf[44], Cf[44], Df[44];
    build_dyn_bsp_coeffs(gain_db, ratio, thresh_db, is_up, Af, Bf, Cf, Df);

    DynBq3 lp_g;
    dynbq3_init_smoother_20hz(&lp_g, fs, 1.0f);

    float *sc_in  = (float *)malloc(bs * sizeof(float));
    float *sc_out = (float *)malloc(bs * sizeof(float));
    float *ha_out = (float *)malloc(bs * sizeof(float));
    float *hb_out = (float *)malloc(bs * sizeof(float));
    float *au_L   = (float *)malloc(bs * sizeof(float));
    float *au_R   = (float *)malloc(bs * sizeof(float));
    float *gin    = (float *)malloc(bs * sizeof(float));
    float *gout   = (float *)malloc(bs * sizeof(float));

    float env = 0.0f, cur_gt = 1.0f, ref1 = 1.0f;

    for (size_t pos = 0; pos < n_frames; pos += bs) {
        size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        vDSP_vadd(L + pos, 1, R + pos, 1, sc_in, 1, (vDSP_Length)m);
        const float *sc_ins[1] = { sc_in };
        float *sc_outs[1]      = { sc_out };
        vDSP_biquadm(bp_sc, sc_ins, 1, sc_outs, 1, (vDSP_Length)m);

        const float *au_ins[2] = { L + pos, R + pos };
        float *au_outs[2]      = { au_L, au_R };
        vDSP_biquadm(bp_au, au_ins, 1, au_outs, 1, (vDSP_Length)m);

        if (ar_en) {
            float ss = 0.0f;
            vDSP_svesq(sc_out, 1, &ss, (vDSP_Length)m);
            float rms = sqrtf(0.5f * ss / (float)m);
            double dt = (double)m / fs;
            float a = (rms > env)
                ? ((att_ms > 0.0f) ? (float)exp(-dt / ((double)att_ms * 1e-3)) : 0.0f)
                : ((rel_ms > 0.0f) ? (float)exp(-dt / ((double)rel_ms * 1e-3)) : 0.0f);
            env = fmaf(1.0f - a, rms - env, env);
            float lv = -100.0f;
            vDSP_vdbcon(&env, 1, &ref1, &lv, 1, 1, 1);
            cur_gt = eval_dyn_bsp(lv, Af, Bf, Cf, Df);
            for (size_t k = 0; k < m; k++) gin[k] = cur_gt;
        } else {
            const float *h_ins[2] = { sc_out, sc_out };
            float *h_outs[2]      = { ha_out, hb_out };
            vDSP_biquadm(ap_hb, h_ins, 1, h_outs, 1, (vDSP_Length)m);
            for (size_t k = 0; k < m; k++) {
                if (((pos + k) & 15) == 0) {
                    /* Exact 0-ULP equivalent of 0.5f * vDSP_vdist(ha, hb) */
                    float v = 0.5f * sqrtf(fmaf(hb_out[k], hb_out[k], ha_out[k] * ha_out[k]));
                    float lv = -100.0f;
                    vDSP_vdbcon(&v, 1, &ref1, &lv, 1, 1, 1);
                    cur_gt = eval_dyn_bsp(lv, Af, Bf, Cf, Df);
                }
                gin[k] = cur_gt;
            }
        }

        dynbq3_process(&lp_g, gin, gout, m);
        for (size_t k = 0; k < m; k++) {
            float gm1 = gout[k] - 1.0f;
            if (do_L) L[pos + k] = L[pos + k] + gm1 * au_L[k];
            if (do_R) R[pos + k] = R[pos + k] + gm1 * au_R[k];
        }
    }

    free(sc_in); free(sc_out); free(ha_out); free(hb_out);
    free(au_L); free(au_R); free(gin); free(gout);
    vDSP_biquadm_DestroySetup(bp_sc);
    vDSP_biquadm_DestroySetup(bp_au);
    if (ap_hb) vDSP_biquadm_DestroySetup(ap_hb);
}

/* Type 17: Dynamic Low-Shelf Boost (upward boost below thresh_db, parallel float32 TDF-II LP1 with
 * per-block vDSP_meanv pole target fp = f0 * (1/mean(G)) and 32-sample chunked 961-sample quadratic xfade).
 */
static void run_dyn17_2ch(float *L, float *R, size_t n_frames, size_t bs, double fs,
                          float f0, float gain_db, float ratio, float thresh_db,
                          int ch_mask, float att_ms, float rel_ms, int ar_en) {
    if (gain_db <= 0.0f || n_frames == 0) return;
    int do_L = (ch_mask & 1) != 0;
    int do_R = (ch_mask & 2) != 0;
    if (!do_L && !do_R) return;

    double c_lp[5];
    lp2_coeffs_bilinear((double)f0, fs, c_lp);
    float c_lpf[5] = { (float)c_lp[0], (float)c_lp[1], (float)c_lp[2], (float)c_lp[3], (float)c_lp[4] };
    vDSP_biquadm_Setup sc_lp = vDSP_biquadm_CreateSetup(c_lp, 1, 1);
    vDSP_biquadm_SetCoefficientsSingle(sc_lp, c_lpf, 0, 0, 1, 1);

    vDSP_biquadm_Setup ap_hb = ar_en ? NULL : make_hilbert_ap2(sqrt(20.0 * (double)f0), fs);

    float Af[44], Bf[44], Cf[44], Df[44];
    build_dyn_bsp_coeffs(gain_db, ratio, thresh_db, 1, Af, Bf, Cf, Df);

    DynBq3 lp_g;
    dynbq3_init_smoother_20hz(&lp_g, fs, 1.0f);

    float *sc_in  = (float *)malloc(bs * sizeof(float));
    float *sc_out = (float *)malloc(bs * sizeof(float));
    float *ha_out = (float *)malloc(bs * sizeof(float));
    float *hb_out = (float *)malloc(bs * sizeof(float));
    float *gin    = (float *)malloc(bs * sizeof(float));
    float *gout   = (float *)malloc(bs * sizeof(float));

    float zLo = 0.0f, zRo = 0.0f, zLn = 0.0f, zRn = 0.0f;
    float f_b0o = 0.0f, f_a1o = 0.0f, f_b0n = 0.0f, f_a1n = 0.0f;
    float f_sum = 0.0f;
    int s_cnt = 0;
    int xfade_len = (int)llround(0.02 * fs) + 1; /* 961 at 48 kHz */
    int ramp_len  = xfade_len - 1;               /* 960 at 48 kHz */
    int xf_pos = xfade_len;
    float xf_inc  = 1.0f / (float)ramp_len;
    float xf_cinc = 32.0f * xf_inc;
    __attribute__((aligned(16))) float xf_v[32];
    float env = 0.0f, cur_gt = 1.0f, ref1 = 1.0f;

    for (size_t pos = 0; pos < n_frames; pos += bs) {
        size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        vDSP_vadd(L + pos, 1, R + pos, 1, sc_in, 1, (vDSP_Length)m);
        const float *sc_ins[1] = { sc_in };
        float *sc_outs[1]      = { sc_out };
        vDSP_biquadm(sc_lp, sc_ins, 1, sc_outs, 1, (vDSP_Length)m);

        if (ar_en) {
            float ss = 0.0f;
            vDSP_svesq(sc_out, 1, &ss, (vDSP_Length)m);
            float rms = sqrtf(0.5f * ss / (float)m);
            double dt = (double)m / fs;
            float a = (rms > env)
                ? ((att_ms > 0.0f) ? (float)exp(-dt / ((double)att_ms * 1e-3)) : 0.0f)
                : ((rel_ms > 0.0f) ? (float)exp(-dt / ((double)rel_ms * 1e-3)) : 0.0f);
            env = fmaf(1.0f - a, rms - env, env);
            float lv = -100.0f;
            vDSP_vdbcon(&env, 1, &ref1, &lv, 1, 1, 1);
            cur_gt = eval_dyn_bsp(lv, Af, Bf, Cf, Df);
            for (size_t k = 0; k < m; k++) gin[k] = cur_gt;
        } else {
            const float *h_ins[2] = { sc_out, sc_out };
            float *h_outs[2]      = { ha_out, hb_out };
            vDSP_biquadm(ap_hb, h_ins, 1, h_outs, 1, (vDSP_Length)m);
            for (size_t k = 0; k < m; k++) {
                if (((pos + k) & 15) == 0) {
                    float v = 0.5f * sqrtf(fmaf(hb_out[k], hb_out[k], ha_out[k] * ha_out[k]));
                    float lv = -100.0f;
                    vDSP_vdbcon(&v, 1, &ref1, &lv, 1, 1, 1);
                    cur_gt = eval_dyn_bsp(lv, Af, Bf, Cf, Df);
                }
                gin[k] = cur_gt;
            }
        }

        dynbq3_process(&lp_g, gin, gout, m);
        float mv = 0.0f;
        vDSP_meanv(gout, 1, &mv, (vDSP_Length)m);
        f_sum += mv;
        s_cnt += 1;

        if (xf_pos >= xfade_len) {
            float gbf = f_sum / (float)s_cnt;
            f_sum = 0.0f; s_cnt = 0;
            if (gbf < 1.0f) gbf = 1.0f;
            float fp = f0 * (1.0f / gbf);
            double kp = tan(2.0 * PId * (double)fp / fs);
            if (kp < 1e-5) kp = 1e-5;
            f_b0n = (float)(kp / (1.0 + kp));
            f_a1n = (float)((kp - 1.0) / (1.0 + kp));
            if (pos == 0) { f_b0o = f_b0n; f_a1o = f_a1n; }
            zLn = zLo; zRn = zRo;
            xf_pos = 0;
            float z0 = 0.0f;
            vDSP_vramp(&z0, &xf_inc, xf_v, 1, 32);
        }

        size_t k = 0;
        while (k < m) {
            if (xf_pos < xfade_len) {
                size_t n = (m - k < 32) ? (m - k) : 32;
                if (n > (size_t)(xfade_len - xf_pos)) n = (size_t)(xfade_len - xf_pos);
                float lpLo[32], lpRo[32], lpLn[32], lpRn[32];
                for (size_t j = 0; j < n; j++) {
                    float xL = do_L ? L[pos + k + j] : 0.0f;
                    float xR = do_R ? R[pos + k + j] : 0.0f;
                    if (do_L) {
                        lpLo[j] = fmaf(f_b0o, xL, zLo); zLo = fmaf(-f_a1o, lpLo[j], f_b0o * xL);
                        lpLn[j] = fmaf(f_b0n, xL, zLn); zLn = fmaf(-f_a1n, lpLn[j], f_b0n * xL);
                    }
                    if (do_R) {
                        lpRo[j] = fmaf(f_b0o, xR, zRo); zRo = fmaf(-f_a1o, lpRo[j], f_b0o * xR);
                        lpRn[j] = fmaf(f_b0n, xR, zRn); zRn = fmaf(-f_a1n, lpRn[j], f_b0n * xR);
                    }
                }
                float w[32], omw[32], t1[32], t2[32], mL[32], mR[32];
                vDSP_vsq(xf_v, 1, w, 1, (vDSP_Length)n);
                for (size_t j = 0; j < n; j++) omw[j] = (xf_pos + (int)j < ramp_len) ? (1.0f - w[j]) : 0.0f;
                if (do_L) {
                    vDSP_vmul(lpLo, 1, omw, 1, t1, 1, (vDSP_Length)n);
                    vDSP_vmul(lpLn, 1, w,   1, t2, 1, (vDSP_Length)n);
                    vDSP_vadd(t1, 1, t2, 1, mL, 1, (vDSP_Length)n);
                }
                if (do_R) {
                    vDSP_vmul(lpRo, 1, omw, 1, t1, 1, (vDSP_Length)n);
                    vDSP_vmul(lpRn, 1, w,   1, t2, 1, (vDSP_Length)n);
                    vDSP_vadd(t1, 1, t2, 1, mR, 1, (vDSP_Length)n);
                }
                vDSP_vsadd(xf_v, 1, &xf_cinc, xf_v, 1, 32);
                for (size_t j = 0; j < n; j++) {
                    float gm1 = gout[k + j] - 1.0f;
                    if (do_L) L[pos + k + j] = L[pos + k + j] + gm1 * mL[j];
                    if (do_R) R[pos + k + j] = R[pos + k + j] + gm1 * mR[j];
                }
                xf_pos += (int)n;
                k += n;
                if (xf_pos >= xfade_len) {
                    zLo = zLn; zRo = zRn;
                    f_b0o = f_b0n; f_a1o = f_a1n;
                }
            } else {
                float xL = do_L ? L[pos + k] : 0.0f;
                float xR = do_R ? R[pos + k] : 0.0f;
                float gm1 = gout[k] - 1.0f;
                if (do_L) {
                    float yLo = fmaf(f_b0o, xL, zLo); zLo = fmaf(-f_a1o, yLo, f_b0o * xL);
                    L[pos + k] = xL + gm1 * yLo;
                }
                if (do_R) {
                    float yRo = fmaf(f_b0o, xR, zRo); zRo = fmaf(-f_a1o, yRo, f_b0o * xR);
                    R[pos + k] = xR + gm1 * yRo;
                }
                k++;
            }
        }
    }

    free(sc_in); free(sc_out); free(ha_out); free(hb_out); free(gin); free(gout);
    vDSP_biquadm_DestroySetup(sc_lp);
    if (ap_hb) vDSP_biquadm_DestroySetup(ap_hb);
}

/* Core 2-channel AUToneMeister pass at a fixed slot configuration. */
static void tone_process_2ch_core(const Tone3Slot *slots, int ns,
                                  const ToneARTriplet *ar_triplets, int n_ar,
                                  int max_order, int alg_ver, double fs,
                                  const float *in2, float *out2, size_t n_frames, size_t block_size,
                                  int phase_flip_mask, int mute_mask,
                                  float input_gain_db, float output_gain_db) {
    float *work = (float *)malloc(2 * n_frames * sizeof(float));
    float in_g = (input_gain_db != 0.0f) ? expf(input_gain_db * (float)(log(10.0) / 20.0)) : 1.0f;
    if (in_g != 1.0f) {
        vDSP_vsmul(in2, 1, &in_g, work, 1, (vDSP_Length)(2 * n_frames));
    } else {
        memcpy(work, in2, 2 * n_frames * sizeof(float));
    }

    /* Stage 1: All active static slots FIRST via native 2-channel vDSP_biquadm */
    double coeffs[128 * 10];
    int n_sec = tone_build_coeffs_2ch(slots, ns, max_order, alg_ver, fs, coeffs, 128);
    if (n_sec > 0) {
        vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(coeffs, (vDSP_Length)n_sec, 2);
        for (size_t pos = 0; pos < n_frames; pos += block_size) {
            size_t m = (pos + block_size <= n_frames) ? block_size : (n_frames - pos);
            const float *ins[2] = { work + pos, work + n_frames + pos };
            float *outs[2]      = { out2 + pos, out2 + n_frames + pos };
            vDSP_biquadm(setup, ins, 1, outs, 1, (vDSP_Length)m);
        }
        vDSP_biquadm_DestroySetup(setup);
    } else {
        memcpy(out2, work, 2 * n_frames * sizeof(float));
    }
    free(work);

    /* Stage 2: All active dynamic slots (type 15, 17) AFTER static slots, in strict slot order */
    float *L = out2;
    float *R = out2 + n_frames;
    int dyn_ord = 0;
    for (int i = 0; i < ns; i++) {
        if ((slots[i].state & 2) == 0) continue;
        int tp = slots[i].type;
        if (tp != 15 && tp != 17) continue;

        float att_ms = 0.0f, rel_ms = 0.0f;
        int ar_en = 0;
        if (ar_triplets != NULL && dyn_ord < n_ar) {
            att_ms = ar_triplets[dyn_ord].attack_ms;
            rel_ms = ar_triplets[dyn_ord].release_ms;
            ar_en  = ar_triplets[dyn_ord].enable_ar;
        }
        dyn_ord++;

        if (tp == 15) {
            run_dyn15_2ch(L, R, n_frames, block_size, fs,
                          slots[i].f0, slots[i].f1_q, slots[i].gain_db,
                          slots[i].f2_order, slots[i].f3,
                          slots[i].ch_mask, att_ms, rel_ms, ar_en);
        } else {
            run_dyn17_2ch(L, R, n_frames, block_size, fs,
                          slots[i].f0, slots[i].gain_db,
                          slots[i].f2_order, slots[i].f3,
                          slots[i].ch_mask, att_ms, rel_ms, ar_en);
        }
    }

    /* Stage 3: Output gain, phase flip, mute */
    float out_g = (output_gain_db != 0.0f) ? expf(output_gain_db * (float)(log(10.0) / 20.0)) : 1.0f;
    for (int c = 0; c < 2; c++) {
        float *ch = out2 + c * n_frames;
        if ((mute_mask >> c) & 1) {
            memset(ch, 0, n_frames * sizeof(float));
        } else {
            float scale = ((phase_flip_mask >> c) & 1) ? -out_g : out_g;
            if (scale == -1.0f) {
                vDSP_vneg(ch, 1, ch, 1, (vDSP_Length)n_frames);
            } else if (scale != 1.0f) {
                vDSP_vsmul(ch, 1, &scale, ch, 1, (vDSP_Length)n_frames);
            }
        }
    }
}

/* Full 2-channel AUToneMeister processor (static vDSP_biquadm first, then dynamic slots in order).
 * Always applies AUToneMeister's 1921-sample (0..1920, 40 ms @ 48 kHz) 32-sample chunked quadratic
 * startup crossfade after static+dynamic slots: from full-block-aligned unmorphed base preset to
 * mvsc-morphed bank when active Aux records morph parameters (mvsc > 0), or self-crossfade otherwise.
 * in2 / out2 layout: planar [L(0..n_frames-1), R(0..n_frames-1)].
 */
void tone_process_2ch(const Tone3Slot *in_slots, int n_slots,
                      const ToneAuxRec *aux, int n_aux,
                      const ToneARTriplet *ar_triplets, int n_ar,
                      float mvsc, int max_order, int alg_ver, double fs,
                      const float *in2, float *out2, size_t n_frames, size_t block_size,
                      int phase_flip_mask, int mute_mask,
                      float input_gain_db, float output_gain_db) {
    if (block_size == 0) block_size = n_frames;
    Tone3Slot slots[64];
    int ns = (n_slots > 64) ? 64 : n_slots;
    memcpy(slots, in_slots, (size_t)ns * sizeof(Tone3Slot));

    int has_active_aux = 0;
    if (n_aux > 0 && aux != NULL) {
        for (int i = 0; i < n_aux; i++) {
            if (aux[i].state & 2) { has_active_aux = 1; break; }
        }
        tone_apply_aux_morph(slots, ns, aux, n_aux, mvsc);
    }

    tone_process_2ch_core(slots, ns, ar_triplets, n_ar, max_order, alg_ver, fs,
                          in2, out2, n_frames, block_size,
                          phase_flip_mask, mute_mask, input_gain_db, output_gain_db);

    if (n_frames == 0) return;

    if (has_active_aux && mvsc > 0.0f) {
        size_t ramp_len = (size_t)llround(0.04 * fs); /* 1920 at 48 kHz */
        size_t lim = (n_frames < ramp_len + 1) ? n_frames : (ramp_len + 1);
        /* Render base bank for full block-aligned frames so AR=1 block RMS sees full block_size */
        size_t xf_run = ((lim + block_size - 1) / block_size) * block_size;
        if (xf_run > n_frames) xf_run = n_frames;

        float *in_xf  = (float *)malloc(2 * xf_run * sizeof(float));
        float *old_xf = (float *)malloc(2 * xf_run * sizeof(float));
        memcpy(in_xf,          in2,            xf_run * sizeof(float));
        memcpy(in_xf + xf_run, in2 + n_frames, xf_run * sizeof(float));

        Tone3Slot base_slots[64];
        memcpy(base_slots, in_slots, (size_t)ns * sizeof(Tone3Slot));
        tone_process_2ch_core(base_slots, ns, ar_triplets, n_ar, max_order, alg_ver, fs,
                              in_xf, old_xf, xf_run, block_size,
                              phase_flip_mask, mute_mask, input_gain_db, output_gain_db);

        apply_startup_xfade_two(old_xf, xf_run, out2, n_frames, 2, fs);
        free(in_xf);
        free(old_xf);
    } else {
        apply_startup_xfade_inplace(out2, 2, n_frames, fs);
    }
}
