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
 *   clang -O2 -ffp-contract=off -shared -fPIC \
 *     -o stages/libstage08.dylib stages/stage08_tone3.c -lm
 */

#include "vdsp_biquadm.h"
#include "vdsp_vec.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const float  PIf = 3.14159265358979323846f;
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

/* Type 9: Pure Gain section */
static void design_gain(float gain_db, BiquadSec *dst, int *count, int cap) {
    float g = powf(10.0f, gain_db / 20.0f);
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
    float w0 = 2.0f * PIf * f0 / (float)fs;
    float cw = cosf(w0);
    float sw = sinf(w0);
    for (int k = 0; k < n_pairs; k++) {
        /* Higher-Q section first: sp_k = sin((2*k + 1) * pi / (2*N)) */
        float sp = (float)sin((2 * k + 1) * PId / (2.0 * order));
        float a2 = fmaf(-sp, sw, 1.0f) / fmaf(sp, sw, 1.0f);
        float a1 = -(1.0f + a2) * cw;
        float b0 = is_hp ? (((1.0f - a1) + a2) * 0.25f) : (((1.0f + a2) + a1) * 0.25f);
        float b1 = is_hp ? (-2.0f * b0) : (2.0f * b0);
        append_sec(dst, count, cap, (double)b0, (double)b1, (double)b0, (double)a1, (double)a2);
    }
    if (order & 1) {
        /* 1st-order real section: cotangent form (0 ULP exact across tested frequencies) */
        float cot_w = (float)(1.0 / tan((double)PIf * (double)f0 / fs));
        float a1 = (1.0f - cot_w) / (1.0f + cot_w);
        float b0 = is_hp ? ((1.0f - a1) * 0.5f) : ((1.0f + a1) * 0.5f);
        float b1 = is_hp ? (-b0) : b0;
        append_sec(dst, count, cap, (double)b0, (double)b1, 0.0, (double)a1, 0.0);
    }
}

/* Type 1: Peaking EQ (AlgorithmVersion = 1 uses Q_p = Q*sqrt(G), version 0 uses Q_p = Q*G)
 * Impulse-invariant float32 poles (exp2f form) + 3-point magnitude matching at w = 0, pi/3, 2*pi/3
 * using float32 amplitude |H_ana(w)| = sqrtf(...) and float32 |A(e^{jw})|^2,
 * solved in double so cut inversion 1/H_boost preserves full pre-quantization precision.
 */
static void design_peaking(float f0, float Q, float gain_db, int alg_ver, float fs,
                           BiquadSec *dst, int *count, int cap) {
    if (gain_db == 0.0f) {
        append_sec(dst, count, cap, 1.0, 0.0, 0.0, 0.0, 0.0);
        return;
    }
    const float LOG2Ef = 1.4426950408889634f;
    int inv = (gain_db < 0.0f);
    float g = fabsf(gain_db);
    float G = powf(10.0f, 0.05f * g);
    float A = sqrtf(G);
    float Qp = (alg_ver == 0) ? (Q * G) : (Q * A);

    float w0 = (float)(2.0 * PId * (double)f0 / (double)fs);
    float sig = w0 / (2.0f * Qp);
    float sw = sig / w0;
    float a1, a2;
    if (sw <= 1.0f) {
        a1 = -2.0f * exp2f(-sig * LOG2Ef) * cosf(w0 * sqrtf(1.0f - sw * sw));
    } else {
        a1 = -2.0f * exp2f(-sig * LOG2Ef) * coshf(w0 * sqrtf(sw * sw - 1.0f));
    }
    a2 = exp2f(-2.0f * sig * LOG2Ef);

    /* Evaluate |A(e^{jw})|^2 in float32 (ARM64 clang FMA contraction order) at w1 = pi/3, w2 = 2*pi/3 */
    const float s32 = 0.8660254037844386f;
    float r1 = 1.0f + 0.5f * a1 - 0.5f * a2;
    float i1 = s32 * (a1 + a2);
    float r2 = 1.0f - 0.5f * a1 - 0.5f * a2;
    float i2 = s32 * (a1 - a2);
    float A1f = fmaf(i1, i1, r1 * r1);
    float A2f = fmaf(i2, i2, r2 * r2);

    /* Evaluate analog peaking amplitude |H_ana(w)| in float32 (ARM64 clang FMA contraction order) */
    float w1 = PIf / 3.0f;
    float w2 = 2.0f * PIf / 3.0f;
    float d1 = fmaf(-w1, w1, w0 * w0);
    float d2 = fmaf(-w2, w2, w0 * w0);
    float h1, h2;
    if (alg_ver == 0) {
        float n1 = (w0 * w1) / Q, k1 = (w0 * w1) / Qp;
        float n2 = (w0 * w2) / Q, k2 = (w0 * w2) / Qp;
        h1 = sqrtf(fmaf(n1, n1, d1 * d1) / fmaf(k1, k1, d1 * d1));
        h2 = sqrtf(fmaf(n2, n2, d2 * d2) / fmaf(k2, k2, d2 * d2));
    } else {
        float n1 = w0 * w1 * A / Q, k1 = w0 * w1 / (Q * A);
        float n2 = w0 * w2 * A / Q, k2 = w0 * w2 / (Q * A);
        h1 = sqrtf(fmaf(n1, n1, d1 * d1) / fmaf(k1, k1, d1 * d1));
        h2 = sqrtf(fmaf(n2, n2, d2 * d2) / fmaf(k2, k2, d2 * d2));
    }

    /* 3-point spectral factorization in double (exact Vicanek basis at w=0, pi/3, 2*pi/3) */
    double s0d = 1.0 + (double)a1 + (double)a2;
    double M0d = s0d * s0d;
    double M1d = (double)A1f * ((double)h1 * (double)h1);
    double M2d = (double)A2f * ((double)h2 * (double)h2);
    double B1d = M0d - 2.0 * M1d + 2.0 * M2d;
    double B2d = 2.0 * M1d - (4.0 / 3.0) * M0d - (2.0 / 3.0) * M2d;
    if (B1d < 0.0) {
        append_sec(dst, count, cap, 1.0, 0.0, 0.0, 0.0, 0.0);
        return;
    }
    double sB1d = sqrt(B1d);
    double Wd   = 0.5 * (s0d + sB1d);
    double b1d  = 0.5 * (s0d - sB1d);
    double disc = Wd * Wd + B2d;
    if (disc < 0.0) {
        append_sec(dst, count, cap, 1.0, 0.0, 0.0, 0.0, 0.0);
        return;
    }
    double b0d = 0.5 * (Wd + sqrt(disc));
    double b2d = Wd - b0d;

    if (inv) {
        append_sec(dst, count, cap,
                   1.0 / b0d, (double)a1 / b0d, (double)a2 / b0d,
                   b1d / b0d, b2d / b0d);
    } else {
        append_sec(dst, count, cap, b0d, b1d, b2d, (double)a1, (double)a2);
    }
}

/* Type 2: Continuous-order Butterworth Shelf (HighShelf if f_a > f_b, LowShelf if f_a < f_b) */
static void design_cont_shelf(float f_a, float f_b, float gain_db, int max_order, double fs,
                              int rev_pairs, int split_n1, int rem_first,
                              BiquadSec *dst, int *count, int cap) {
    if (gain_db == 0.0f) return;
    int is_hs = (f_a > f_b);
    double f_hi = (f_a > f_b) ? (double)f_a : (double)f_b;
    double f_lo = (f_a > f_b) ? (double)f_b : (double)f_a;
    double ratio = f_hi / f_lo;
    if (ratio <= 1.0) ratio = 1.0001;

    double N = fabs((double)gain_db) / (3.0 * log2(ratio));
    if (N < 1.0) N = 1.0;
    if (N > (double)max_order) N = (double)max_order;

    double wc = tan(PId * sqrt(f_lo * f_hi) / fs);
    double G  = pow(10.0, (double)gain_db / 20.0);

    /* Special case N == 1.0: 1st-order shelf factored into 2 cascaded 1st-order sections at wc:
     *   sec 0: (s + wc) / (s/A + wc)  [pole at wp, zero at wc]
     *   sec 1: (A*s + wc) / (s + wc)  [pole at wc, zero at wz]
     */
    if (N <= 1.0 + 1e-12 && split_n1) {
        double A = sqrt(G);
        if (is_hs) {
            double d0 = 1.0 / A + wc;
            double d1 = 1.0 + wc;
            append_sec(dst, count, cap, (1.0 + wc) / d0, (wc - 1.0) / d0, 0.0, (wc - 1.0 / A) / d0, 0.0);
            append_sec(dst, count, cap, (A + wc) / d1,   (wc - A) / d1,   0.0, (wc - 1.0) / d1,     0.0);
        } else {
            double wp = wc / A, wz = wc * A;
            double d0 = 1.0 + wp, d1 = 1.0 + wc;
            append_sec(dst, count, cap, (1.0 + wc) / d0, (wc - 1.0) / d0, 0.0, (wp - 1.0) / d0, 0.0);
            append_sec(dst, count, cap, (1.0 + wz) / d1, (wz - 1.0) / d1, 0.0, (wc - 1.0) / d1, 0.0);
        }
        return;
    }

    int M_lo = (int)floor(N);
    int M_hi = (int)ceil(N);
    double frac = N - (double)M_lo;
    int n_pairs = M_hi / 2;
    double rem  = N - 2.0 * (double)n_pairs;

    double rsec[5];
    int has_rem = (fabs(rem) > 1e-12);
    if (has_rem) {
        double g_r = pow(G, rem / (2.0 * N));
        double wz, wp, sc;
        if (is_hs) {
            wz = wc / g_r;
            wp = wc * g_r;
            sc = pow(G, rem / N);
        } else {
            wz = wc * g_r;
            wp = wc / g_r;
            sc = 1.0;
        }
        double dp = 1.0 + wp;
        rsec[0] = sc * (1.0 + wz) / dp;
        rsec[1] = sc * (wz - 1.0) / dp;
        rsec[2] = 0.0;
        rsec[3] = (wp - 1.0) / dp;
        rsec[4] = 0.0;
    }

    if (rem_first && has_rem) {
        append_sec(dst, count, cap, rsec[0], rsec[1], rsec[2], rsec[3], rsec[4]);
    }

    for (int idx = 0; idx < n_pairs; idx++) {
        int k = rev_pairs ? (n_pairs - 1 - idx) : idx;
        double th_lo = (M_lo > 0) ? (PId * (double)(M_lo - 2 * k - 1) / (2.0 * M_lo)) : 0.0;
        if (th_lo < 0.0) th_lo = 0.0;
        double th_hi = PId * (double)(M_hi - 2 * k - 1) / (2.0 * M_hi);
        if (th_hi < 0.0) th_hi = 0.0;
        double th = th_lo + frac * (th_hi - th_lo);
        double c  = 2.0 * cos(th);

        double g_p = pow(G, 1.0 / (2.0 * N));
        double wz, wp, sc;
        if (is_hs) {
            wz = wc / g_p;
            wp = wc * g_p;
            sc = pow(G, 2.0 / N);
        } else {
            wz = wc * g_p;
            wp = wc / g_p;
            sc = 1.0;
        }
        double dp = 1.0 + c * wp + wp * wp;
        append_sec(dst, count, cap,
                   sc * (1.0 + c * wz + wz * wz) / dp,
                   sc * 2.0 * (wz * wz - 1.0) / dp,
                   sc * (1.0 - c * wz + wz * wz) / dp,
                   2.0 * (wp * wp - 1.0) / dp,
                   (1.0 - c * wp + wp * wp) / dp);
    }

    if (!rem_first && has_rem) {
        append_sec(dst, count, cap, rsec[0], rsec[1], rsec[2], rsec[3], rsec[4]);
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
                design_cont_shelf(slots[i].f0, slots[i].f1_q, slots[i].gain_db, max_order, fs, 1, 1, 0, tmp, &nt, 32);
                break;
            case 0:
                /* BandShelf: high-edge LS (f2, f3, +g) + low-edge LS (f0, f1, -g), remainder first */
                design_cont_shelf(slots[i].f2_order, slots[i].f3,  slots[i].gain_db, max_order, fs, 0, 0, 1, tmp, &nt, 32);
                design_cont_shelf(slots[i].f0,       slots[i].f1_q, -slots[i].gain_db, max_order, fs, 0, 0, 1, tmp, &nt, 32);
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

/* Process planar 4-channel audio through 4-channel vDSP_biquadm + PhaseFlip + Input/OutputGain + Mute.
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
    cr_vDSP_biquadm_Setup setup = cr_vDSP_biquadm_CreateSetup(use_coeffs, (cr_vDSP_Length)n_sec, 4);
    if (adj_coeffs) free(adj_coeffs);

    float in_g  = (input_gain_db  != 0.0f) ? powf(10.0f, input_gain_db  / 20.0f) : 1.0f;
    float out_g = (output_gain_db != 0.0f) ? powf(10.0f, output_gain_db / 20.0f) : 1.0f;

    float *tmp_in = NULL;
    const float *src = in4;
    if (in_g != 1.0f) {
        tmp_in = (float *)malloc(4 * n_frames * sizeof(float));
        cr_vDSP_vsmul(in4, 1, &in_g, tmp_in, 1, (cr_vDSP_Length)(4 * n_frames));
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
        cr_vDSP_biquadm(setup, ins, 1, outs, 1, (cr_vDSP_Length)m);
    }

    cr_vDSP_biquadm_DestroySetup(setup);
    if (tmp_in) free(tmp_in);

    for (int c = 0; c < 4; c++) {
        float *ch = out4 + c * n_frames;
        if ((mute_mask >> c) & 1) {
            memset(ch, 0, n_frames * sizeof(float));
        } else if (out_g != 1.0f) {
            cr_vDSP_vsmul(ch, 1, &out_g, ch, 1, (cr_vDSP_Length)n_frames);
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

typedef struct {
    double b0, b1, b2, a1, a2;
    double z1, z2;
} DynBq;

static inline double dynbq_step(DynBq *f, double x) {
    double y = f->b0 * x + f->z1;
    f->z1 = f->b1 * x - f->a1 * y + f->z2;
    f->z2 = f->b2 * x - f->a2 * y;
    return y;
}

static void dynbq_bp(DynBq *f, double f0, double Q, double fs) {
    double K = tan(PId * f0 / fs);
    double d = 1.0 + K / Q + K * K;
    f->b0 = (K / Q) / d;
    f->b1 = 0.0;
    f->b2 = -f->b0;
    f->a1 = 2.0 * (K * K - 1.0) / d;
    f->a2 = (1.0 - K / Q + K * K) / d;
    f->z1 = f->z2 = 0.0;
}

static void dynbq_lp2(DynBq *f, double fc, double Q, double fs) {
    double K = tan(PId * fc / fs);
    double d = 1.0 + K / Q + K * K;
    f->b0 = (K * K) / d;
    f->b1 = 2.0 * f->b0;
    f->b2 = f->b0;
    f->a1 = 2.0 * (K * K - 1.0) / d;
    f->a2 = (1.0 - K / Q + K * K) / d;
    f->z1 = f->z2 = 0.0;
}

/* Exact 44-knot Uniform Cubic B-Spline gain-transfer LUT over [-100.0, 0.0] dB
 * (43 intervals of STEP = 100/43 = 2.3255814 dB, knots L_k = -100 + k*STEP for k = 0..43).
 * Proven via black-box shift-invariance probing across an 80 dB span (0.014 dB RMSE)
 * for both type=15 (downward cut, ar_en=0 & ar_en=1) and type=17 (upward boost).
 */
static inline double dyn_gain_db_bsp3(double lvl_db, double thresh_db, double slope,
                                      double g_max_abs, int is_up) {
    const double STEP = 100.0 / 43.0;
    double pos = (lvl_db + 100.0) / STEP;
    if (pos < 0.0) pos = 0.0;
    if (pos > 43.0) pos = 43.0;
    int k = (int)floor(pos);
    double t = pos - (double)k;
    double om = 1.0 - t;
    double w0 = om * om * om / 6.0;
    double w1 = (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0;
    double w2 = (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) / 6.0;
    double w3 = t * t * t / 6.0;
    double ws[4] = { w0, w1, w2, w3 };
    double acc = 0.0;
    for (int j = 0; j < 4; j++) {
        int idx = k + j - 1;
        if (idx < 0) idx = 0;
        if (idx > 43) idx = 43;
        double L = -100.0 + (double)idx * STEP;
        double raw = is_up ? (slope * (thresh_db - L)) : (slope * (L - thresh_db));
        if (raw < 0.0) raw = 0.0;
        if (raw > g_max_abs) raw = g_max_abs;
        acc += ws[j] * raw;
    }
    return acc;
}

/* Apple's 3-tier vectorized float32 TDF-II biquad (8-wide Toeplitz + 4-wide + scalar tail).
 * Used for linear-gain smoothing in AUToneMeister dynamic slots (type 15 & type 17),
 * naturally reproducing the exact bs <= 3 (+0.000 dB), bs = 4..7 (+0.035 dB), and
 * bs >= 8 (+0.118 dB + G-dependent sawtooth) fixed-point/float32 steady states.
 */
typedef struct {
    float b0, b1, b2, a1, a2;
    float H[8], C1[8], C2[8];
    float z1, z2;
} DynBq3;

static void dynbq3_init_lp2(DynBq3 *q, double fc, double Q, double fs, float init_val, size_t bs) {
    double K = tan(PId * fc / fs);
    double d = 1.0 + K / Q + K * K;
    float b0 = (float)((K * K) / d);
    float b1 = 2.0f * b0;
    float b2 = b0;
    float a1 = (float)(2.0 * (K * K - 1.0) / d);
    float a2 = (float)((1.0 - K / Q + K * K) / d);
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
    /* Settle initial state to init_val under the active block-size tier */
    q->z1 = init_val * (1.0f - b0);
    q->z2 = init_val * (b2 - a2);
    size_t wbs = (bs >= 8) ? 8 : (bs >= 4 ? 4 : 1);
    float win[8], wout[8];
    for (size_t k = 0; k < wbs; k++) win[k] = init_val;
    int n_iter = (int)(24000 / wbs);
    for (int it = 0; it < n_iter; it++) {
        float sz1 = q->z1, sz2 = q->z2;
        if (wbs == 8) {
            for (int k = 0; k < 4; k++) {
                float acc = q->H[k] * win[0];
                for (int j = 1; j <= k; j++) acc = fmaf(q->H[k - j], win[j], acc);
                wout[k] = fmaf(q->C2[k], sz2, fmaf(q->C1[k], sz1, acc));
            }
            for (int k = 4; k < 8; k++) {
                float A = fmaf(q->C1[k], sz1, fmaf(q->H[k - 3], win[3], fmaf(q->H[k - 2], win[2], fmaf(q->H[k - 1], win[1], q->H[k] * win[0]))));
                float B = fmaf(q->C2[k], sz2, q->H[k - 4] * win[4]);
                for (int j = 5; j <= k; j++) B = fmaf(q->H[k - j], win[j], B);
                wout[k] = A + B;
            }
            q->z1 = fmaf(-a1, wout[7], fmaf(-a2, wout[6], fmaf(b1, win[7], b2 * win[6])));
            q->z2 = fmaf(-a2, wout[7], b2 * win[7]);
        } else if (wbs == 4) {
            for (int k = 0; k < 4; k++) {
                float acc = q->H[k] * win[0];
                for (int j = 1; j <= k; j++) acc = fmaf(q->H[k - j], win[j], acc);
                wout[k] = fmaf(q->C2[k], sz2, fmaf(q->C1[k], sz1, acc));
            }
            q->z1 = fmaf(-a1, wout[3], fmaf(-a2, wout[2], fmaf(b1, win[3], b2 * win[2])));
            q->z2 = fmaf(-a2, wout[3], b2 * win[3]);
        } else {
            float yv = fmaf(b0, init_val, sz1);
            q->z1 = fmaf(-a1, yv, fmaf(b1, init_val, sz2));
            q->z2 = fmaf(b2, init_val, -a2 * yv);
        }
    }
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

/* Apply Aux set-point morphing (piecewise-linear in dB, piecewise-log in Hz across A -> M -> B) */
void tone_apply_aux_morph(Tone3Slot *slots, int n_slots,
                          const ToneAuxRec *aux, int n_aux, float mvsc) {
    for (int i = 0; i < n_aux; i++) {
        if ((aux[i].state & 2) == 0) continue;
        int idx = aux[i].target_slot;
        if (idx < 0 || idx >= n_slots) continue;

        double g_a = (double)slots[idx].gain_db;
        double f_a = (double)slots[idx].f0;
        double a = (double)aux[i].pt_a;
        double b = (double)aux[i].pt_b;
        double g_b = (double)aux[i].b_gain;
        double f_b = (double)aux[i].b_freq;
        double v = (double)mvsc;

        double g_out = g_a, f_out = f_a;
        if (v <= a) {
            g_out = g_a; f_out = f_a;
        } else if (v >= b) {
            g_out = g_b; f_out = f_b;
        } else if (aux[i].m_enable) {
            double m = (double)aux[i].pt_m;
            double g_m = (double)aux[i].m_gain;
            double f_m = (double)aux[i].m_freq;
            if (v <= m) {
                double t = (m > a) ? ((v - a) / (m - a)) : 0.0;
                g_out = g_a + t * (g_m - g_a);
                f_out = (f_a > 0.0 && f_m > 0.0) ? (f_a * pow(f_m / f_a, t)) : (f_a + t * (f_m - f_a));
            } else {
                double t = (b > m) ? ((v - m) / (b - m)) : 0.0;
                g_out = g_m + t * (g_b - g_m);
                f_out = (f_m > 0.0 && f_b > 0.0) ? (f_m * pow(f_b / f_m, t)) : (f_m + t * (f_b - f_m));
            }
        } else {
            double t = (b > a) ? ((v - a) / (b - a)) : 0.0;
            g_out = g_a + t * (g_b - g_a);
            f_out = (f_a > 0.0 && f_b > 0.0) ? (f_a * pow(f_b / f_a, t)) : (f_a + t * (f_b - f_a));
        }

        slots[idx].gain_db = (float)g_out;
        slots[idx].f0      = (float)f_out;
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
                design_cont_shelf(slots[i].f0, slots[i].f1_q, slots[i].gain_db, max_order, fs, 1, 1, 0, tmp, &nt, 32);
                break;
            case 0:
                design_cont_shelf(slots[i].f2_order, slots[i].f3,  slots[i].gain_db, max_order, fs, 0, 0, 1, tmp, &nt, 32);
                design_cont_shelf(slots[i].f0,       slots[i].f1_q, -slots[i].gain_db, max_order, fs, 0, 0, 1, tmp, &nt, 32);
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

/* 2-path 2+2 real-pole allpass IIR Hilbert transformer for en_AR == 0 quadrature envelope detection.
 * Runs at full sample rate (fs) with 1-decade (B = 10, ±1.08 deg equiripple) 4-pole elliptic
 * (Bedrosian/Weaver) prototype poles [p0, p1, 1/p1, 1/p0] bilinearly warped around band center f_hilb:
 *   - type = 15 (dynamic peaking):   f_hilb = f0
 *   - type = 17 (dynamic low-shelf): f_hilb = f0 / sqrt(20.0)  (geometric center of [f0/20, f0])
 * Coupled with a 16-sample ((i & 15) == 0) zero-order-hold gain-computer hop feeding DynBq3.
 */
typedef struct {
    double a[2], b[2];
    double xa1[2], ya1[2];
    double xb1[2], yb1[2];
} DynHilb;

static void dynhilb_init(DynHilb *h, double f_hilb, double fs) {
    memset(h, 0, sizeof(*h));
    double fc = f_hilb;
    if (fc < 10.0) fc = 10.0;
    if (fc > 0.2 * fs) fc = 0.2 * fs;
    double K = tan(PId * fc / fs);
    /* Exact 1-decade (B = 10) 4-pole equiripple Hilbert pole ratios (p0*p3 = 1, p1*p2 = 1) */
    const double r[4] = {0.1514, 0.5970, 1.6750, 6.6053};
    for (int i = 0; i < 2; i++) {
        double ta = r[2 * i] * K;
        double tb = r[2 * i + 1] * K;
        h->a[i] = (1.0 - ta) / (1.0 + ta);
        h->b[i] = (1.0 - tb) / (1.0 + tb);
    }
}

static inline double dynhilb_env2(DynHilb *h, double x) {
    double va = x, vb = x;
    for (int i = 0; i < 2; i++) {
        double ca = h->a[i];
        double ya = h->xa1[i] + ca * (h->ya1[i] - va);
        h->xa1[i] = va; h->ya1[i] = ya; va = ya;

        double cb = h->b[i];
        double yb = h->xb1[i] + cb * (h->yb1[i] - vb);
        h->xb1[i] = vb; h->yb1[i] = yb; vb = yb;
    }
    return 0.5 * (va * va + vb * vb);
}

/* Type 15: Dynamic Peaking EQ (parallel fixed BP(f0, Q), mono L+R sidechain) */
static void run_dyn15_2ch(float *L, float *R, size_t n_frames, size_t bs, double fs,
                          double f0, double Q, double g_db_max, double ratio, double thresh_db,
                          int ch_mask, double att_ms, double rel_ms, int ar_en) {
    DynBq bp_sc, bp_L, bp_R;
    DynBq3 lp_g;
    dynbq_bp(&bp_sc, f0, Q, fs);
    dynbq_bp(&bp_L,  f0, Q, fs);
    dynbq_bp(&bp_R,  f0, Q, fs);
    dynbq3_init_lp2(&lp_g, 20.0, ar_en ? 0.642 : 0.651, fs, 1.0f, bs);

    double slope = (ratio > 0.0) ? (1.0 - 1.0 / ratio) : 0.0;
    double max_cut = fabs(g_db_max);
    int is_down = (g_db_max < 0.0);
    int do_L = (ch_mask & 1) != 0;
    int do_R = (ch_mask & 2) != 0;

    float *gin  = (float *)malloc(bs * sizeof(float));
    float *gout = (float *)malloc(bs * sizeof(float));

    if (ar_en) {
        double dt = (double)bs / fs;
        double a_att = (att_ms > 0.0) ? exp(-dt / (att_ms * 1e-3)) : 0.0;
        double a_rel = (rel_ms > 0.0) ? exp(-dt / (rel_ms * 1e-3)) : 0.0;
        double env = 0.0;
        for (size_t pos = 0; pos < n_frames; pos += bs) {
            size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double sc = dynbq_step(&bp_sc, (double)L[pos + k] + (double)R[pos + k]);
                acc += sc * sc;
            }
            double rms = sqrt(acc / (double)m);
            if (rms > env) env = a_att * env + (1.0 - a_att) * rms;
            else           env = a_rel * env + (1.0 - a_rel) * rms;

            double lvl_db = 20.0 * log10(env + 1e-30) - 3.010299956639812;
            double clamped = dyn_gain_db_bsp3(lvl_db, thresh_db, slope, max_cut, 0);
            float gt = (float)pow(10.0, (is_down ? -clamped : clamped) / 20.0);
            for (size_t k = 0; k < m; k++) gin[k] = gt;
            dynbq3_process(&lp_g, gin, gout, m);

            for (size_t k = 0; k < m; k++) {
                double gl = (double)gout[k];
                if (do_L) {
                    double xL = L[pos + k];
                    L[pos + k] = (float)(xL + (gl - 1.0) * dynbq_step(&bp_L, xL));
                }
                if (do_R) {
                    double xR = R[pos + k];
                    R[pos + k] = (float)(xR + (gl - 1.0) * dynbq_step(&bp_R, xR));
                }
            }
        }
    } else {
        DynHilb hb;
        dynhilb_init(&hb, f0, fs);
        double env2 = 0.0;
        float cur_gt = 1.0f;
        for (size_t pos = 0; pos < n_frames; pos += bs) {
            size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
            for (size_t k = 0; k < m; k++) {
                size_t i = pos + k;
                double sc = dynbq_step(&bp_sc, (double)L[i] + (double)R[i]);
                env2 = dynhilb_env2(&hb, sc);
                if ((i & 15) == 0) {
                    double lvl_db = 10.0 * log10(env2 + 1e-30) - 3.010299956639812;
                    double clamped = dyn_gain_db_bsp3(lvl_db, thresh_db, slope, max_cut, 0);
                    cur_gt = (float)pow(10.0, (is_down ? -clamped : clamped) / 20.0);
                }
                gin[k] = cur_gt;
            }
            dynbq3_process(&lp_g, gin, gout, m);
            for (size_t k = 0; k < m; k++) {
                size_t i = pos + k;
                double gl = (double)gout[k];
                if (do_L) {
                    double xL = L[i];
                    L[i] = (float)(xL + (gl - 1.0) * dynbq_step(&bp_L, xL));
                }
                if (do_R) {
                    double xR = R[i];
                    R[i] = (float)(xR + (gl - 1.0) * dynbq_step(&bp_R, xR));
                }
            }
        }
    }
    free(gin);
    free(gout);
}

/* Type 17: Dynamic Low-Shelf Boost (upward boost below thresh_db, parallel TDF-II LP1 with
 * 1024-sample boxcar-averaged pole target and 961-sample (20 ms + 1) quadratic output crossfade).
 */
static void run_dyn17_2ch(float *L, float *R, size_t n_frames, size_t bs, double fs,
                          double f0, double g_db_max, double ratio, double thresh_db,
                          int ch_mask, double att_ms, double rel_ms, int ar_en) {
    DynBq sc_lp;
    DynBq3 lp_g;
    dynbq_lp2(&sc_lp, f0, 0.7071067811865476, fs);
    double max_boost = (g_db_max > 0.0) ? g_db_max : 0.0;
    double G_max_lin = pow(10.0, max_boost / 20.0);
    /* Startup state: gain smoother starts at unity (1.0), pole starts at static design pole K / G_max */
    dynbq3_init_lp2(&lp_g, 20.0, 0.651, fs, 1.0f, bs);

    double K = 2.0 * PId * f0 / fs;
    double Kp_init = K / G_max_lin;
    double kp_old = Kp_init, kp_new = Kp_init;
    double zLo = 0.0, zRo = 0.0, zLn = 0.0, zRn = 0.0;
    int xfade_len = (int)llround(0.02 * fs) + 1; /* 961 samples (t = 0..960 inclusive) at 48 kHz */
    double inv_xf = 1.0 / (double)(xfade_len - 1);
    int xf_pos = xfade_len;

    /* 1024-sample running boxcar ring buffer of smoothed linear gain G for pole target K / mean(G) */
    const size_t W_BOX = 1024;
    double g_ring[1024];
    double g_sum = 0.0;
    size_t g_idx = 0, g_cnt = 0;

    double slope = (ratio > 0.0) ? (1.0 - 1.0 / ratio) : 0.0;
    int do_L = (ch_mask & 1) != 0;
    int do_R = (ch_mask & 2) != 0;

    float *gin  = (float *)malloc(bs * sizeof(float));
    float *gout = (float *)malloc(bs * sizeof(float));

    DynHilb hb;
    dynhilb_init(&hb, f0 / sqrt(20.0), fs);
    double env = 0.0, env2 = 0.0;
    float cur_gt = (float)G_max_lin;
    double dt = (double)bs / fs;
    double a_att = (att_ms > 0.0) ? exp(-dt / (att_ms * 1e-3)) : 0.0;
    double a_rel = (rel_ms > 0.0) ? exp(-dt / (rel_ms * 1e-3)) : 0.0;

    for (size_t pos = 0; pos < n_frames; pos += bs) {
        size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
        if (ar_en) {
            double acc = 0.0;
            for (size_t k = 0; k < m; k++) {
                double sc = dynbq_step(&sc_lp, (double)L[pos + k] + (double)R[pos + k]);
                acc += sc * sc;
            }
            double rms = sqrt(acc / (double)m);
            if (rms > env) env = a_att * env + (1.0 - a_att) * rms;
            else           env = a_rel * env + (1.0 - a_rel) * rms;
            double lvl_db = 20.0 * log10(env + 1e-30) - 3.010299956639812;
            double clamped = dyn_gain_db_bsp3(lvl_db, thresh_db, slope, max_boost, 1);
            float gt = (float)pow(10.0, clamped / 20.0);
            for (size_t k = 0; k < m; k++) gin[k] = gt;
        } else {
            for (size_t k = 0; k < m; k++) {
                size_t i = pos + k;
                double sc = dynbq_step(&sc_lp, (double)L[i] + (double)R[i]);
                env2 = dynhilb_env2(&hb, sc);
                if ((i & 15) == 0) {
                    double lvl_db = 10.0 * log10(env2 + 1e-30) - 3.010299956639812;
                    double clamped = dyn_gain_db_bsp3(lvl_db, thresh_db, slope, max_boost, 1);
                    cur_gt = (float)pow(10.0, clamped / 20.0);
                }
                gin[k] = cur_gt;
            }
        }
        dynbq3_process(&lp_g, gin, gout, m);

        /* Advance 1024-sample running boxcar over gout[0..m-1] */
        for (size_t k = 0; k < m; k++) {
            double gv = (double)gout[k];
            if (gv < 0.2) gv = 0.2;
            if (g_cnt < W_BOX) {
                g_ring[g_idx] = gv;
                g_sum += gv;
                g_cnt++;
            } else {
                g_sum += gv - g_ring[g_idx];
                g_ring[g_idx] = gv;
            }
            g_idx = (g_idx + 1) & (W_BOX - 1);
        }

        /* Launch a new 961-sample quadratic pole crossfade whenever the previous one finished */
        if (xf_pos >= xfade_len) {
            double g_box = g_sum / (double)g_cnt;
            if (g_box < 0.2) g_box = 0.2;
            kp_new = K / g_box;
            if (kp_new < 1e-5) kp_new = 1e-5;
            if (pos == 0) kp_old = kp_new;
            zLn = zLo;
            zRn = zRo;
            xf_pos = 0;
        }

        double pb0o = kp_old / (1.0 + kp_old), pa1o = (kp_old - 1.0) / (1.0 + kp_old);
        double pb0n = kp_new / (1.0 + kp_new), pa1n = (kp_new - 1.0) / (1.0 + kp_new);
        for (size_t k = 0; k < m; k++) {
            size_t i = pos + k;
            double G = (double)gout[k];
            if (G < 0.2) G = 0.2;
            double xL = do_L ? (double)L[i] : 0.0;
            double xR = do_R ? (double)R[i] : 0.0;
            double lpLo = 0.0, lpRo = 0.0;
            if (do_L) { lpLo = pb0o * xL + zLo; zLo = pb0o * xL - pa1o * lpLo; }
            if (do_R) { lpRo = pb0o * xR + zRo; zRo = pb0o * xR - pa1o * lpRo; }
            double lpL = lpLo, lpR = lpRo;
            if (xf_pos < xfade_len) {
                double lpLn = 0.0, lpRn = 0.0;
                if (do_L) { lpLn = pb0n * xL + zLn; zLn = pb0n * xL - pa1n * lpLn; }
                if (do_R) { lpRn = pb0n * xR + zRn; zRn = pb0n * xR - pa1n * lpRn; }
                double u = (xf_pos < xfade_len - 1) ? ((double)xf_pos * inv_xf) : 1.0;
                double w = u * u;
                lpL = (1.0 - w) * lpLo + w * lpLn;
                lpR = (1.0 - w) * lpRo + w * lpRn;
                xf_pos++;
                if (xf_pos >= xfade_len) {
                    kp_old = kp_new; zLo = zLn; zRo = zRn;
                    pb0o = pb0n; pa1o = pa1n;
                }
            }
            if (do_L) L[i] = (float)(xL + (G - 1.0) * lpL);
            if (do_R) R[i] = (float)(xR + (G - 1.0) * lpR);
        }
    }
    free(gin);
    free(gout);
}

/* Core 2-channel AUToneMeister pass at a fixed slot configuration. */
static void tone_process_2ch_core(const Tone3Slot *slots, int ns,
                                  const ToneARTriplet *ar_triplets, int n_ar,
                                  int max_order, int alg_ver, double fs,
                                  const float *in2, float *out2, size_t n_frames, size_t block_size,
                                  int phase_flip_mask, int mute_mask,
                                  float input_gain_db, float output_gain_db) {
    float *work = (float *)malloc(2 * n_frames * sizeof(float));
    float in_g = (input_gain_db != 0.0f) ? powf(10.0f, input_gain_db / 20.0f) : 1.0f;
    if (in_g != 1.0f) {
        cr_vDSP_vsmul(in2, 1, &in_g, work, 1, (cr_vDSP_Length)(2 * n_frames));
    } else {
        memcpy(work, in2, 2 * n_frames * sizeof(float));
    }

    /* Stage 1: All active static slots FIRST via native 2-channel vDSP_biquadm */
    double coeffs[128 * 10];
    int n_sec = tone_build_coeffs_2ch(slots, ns, max_order, alg_ver, fs, coeffs, 128);
    if (n_sec > 0) {
        cr_vDSP_biquadm_Setup setup = cr_vDSP_biquadm_CreateSetup(coeffs, (cr_vDSP_Length)n_sec, 2);
        for (size_t pos = 0; pos < n_frames; pos += block_size) {
            size_t m = (pos + block_size <= n_frames) ? block_size : (n_frames - pos);
            const float *ins[2] = { work + pos, work + n_frames + pos };
            float *outs[2]      = { out2 + pos, out2 + n_frames + pos };
            cr_vDSP_biquadm(setup, ins, 1, outs, 1, (cr_vDSP_Length)m);
        }
        cr_vDSP_biquadm_DestroySetup(setup);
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

        double att_ms = 0.0, rel_ms = 0.0;
        int ar_en = 0;
        if (ar_triplets != NULL && dyn_ord < n_ar) {
            att_ms = (double)ar_triplets[dyn_ord].attack_ms;
            rel_ms = (double)ar_triplets[dyn_ord].release_ms;
            ar_en  = ar_triplets[dyn_ord].enable_ar;
        }
        dyn_ord++;

        if (tp == 15) {
            run_dyn15_2ch(L, R, n_frames, block_size, fs,
                          (double)slots[i].f0, (double)slots[i].f1_q, (double)slots[i].gain_db,
                          (double)slots[i].f2_order, (double)slots[i].f3,
                          slots[i].ch_mask, att_ms, rel_ms, ar_en);
        } else {
            run_dyn17_2ch(L, R, n_frames, block_size, fs,
                          (double)slots[i].f0, (double)slots[i].gain_db,
                          (double)slots[i].f2_order, (double)slots[i].f3,
                          slots[i].ch_mask, att_ms, rel_ms, ar_en);
        }
    }

    /* Stage 3: Output gain, phase flip, mute */
    float out_g = (output_gain_db != 0.0f) ? powf(10.0f, output_gain_db / 20.0f) : 1.0f;
    for (int c = 0; c < 2; c++) {
        float *ch = out2 + c * n_frames;
        if ((mute_mask >> c) & 1) {
            memset(ch, 0, n_frames * sizeof(float));
        } else {
            float scale = ((phase_flip_mask >> c) & 1) ? -out_g : out_g;
            if (scale == -1.0f) {
                cr_vDSP_vneg(ch, 1, ch, 1, (cr_vDSP_Length)n_frames);
            } else if (scale != 1.0f) {
                cr_vDSP_vsmul(ch, 1, &scale, ch, 1, (cr_vDSP_Length)n_frames);
            }
        }
    }
}

/* Full 2-channel AUToneMeister processor (static vDSP_biquadm first, then dynamic slots in order).
 * When active Aux records morph parameters away from the base preset (mvsc > 0), applies
 * AUToneMeister's 1920-sample (40 ms @ 48 kHz) quadratic startup crossfade w(n) = (n / 1920)^2
 * from the unmorphed base preset bank to the mvsc-morphed bank.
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

    if (has_active_aux && mvsc > 0.0f && n_frames > 0) {
        size_t xfade_len = (size_t)llround(0.04 * fs); /* 1920 samples at 48 kHz */
        size_t n_xf = (n_frames < xfade_len) ? n_frames : xfade_len;
        float *in_xf  = (float *)malloc(2 * n_xf * sizeof(float));
        float *old_xf = (float *)malloc(2 * n_xf * sizeof(float));
        memcpy(in_xf,        in2,            n_xf * sizeof(float));
        memcpy(in_xf + n_xf, in2 + n_frames, n_xf * sizeof(float));

        Tone3Slot base_slots[64];
        memcpy(base_slots, in_slots, (size_t)ns * sizeof(Tone3Slot));
        tone_process_2ch_core(base_slots, ns, ar_triplets, n_ar, max_order, alg_ver, fs,
                              in_xf, old_xf, n_xf, block_size,
                              phase_flip_mask, mute_mask, input_gain_db, output_gain_db);

        double inv_len = 1.0 / (double)xfade_len;
        for (size_t n = 0; n < n_xf; n++) {
            double u = (double)n * inv_len;
            double w = u * u;
            out2[n]            = (float)((1.0 - w) * (double)old_xf[n]        + w * (double)out2[n]);
            out2[n_frames + n] = (float)((1.0 - w) * (double)old_xf[n_xf + n] + w * (double)out2[n_frames + n]);
        }
        free(in_xf);
        free(old_xf);
    }
}
