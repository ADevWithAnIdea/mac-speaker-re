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
 *            block-RMS + exp(-dt/tau) AR envelope when en_AR=1 or 2x-decimated
 *            4+4 IIR allpass Hilbert envelope when en_AR=0, smooth softplus gain
 *            computer (0.60 / 0.30 dB), 20 Hz Q=0.642 3-tier vectorized float32
 *            TDF-II linear-G smoother reproducing bs=1/4/8 quantization)
 *   type 17: Dynamic Low-Shelf Boost (upward boost below T: clamp((1-1/R)*(T-L), 0, g_max),
 *            mono L+R LP2(f0) sidechain + 2x-decimated Hilbert envelope when en_AR=0,
 *            20 Hz Q=0.642 3-tier vectorized float32 TDF-II linear-G smoother, parallel
 *            1st-order TDF-II LP with K=2*pi*f0/fs and block-updated Kp=K/G smoothed by
 *            14 Hz 2nd-order LPF)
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

/* Types 3 & 4: Butterworth LPF (is_hp=0) and HPF (is_hp=1), arbitrary order >= 1 */
static void design_butterworth(float f0, int order, int is_hp, double fs,
                               BiquadSec *dst, int *count, int cap) {
    if (order < 1) order = 1;
    double K = tan((double)PIf * (double)f0 / fs);
    int n_pairs = order / 2;
    for (int k = 0; k < n_pairs; k++) {
        /* Higher-Q section first: c_k = 2 * sin((2*k + 1) * pi / (2*N)) */
        double c = 2.0 * sin((2 * k + 1) * PId / (2.0 * order));
        double d = 1.0 + c * K + K * K;
        float a1 = (float)(2.0 * (K * K - 1.0) / d);
        float a2 = (float)((1.0 - c * K + K * K) / d);
        float s  = (1.0f + a2);
        float b0 = is_hp ? ((s - a1) * 0.25f) : ((s + a1) * 0.25f);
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

    /* Evaluate |A(e^{jw})|^2 in float32 at w1 = pi/3, w2 = 2*pi/3 */
    const float s32 = 0.8660254037844386f;
    float r1 = 1.0f + 0.5f * a1 - 0.5f * a2;
    float i1 = s32 * (a1 + a2);
    float r2 = 1.0f - 0.5f * a1 - 0.5f * a2;
    float i2 = s32 * (a1 - a2);
    float A1f = r1 * r1 + i1 * i1;
    float A2f = r2 * r2 + i2 * i2;

    /* Evaluate analog peaking amplitude |H_ana(w)| in float32 at w1 = pi/3, w2 = 2*pi/3 */
    float w1 = PIf / 3.0f;
    float w2 = 2.0f * PIf / 3.0f;
    float d1 = w0 * w0 - w1 * w1;
    float d2 = w0 * w0 - w2 * w2;
    float h1, h2;
    if (alg_ver == 0) {
        float n1 = (w0 * w1) / Q, k1 = (w0 * w1) / Qp;
        float n2 = (w0 * w2) / Q, k2 = (w0 * w2) / Qp;
        h1 = sqrtf((d1 * d1 + n1 * n1) / (d1 * d1 + k1 * k1));
        h2 = sqrtf((d2 * d2 + n2 * n2) / (d2 * d2 + k2 * k2));
    } else {
        float n1 = w0 * w1 * A / Q, k1 = w0 * w1 / (Q * A);
        float n2 = w0 * w2 * A / Q, k2 = w0 * w2 / (Q * A);
        h1 = sqrtf((d1 * d1 + n1 * n1) / (d1 * d1 + k1 * k1));
        h2 = sqrtf((d2 * d2 + n2 * n2) / (d2 * d2 + k2 * k2));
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
                              int rev_pairs, int split_n1,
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

    if (fabs(rem) > 1e-12) {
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
        append_sec(dst, count, cap,
                   sc * (1.0 + wz) / dp,
                   sc * (wz - 1.0) / dp,
                   0.0,
                   (wp - 1.0) / dp,
                   0.0);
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
                design_cont_shelf(slots[i].f0, slots[i].f1_q, slots[i].gain_db, max_order, fs, 1, 1, tmp, &nt, 32);
                break;
            case 0:
                /* BandShelf: low edge HS (f1, f0, +g) + high edge HS (f3, f2, -g) */
                design_cont_shelf(slots[i].f1_q, slots[i].f0,  slots[i].gain_db, max_order, fs, 1, 0, tmp, &nt, 32);
                design_cont_shelf(slots[i].f3,   slots[i].f2_order, -slots[i].gain_db, max_order, fs, 1, 0, tmp, &nt, 32);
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
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(coeffs, (vDSP_Length)n_sec, 4);

    float in_g  = (input_gain_db  != 0.0f) ? powf(10.0f, input_gain_db  / 20.0f) : 1.0f;
    float out_g = (output_gain_db != 0.0f) ? powf(10.0f, output_gain_db / 20.0f) : 1.0f;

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

    for (int c = 0; c < 4; c++) {
        float *ch = out4 + c * n_frames;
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

static inline double dyn_soft_knee(double u, double W) {
    if (W <= 0.0) return (u > 0.0) ? u : 0.0;
    if (u <= -0.5 * W) return 0.0;
    if (u >=  0.5 * W) return u;
    double t = u + 0.5 * W;
    return (t * t) / (2.0 * W);
}

static inline double dyn_softplus(double u, double s) {
    if (s <= 0.0) return (u > 0.0) ? u : 0.0;
    double z = u / s;
    if (z > 30.0) return u;
    if (z < -30.0) return 0.0;
    return s * log1p(exp(z));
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
                design_cont_shelf(slots[i].f0, slots[i].f1_q, slots[i].gain_db, max_order, fs, 1, 1, tmp, &nt, 32);
                break;
            case 0:
                design_cont_shelf(slots[i].f1_q, slots[i].f0,       slots[i].gain_db, max_order, fs, 1, 0, tmp, &nt, 32);
                design_cont_shelf(slots[i].f3,   slots[i].f2_order, -slots[i].gain_db, max_order, fs, 1, 0, tmp, &nt, 32);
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

/* 2-path 4+4 real-pole allpass IIR Hilbert transformer for en_AR == 0 quadrature envelope detection.
 * Runs 2x-decimated (fs / 2, odd samples) covering [13.26 Hz .. 10 kHz]:
 *   - 0.5 * (I^2 + Q^2) matches RMS identically for both DC and sine waves (zero ripple >= 20 Hz)
 *   - Lowest pole at 13.26 Hz reproduces the measured 12.0 ms (397 samples / 6 dB) decay tail
 *   - Odd-sample decimation reproduces the exact fs/4 (12 kHz) cos-phase null
 */
typedef struct {
    double a[4], b[4];
    double xa1[4], ya1[4];
    double xb1[4], yb1[4];
} DynHilb;

static void dynhilb_init(DynHilb *h, double fs_half) {
    memset(h, 0, sizeof(*h));
    const double f_lo = 13.26;
    const double f_hi = 0.4166666666666667 * fs_half; /* 10 kHz at fs_half = 24 kHz */
    double r = pow(f_hi / f_lo, 1.0 / 7.0);
    for (int i = 0; i < 4; i++) {
        double fa = f_lo * pow(r, 2 * i);
        double fb = f_lo * pow(r, 2 * i + 1);
        double ta = tan(PId * fa / fs_half);
        double tb = tan(PId * fb / fs_half);
        h->a[i] = (1.0 - ta) / (1.0 + ta);
        h->b[i] = (1.0 - tb) / (1.0 + tb);
    }
}

static inline double dynhilb_env2(DynHilb *h, double x) {
    double va = x, vb = x;
    for (int i = 0; i < 4; i++) {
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
    dynbq3_init_lp2(&lp_g, 20.0, 0.642, fs, 1.0f, bs);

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
            double cut = slope * dyn_softplus(lvl_db - thresh_db, 0.60);
            double clamped = max_cut - dyn_softplus(max_cut - cut, 0.30);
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
        dynhilb_init(&hb, 0.5 * fs);
        double env2 = 0.0;
        for (size_t pos = 0; pos < n_frames; pos += bs) {
            size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
            for (size_t k = 0; k < m; k++) {
                size_t i = pos + k;
                double sc = dynbq_step(&bp_sc, (double)L[i] + (double)R[i]);
                if (i & 1) env2 = dynhilb_env2(&hb, sc);
                double lvl_db = 10.0 * log10(env2 + 1e-30) - 3.010299956639812;
                double cut = slope * dyn_soft_knee(lvl_db - thresh_db, 4.0);
                double clamped = max_cut - dyn_soft_knee(max_cut - cut, 1.5);
                gin[k] = (float)pow(10.0, (is_down ? -clamped : clamped) / 20.0);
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

/* Type 17: Dynamic Low-Shelf Boost (upward boost below thresh_db, parallel TDF-II LP1 with moving pole) */
static void run_dyn17_2ch(float *L, float *R, size_t n_frames, size_t bs, double fs,
                          double f0, double g_db_max, double ratio, double thresh_db,
                          int ch_mask, double att_ms, double rel_ms, int ar_en) {
    DynBq sc_lp, lp_p, lp_gd;
    double g_off = (bs >= 8) ? 0.1178 : (bs >= 4 ? 0.0350 : 0.0);
    dynbq_lp2(&sc_lp, f0, 0.7071067811865476, fs);
    double max_boost = (g_db_max > 0.0) ? g_db_max : 0.0;
    double G_init = pow(10.0, (max_boost + g_off) / 20.0);
    dynbq_lp2(&lp_gd, 20.0, 0.654, fs);
    lp_gd.z1 = (1.0 - lp_gd.b0) * G_init;
    lp_gd.z2 = (lp_gd.b2 - lp_gd.a2) * G_init;

    double K = 2.0 * PId * f0 / fs;
    double Kp_init = K / G_init;
    dynbq_lp2(&lp_p, 14.0, 0.654, fs);
    lp_p.z1 = (1.0 - lp_p.b0) * Kp_init;
    lp_p.z2 = (lp_p.b2 - lp_p.a2) * Kp_init;
    double cur_Kp = Kp_init;

    double slope = (ratio > 0.0) ? (1.0 - 1.0 / ratio) : 0.0;
    double zL = 0.0, zR = 0.0;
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
                double sc = dynbq_step(&sc_lp, (double)L[pos + k] + (double)R[pos + k]);
                acc += sc * sc;
            }
            double rms = sqrt(acc / (double)m);
            if (rms > env) env = a_att * env + (1.0 - a_att) * rms;
            else           env = a_rel * env + (1.0 - a_rel) * rms;

            double lvl_db = 20.0 * log10(env + 1e-30) - 3.010299956639812;
            double boost = slope * dyn_softplus(thresh_db - lvl_db, 0.60);
            double clamped = max_boost - dyn_softplus(max_boost - boost, 0.30);
            double gtd = pow(10.0, (clamped + g_off) / 20.0);
            for (size_t k = 0; k < m; k++) gout[k] = (float)dynbq_step(&lp_gd, gtd);

            for (size_t k = 0; k < m; k++) {
                double G = (double)gout[k];
                if (G < 0.2) G = 0.2;
                if (k == 0) cur_Kp = K / G;
                double Kp = dynbq_step(&lp_p, cur_Kp);
                if (Kp < 1e-5) Kp = 1e-5;
                double pb0 = Kp / (1.0 + Kp);
                double pa1 = (Kp - 1.0) / (1.0 + Kp);
                if (do_L) {
                    double xL = L[pos + k];
                    double lpL = pb0 * xL + zL; zL = pb0 * xL - pa1 * lpL;
                    L[pos + k] = (float)(xL + (G - 1.0) * lpL);
                }
                if (do_R) {
                    double xR = R[pos + k];
                    double lpR = pb0 * xR + zR; zR = pb0 * xR - pa1 * lpR;
                    R[pos + k] = (float)(xR + (G - 1.0) * lpR);
                }
            }
        }
    } else {
        DynHilb hb;
        dynhilb_init(&hb, 0.5 * fs);
        double env2 = 0.0;
        for (size_t pos = 0; pos < n_frames; pos += bs) {
            size_t m = (pos + bs <= n_frames) ? bs : (n_frames - pos);
            for (size_t k = 0; k < m; k++) {
                size_t i = pos + k;
                double sc = dynbq_step(&sc_lp, (double)L[i] + (double)R[i]);
                if (i & 1) env2 = dynhilb_env2(&hb, sc);
                double lvl_db = 10.0 * log10(env2 + 1e-30) - 3.010299956639812;
                double boost = slope * dyn_soft_knee(thresh_db - lvl_db, 4.0);
                double clamped = max_boost - dyn_soft_knee(max_boost - boost, 2.0);
                gout[k] = (float)dynbq_step(&lp_gd, pow(10.0, (clamped + g_off) / 20.0));
            }
            for (size_t k = 0; k < m; k++) {
                size_t i = pos + k;
                double G = (double)gout[k];
                if (G < 0.2) G = 0.2;
                if (k == 0) cur_Kp = K / G;
                double Kp = dynbq_step(&lp_p, cur_Kp);
                if (Kp < 1e-5) Kp = 1e-5;
                double pb0 = Kp / (1.0 + Kp);
                double pa1 = (Kp - 1.0) / (1.0 + Kp);
                if (do_L) {
                    double xL = L[i];
                    double lpL = pb0 * xL + zL; zL = pb0 * xL - pa1 * lpL;
                    L[i] = (float)(xL + (G - 1.0) * lpL);
                }
                if (do_R) {
                    double xR = R[i];
                    double lpR = pb0 * xR + zR; zR = pb0 * xR - pa1 * lpR;
                    R[i] = (float)(xR + (G - 1.0) * lpR);
                }
            }
        }
    }
    free(gin);
    free(gout);
}

/* Full 2-channel AUToneMeister processor (static vDSP_biquadm first, then dynamic slots in order).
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
    if (n_aux > 0 && aux != NULL) {
        tone_apply_aux_morph(slots, ns, aux, n_aux, mvsc);
    }

    float *work = (float *)malloc(2 * n_frames * sizeof(float));
    float in_g = (input_gain_db != 0.0f) ? powf(10.0f, input_gain_db / 20.0f) : 1.0f;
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
                vDSP_vneg(ch, 1, ch, 1, (vDSP_Length)n_frames);
            } else if (scale != 1.0f) {
                vDSP_vsmul(ch, 1, &scale, ch, 1, (vDSP_Length)n_frames);
            }
        }
    }
}
