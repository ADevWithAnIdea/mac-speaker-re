/* Clean-room native C implementation of macOS AID37 Stage 8: 08_Tone3 (AUToneMeister / tmst).
 *
 * Strictly derived from black-box probing via universal_host and public Apple Accelerate APIs.
 * Uses native 4-channel vDSP_biquadm with strict slot-index cascade ordering (slots 0..59).
 *
 * Supported filter types (analytical closed-form from public AU parameters):
 *   type 0: Continuous-order Butterworth BandShelf (low-edge HS + high-edge HS)
 *   type 1: Peaking EQ (AlgorithmVersion 1 & 0): float32 impulse-invariant poles +
 *           3-point magnitude matching at w = 0, pi/3, 2*pi/3 + exact inverse 1/H_boost for cuts
 *   type 2: Continuous-order Butterworth Shelf (HighShelf if f0 > f1, LowShelf if f0 < f1;
 *           N = clamp(|g| / (3 * log2(f_hi / f_lo)), 1, MaxAllowedFilterOrder);
 *           1st-order N=1 factored into 2 cascaded 1st-order sections at wc)
 *   type 3: Butterworth LPF (bilinear poles, high-Q first, float32 DC normalization ((1+a2)+a1)/4)
 *   type 4: Butterworth HPF (bilinear poles, high-Q first, float32 Nyquist normalization ((1+a2)-a1)/4)
 *   type 9: Pure Gain ([f32(10^(g/20)), 0, 0, 0, 0] in-order inside vDSP_biquadm)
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
    double K = tan(PId * (double)f0 / fs);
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
        /* 1st-order real section */
        double d = 1.0 + K;
        float a1 = (float)((K - 1.0) / d);
        float b0 = is_hp ? ((1.0f - a1) * 0.5f) : ((1.0f + a1) * 0.5f);
        float b1 = is_hp ? (-b0) : b0;
        append_sec(dst, count, cap, (double)b0, (double)b1, 0.0, (double)a1, 0.0);
    }
}

/* Type 1: Peaking EQ (AlgorithmVersion = 1 uses Q_p = Q*sqrt(G), version 0 uses Q_p = Q*G)
 * Impulse-invariant float32 poles + 3-point magnitude matching at w = 0, pi/3, 2*pi/3
 * using float32 amplitude |H_ana(w)| = sqrtf(...) and float32 |A(e^{jw})|^2,
 * solved in double so cut inversion 1/H_boost preserves full pre-quantization precision.
 */
static void design_peaking(float f0, float Q, float gain_db, int alg_ver, float fs,
                           BiquadSec *dst, int *count, int cap) {
    if (gain_db == 0.0f) {
        append_sec(dst, count, cap, 1.0, 0.0, 0.0, 0.0, 0.0);
        return;
    }
    int inv = (gain_db < 0.0f);
    float g = fabsf(gain_db);
    float G = powf(10.0f, 0.05f * g);
    float A = sqrtf(G);
    float Qp = (alg_ver == 0) ? (Q * G) : (Q * A);

    float w0 = 2.0f * PIf * (f0 / fs);
    float sig = (w0 / (2.0f * Q)) / ((alg_ver == 0) ? G : A);
    float disc_p = w0 * w0 - sig * sig;
    float a1, a2;
    if (disc_p >= 0.0f) {
        a1 = -2.0f * expf(-sig) * cosf(sqrtf(disc_p));
    } else {
        a1 = -2.0f * expf(-sig) * coshf(sqrtf(-disc_p));
    }
    a2 = expf(-2.0f * sig);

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
        if (slots[i].state != 3) continue;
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
