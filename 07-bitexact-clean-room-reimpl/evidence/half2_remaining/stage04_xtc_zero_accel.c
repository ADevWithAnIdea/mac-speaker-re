/* Clean-room native macOS Accelerate/vDSP bit-exact (0 ULP) implementation of 04_XTC (axtc).
 *
 * CRITICAL: Compile with `-ffp-contract=off` so `M[k] * W11r[k] + (1.0f - M[k])` is NOT
 * contracted into FMA.
 *
 * Clean-room provenance (100% black-box probing via universal_host, see probes/probe05_xtc.py):
 *   1. Filter synthesis (W -> 95-tap FIR, 0 ULP on both AID37 preset h_new and AU-default h_old):
 *      - Raw-deflate W11, W12 (512 f32 complex bins, N_fft = 1024, Ntaps = 95).
 *      - Delay: `delay = (int)ceilf(95.0f * gd_pct / 100.0f - 0.5f)`, followed by exact float32
 *        seconds round-trip `delay_f = ((float)delay / sr) * sr` (reproduces 2^-18 quirk at d=47).
 *      - Linear phase: `ph[k] = exp(-j * 2*pi * k * delay_f / 1024)` computed in double -> float,
 *        with `ph_r[0] = 1.0f`, `ph_i[0] = (delay & 1) ? -1.0f : 1.0f`.
 *      - Crossover & Mix (float32, non-FMA):
 *          Mhp = 1.0f / (1.0f + expf(hp_o * logf(hp_f / f)))
 *          Mlp = 1.0f - 1.0f / (1.0f + expf(lp_o * logf(lp_f / f)))
 *          M[k] = (mix_pct / 100.0f) * (Mhp * Mlp)
 *          L: er[k] = M[k]*W11r[k] + (1.0f - M[k]), ei[k] = M[k]*W11i[k]
 *          R: er[k] = M[k]*W12r[k],                 ei[k] = M[k]*W12i[k]
 *      - Phase application & Nyquist packing:
 *          vDSP_zvmul(E, PH, R, 512, +1);
 *          r[0] = (ch == 0) ? 1.0f : 0.0f;
 *          i[0] = (i[511] < 0.0f ? -1.0f : +1.0f) * hypotf(r[511], i[511]);
 *      - 64-byte aligned `vDSP_DFT_zrop(1024, vDSP_DFT_INVERSE)` -> `vDSP_ztoc` -> `vDSP_vsmul(1/1024)`.
 *      - Length-95 Tukey window (`N1 = 94.0f`, `c_tuk = (float)(2.0 * M_PI / (double)tuk_alpha)`).
 *      - Exact DC gain preservation via `vDSP_sve`:
 *          `dc = (vDSP_sve(h1k, 1024) - vDSP_sve(h_win, 95)) / 95.0f`; `vDSP_vsadd(h_win, dc)`.
 *   2. Block convolver (0 ULP on Mix=0% identity AND steady-state real audio across bs=64..1024):
 *      - 64-byte aligned `vDSP_DFT_zrop` (N = 640 = 5 * 2^7, smallest vDSP_DFT length >= 512 + 95).
 *      - Overlap-save with 640-sample shift buffer `[prev_(640-n) | curr_n]`, internal chunks <= 512.
 *      - Filter placed at `hoff = 512` (`[zeros(512) | h[0..94] | zeros(33)]`), pre-scaled by `1/2560`.
 *      - Complex multiply via `vDSP_zvmul(X, H)` (with real DC/Nyquist products at index 0).
 *      - Separate inverse DFTs for L*Hs and R*Hc summed in time domain via `vDSP_vadd`, valid slice
 *        at `roff = 512 - n`.
 *   3. Startup crossfades (0 ULP across ALL 1,226,268 floats of system_sounds for bs=64, 128, 256, 512):
 *      - Step: `cf_sec = cf_ms / 1000.0f`; `step = (1.0f / sr) / cf_sec` (`0x395a740d` at 100ms/48kHz),
 *        `mstep = -step`; runs for `cf_len + 1` samples (`0..4800` inclusive = 4801 samples).
 *      - Per chunk (64-byte aligned buffers):
 *          `float sd = 1.0f - su;`
 *          `vDSP_vrampmul2(yBL, yBR, 1, &su, &step, oL, oR, 1, ncf);`
 *          `vDSP_vrampmuladd2(yAL, yAR, 1, &sd, &mstep, oL, oR, 1, ncf);`
 *      - Crossfade #1 (`0..4800`): AU default-param filter `h_old` -> AID37 preset filter `h_new`.
 *      - Crossfade #2 (post-init BypassMode write): starts at next block boundary after CF1 finishes
 *        (`ceil(4801 / bs) * bs`: 5120 for bs=512, 4864 for bs=256), crossfading active `h_new` to
 *        a freshly reset (zero-history) `h_new` convolver over 4801 samples.
 */


/* Zero-Accelerate clean-room shim wrapping stage04_xtc.c with Half-2 primitives ONLY */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "vdsp_vec.h"
enum { CR_FFT_FORWARD = +1, CR_FFT_INVERSE = -1 };
void cr_vDSP_DFT_zrop(const float *Ir, const float *Ii, float *Or, float *Oi, size_t N, int direction);
#include "apple_libm.h"
#include "apple_libm_extra.h"

typedef cr_DSPSplitComplex DSPSplitComplex;
typedef struct { float real; float imag; } DSPComplex;

typedef struct { size_t N; int dir; } cr_dft_setup_t;
typedef cr_dft_setup_t *vDSP_DFT_Setup;
#define vDSP_DFT_FORWARD CR_FFT_FORWARD
#define vDSP_DFT_INVERSE CR_FFT_INVERSE

static inline vDSP_DFT_Setup vDSP_DFT_zrop_CreateSetup(vDSP_DFT_Setup prev, size_t N, int dir) {
    (void)prev;
    cr_dft_setup_t *s = (cr_dft_setup_t *)malloc(sizeof(*s));
    s->N = N; s->dir = dir;
    return s;
}
static inline void vDSP_DFT_DestroySetup(vDSP_DFT_Setup s) { free(s); }
static inline void vDSP_DFT_Execute(vDSP_DFT_Setup s, const float *Ir, const float *Ii, float *Or, float *Oi) {
    cr_vDSP_DFT_zrop(Ir, Ii, Or, Oi, s->N, s->dir);
}

static inline void vDSP_ctoz(const DSPComplex *C, ptrdiff_t IC, const DSPSplitComplex *Z, ptrdiff_t IZ, size_t N) {
    const float *p = (const float *)C;
    for (size_t i = 0; i < N; i++) {
        Z->realp[(ptrdiff_t)i * IZ] = p[(ptrdiff_t)i * IC];
        Z->imagp[(ptrdiff_t)i * IZ] = p[(ptrdiff_t)i * IC + 1];
    }
}
static inline void vDSP_ztoc(const DSPSplitComplex *Z, ptrdiff_t IZ, DSPComplex *C, ptrdiff_t IC, size_t N) {
    float *p = (float *)C;
    for (size_t i = 0; i < N; i++) {
        p[(ptrdiff_t)i * IC]     = Z->realp[(ptrdiff_t)i * IZ];
        p[(ptrdiff_t)i * IC + 1] = Z->imagp[(ptrdiff_t)i * IZ];
    }
}

#define vDSP_zvmul        cr_vDSP_zvmul
#define vDSP_vsmul        cr_vDSP_vsmul
#define vDSP_vmul         cr_vDSP_vmul
#define vDSP_sve          cr_vDSP_sve
#define vDSP_vsadd        cr_vDSP_vsadd
#define vDSP_vadd         cr_vDSP_vadd
#define vDSP_vrampmul2    cr_vDSP_vrampmul2
#define vDSP_vrampmuladd2 cr_vDSP_vrampmuladd2

#define expf   cr_expf
#define logf   cr_logf
#define hypotf cr_hypotf
#define cosf   cr_cosf
#define powf   cr_powf

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static float *alloc_aligned64(size_t n_floats) {
    void *p = NULL;
    size_t bytes = (n_floats * sizeof(float) + 63ULL) & ~63ULL;
    if (bytes < 64) bytes = 64;
    if (posix_memalign(&p, 64, bytes) != 0) return NULL;
    memset(p, 0, bytes);
    return (float *)p;
}

void stage04_synth_taps(
    const float *W11r, const float *W11i,
    const float *W12r, const float *W12i,
    float lp_f, float lp_o, float hp_f, float hp_o,
    float tuk_alpha, float gd_pct, float mix_pct,
    float gain_trim_db, float sr,
    int bypass_xover, int bypass_fir_opt,
    float *h_same_out, float *h_cross_out
) {
    const int Nfft = 1024;
    const int N2 = 512;
    const int Ntaps = 95;

    int delay = (int)ceilf((float)Ntaps * gd_pct / 100.0f - 0.5f);
    if (delay < 0) delay = 0;
    if (delay >= Ntaps) delay = Ntaps - 1;
    /* Exact float32 seconds round-trip (preserves exact delay_f = 47.0 + 2^-18 at d=47, sr=48000). */
    float delay_f = ((float)delay / sr) * sr;

    float *ph_r = alloc_aligned64(N2);
    float *ph_i = alloc_aligned64(N2);
    float *er = alloc_aligned64(N2);
    float *ei = alloc_aligned64(N2);
    float *r512 = alloc_aligned64(N2);
    float *i512 = alloc_aligned64(N2);
    float *o512r = alloc_aligned64(N2);
    float *o512i = alloc_aligned64(N2);
    float *h1k = alloc_aligned64(Nfft);

    ph_r[0] = 1.0f;
    ph_i[0] = (delay & 1) ? -1.0f : 1.0f;
    for (int k = 1; k < N2; k++) {
        double ang = -2.0 * M_PI * (double)k * (double)delay_f / (double)Nfft;
        ph_r[k] = (float)cos(ang);
        ph_i[k] = (float)sin(ang);
    }

    float M[512];
    float mix = mix_pct / 100.0f;
    M[0] = 0.0f;
    for (int k = 1; k < N2; k++) {
        if (bypass_xover) {
            M[k] = mix;
        } else {
            float ff = (float)k * sr / (float)Nfft;
            float Mhp = 1.0f / (1.0f + expf(hp_o * logf(hp_f / ff)));
            float Mlp = 1.0f - 1.0f / (1.0f + expf(lp_o * logf(lp_f / ff)));
            M[k] = mix * (Mhp * Mlp);
        }
    }

    float w[95];
    if (tuk_alpha <= 0.0f) {
        for (int n = 0; n < Ntaps; n++) w[n] = 1.0f;
    } else {
        float N1 = (float)(Ntaps - 1);
        float c_tuk = (float)(2.0 * M_PI / (double)tuk_alpha);
        for (int n = 0; n < Ntaps; n++) {
            float x = (float)n / N1;
            if (x < tuk_alpha * 0.5f) {
                w[n] = 0.5f * (1.0f + cosf(c_tuk * (x - tuk_alpha * 0.5f)));
            } else if (x > 1.0f - tuk_alpha * 0.5f) {
                w[n] = 0.5f * (1.0f + cosf(c_tuk * (x - 1.0f + tuk_alpha * 0.5f)));
            } else {
                w[n] = 1.0f;
            }
        }
    }

    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, Nfft, vDSP_DFT_INVERSE);
    DSPSplitComplex A = { er, ei };
    DSPSplitComplex B = { ph_r, ph_i };
    DSPSplitComplex C = { r512, i512 };
    DSPSplitComplex O = { o512r, o512i };
    float sc = 1.0f / (float)Nfft;
    float trim = (gain_trim_db == 0.0f) ? 1.0f : powf(10.0f, gain_trim_db / 20.0f);

    for (int ch = 0; ch < 2; ch++) {
        const float *Wr = (ch == 0) ? W11r : W12r;
        const float *Wi = (ch == 0) ? W11i : W12i;
        float *hout = (ch == 0) ? h_same_out : h_cross_out;

        er[0] = (ch == 0) ? 1.0f : 0.0f;
        ei[0] = 0.0f;
        for (int k = 1; k < N2; k++) {
            if (ch == 0) {
                /* Must be non-FMA (-ffp-contract=off). */
                er[k] = M[k] * Wr[k] + (1.0f - M[k]);
                ei[k] = M[k] * Wi[k];
            } else {
                er[k] = M[k] * Wr[k];
                ei[k] = M[k] * Wi[k];
            }
        }

        /* Operand order (E, PH) matches Apple's exact complex multiply rounding. */
        vDSP_zvmul(&A, 1, &B, 1, &C, 1, N2, 1);
        r512[0] = (ch == 0) ? 1.0f : 0.0f;
        i512[0] = (i512[511] < 0.0f ? -1.0f : +1.0f) * hypotf(r512[511], i512[511]);

        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, N2);
        vDSP_vsmul(h1k, 1, &sc, h1k, 1, Nfft);

        vDSP_vmul(h1k, 1, w, 1, hout, 1, Ntaps);
        if (!bypass_fir_opt) {
            float sf = 0.0f, sk = 0.0f;
            vDSP_sve(h1k, 1, &sf, Nfft);
            vDSP_sve(hout, 1, &sk, Ntaps);
            float dc = (sf - sk) / (float)Ntaps;
            vDSP_vsadd(hout, 1, &dc, hout, 1, Ntaps);
        }
        if (trim != 1.0f) {
            vDSP_vsmul(hout, 1, &trim, hout, 1, Ntaps);
        }
    }

    vDSP_DFT_DestroySetup(inv1k);
    free(ph_r); free(ph_i);
    free(er); free(ei);
    free(r512); free(i512);
    free(o512r); free(o512i);
    free(h1k);
}

typedef struct {
    vDSP_DFT_Setup fwd;
    vDSP_DFT_Setup inv;
    float *Hs_r, *Hs_i;
    float *Hc_r, *Hc_i;
    float *ringL, *ringR;
    float *xr, *xi;
    float *XLr, *XLi, *XRr, *XRi;
    float *T1r, *T1i, *T2r, *T2i;
    float *yr, *yi;
    float *out1, *out2;
} Conv640;

static Conv640 *conv640_create(const float *h_same, const float *h_cross, size_t h_len) {
    const size_t N = 640;
    const size_t N2 = 320;
    Conv640 *c = (Conv640 *)calloc(1, sizeof(Conv640));
    c->fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    c->inv = vDSP_DFT_zrop_CreateSetup(c->fwd, N, vDSP_DFT_INVERSE);

    c->Hs_r = alloc_aligned64(N2); c->Hs_i = alloc_aligned64(N2);
    c->Hc_r = alloc_aligned64(N2); c->Hc_i = alloc_aligned64(N2);
    c->ringL = alloc_aligned64(N); c->ringR = alloc_aligned64(N);
    c->xr = alloc_aligned64(N2); c->xi = alloc_aligned64(N2);
    c->XLr = alloc_aligned64(N2); c->XLi = alloc_aligned64(N2);
    c->XRr = alloc_aligned64(N2); c->XRi = alloc_aligned64(N2);
    c->T1r = alloc_aligned64(N2); c->T1i = alloc_aligned64(N2);
    c->T2r = alloc_aligned64(N2); c->T2i = alloc_aligned64(N2);
    c->yr = alloc_aligned64(N2); c->yi = alloc_aligned64(N2);
    c->out1 = alloc_aligned64(N); c->out2 = alloc_aligned64(N);

    float *tmp = alloc_aligned64(N);
    float inv4N = 1.0f / (float)(4 * N);
    DSPSplitComplex xs = { c->xr, c->xi };

    memcpy(tmp + 512, h_same, h_len * sizeof(float));
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(c->fwd, c->xr, c->xi, c->Hs_r, c->Hs_i);
    vDSP_vsmul(c->Hs_r, 1, &inv4N, c->Hs_r, 1, N2);
    vDSP_vsmul(c->Hs_i, 1, &inv4N, c->Hs_i, 1, N2);

    memset(tmp, 0, N * sizeof(float));
    memcpy(tmp + 512, h_cross, h_len * sizeof(float));
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(c->fwd, c->xr, c->xi, c->Hc_r, c->Hc_i);
    vDSP_vsmul(c->Hc_r, 1, &inv4N, c->Hc_r, 1, N2);
    vDSP_vsmul(c->Hc_i, 1, &inv4N, c->Hc_i, 1, N2);

    free(tmp);
    return c;
}

static void conv640_reset(Conv640 *c) {
    memset(c->ringL, 0, 640 * sizeof(float));
    memset(c->ringR, 0, 640 * sizeof(float));
}

static void conv640_destroy(Conv640 *c) {
    if (!c) return;
    vDSP_DFT_DestroySetup(c->inv);
    vDSP_DFT_DestroySetup(c->fwd);
    free(c->Hs_r); free(c->Hs_i); free(c->Hc_r); free(c->Hc_i);
    free(c->ringL); free(c->ringR);
    free(c->xr); free(c->xi);
    free(c->XLr); free(c->XLi); free(c->XRr); free(c->XRi);
    free(c->T1r); free(c->T1i); free(c->T2r); free(c->T2i);
    free(c->yr); free(c->yi);
    free(c->out1); free(c->out2);
    free(c);
}

static void conv640_block(Conv640 *c, const float *inL, const float *inR, float *outL, float *outR, size_t n) {
    const size_t N = 640;
    const size_t N2 = 320;
    memmove(c->ringL, c->ringL + n, (N - n) * sizeof(float));
    memmove(c->ringR, c->ringR + n, (N - n) * sizeof(float));
    memcpy(c->ringL + (N - n), inL, n * sizeof(float));
    memcpy(c->ringR + (N - n), inR, n * sizeof(float));

    DSPSplitComplex xs = { c->xr, c->xi };
    DSPSplitComplex XL = { c->XLr, c->XLi }, XR = { c->XRr, c->XRi };
    DSPSplitComplex Hs = { c->Hs_r, c->Hs_i }, Hc = { c->Hc_r, c->Hc_i };
    DSPSplitComplex T1 = { c->T1r, c->T1i }, T2 = { c->T2r, c->T2i };
    DSPSplitComplex ys = { c->yr, c->yi };

    vDSP_ctoz((const DSPComplex *)c->ringL, 2, &xs, 1, N2);
    vDSP_DFT_Execute(c->fwd, c->xr, c->xi, c->XLr, c->XLi);
    vDSP_ctoz((const DSPComplex *)c->ringR, 2, &xs, 1, N2);
    vDSP_DFT_Execute(c->fwd, c->xr, c->xi, c->XRr, c->XRi);

    size_t roff = 512 - n;

    /* yL = L * h_same + R * h_cross */
    vDSP_zvmul(&XL, 1, &Hs, 1, &T1, 1, N2, 1);
    c->T1r[0] = c->XLr[0] * c->Hs_r[0];
    c->T1i[0] = c->XLi[0] * c->Hs_i[0];
    vDSP_DFT_Execute(c->inv, c->T1r, c->T1i, c->yr, c->yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)c->out1, 2, N2);

    vDSP_zvmul(&XR, 1, &Hc, 1, &T2, 1, N2, 1);
    c->T2r[0] = c->XRr[0] * c->Hc_r[0];
    c->T2i[0] = c->XRi[0] * c->Hc_i[0];
    vDSP_DFT_Execute(c->inv, c->T2r, c->T2i, c->yr, c->yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)c->out2, 2, N2);
    vDSP_vadd(c->out1 + roff, 1, c->out2 + roff, 1, outL, 1, n);

    /* yR = R * h_same + L * h_cross */
    vDSP_zvmul(&XR, 1, &Hs, 1, &T1, 1, N2, 1);
    c->T1r[0] = c->XRr[0] * c->Hs_r[0];
    c->T1i[0] = c->XRi[0] * c->Hs_i[0];
    vDSP_DFT_Execute(c->inv, c->T1r, c->T1i, c->yr, c->yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)c->out1, 2, N2);

    vDSP_zvmul(&XL, 1, &Hc, 1, &T2, 1, N2, 1);
    c->T2r[0] = c->XLr[0] * c->Hc_r[0];
    c->T2i[0] = c->XLi[0] * c->Hc_i[0];
    vDSP_DFT_Execute(c->inv, c->T2r, c->T2i, c->yr, c->yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)c->out2, 2, N2);
    vDSP_vadd(c->out1 + roff, 1, c->out2 + roff, 1, outR, 1, n);
}

void stage04_process_planar(
    const float *inL, const float *inR,
    float *outL, float *outR,
    size_t n_frames, size_t block_size,
    const float *hL_old, const float *hR_old,
    const float *hL_new, const float *hR_new,
    float cf_ms, float sr, int do_startup_cf, int do_second_cf
) {
    Conv640 *c_old = do_startup_cf ? conv640_create(hL_old, hR_old, 95) : NULL;
    Conv640 *c_new = conv640_create(hL_new, hR_new, 95);
    Conv640 *c_new2 = (do_startup_cf && do_second_cf) ? conv640_create(hL_new, hR_new, 95) : NULL;

    /* 64-byte aligned scratch buffers so vDSP_vrampmul2/vrampmuladd2 take exact aligned vector path. */
    float *yAL = alloc_aligned64(512);
    float *yAR = alloc_aligned64(512);
    float *yBL = alloc_aligned64(512);
    float *yBR = alloc_aligned64(512);
    float *oL  = alloc_aligned64(512);
    float *oR  = alloc_aligned64(512);

    const float cf_sec = cf_ms / 1000.0f;
    const size_t cf_len = (cf_ms > 0.0f) ? (size_t)llround((double)cf_ms * (double)sr / 1000.0) : 0;
    const size_t cf_total = (cf_len > 0) ? (cf_len + 1) : 0; /* 4801 samples (0..4800 inclusive) */
    const float step = (cf_sec > 0.0f) ? ((1.0f / sr) / cf_sec) : 0.0f; /* 0x395a740d at 100ms, 48kHz */
    const float mstep = -step;

    int phase = (do_startup_cf && cf_total > 0) ? 1 : 3;
    size_t cf1_pos = 0;
    size_t cf2_pos = 0;
    float su1 = 0.0f;
    float su2 = 0.0f;

    size_t pos = 0;
    while (pos < n_frames) {
        size_t n_req = (n_frames - pos) < block_size ? (n_frames - pos) : block_size;
        size_t off = 0;
        while (off < n_req) {
            size_t n = (n_req - off) > 512 ? 512 : (n_req - off);
            const float *pL = inL + pos + off;
            const float *pR = inR + pos + off;
            float *dstL = outL + pos + off;
            float *dstR = outR + pos + off;

            if (phase == 1) {
                conv640_block(c_old, pL, pR, yAL, yAR, n);
                conv640_block(c_new, pL, pR, yBL, yBR, n);
                size_t rem = (cf1_pos < cf_total) ? (cf_total - cf1_pos) : 0;
                size_t n_cf = n < rem ? n : rem;
                if (n_cf > 0) {
                    float sd = 1.0f - su1;
                    vDSP_vrampmul2(yBL, yBR, 1, &su1, &step, oL, oR, 1, n_cf);
                    vDSP_vrampmuladd2(yAL, yAR, 1, &sd, &mstep, oL, oR, 1, n_cf);
                    cf1_pos += n_cf;
                }
                if (n_cf < n) {
                    memcpy(oL + n_cf, yBL + n_cf, (n - n_cf) * sizeof(float));
                    memcpy(oR + n_cf, yBR + n_cf, (n - n_cf) * sizeof(float));
                }
                memcpy(dstL, oL, n * sizeof(float));
                memcpy(dstR, oR, n * sizeof(float));
                if (cf1_pos >= cf_total) {
                    if (do_second_cf && c_new2) {
                        phase = 2;
                        cf2_pos = 0;
                        su2 = 0.0f;
                        conv640_reset(c_new2);
                    } else {
                        phase = 3;
                    }
                }
            } else if (phase == 2) {
                conv640_block(c_new, pL, pR, yAL, yAR, n);
                conv640_block(c_new2, pL, pR, yBL, yBR, n);
                size_t rem = (cf2_pos < cf_total) ? (cf_total - cf2_pos) : 0;
                size_t n_cf = n < rem ? n : rem;
                if (n_cf > 0) {
                    float sd = 1.0f - su2;
                    vDSP_vrampmul2(yBL, yBR, 1, &su2, &step, oL, oR, 1, n_cf);
                    vDSP_vrampmuladd2(yAL, yAR, 1, &sd, &mstep, oL, oR, 1, n_cf);
                    cf2_pos += n_cf;
                }
                if (n_cf < n) {
                    memcpy(oL + n_cf, yBL + n_cf, (n - n_cf) * sizeof(float));
                    memcpy(oR + n_cf, yBR + n_cf, (n - n_cf) * sizeof(float));
                }
                memcpy(dstL, oL, n * sizeof(float));
                memcpy(dstR, oR, n * sizeof(float));
                if (cf2_pos >= cf_total) {
                    phase = 3;
                }
            } else {
                conv640_block((do_startup_cf && do_second_cf && c_new2) ? c_new2 : c_new, pL, pR, dstL, dstR, n);
            }
            off += n;
        }
        pos += n_req;
    }

    free(yAL); free(yAR); free(yBL); free(yBR); free(oL); free(oR);
    conv640_destroy(c_old);
    conv640_destroy(c_new);
    conv640_destroy(c_new2);
}
