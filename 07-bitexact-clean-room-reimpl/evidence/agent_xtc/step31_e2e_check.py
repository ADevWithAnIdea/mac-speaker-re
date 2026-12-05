"""Step 31: Check (1) clean mul variants on N=640, (2) f32 vs f64 crossover/Tukey in W->h,
and (3) full end-to-end clean-room XTC on ALL frames of system_sounds (bs=512 and bs=256)!"""
import array
import ctypes
import json
import math
import plistlib
import struct
import subprocess
import sys
import zlib
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")

# 1. Clean test of step30 mul variants on exact delta[10] (no race)
lib30 = ctypes.CDLL(str(SCRATCH / "libstep30.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib30.test_mul_variants.argtypes = [_fp, _fp, ctypes.c_int]
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 12288
ov = [("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, 0.0)]
h_delta = array.array("f", [0.0]*95); h_delta[10] = 1.0
print("=== 1. Clean complex mul variants on Mix=0%, Tukey=0 (sh=0, sh=256) ===")
for sh in [0, 256]:
    imp = array.array("f", [0.0]) * (N * 2); imp[(10240 + sh) * 2] = 1.0
    o = oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov)
    L, _ = oracle.deinterleave(o, 2)
    ref = array.array("f", L[10240:10240+512])
    lib30.test_mul_variants(ptr(h_delta), ptr(ref), sh)

# 2. Build complete clean-room C engine (W -> h synthesis + N=640 vDSP_DFT_zrop + Crossfade #1 & #2)
c_engine = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *a64(size_t n) {
    void *p = NULL;
    size_t bytes = ((n * sizeof(float) + 63) & ~63ULL);
    if (bytes < 64) bytes = 64;
    posix_memalign(&p, 64, bytes);
    memset(p, 0, bytes);
    return (float *)p;
}

/* Synthesize 95-tap h_same, h_cross from W11, W12 (length 512) and parameters.
 * f32_mode: 0 = f64 math + DFT_zropD, 1 = f32 crossover/tukey + DFT_zrop(1024), 2 = f64 crossover + fft_zrip(1024)
 */
void synth_xtc_taps(
    const float *W11r, const float *W11i,
    const float *W12r, const float *W12i,
    float lp_f, float lp_o, float hp_f, float hp_o,
    float tuk_alpha, float gd_pct, float mix_pct, float sr,
    float *h_same_out, float *h_cross_out,
    int f32_mode
) {
    const int Nfft = 1024, N2 = 512, Ntaps = 95;
    int delay = (int)ceilf((float)Ntaps * gd_pct / 100.0f - 0.5f);
    if (delay < 0) delay = 0;
    if (delay >= Ntaps) delay = Ntaps - 1;
    double mix = (double)mix_pct / 100.0;

    double e11r[512], e11i[512], e12r[512], e12i[512];
    if (f32_mode == 1) {
        for (int k = 0; k < N2; k++) {
            float M = 0.0f;
            if (k > 0) {
                float f = (float)k * sr / (float)Nfft;
                float hp = 1.0f / (1.0f + powf(hp_f / f, hp_o));
                float lp = 1.0f / (1.0f + powf(f / lp_f, lp_o));
                M = hp * lp;
            }
            float m = mix_pct / 100.0f;
            float r11 = M * (W11r[k] - 1.0f) + 1.0f;
            float i11 = M * W11i[k];
            float r12 = M * W12r[k];
            float i12 = M * W12i[k];
            e11r[k] = (double)(m * r11 + (1.0f - m));
            e11i[k] = (double)(m * i11);
            e12r[k] = (double)(m * r12);
            e12i[k] = (double)(m * i12);
        }
    } else {
        for (int k = 0; k < N2; k++) {
            double M = 0.0;
            if (k > 0) {
                double f = (double)k * (double)sr / (double)Nfft;
                double hp = 1.0 / (1.0 + pow((double)hp_f / f, (double)hp_o));
                double lp = 1.0 / (1.0 + pow(f / (double)lp_f, (double)lp_o));
                M = hp * lp;
            }
            double r11 = M * ((double)W11r[k] - 1.0) + 1.0;
            double i11 = M * (double)W11i[k];
            double r12 = M * (double)W12r[k];
            double i12 = M * (double)W12i[k];
            e11r[k] = mix * r11 + (1.0 - mix);
            e11i[k] = mix * i11;
            e12r[k] = mix * r12;
            e12i[k] = mix * i12;
        }
    }

    /* Nyquist bin: magnitude of bin 511 (positive for AID37/def crossover where lp <= 15kHz) */
    double M511 = (1.0 / (1.0 + pow((double)hp_f / (511.0 * (double)sr / 1024.0), (double)hp_o))) *
                  (1.0 / (1.0 + pow((511.0 * (double)sr / 1024.0) / (double)lp_f, (double)lp_o)));
    double r11_511 = M511 * ((double)W11r[511] - 1.0) + 1.0;
    double i11_511 = M511 * (double)W11i[511];
    double r12_511 = M511 * (double)W12r[511];
    double i12_511 = M511 * (double)W12i[511];
    double nyq11 = mix * hypot(r11_511, i11_511) + (1.0 - mix);
    double nyq12 = mix * hypot(r12_511, i12_511);

    double tL[1024], tR[1024];
    if (f32_mode == 0) {
        vDSP_DFT_SetupD inv = vDSP_DFT_zrop_CreateSetupD(NULL, Nfft, vDSP_DFT_INVERSE);
        double yr[512], yi[512];
        DSPDoubleSplitComplex Y = {yr, yi};
        e11i[0] = nyq11;
        vDSP_DFT_ExecuteD(inv, e11r, e11i, yr, yi);
        vDSP_ztocD(&Y, 1, (DSPDoubleComplex *)tL, 2, N2);
        e12i[0] = nyq12;
        vDSP_DFT_ExecuteD(inv, e12r, e12i, yr, yi);
        vDSP_ztocD(&Y, 1, (DSPDoubleComplex *)tR, 2, N2);
        for (int i = 0; i < Nfft; i++) { tL[i] /= (double)Nfft; tR[i] /= (double)Nfft; }
        vDSP_DFT_DestroySetupD(inv);
    } else {
        float *fr = a64(N2), *fi = a64(N2), *yr = a64(N2), *yi = a64(N2), *fo = a64(Nfft);
        float sc = 1.0f / (float)Nfft;
        if (f32_mode == 1) {
            vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(NULL, Nfft, vDSP_DFT_INVERSE);
            DSPSplitComplex Y = {yr, yi};
            for (int k = 0; k < N2; k++) { fr[k] = (float)e11r[k]; fi[k] = (float)e11i[k]; }
            fi[0] = (float)nyq11;
            vDSP_DFT_Execute(inv, fr, fi, yr, yi);
            vDSP_ztoc(&Y, 1, (DSPComplex *)fo, 2, N2);
            vDSP_vsmul(fo, 1, &sc, fo, 1, Nfft);
            for (int i = 0; i < Nfft; i++) tL[i] = fo[i];

            for (int k = 0; k < N2; k++) { fr[k] = (float)e12r[k]; fi[k] = (float)e12i[k]; }
            fi[0] = (float)nyq12;
            vDSP_DFT_Execute(inv, fr, fi, yr, yi);
            vDSP_ztoc(&Y, 1, (DSPComplex *)fo, 2, N2);
            vDSP_vsmul(fo, 1, &sc, fo, 1, Nfft);
            for (int i = 0; i < Nfft; i++) tR[i] = fo[i];
            vDSP_DFT_DestroySetup(inv);
        } else {
            FFTSetup s = vDSP_create_fftsetup(10, FFT_RADIX2);
            DSPSplitComplex A = {fr, fi};
            for (int k = 0; k < N2; k++) { fr[k] = (float)e11r[k]; fi[k] = (float)e11i[k]; }
            fi[0] = (float)nyq11;
            vDSP_fft_zrip(s, &A, 1, 10, FFT_INVERSE);
            vDSP_ztoc(&A, 1, (DSPComplex *)fo, 2, N2);
            vDSP_vsmul(fo, 1, &sc, fo, 1, Nfft);
            for (int i = 0; i < Nfft; i++) tL[i] = fo[i];

            for (int k = 0; k < N2; k++) { fr[k] = (float)e12r[k]; fi[k] = (float)e12i[k]; }
            fi[0] = (float)nyq12;
            vDSP_fft_zrip(s, &A, 1, 10, FFT_INVERSE);
            vDSP_ztoc(&A, 1, (DSPComplex *)fo, 2, N2);
            vDSP_vsmul(fo, 1, &sc, fo, 1, Nfft);
            for (int i = 0; i < Nfft; i++) tR[i] = fo[i];
            vDSP_destroy_fftsetup(s);
        }
        free(fr); free(fi); free(yr); free(yi); free(fo);
    }

    /* Symmetric Tukey window on length 95 (0..94) */
    double win[95];
    double per = (double)tuk_alpha * (double)(Ntaps - 1) / 2.0;
    for (int n = 0; n < Ntaps; n++) {
        if (per > 0.0 && (double)n < per) {
            win[n] = 0.5 * (1.0 - cos(M_PI * (double)n / per));
        } else if (per > 0.0 && (double)n > (double)(Ntaps - 1) - per) {
            win[n] = 0.5 * (1.0 - cos(M_PI * (double)(Ntaps - 1 - n) / per));
        } else {
            win[n] = 1.0;
        }
    }

    double sumL = 0.0, sumR = 0.0;
    double hL[95], hR[95];
    for (int n = 0; n < Ntaps; n++) {
        int idx = (n - delay + Nfft) % Nfft;
        hL[n] = tL[idx] * win[n];
        hR[n] = tR[idx] * win[n];
        sumL += hL[n];
        sumR += hR[n];
    }
    double dcL = (1.0 - sumL) / (double)Ntaps;
    double dcR = (0.0 - sumR) / (double)Ntaps;
    for (int n = 0; n < Ntaps; n++) {
        h_same_out[n] = (float)(hL[n] + dcL);
        h_cross_out[n] = (float)(hR[n] + dcR);
    }
}

typedef struct {
    vDSP_DFT_Setup fwd, inv;
    float *Hs_r, *Hs_i, *Hc_r, *Hc_i;
    float *ringL, *ringR;
    float *xr, *xi, *XLr, *XLi, *XRr, *XRi, *T1r, *T1i, *T2r, *T2i, *yr, *yi, *out1, *out2;
} Conv640;

static Conv640 *conv640_create(const float *h_same, const float *h_cross, size_t h_len) {
    const size_t N = 640, N2 = 320;
    Conv640 *c = calloc(1, sizeof(Conv640));
    c->fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    c->inv = vDSP_DFT_zrop_CreateSetup(c->fwd, N, vDSP_DFT_INVERSE);
    c->Hs_r = a64(N2); c->Hs_i = a64(N2); c->Hc_r = a64(N2); c->Hc_i = a64(N2);
    c->ringL = a64(N); c->ringR = a64(N);
    c->xr = a64(N2); c->xi = a64(N2);
    c->XLr = a64(N2); c->XLi = a64(N2); c->XRr = a64(N2); c->XRi = a64(N2);
    c->T1r = a64(N2); c->T1i = a64(N2); c->T2r = a64(N2); c->T2i = a64(N2);
    c->yr = a64(N2); c->yi = a64(N2);
    c->out1 = a64(N); c->out2 = a64(N);

    float *tmp = a64(N);
    float inv4N = 1.0f / (float)(4 * N);
    DSPSplitComplex xs = {c->xr, c->xi};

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
    vDSP_DFT_DestroySetup(c->inv); vDSP_DFT_DestroySetup(c->fwd);
    free(c->Hs_r); free(c->Hs_i); free(c->Hc_r); free(c->Hc_i);
    free(c->ringL); free(c->ringR); free(c->xr); free(c->xi);
    free(c->XLr); free(c->XLi); free(c->XRr); free(c->XRi);
    free(c->T1r); free(c->T1i); free(c->T2r); free(c->T2i);
    free(c->yr); free(c->yi); free(c->out1); free(c->out2);
    free(c);
}

static void conv640_block(Conv640 *c, const float *inL, const float *inR, float *outL, float *outR, size_t n) {
    const size_t N = 640, N2 = 320;
    memmove(c->ringL, c->ringL + n, (N - n) * sizeof(float));
    memmove(c->ringR, c->ringR + n, (N - n) * sizeof(float));
    memcpy(c->ringL + (N - n), inL, n * sizeof(float));
    memcpy(c->ringR + (N - n), inR, n * sizeof(float));

    DSPSplitComplex xs = {c->xr, c->xi};
    DSPSplitComplex XL = {c->XLr, c->XLi}, XR = {c->XRr, c->XRi};
    DSPSplitComplex Hs = {c->Hs_r, c->Hs_i}, Hc = {c->Hc_r, c->Hc_i};
    DSPSplitComplex T1 = {c->T1r, c->T1i}, T2 = {c->T2r, c->T2i}, ys = {c->yr, c->yi};

    vDSP_ctoz((const DSPComplex *)c->ringL, 2, &xs, 1, N2);
    vDSP_DFT_Execute(c->fwd, c->xr, c->xi, c->XLr, c->XLi);
    vDSP_ctoz((const DSPComplex *)c->ringR, 2, &xs, 1, N2);
    vDSP_DFT_Execute(c->fwd, c->xr, c->xi, c->XRr, c->XRi);

    size_t roff = 512 - n;

    vDSP_zvmul(&XL, 1, &Hs, 1, &T1, 1, N2, 1); c->T1r[0] = c->XLr[0]*c->Hs_r[0]; c->T1i[0] = c->XLi[0]*c->Hs_i[0];
    vDSP_DFT_Execute(c->inv, c->T1r, c->T1i, c->yr, c->yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)c->out1, 2, N2);
    vDSP_zvmul(&XR, 1, &Hc, 1, &T2, 1, N2, 1); c->T2r[0] = c->XRr[0]*c->Hc_r[0]; c->T2i[0] = c->XRi[0]*c->Hc_i[0];
    vDSP_DFT_Execute(c->inv, c->T2r, c->T2i, c->yr, c->yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)c->out2, 2, N2);
    vDSP_vadd(c->out1 + roff, 1, c->out2 + roff, 1, outL, 1, n);

    vDSP_zvmul(&XR, 1, &Hs, 1, &T1, 1, N2, 1); c->T1r[0] = c->XRr[0]*c->Hs_r[0]; c->T1i[0] = c->XRi[0]*c->Hs_i[0];
    vDSP_DFT_Execute(c->inv, c->T1r, c->T1i, c->yr, c->yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)c->out1, 2, N2);
    vDSP_zvmul(&XL, 1, &Hc, 1, &T2, 1, N2, 1); c->T2r[0] = c->XLr[0]*c->Hc_r[0]; c->T2i[0] = c->XLi[0]*c->Hc_i[0];
    vDSP_DFT_Execute(c->inv, c->T2r, c->T2i, c->yr, c->yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)c->out2, 2, N2);
    vDSP_vadd(c->out1 + roff, 1, c->out2 + roff, 1, outR, 1, n);
}

void process_xtc_full(
    const float *inL, const float *inR,
    float *outL, float *outR,
    size_t n_frames, size_t block_size,
    const float *hL_old, const float *hR_old,
    const float *hL_new, const float *hR_new,
    size_t cf_len, int do_second_cf
) {
    Conv640 *c_old = conv640_create(hL_old, hR_old, 95);
    Conv640 *c_new = conv640_create(hL_new, hR_new, 95);
    Conv640 *c_new2 = conv640_create(hL_new, hR_new, 95);

    float *ru = malloc((cf_len + 1) * sizeof(float));
    float *rd = malloc((cf_len + 1) * sizeof(float));
    float z = 0.0f, step = 1.0f / (float)cf_len;
    vDSP_vramp(&z, &step, ru, 1, cf_len + 1);
    for (size_t i = 0; i <= cf_len; i++) rd[i] = 1.0f - ru[i];

    float yAL[512], yAR[512], yBL[512], yBR[512];
    size_t cf1_pos = 0;
    int phase = 1; /* 1: cf1 (c_old -> c_new), 2: cf2 (c_new -> c_new2), 3: steady (c_new2) */
    size_t cf2_pos = 0;

    size_t pos = 0;
    while (pos < n_frames) {
        size_t n_req = (n_frames - pos) < block_size ? (n_frames - pos) : block_size;
        size_t off = 0;
        while (off < n_req) {
            size_t n = (n_req - off) > 512 ? 512 : (n_req - off);
            const float *pL = inL + pos + off;
            const float *pR = inR + pos + off;
            float *oL = outL + pos + off;
            float *oR = outR + pos + off;

            if (phase == 1) {
                conv640_block(c_old, pL, pR, yAL, yAR, n);
                conv640_block(c_new, pL, pR, yBL, yBR, n);
                for (size_t k = 0; k < n; k++) {
                    if (cf1_pos <= cf_len) {
                        float g = ru[cf1_pos], om = rd[cf1_pos];
                        oL[k] = om * yAL[k] + g * yBL[k];
                        oR[k] = om * yAR[k] + g * yBR[k];
                        cf1_pos++;
                    } else {
                        oL[k] = yBL[k];
                        oR[k] = yBR[k];
                    }
                }
                if (cf1_pos > cf_len) {
                    if (do_second_cf) {
                        phase = 2;
                        cf2_pos = 0;
                        conv640_reset(c_new2); /* Zeroed incoming history -> matches exact 5121..5214 anomaly! */
                    } else {
                        phase = 3;
                    }
                }
            } else if (phase == 2) {
                conv640_block(c_new, pL, pR, yAL, yAR, n);
                conv640_block(c_new2, pL, pR, yBL, yBR, n);
                for (size_t k = 0; k < n; k++) {
                    if (cf2_pos <= cf_len) {
                        float g = ru[cf2_pos], om = rd[cf2_pos];
                        oL[k] = om * yAL[k] + g * yBL[k];
                        oR[k] = om * yAR[k] + g * yBR[k];
                        cf2_pos++;
                    } else {
                        oL[k] = yBL[k];
                        oR[k] = yBR[k];
                    }
                }
                if (cf2_pos > cf_len) {
                    phase = 3;
                }
            } else {
                conv640_block(do_second_cf ? c_new2 : c_new, pL, pR, oL, oR, n);
            }
            off += n;
        }
        pos += n_req;
    }

    free(ru); free(rd);
    conv640_destroy(c_old); conv640_destroy(c_new); conv640_destroy(c_new2);
}
"""
(SCRATCH / "step31_e2e.c").write_text(c_engine)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step31_e2e.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep31.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep31.dylib"))
lib.synth_xtc_taps.argtypes = [_fp]*4 + [ctypes.c_float]*8 + [_fp, _fp, ctypes.c_int]
lib.process_xtc_full.argtypes = [_fp]*4 + [ctypes.c_size_t]*2 + [_fp]*4 + [ctypes.c_size_t, ctypes.c_int]

# Load W from AID37 austrip
with open("/Users/user/gravity/audio_investigation/universal_analysis/plans/AID37_general.json") as f:
    plan = json.load(f)
with open(plan["strip_path"], "rb") as f:
    strip = plistlib.load(f)
ap = [e["aupreset"] for e in strip["strips"][0]["effects"] if e["displayname"] == "XTC"][0]
W = ap["DspLibXTC_customFilterDictionary"]["Setup_0"]["W"]
def load_w(key):
    raw = zlib.decompress(W[key], -15)
    return array.array("f", struct.unpack(f"<{len(raw)//4}f", raw))
W11r, W11i = load_w("W11real"), load_w("W11imag")
W12r, W12i = load_w("W12real"), load_w("W12imag")

hL_old = array.array("f", [0.0]*95); hR_old = array.array("f", [0.0]*95)
hL_new = array.array("f", [0.0]*95); hR_new = array.array("f", [0.0]*95)
lib.synth_xtc_taps(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                   10000.0, 4.0, 900.0, 2.0, 1.0, 50.0, 75.0, 48000.0, ptr(hL_old), ptr(hR_old), 0)
lib.synth_xtc_taps(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                   9000.0, 4.0, 800.0, 4.0, 0.19882813096046448, 10.479999542236328, 50.0, 48000.0, ptr(hL_new), ptr(hR_new), 0)

# Test on FULL system_sounds (all frames!) for bs=512 AND bs=256!
x_full = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v100_Poff" / "03_Tone1.f32")
n_frames = len(x_full) // 2
xL, xR = oracle.deinterleave(x_full, 2)
print(f"\n=== 2. FULL system_sounds ({n_frames} frames) clean-room E2E test ===")
for bs in [512, 256]:
    y_ref = oracle.run_box("XTC", x_full, in_ch=2, block_size=bs)
    y_ref_L, y_ref_R = oracle.deinterleave(y_ref, 2)
    oL = array.array("f", [0.0]) * n_frames
    oR = array.array("f", [0.0]) * n_frames
    lib.process_xtc_full(ptr(xL), ptr(xR), ptr(oL), ptr(oR), n_frames, bs,
                         ptr(hL_old), ptr(hR_old), ptr(hL_new), ptr(hR_new), 4800, 1)
    y_pred = oracle.interleave([oL, oR])
    print(f"\n  --- block_size = {bs} ---")
    for label, s, e in [
        ("FULL 0..end", 0, n_frames),
        ("CF1  0..4799", 0, 4800),
        ("MID  4800..5119", 4800, 5120),
        ("CF2  5120..5215", 5120, 5216),
        ("CF2  5120..10239", 5120, 10240),
        ("SS   5120..end", 5120, n_frames),
        ("SS   10240..end", 10240, n_frames),
    ]:
        c = oracle.compare_f32(y_ref[s*2:e*2], y_pred[s*2:e*2])
        print(f"    {label:16s}: max_abs={c['max_abs']:.3e} SNR={c['snr_db']:7.2f} dB diffs={c['diffs']}/{c['n']}")
