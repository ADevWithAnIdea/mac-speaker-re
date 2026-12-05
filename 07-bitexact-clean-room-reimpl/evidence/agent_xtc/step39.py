"""Step 39: (1) Test vsdiv(2560) / vsdiv(640) / scalar mul / etc. to turn 437/512 into 512/512 (0 ULP) on Mix=0%!
(2) Apply the exact f64->f32 phase + vDSP_DFT_zrop(1024) synthesis to AID37 W -> h_same, h_cross AND full system_sounds!"""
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

c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *a64(size_t n) {
    void *p = NULL; posix_memalign(&p, 4096, (n + 64)*4); memset(p, 0, (n + 64)*4);
    return (float *)p;
}

static int cnt_eq(const float *a, const float *b, int n, int *max_ulp, float *mx) {
    int eq = 0; *max_ulp = 0; *mx = 0;
    for (int i = 0; i < n; i++) {
        uint32_t ua, ub; memcpy(&ua, &a[i], 4); memcpy(&ub, &b[i], 4);
        if (ua == ub) eq++;
        else {
            float d = fabsf(a[i] - b[i]); if (d > *mx) *mx = d;
            if ((ua >> 31) == (ub >> 31)) {
                int u = abs((int)ua - (int)ub);
                if (u > *max_ulp) *max_ulp = u;
            }
        }
    }
    return eq;
}

void crack_last_1ulp(const float *ref0, const float *ref256, const float *blk1) {
    vDSP_DFT_Setup fwd640 = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv640 = vDSP_DFT_zrop_CreateSetup(fwd640, 640, vDSP_DFT_INVERSE);
    vDSP_DFT_Setup inv1k  = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);

    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024] = {0};
    r512[0] = 1.0f; i512[0] = 1.0f;
    for (int k = 1; k < 512; k++) {
        double ang = -2.0 * M_PI * (double)k * 10.0 / 1024.0;
        r512[k] = (float)cos(ang); i512[k] = (float)sin(ang);
    }
    vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
    DSPSplitComplex O = {o512r, o512i};
    vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
    float sc1k = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc1k, h1k, 1, 1024);

    float h95[95]; memcpy(h95, h1k, 95*4);
    float s = 0.0f; vDSP_sve(h95, 1, &s, 95);
    float dc = (1.0f - s) / 95.0f; vDSP_vsadd(h95, 1, &dc, h95, 1, 95);

    float *tmp = a64(640), *out = a64(640);
    float *hr = a64(320), *hi = a64(320), *Hr = a64(320), *Hi = a64(320);
    float *xr = a64(320), *xi = a64(320), *Xr = a64(320), *Xi = a64(320);
    float *Yr = a64(320), *Yi = a64(320), *yr = a64(320), *yi = a64(320);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};

    /* Test 10 subtle scaling & mul variants!
     *   0: H *= (1.0f/2560.0f) via vDSP_vsmul + zvmul(X, H)
     *   1: H /= 2560.0f via vDSP_vsdiv + zvmul(X, H)
     *   2: H /= 2560.0f via scalar loop + zvmul(X, H)
     *   3: H *= (1.0f/2560.0f) + zvmul(H, X)
     *   4: H /= 2560.0f + zvmul(H, X)
     *   5: H *= (1.0f/2560.0f) + zvma(X, H, 0)
     *   6: H /= 2560.0f + zvma(X, H, 0)
     *   7: H *= (1.0f/2560.0f) + scalar fmaf(Xr,Hr,-Xi*Hi)
     *   8: H /= 2560.0f + scalar fmaf(Xr,Hr,-Xi*Hi)
     *   9: H *= (1.0f/2560.0f) + scalar no-fma
     *  10: H /= 2560.0f + scalar no-fma
     *  11: H *= (float)(1.0 / 2560.0) (same as 1.0f/2560.0f) + zvmul(1..319)
     *  12: H /= 640.0f, out *= 0.25f
     *  13: H /= 1280.0f, X *= 0.5f
     *  14: H unscaled, Y /= 2560.0f via vDSP_vsdiv
     *  15: H *= (1.0f/2560.0f), what if h[95] = h1k[95] (96 taps instead of 95!!)?
     */
    const char *names[] = {
        "0: vsmul(H, 1/2560) + zvmul(X,H)",
        "1: vsdiv(H, 2560)   + zvmul(X,H)",
        "2: scalar H/2560    + zvmul(X,H)",
        "3: vsmul(H, 1/2560) + zvmul(H,X)",
        "4: vsdiv(H, 2560)   + zvmul(H,X)",
        "5: vsmul(H, 1/2560) + zvma(X,H,0)",
        "6: vsdiv(H, 2560)   + zvma(X,H,0)",
        "7: vsmul(H, 1/2560) + fmaf",
        "8: vsdiv(H, 2560)   + fmaf",
        "9: vsmul(H, 1/2560) + scalar_nofma",
        "10: vsdiv(H, 2560)  + scalar_nofma",
        "11: H*(1/2560) + X*H (in-place inv)",
        "12: vsdiv(H, 640)   + out*0.25",
        "13: vsdiv(H, 1280)  + X*0.5",
        "14: vsdiv(Y, 2560)  before inv",
        "15: 96 taps (h1k[0..95]) + vsdiv(H,2560)",
    };

    float *zr = a64(320), *zi = a64(320);
    DSPSplitComplex Zs = {zr, zi};
    float inv4N = 1.0f / 2560.0f, d2560 = 2560.0f, d640 = 640.0f, d1280 = 1280.0f, qtr = 0.25f, half = 0.5f;

    for (int m = 0; m < 16; m++) {
        memset(tmp, 0, 640*4);
        if (m == 15) memcpy(tmp + 512, h1k, 96*4);
        else memcpy(tmp + 512, h95, 95*4);
        vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
        vDSP_DFT_Execute(fwd640, hr, hi, Hr, Hi);

        if (m==0 || m==3 || m==5 || m==7 || m==9 || m==11) {
            vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, 320); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, 320);
        } else if (m==1 || m==4 || m==6 || m==8 || m==10 || m==15) {
            vDSP_vsdiv(Hr, 1, &d2560, Hr, 1, 320); vDSP_vsdiv(Hi, 1, &d2560, Hi, 1, 320);
        } else if (m==2) {
            for (int k=0;k<320;k++){ Hr[k] /= 2560.0f; Hi[k] /= 2560.0f; }
        } else if (m==12) {
            vDSP_vsdiv(Hr, 1, &d640, Hr, 1, 320); vDSP_vsdiv(Hi, 1, &d640, Hi, 1, 320);
        } else if (m==13) {
            vDSP_vsdiv(Hr, 1, &d1280, Hr, 1, 320); vDSP_vsdiv(Hi, 1, &d1280, Hi, 1, 320);
        }

        int xidxs[3] = {0, 128, 384};
        const float *refs[3] = {blk1, ref0, ref256};
        int eqs[3], us[3]; float mxs[3];
        for (int t = 0; t < 3; t++) {
            memset(tmp, 0, 640*4); tmp[xidxs[t]] = 1.0f;
            vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
            vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
            if (m == 13) { vDSP_vsmul(Xr, 1, &half, Xr, 1, 320); vDSP_vsmul(Xi, 1, &half, Xi, 1, 320); }

            if (m==3 || m==4) { vDSP_zvmul(&Hs, 1, &Xs, 1, &Ys, 1, 320, 1); }
            else if (m==5 || m==6) { vDSP_zvma(&Xs, 1, &Hs, 1, &Zs, 1, &Ys, 1, 320); }
            else if (m==7 || m==8) {
                for (int k=1;k<320;k++){ Yr[k]=fmaf(Xr[k],Hr[k],-(Xi[k]*Hi[k])); Yi[k]=fmaf(Xr[k],Hi[k],Xi[k]*Hr[k]); }
            } else if (m==9 || m==10) {
                for (int k=1;k<320;k++){
                    volatile float a=Xr[k]*Hr[k], b=Xi[k]*Hi[k], c=Xr[k]*Hi[k], d=Xi[k]*Hr[k];
                    Yr[k]=a-b; Yi[k]=c+d;
                }
            } else { vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1); }
            Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];

            if (m == 14) { vDSP_vsdiv(Yr, 1, &d2560, Yr, 1, 320); vDSP_vsdiv(Yi, 1, &d2560, Yi, 1, 320); }

            if (m == 11) {
                vDSP_DFT_Execute(inv640, Yr, Yi, Yr, Yi);
                vDSP_ztoc(&Ys, 1, (DSPComplex *)out, 2, 320);
            } else {
                vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
                vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, 320);
            }
            if (m == 12) vDSP_vsmul(out, 1, &qtr, out, 1, 512);
            eqs[t] = cnt_eq(refs[t], out, 512, &us[t], &mxs[t]);
        }
        printf("  %-40s | blk1=%3d(u=%d) sh0=%3d(u=%d) sh256=%3d(u=%d) mx=%.2e\n",
               names[m], eqs[0], us[0], eqs[1], us[1], eqs[2], us[2], mxs[1]);
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k); vDSP_DFT_DestroySetup(inv640); vDSP_DFT_DestroySetup(fwd640);
}

/* Test W -> h_same, h_cross using the EXACT f64->f32 phase + vDSP_DFT_zrop(1024) synthesis! */
void synth_exact_0ulp(
    const float *W11r, const float *W11i,
    const float *W12r, const float *W12i,
    float lp_f, float lp_o, float hp_f, float hp_o,
    float tuk_alpha, float gd_pct, float mix_pct, float sr,
    float *h_same_out, float *h_cross_out,
    int mode /* bit0: f32_xover, bit1: f32_phase_mul, bit2: f32_tukey, bit3: f32_dc_sve */
) {
    const int Nfft = 1024, N2 = 512, Ntaps = 95;
    int delay = (int)ceilf((float)Ntaps * gd_pct / 100.0f - 0.5f);
    double mix = (double)mix_pct / 100.0;

    float *r11 = a64(N2), *i11 = a64(N2), *r12 = a64(N2), *i12 = a64(N2);
    float *o11r = a64(N2), *o11i = a64(N2), *o12r = a64(N2), *o12i = a64(N2);

    double e11r_511=0, e11i_511=0, e12r_511=0, e12i_511=0;
    for (int k = 0; k < N2; k++) {
        double rr11, ii11, rr12, ii12;
        if (mode & 1) {
            float M = 0.0f;
            if (k > 0) {
                float f = (float)k * sr / (float)Nfft;
                M = (1.0f / (1.0f + powf(hp_f / f, hp_o))) * (1.0f / (1.0f + powf(f / lp_f, lp_o)));
            }
            float mf = mix_pct / 100.0f;
            float t11r = M * (W11r[k] - 1.0f) + 1.0f;
            float t11i = M * W11i[k];
            float t12r = M * W12r[k];
            float t12i = M * W12i[k];
            if (k == 511) { e11r_511=t11r; e11i_511=t11i; e12r_511=t12r; e12i_511=t12i; }
            rr11 = mf * t11r + (1.0f - mf); ii11 = mf * t11i;
            rr12 = mf * t12r; ii12 = mf * t12i;
        } else {
            double M = 0.0;
            if (k > 0) {
                double f = (double)k * (double)sr / (double)Nfft;
                M = (1.0 / (1.0 + pow((double)hp_f / f, (double)hp_o))) * (1.0 / (1.0 + pow(f / (double)lp_f, (double)lp_o)));
            }
            double t11r = M * ((double)W11r[k] - 1.0) + 1.0;
            double t11i = M * (double)W11i[k];
            double t12r = M * (double)W12r[k];
            double t12i = M * (double)W12i[k];
            if (k == 511) { e11r_511=t11r; e11i_511=t11i; e12r_511=t12r; e12i_511=t12i; }
            rr11 = mix * t11r + (1.0 - mix); ii11 = mix * t11i;
            rr12 = mix * t12r; ii12 = mix * t12i;
        }
        /* Apply frequency-domain linear phase shift e^{-j 2pi k * delay / 1024} */
        if (k == 0) {
            r11[0] = (float)rr11;
            r12[0] = (float)rr12;
        } else {
            double ang = -2.0 * M_PI * (double)k * (double)delay / (double)Nfft;
            double c = cos(ang), s = sin(ang);
            if (mode & 2) {
                float cf = (float)c, sf = (float)s;
                float fr11 = (float)rr11, fi11 = (float)ii11;
                float fr12 = (float)rr12, fi12 = (float)ii12;
                r11[k] = fr11 * cf - fi11 * sf;
                i11[k] = fr11 * sf + fi11 * cf;
                r12[k] = fr12 * cf - fi12 * sf;
                i12[k] = fr12 * sf + fi12 * cf;
            } else {
                r11[k] = (float)(rr11 * c - ii11 * s);
                i11[k] = (float)(rr11 * s + ii11 * c);
                r12[k] = (float)(rr12 * c - ii12 * s);
                i12[k] = (float)(rr12 * s + ii12 * c);
            }
        }
    }
    double nyq_sgn = (delay & 1) ? -1.0 : 1.0;
    i11[0] = (float)(nyq_sgn * (mix * hypot(e11r_511, e11i_511) + (1.0 - mix)));
    i12[0] = (float)(nyq_sgn * (mix * hypot(e12r_511, e12i_511)));

    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, Nfft, vDSP_DFT_INVERSE);
    float tL[1024], tR[1024];
    vDSP_DFT_Execute(inv1k, r11, i11, o11r, o11i);
    DSPSplitComplex O11 = {o11r, o11i}; vDSP_ztoc(&O11, 1, (DSPComplex *)tL, 2, N2);
    vDSP_DFT_Execute(inv1k, r12, i12, o12r, o12i);
    DSPSplitComplex O12 = {o12r, o12i}; vDSP_ztoc(&O12, 1, (DSPComplex *)tR, 2, N2);
    float sc = 1.0f / 1024.0f;
    vDSP_vsmul(tL, 1, &sc, tL, 1, Nfft);
    vDSP_vsmul(tR, 1, &sc, tR, 1, Nfft);
    vDSP_DFT_DestroySetup(inv1k);

    for (int n = 0; n < Ntaps; n++) {
        float w = 1.0f;
        if (mode & 4) {
            float per = tuk_alpha * 94.0f / 2.0f;
            if (per > 0 && (float)n < per) w = 0.5f * (1.0f - cosf((float)M_PI * (float)n / per));
            else if (per > 0 && (float)n > 94.0f - per) w = 0.5f * (1.0f - cosf((float)M_PI * (94.0f - (float)n) / per));
        } else {
            double per = (double)tuk_alpha * 94.0 / 2.0;
            if (per > 0 && (double)n < per) w = (float)(0.5 * (1.0 - cos(M_PI * (double)n / per)));
            else if (per > 0 && (double)n > 94.0 - per) w = (float)(0.5 * (1.0 - cos(M_PI * (94.0 - (double)n) / per)));
        }
        h_same_out[n] = tL[n] * w;
        h_cross_out[n] = tR[n] * w;
    }

    if (mode & 8) {
        float sL=0, sR=0;
        vDSP_sve(h_same_out, 1, &sL, Ntaps); vDSP_sve(h_cross_out, 1, &sR, Ntaps);
        float dL = (1.0f - sL) / 95.0f, dR = (0.0f - sR) / 95.0f;
        vDSP_vsadd(h_same_out, 1, &dL, h_same_out, 1, Ntaps);
        vDSP_vsadd(h_cross_out, 1, &dR, h_cross_out, 1, Ntaps);
    } else {
        double sL=0, sR=0;
        for (int n=0;n<Ntaps;n++){ sL += h_same_out[n]; sR += h_cross_out[n]; }
        float dL = (float)((1.0 - sL)/95.0), dR = (float)((0.0 - sR)/95.0);
        for (int n=0;n<Ntaps;n++){ h_same_out[n] += dL; h_cross_out[n] += dR; }
    }
    free(r11); free(i11); free(r12); free(i12); free(o11r); free(o11i); free(o12r); free(o12i);
}
"""
(SCRATCH / "step39.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step39.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep39.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep39.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.crack_last_1ulp.argtypes = [_fp]*3
lib.synth_exact_0ulp.argtypes = [_fp]*4 + [ctypes.c_float]*8 + [_fp, _fp, ctypes.c_int]
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 12288
def get_clean(sh):
    ov = [("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, 0.0)]
    imp = array.array("f", [0.0]) * (N * 2); imp[(10240 + sh) * 2] = 1.0
    L, R = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov), 2)
    assert max(abs(v) for v in R[10240:11264]) == 0.0
    return L

ref0   = array.array("f", get_clean(0)[10240:10752])
ref256 = array.array("f", get_clean(256)[10240:10752])
blk1   = array.array("f", get_clean(384)[10752:11264])

print("=== PART 1: Crack last 1 ULP on Mix=0%, Tukey=0.0 ===")
lib.crack_last_1ulp(ptr(ref0), ptr(ref256), ptr(blk1))

# PART 2: Test exact W -> h_same, h_cross synthesis with f64->f32 phase + DFT_zrop(1024)!
print("\n=== PART 2: Test f64->f32 phase + DFT_zrop(1024) on AID37 W -> h_same, h_cross ===")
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

imp = array.array("f", [0.0]) * (N * 2); imp[10240 * 2] = 1.0
o_def = oracle.run_box("XTC", imp, in_ch=2, block_size=512)
LL_or, RL_or = oracle.deinterleave(o_def, 2)
hS_or = array.array("f", LL_or[10240:10240+95])
hC_or = array.array("f", RL_or[10240:10240+95])

# Also test passing synthesized hS, hC through Conv640 vs LL_or[10240:10752], RL_or[10240:10752]!
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl/stages")
import stage04_xtc
for mode in range(16):
    hS = array.array("f", [0.0])*95; hC = array.array("f", [0.0])*95
    lib.synth_exact_0ulp(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                         9000.0, 4.0, 800.0, 4.0, 0.19882813096046448, 10.479999542236328, 50.0, 48000.0,
                         ptr(hS), ptr(hC), mode)
    # Run through Conv640 (stage04_process_planar with do_startup_cf=0)!
    oL = array.array("f", [0.0])*512; oR = array.array("f", [0.0])*512
    iL = array.array("f", [0.0])*512; iR = array.array("f", [0.0])*512; iL[0] = 1.0
    stage04_xtc._lib.stage04_process_planar(ptr(iL), ptr(iR), ptr(oL), ptr(oR), 512, 512, ptr(hS), ptr(hC), ptr(hS), ptr(hC), 0, 0, 0)
    cS = oracle.compare_f32(LL_or[10240:10752], oL)
    cC = oracle.compare_f32(RL_or[10240:10752], oR)
    if cS["max_abs"] < 2e-7:
        print(f"  mode={mode:2d} (f32x={mode&1} phm={(mode>>1)&1} tuk={(mode>>2)&1} sve={(mode>>3)&1}) | LL diffs={cS['diffs']:3d}/512 max_ulp={cS['max_ulp']:6d} max_abs={cS['max_abs']:.2e} SNR={cS['snr_db']:6.2f} dB | RL diffs={cC['diffs']:3d}/512 max_abs={cC['max_abs']:.2e}")
