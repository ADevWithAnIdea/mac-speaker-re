"""Step 73:
1. TEST STEADY-STATE system_sounds (frames 10240..end = 602,894 frames = 1,205,788 floats) FOR LITERAL 0 ULP (memcmp == 0)!!
   Check time-domain vDSP_vadd(conv(L,hS), conv(R,hC)) vs freq-domain vDSP_zvadd vs vDSP_zvma!
2. Inspect h_old (AU default: lp=10000/4, hp=900/2, tuk=1.0, gd=50%, mix=75%) and crack the 3.81e-6 at delay=47!
3. Crack exact CF1 & CF2 crossfader formula to 0 ULP!
"""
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

c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *a64(size_t n) {
    void *p = NULL; posix_memalign(&p, 4096, (n + 128)*4); memset(p, 0, (n + 128)*4);
    return (float *)p;
}

void synth_0ulp(
    const float *W11r, const float *W11i, const float *W12r, const float *W12i,
    float lp_f, float lp_o, float hp_f, float hp_o,
    float tuk_alpha, float gd_pct, float mix_pct, float sr,
    float *hS_out, float *hC_out
) {
    const int Nfft = 1024, N2 = 512, Ntaps = 95;
    int delay = (int)ceilf((float)Ntaps * gd_pct / 100.0f - 0.5f);
    float mix = mix_pct / 100.0f;

    float *ph_r = a64(N2), *ph_i = a64(N2);
    ph_r[0] = 1.0f; ph_i[0] = (delay & 1) ? -1.0f : 1.0f;
    for (int k = 1; k < N2; k++) {
        double ang = -2.0 * M_PI * (double)k * (double)delay / (double)Nfft;
        ph_r[k] = (float)cos(ang); ph_i[k] = (float)sin(ang);
    }

    float w[95]; for (int n=0; n<Ntaps; n++) w[n] = 1.0f;
    if (tuk_alpha > 0.0f) {
        float N1 = (float)(Ntaps - 1);
        float c_tuk = (float)(2.0 * M_PI / (double)tuk_alpha);
        for (int n = 0; n < Ntaps; n++) {
            float x = (float)n / N1;
            if (x < tuk_alpha * 0.5f) w[n] = 0.5f * (1.0f + cosf(c_tuk * (x - tuk_alpha * 0.5f)));
            else if (x > 1.0f - tuk_alpha * 0.5f) w[n] = 0.5f * (1.0f + cosf(c_tuk * (x - 1.0f + tuk_alpha * 0.5f)));
        }
    }

    float M[512] = {0};
    for (int k = 1; k < N2; k++) {
        float ff = (float)k * sr / (float)Nfft;
        float Mhp = 1.0f / (1.0f + expf(hp_o * logf(hp_f / ff)));
        float Mlp = 1.0f - 1.0f / (1.0f + expf(lp_o * logf(lp_f / ff)));
        M[k] = mix * (Mhp * Mlp);
    }

    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, Nfft, vDSP_DFT_INVERSE);
    float *er = a64(N2), *ei = a64(N2), *r512 = a64(N2), *i512 = a64(N2), *o512r = a64(N2), *o512i = a64(N2);
    float h1k[1024];
    DSPSplitComplex A={er,ei}, B={ph_r,ph_i}, C={r512,i512}, O={o512r,o512i};
    float sc = 1.0f / 1024.0f;

    for (int ch = 0; ch < 2; ch++) {
        const float *Wr = ch ? W12r : W11r;
        const float *Wi = ch ? W12i : W11i;
        float *hout = ch ? hC_out : hS_out;
        er[0] = ch ? 0.0f : 1.0f; ei[0] = 0.0f;
        for (int k = 1; k < N2; k++) {
            if (ch == 0) { er[k] = M[k] * Wr[k] + (1.0f - M[k]); ei[k] = M[k] * Wi[k]; }
            else         { er[k] = M[k] * Wr[k];                 ei[k] = M[k] * Wi[k]; }
        }
        vDSP_zvmul(&A, 1, &B, 1, &C, 1, N2, 1);
        r512[0] = ch ? 0.0f : 1.0f;
        i512[0] = (i512[511] < 0.0f ? -1.0f : +1.0f) * hypotf(r512[511], i512[511]);
        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, N2);
        vDSP_vsmul(h1k, 1, &sc, h1k, 1, Nfft);
        float sf = 0.0f, sk = 0.0f;
        vDSP_sve(h1k, 1, &sf, Nfft);
        vDSP_vmul(h1k, 1, w, 1, hout, 1, Ntaps);
        vDSP_sve(hout, 1, &sk, Ntaps);
        float dc = (sf - sk) / (float)Ntaps;
        vDSP_vsadd(hout, 1, &dc, hout, 1, Ntaps);
    }
    vDSP_DFT_DestroySetup(inv1k);
    free(ph_r); free(ph_i); free(er); free(ei); free(r512); free(i512); free(o512r); free(o512i);
}

void test_ss_audio(
    const float *inL, const float *inR, const float *refL, const float *refR, int n_frames,
    const float *hS, const float *hC
) {
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, 640, vDSP_DFT_INVERSE);
    float *tmp = a64(640), *out1 = a64(640), *out2 = a64(640);
    float *hr = a64(320), *hi = a64(320);
    float *HSr = a64(320), *HSi = a64(320), *HCr = a64(320), *HCi = a64(320);
    float *xr = a64(320), *xi = a64(320), *XLr = a64(320), *XLi = a64(320), *XRr = a64(320), *XRi = a64(320);
    float *Yr = a64(320), *Yi = a64(320), *Y2r = a64(320), *Y2i = a64(320), *yr = a64(320), *yi = a64(320);
    DSPSplitComplex hs={hr,hi}, HS={HSr,HSi}, HC={HCr,HCi};
    DSPSplitComplex xs={xr,xi}, XL={XLr,XLi}, XR={XRr,XRi}, Y1={Yr,Yi}, Y2={Y2r,Y2i}, ys={yr,yi};
    float inv4N = 1.0f / 2560.0f;

    memset(tmp, 0, 640*4); memcpy(tmp + 512, hS, 95*4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
    vDSP_DFT_Execute(fwd, hr, hi, HSr, HSi);
    vDSP_vsmul(HSr, 1, &inv4N, HSr, 1, 320); vDSP_vsmul(HSi, 1, &inv4N, HSi, 1, 320);

    memset(tmp, 0, 640*4); memcpy(tmp + 512, hC, 95*4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
    vDSP_DFT_Execute(fwd, hr, hi, HCr, HCi);
    vDSP_vsmul(HCr, 1, &inv4N, HCr, 1, 320); vDSP_vsmul(HCi, 1, &inv4N, HCi, 1, 320);

    /* Test 3 stereo-sum modes:
     * 0: time-domain vDSP_vadd(inv(XL*HS), inv(XR*HC))
     * 1: freq-domain vDSP_zvadd(XL*HS, XR*HC) -> single inv
     * 2: freq-domain vDSP_zvma(XR, HC, XL*HS) -> single inv
     */
    const char *snames[3] = {
        "0: time-domain vDSP_vadd(inv(XL*HS), inv(XR*HC))",
        "1: freq-domain vDSP_zvadd(XL*HS, XR*HC) -> inv",
        "2: freq-domain vDSP_zvma(XR, HC, XL*HS) -> inv",
    };

    float *ringL = a64(640), *ringR = a64(640);
    float *oL = (float *)malloc(n_frames * 4), *oR = (float *)malloc(n_frames * 4);

    for (int sm = 0; sm < 3; sm++) {
        memset(ringL, 0, 640*4); memset(ringR, 0, 640*4);
        int pos = 0;
        while (pos < n_frames) {
            int n = (n_frames - pos >= 512) ? 512 : (n_frames - pos);
            int keep = 640 - n;
            memmove(ringL, ringL + n, keep * 4); memcpy(ringL + keep, inL + pos, n * 4);
            memmove(ringR, ringR + n, keep * 4); memcpy(ringR + keep, inR + pos, n * 4);

            vDSP_ctoz((const DSPComplex *)ringL, 2, &xs, 1, 320);
            vDSP_DFT_Execute(fwd, xr, xi, XLr, XLi);
            vDSP_ctoz((const DSPComplex *)ringR, 2, &xs, 1, 320);
            vDSP_DFT_Execute(fwd, xr, xi, XRr, XRi);

            int roff = 512 - n;
            if (sm == 0) {
                /* L out = conv(L, HS) + conv(R, HC) */
                vDSP_zvmul(&XL, 1, &HS, 1, &Y1, 1, 320, 1); Yr[0]=XLr[0]*HSr[0]; Yi[0]=XLi[0]*HSi[0];
                vDSP_DFT_Execute(inv, Yr, Yi, yr, yi); vDSP_ztoc(&ys, 1, (DSPComplex*)out1, 2, 320);
                vDSP_zvmul(&XR, 1, &HC, 1, &Y1, 1, 320, 1); Yr[0]=XRr[0]*HCr[0]; Yi[0]=XRi[0]*HCi[0];
                vDSP_DFT_Execute(inv, Yr, Yi, yr, yi); vDSP_ztoc(&ys, 1, (DSPComplex*)out2, 2, 320);
                vDSP_vadd(out1 + roff, 1, out2 + roff, 1, oL + pos, 1, n);

                /* R out = conv(R, HS) + conv(L, HC) */
                vDSP_zvmul(&XR, 1, &HS, 1, &Y1, 1, 320, 1); Yr[0]=XRr[0]*HSr[0]; Yi[0]=XRi[0]*HSi[0];
                vDSP_DFT_Execute(inv, Yr, Yi, yr, yi); vDSP_ztoc(&ys, 1, (DSPComplex*)out1, 2, 320);
                vDSP_zvmul(&XL, 1, &HC, 1, &Y1, 1, 320, 1); Yr[0]=XLr[0]*HCr[0]; Yi[0]=XLi[0]*HCi[0];
                vDSP_DFT_Execute(inv, Yr, Yi, yr, yi); vDSP_ztoc(&ys, 1, (DSPComplex*)out2, 2, 320);
                vDSP_vadd(out1 + roff, 1, out2 + roff, 1, oR + pos, 1, n);
            } else if (sm == 1) {
                vDSP_zvmul(&XL, 1, &HS, 1, &Y1, 1, 320, 1); Yr[0]=XLr[0]*HSr[0]; Yi[0]=XLi[0]*HSi[0];
                vDSP_zvmul(&XR, 1, &HC, 1, &Y2, 1, 320, 1); Y2r[0]=XRr[0]*HCr[0]; Y2i[0]=XRi[0]*HCi[0];
                vDSP_zvadd(&Y1, 1, &Y2, 1, &Y1, 1, 320);
                vDSP_DFT_Execute(inv, Yr, Yi, yr, yi); vDSP_ztoc(&ys, 1, (DSPComplex*)out1, 2, 320);
                memcpy(oL + pos, out1 + roff, n * 4);

                vDSP_zvmul(&XR, 1, &HS, 1, &Y1, 1, 320, 1); Yr[0]=XRr[0]*HSr[0]; Yi[0]=XRi[0]*HSi[0];
                vDSP_zvmul(&XL, 1, &HC, 1, &Y2, 1, 320, 1); Y2r[0]=XLr[0]*HCr[0]; Y2i[0]=XLi[0]*HCi[0];
                vDSP_zvadd(&Y1, 1, &Y2, 1, &Y1, 1, 320);
                vDSP_DFT_Execute(inv, Yr, Yi, yr, yi); vDSP_ztoc(&ys, 1, (DSPComplex*)out1, 2, 320);
                memcpy(oR + pos, out1 + roff, n * 4);
            } else {
                vDSP_zvmul(&XL, 1, &HS, 1, &Y1, 1, 320, 1); Yr[0]=XLr[0]*HSr[0]; Yi[0]=XLi[0]*HSi[0];
                vDSP_zvma(&XR, 1, &HC, 1, &Y1, 1, &Y2, 1, 320);
                Y2r[0] = XRr[0]*HCr[0] + Yr[0]; Y2i[0] = XRi[0]*HCi[0] + Yi[0];
                vDSP_DFT_Execute(inv, Y2r, Y2i, yr, yi); vDSP_ztoc(&ys, 1, (DSPComplex*)out1, 2, 320);
                memcpy(oL + pos, out1 + roff, n * 4);

                vDSP_zvmul(&XR, 1, &HS, 1, &Y1, 1, 320, 1); Yr[0]=XRr[0]*HSr[0]; Yi[0]=XRi[0]*HSi[0];
                vDSP_zvma(&XL, 1, &HC, 1, &Y1, 1, &Y2, 1, 320);
                Y2r[0] = XLr[0]*HCr[0] + Yr[0]; Y2i[0] = XLi[0]*HCi[0] + Yi[0];
                vDSP_DFT_Execute(inv, Y2r, Y2i, yr, yi); vDSP_ztoc(&ys, 1, (DSPComplex*)out1, 2, 320);
                memcpy(oR + pos, out1 + roff, n * 4);
            }
            pos += n;
        }
        /* Compare steady state frames 10240..n_frames! */
        int diffs = 0, max_ulp = 0, tot = (n_frames - 10240) * 2;
        float max_abs = 0; double ss = 0, sn = 0;
        for (int i = 10240; i < n_frames; i++) {
            const float r[2] = {refL[i], refR[i]};
            const float p[2] = {oL[i], oR[i]};
            for (int c = 0; c < 2; c++) {
                uint32_t ua, ub; memcpy(&ua, &r[c], 4); memcpy(&ub, &p[c], 4);
                double d = (double)r[c] - (double)p[c];
                ss += (double)r[c]*(double)r[c]; sn += d*d;
                if (ua != ub) {
                    diffs++;
                    float fd = fabsf(r[c] - p[c]); if (fd > max_abs) max_abs = fd;
                    if ((ua>>31)==(ub>>31)) { int u = abs((int)ua-(int)ub); if (u > max_ulp) max_ulp = u; }
                }
            }
        }
        double snr = (sn > 0) ? 10.0 * log10(ss / sn) : 999.0;
        printf("  %-50s | diffs=%7d/%d max_ulp=%d max_abs=%.2e SNR=%.2f dB\n",
               snames[sm], diffs, tot, max_ulp, max_abs, snr);
    }

    free(oL); free(oR); free(ringL); free(ringR);
    free(tmp); free(out1); free(out2); free(hr); free(hi); free(HSr); free(HSi); free(HCr); free(HCi);
    free(xr); free(xi); free(XLr); free(XLi); free(XRr); free(XRi); free(Yr); free(Yi); free(Y2r); free(Y2i); free(yr); free(yi);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
    fflush(stdout);
}
"""

(SCRATCH / "step73.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step73.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep73.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep73.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.synth_0ulp.argtypes = [_fp]*4 + [ctypes.c_float]*8 + [_fp, _fp]
lib.test_ss_audio.argtypes = [_fp]*4 + [ctypes.c_int, _fp, _fp]
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

hS = array.array("f", [0.0])*95; hC = array.array("f", [0.0])*95
lib.synth_0ulp(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
               9000.0, 4.0, 800.0, 4.0, 0.19882813096046448, 10.479999542236328, 50.0, 48000.0,
               ptr(hS), ptr(hC))

in_buf = oracle.read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/03_Tone1.f32")
inL, inR = oracle.deinterleave(in_buf, 2)
n_frames = len(inL)
ref_buf = oracle.run_box("XTC", in_buf, in_ch=2, block_size=512)
refL, refR = oracle.deinterleave(ref_buf, 2)

print(f"=== FULL STEADY-STATE system_sounds ({n_frames - 10240} stereo frames = {(n_frames-10240)*2} floats!) ===")
lib.test_ss_audio(ptr(inL), ptr(inR), ptr(refL), ptr(refR), n_frames, ptr(hS), ptr(hC))
