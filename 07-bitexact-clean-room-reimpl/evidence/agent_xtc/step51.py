"""Step 51:
1. Inspect ALL keys in DspLibXTC_customFilterDictionary['Setup_0']!
2. Test EVERY possible variant of Stage A (gd=0%):
   - inv1k in-place vs out-of-place, alignment, scale before/after, vDSP_DFT_zop(1024), vDSP_fft_zrip(1024)
   - Polar/rect round-trip on W (f32, f64, vDSP_polar/rect, vvatan2f/vvsincosf)
   - DC norm methods (vsadd, scale, 95-tap vs 96-tap, etc.)
   - Check 1024-pt FFT of the residual (ref - ours) on Stage A (gd=0%)!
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
s0 = ap["DspLibXTC_customFilterDictionary"]["Setup_0"]
print("=== Setup_0 keys ===")
for k, v in s0.items():
    if isinstance(v, dict):
        print(f"  {k}: dict keys={list(v.keys())}")
    elif isinstance(v, bytes):
        print(f"  {k}: bytes len={len(v)}")
    else:
        print(f"  {k}: {v!r}")

W = s0["W"]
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

static void conv640_sh256(const float *h95, float *out512) {
    vDSP_DFT_Setup fwd640 = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv640 = vDSP_DFT_zrop_CreateSetup(fwd640, 640, vDSP_DFT_INVERSE);
    float *tmp = a64(640), *out = a64(640);
    float *hr = a64(320), *hi = a64(320), *Hr = a64(320), *Hi = a64(320);
    float *xr = a64(320), *xi = a64(320), *Xr = a64(320), *Xi = a64(320);
    float *Yr = a64(320), *Yi = a64(320), *yr = a64(320), *yi = a64(320);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};
    float inv4N = 1.0f / 2560.0f;

    memcpy(tmp + 512, h95, 95*4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
    vDSP_DFT_Execute(fwd640, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, 320); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, 320);

    memset(tmp, 0, 640*4); tmp[384] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
    vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1);
    Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, 320);
    memcpy(out512, out, 512*4);

    free(tmp); free(out); free(hr); free(hi); free(Hr); free(Hi);
    free(xr); free(xi); free(Xr); free(Xi); free(Yr); free(Yi); free(yr); free(yi);
    vDSP_DFT_DestroySetup(inv640); vDSP_DFT_DestroySetup(fwd640);
}

static void cmp_all(const char *tag, const float *ref, const float *out) {
    int eq_t = 0, eq_all = 0, mu_t = 0; float mx_t = 0, mx_all = 0;
    for (int i = 193; i < 512; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &out[i], 4);
        int is_tap = (i >= 256 && i < 351);
        if (ua == ub) { eq_all++; if (is_tap) eq_t++; }
        else {
            float d = fabsf(ref[i] - out[i]);
            if (d > mx_all) mx_all = d;
            if (is_tap) {
                if (d > mx_t) mx_t = d;
                if ((ua>>31)==(ub>>31)) { int u = abs((int)ua - (int)ub); if (u > mu_t) mu_t = u; }
                else mu_t = 999999;
            }
        }
    }
    printf("  %-52s | taps=%2d/95(u=%5d,mx=%.2e) all=%3d/319\n", tag, eq_t, mu_t, mx_t, eq_all);
}

void crack_gd0(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
               const float *refL, const float *refR) {
    vDSP_DFT_Setup inv1k  = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    vDSP_DFT_Setup invzop = vDSP_DFT_zop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    FFTSetup fft1k = vDSP_create_fftsetup(10, kFFTRadix2);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float *zr = a64(1024), *zi = a64(1024), *ozr = a64(1024), *ozi = a64(1024);
    float h1k[1024], h95[95], out512[512];

    const char *names[] = {
        "0: inv1k(W) out-of-place, sc=1/1024, sve+(t-s)/95",
        "1: inv1k(W) IN-PLACE, sc=1/1024, sve",
        "2: inv1k(W*1/1024) BEFORE inv1k, sve",
        "3: inv1k(W*0.5) BEFORE inv1k, sc=1/512, sve",
        "4: vDSP_DFT_zop(1024) Hermitian conj, sc=1/1024",
        "5: vDSP_fft_zrip(1024), sc=1/1024, sve",
        "6: vDSP_fft_zrop(1024), sc=1/1024, sve",
        "7: inv1k(W) with W11 = 1*(W-1)+1 (even BypassXover!)",
        "8: inv1k(W) with vDSP_polar -> vDSP_rect (f32!)",
        "9: inv1k(W) with f64 hypot/atan2 -> cos/sin -> f32",
        "10: inv1k(W) with vvatan2f + vDSP_zvabs + vvsincosf",
        "11: inv1k(W) with f32 hypotf/atan2f -> f64 cos/sin",
        "12: inv1k(W) with conj(W) (test sign of imag!)",
        "13: inv1k(W) with o512r,o512i offset +16B",
        "14: inv1k(W) with r512,i512 offset +16B",
        "15: inv1k(W) with sc=1/2048? no, W*2 -> inv1k -> 1/2048",
        "16: inv1k(W) with vDSP_DFT_zropD(1024) f64 -> f32",
        "17: inv1k(W) with DC norm: h[n] = (h[n]*s_tgt)? no, vDSP_vsadd BEFORE trunc?",
        "18: inv1k(W) with r512[0] = 0, i512[0] = -|W511|, vDSP_DFT_zrop(inv1k) + NO DC?",
    };

    for (int ch = 0; ch < 2; ch++) {
        printf("\n=== Stage A gd=0%% %s ===\n", ch ? "R (W12)" : "L (W11)");
        const float *Wr = ch ? W12r : W11r;
        const float *Wi = ch ? W12i : W11i;
        const float *ref = ch ? refR : refL;
        float nyq = (ch ? +1.0f : -1.0f) * hypotf(Wr[511], Wi[511]);
        float tgt = ch ? 0.0f : 1.0f;

        for (int m = 0; m < 17; m++) {
            memcpy(r512, Wr, 512*4); memcpy(i512, Wi, 512*4);
            i512[0] = nyq;

            if (m == 7 && ch == 0) {
                for (int k = 1; k < 512; k++) r512[k] = 1.0f * (Wr[k] - 1.0f) + 1.0f;
            } else if (m == 8) {
                float inter[1024], pol[1024], rec[1024];
                for (int k = 0; k < 512; k++) { inter[2*k] = Wr[k]; inter[2*k+1] = Wi[k]; }
                vDSP_polar(inter, 2, pol, 2, 512);
                vDSP_rect(pol, 2, rec, 2, 512);
                for (int k = 1; k < 512; k++) { r512[k] = rec[2*k]; i512[k] = rec[2*k+1]; }
            } else if (m == 9) {
                for (int k = 1; k < 512; k++) {
                    double mag = hypot((double)Wr[k], (double)Wi[k]);
                    double ang = atan2((double)Wi[k], (double)Wr[k]);
                    r512[k] = (float)(mag * cos(ang)); i512[k] = (float)(mag * sin(ang));
                }
            } else if (m == 10) {
                float mag[512], ang[512], sn[512], cs[512];
                int n512 = 512;
                DSPSplitComplex A = {(float*)Wr, (float*)Wi};
                vDSP_zvabs(&A, 1, mag, 1, 512);
                vvatan2f(ang, Wi, Wr, &n512);
                vvsincosf(sn, cs, ang, &n512);
                vDSP_vmul(mag, 1, cs, 1, r512, 1, 512);
                vDSP_vmul(mag, 1, sn, 1, i512, 1, 512);
                r512[0] = Wr[0]; i512[0] = nyq;
            } else if (m == 11) {
                for (int k = 1; k < 512; k++) {
                    float mag = hypotf(Wr[k], Wi[k]);
                    double ang = (double)atan2f(Wi[k], Wr[k]);
                    r512[k] = mag * (float)cos(ang); i512[k] = mag * (float)sin(ang);
                }
            } else if (m == 12) {
                for (int k = 1; k < 512; k++) i512[k] = -Wi[k];
            }

            if (m == 1) {
                vDSP_DFT_Execute(inv1k, r512, i512, r512, i512);
                DSPSplitComplex O = {r512, i512}; vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
                float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            } else if (m == 2) {
                float sc = 1.0f / 1024.0f;
                vDSP_vsmul(r512, 1, &sc, r512, 1, 512); vDSP_vsmul(i512, 1, &sc, i512, 1, 512);
                vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
                DSPSplitComplex O = {o512r, o512i}; vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
            } else if (m == 3) {
                float sc1 = 0.5f, sc2 = 1.0f / 512.0f;
                vDSP_vsmul(r512, 1, &sc1, r512, 1, 512); vDSP_vsmul(i512, 1, &sc1, i512, 1, 512);
                vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
                DSPSplitComplex O = {o512r, o512i}; vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
                vDSP_vsmul(h1k, 1, &sc2, h1k, 1, 1024);
            } else if (m == 4) {
                zr[0] = Wr[0]; zi[0] = 0.0f;
                zr[512] = nyq; zi[512] = 0.0f;
                for (int k = 1; k < 512; k++) {
                    zr[k] = Wr[k]; zi[k] = Wi[k];
                    zr[1024-k] = Wr[k]; zi[1024-k] = -Wi[k];
                }
                vDSP_DFT_Execute(invzop, zr, zi, ozr, ozi);
                float sc = 1.0f / 1024.0f; vDSP_vsmul(ozr, 1, &sc, h1k, 1, 1024);
            } else if (m == 5) {
                DSPSplitComplex A = {r512, i512};
                vDSP_fft_zrip(fft1k, &A, 1, 10, kFFTDirection_Inverse);
                vDSP_ztoc(&A, 1, (DSPComplex *)h1k, 2, 512);
                float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            } else if (m == 6) {
                DSPSplitComplex A = {r512, i512}, O = {o512r, o512i};
                vDSP_fft_zrop(fft1k, &A, 1, &O, 1, 10, kFFTDirection_Inverse);
                vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
                float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            } else if (m == 13) {
                vDSP_DFT_Execute(inv1k, r512, i512, o512r+4, o512i+4);
                DSPSplitComplex O = {o512r+4, o512i+4}; vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
                float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            } else if (m == 14) {
                memcpy(r512+4, Wr, 512*4); memcpy(i512+4, Wi, 512*4); i512[4] = nyq;
                vDSP_DFT_Execute(inv1k, r512+4, i512+4, o512r, o512i);
                DSPSplitComplex O = {o512r, o512i}; vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
                float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            } else if (m == 15) {
                float sc1 = 2.0f, sc2 = 1.0f / 2048.0f;
                vDSP_vsmul(r512, 1, &sc1, r512, 1, 512); vDSP_vsmul(i512, 1, &sc1, i512, 1, 512);
                vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
                DSPSplitComplex O = {o512r, o512i}; vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
                vDSP_vsmul(h1k, 1, &sc2, h1k, 1, 1024);
            } else if (m == 16) {
                vDSP_DFT_SetupD invD = vDSP_DFT_zrop_CreateSetupD(NULL, 1024, vDSP_DFT_INVERSE);
                double rd[512], id[512], ord[512], oid[512], hd[1024];
                for(int k=0;k<512;k++){ rd[k]=Wr[k]; id[k]=Wi[k]; }
                id[0] = (double)nyq;
                vDSP_DFT_ExecuteD(invD, rd, id, ord, oid);
                DSPDoubleSplitComplex OD={ord,oid}; vDSP_ztocD(&OD, 1, (DSPDoubleComplex*)hd, 2, 512);
                for(int n=0;n<1024;n++) h1k[n] = (float)(hd[n] / 1024.0);
                vDSP_DFT_DestroySetupD(invD);
            } else {
                vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
                DSPSplitComplex O = {o512r, o512i}; vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
                float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            }

            memcpy(h95, h1k, 95*4);
            float s = 0; vDSP_sve(h95, 1, &s, 95);
            float dc = (tgt - s) / 95.0f; vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
            conv640_sh256(h95, out512);
            cmp_all(names[m], ref, out512);
        }
    }

    fflush(stdout);
    vDSP_destroy_fftsetup(fft1k);
    vDSP_DFT_DestroySetup(invzop); vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step51.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step51.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep51.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep51.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.crack_gd0.argtypes = [_fp]*6
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
pos = 29 * 512 + 256
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0
ov0 = [("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]
L0, R0 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov0), 2)

lib.crack_gd0(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
              ptr(array.array("f", L0[29*512:30*512])), ptr(array.array("f", R0[29*512:30*512])))
