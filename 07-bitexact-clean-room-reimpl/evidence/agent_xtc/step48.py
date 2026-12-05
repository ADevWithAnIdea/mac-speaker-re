"""Step 48: Surgical dissection of W -> h_same, h_cross on Stages A, B, C, D (plus Bypass FIR optimizer!)
using blk 29 sh=256 [193..511] (proven ZERO crossfade, 319/319 0-ULP on Mix=0%!).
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

    memset(tmp, 0, 640*4); tmp[384] = 1.0f; /* sh=256 -> x[128+256=384]=1 */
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

static void cmp_seg(const char *tag, const float *ref, const float *out, int s, int e) {
    int eq = 0, mu = 0; float mx = 0; double ss = 0, sn = 0;
    for (int i = s; i < e; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &out[i], 4);
        double d = (double)ref[i] - (double)out[i];
        ss += (double)ref[i]*(double)ref[i]; sn += d*d;
        if (ua == ub) eq++;
        else {
            float fd = fabsf(ref[i] - out[i]); if (fd > mx) mx = fd;
            if ((ua >> 31) == (ub >> 31)) { int u = abs((int)ua - (int)ub); if (u > mu) mu = u; }
            else mu = 999999;
        }
    }
    double snr = (sn > 0) ? 10.0 * log10(ss / sn) : 999.0;
    printf("  %-52s | eq=%3d/%d mu=%6d mx=%.2e SNR=%6.2f dB\n", tag, eq, e-s, mu, mx, snr);
}

void probe_stageA(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                  const float *refL, const float *refR, const float *refL_noopt, const float *refR_noopt) {
    /* First compare Stage A with vs without Bypass FIR optimizer! */
    printf("=== Stage A: BypassXover=1, Tukey=0, Mix=100%% ===\n");
    cmp_seg("Oracle(opt=ON) vs Oracle(opt=OFF) L [256..350]", refL, refL_noopt, 256, 351);
    cmp_seg("Oracle(opt=ON) vs Oracle(opt=OFF) R [256..350]", refR, refR_noopt, 256, 351);

    /* Inspect exact values of W11[0], W11[511], W12[0], W12[511] */
    printf("  W11[0]=(%+.9e, %+.9e) W11[511]=(%+.9e, %+.9e)\n", W11r[0], W11i[0], W11r[511], W11i[511]);
    printf("  W12[0]=(%+.9e, %+.9e) W12[511]=(%+.9e, %+.9e)\n", W12r[0], W12i[0], W12r[511], W12i[511]);
    /* Check sum of Oracle Stage A taps (DC gain!) */
    double sL=0, sR=0, sLno=0, sRno=0;
    for(int i=0;i<95;i++){ sL+=refL[256+i]; sR+=refR[256+i]; sLno+=refL_noopt[256+i]; sRno+=refR_noopt[256+i]; }
    printf("  Oracle sum(hL)=%.9f sum(hR)=%.9f | noopt sum(hL)=%.9f sum(hR)=%.9f\n", sL, sR, sLno, sRno);

    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float *ph_r = a64(512), *ph_i = a64(512);
    ph_r[0] = 1.0f; ph_i[0] = 1.0f;
    for (int k = 1; k < 512; k++) {
        double ang = -2.0 * M_PI * (double)k * 10.0 / 1024.0;
        ph_r[k] = (float)cos(ang); ph_i[k] = (float)sin(ang);
    }

    /* Try multiple Nyquist & phase-mul & DC-norm variants for Stage A! */
    const char *vnames[] = {
        "v0: zvmul(W, ph) f32, nyq=W[511].r, no DC norm",
        "v1: zvmul(W, ph) f32, nyq=-|W[511]|, no DC norm",
        "v2: zvmul(W, ph) f32, nyq=+|W[511]|, no DC norm",
        "v3: zvmul(W, ph) f32, nyq=0, no DC norm",
        "v4: zvmul(W, ph) f32, nyq=W[511].r, DC norm (1,0)",
        "v5: zvmul(W, ph) f32, nyq=-|W[511]|, DC norm (1,0)",
        "v6: zvmul(W, ph) f32, nyq=+|W[511]|, DC norm (1,0)",
        "v7: f64 W*ph -> f32, nyq=W[511].r, DC norm (1,0)",
        "v8: f64 W*ph -> f32, nyq=-|W[511]|, DC norm (1,0)",
        "v9: zvmul(W, ph) f32, r[0]=1.0/0.0, nyq=W[511].r, DC norm",
        "v10: zvmul(ph, W) f32, nyq=W[511].r, DC norm (1,0)",
        "v11: zvmul(W, ph) f32, nyq=W[511].r, DC norm (W0)",
    };

    float h1k[1024], h95[95], out512[512];
    for (int v = 0; v < 12; v++) {
        for (int ch = 0; ch < 2; ch++) {
            const float *Wr = ch ? W12r : W11r;
            const float *Wi = ch ? W12i : W11i;
            if (v == 7 || v == 8) {
                r512[0] = Wr[0];
                for (int k = 1; k < 512; k++) {
                    double ang = -2.0 * M_PI * (double)k * 10.0 / 1024.0;
                    double c = cos(ang), s = sin(ang);
                    r512[k] = (float)((double)Wr[k]*c - (double)Wi[k]*s);
                    i512[k] = (float)((double)Wr[k]*s + (double)Wi[k]*c);
                }
            } else {
                DSPSplitComplex A = {(float*)Wr, (float*)Wi}, B = {ph_r, ph_i}, C = {r512, i512};
                if (v == 10) vDSP_zvmul(&B, 1, &A, 1, &C, 1, 512, 1);
                else vDSP_zvmul(&A, 1, &B, 1, &C, 1, 512, 1);
                r512[0] = (v == 9) ? (ch ? 0.0f : 1.0f) : Wr[0];
            }
            float nyq_mag = hypotf(Wr[511], Wi[511]);
            if (v==0 || v==4 || v==7 || v==9 || v==10 || v==11) i512[0] = Wr[511];
            else if (v==1 || v==5 || v==8) i512[0] = -nyq_mag;
            else if (v==2 || v==6) i512[0] = +nyq_mag;
            else if (v==3) i512[0] = 0.0f;

            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            DSPSplitComplex O = {o512r, o512i}; vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
            float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            memcpy(h95, h1k, 95*4);
            if (v >= 4) {
                float s = 0; vDSP_sve(h95, 1, &s, 95);
                float tgt = (v == 11) ? Wr[0] : (ch ? 0.0f : 1.0f);
                float dc = (tgt - s) / 95.0f;
                vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
            }
            conv640_sh256(h95, out512);
            if (ch == 0) {
                char tag[96]; snprintf(tag, sizeof(tag), "%s [L]", vnames[v]);
                cmp_seg(tag, refL, out512, 193, 512);
            } else {
                char tag[96]; snprintf(tag, sizeof(tag), "%s [R]", vnames[v]);
                cmp_seg(tag, refR, out512, 193, 512);
            }
        }
    }

    /* Print first 10 tap diffs for best candidate vs refL to diagnose residual! */
    printf("\n=== First 10 tap diffs of v5 (nyq=-|W[511]|) vs Oracle Stage A [L] ===\n");
    {
        DSPSplitComplex A = {(float*)W11r, (float*)W11i}, B = {ph_r, ph_i}, C = {r512, i512};
        vDSP_zvmul(&A, 1, &B, 1, &C, 1, 512, 1);
        r512[0] = W11r[0]; i512[0] = -hypotf(W11r[511], W11i[511]);
        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        DSPSplitComplex O = {o512r, o512i}; vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
        float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
        memcpy(h95, h1k, 95*4);
        float s = 0; vDSP_sve(h95, 1, &s, 95);
        float dc = (1.0f - s) / 95.0f; vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
        conv640_sh256(h95, out512);
        for (int i = 0; i < 16; i++) {
            float d = refL[256+i] - out512[256+i];
            printf("  tap %2d: oracle=%+.9f ours=%+.9f diff=%+.3e\n", i, refL[256+i], out512[256+i], d);
        }
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step48.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step48.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep48.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep48.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.probe_stageA.argtypes = [_fp]*8
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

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

N = 16384
pos = 29 * 512 + 256
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0

ovA = [("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]
LA, RA = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ovA), 2)

ovA_noopt = ovA + [("XTC", 3, 1.0)]
LA_no, RA_no = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ovA_noopt), 2)

refL = array.array("f", LA[29*512:30*512])
refR = array.array("f", RA[29*512:30*512])
refL_no = array.array("f", LA_no[29*512:30*512])
refR_no = array.array("f", RA_no[29*512:30*512])

lib.probe_stageA(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i), ptr(refL), ptr(refR), ptr(refL_no), ptr(refR_no))
