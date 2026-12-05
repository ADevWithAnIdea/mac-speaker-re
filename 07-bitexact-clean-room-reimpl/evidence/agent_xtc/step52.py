"""Step 52: Isolate EVERY piece of synthesis without W, AND inspect Bypass FIR optimizer = 1,
AND compute the spectrum of Stage A (gd=0%) residual!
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

void test_isolated(const float *ref_tuk1_gd0, const float *ref_tuk019_gd10,
                   const float *ref_mix0_gd10_noopt, const float *ref_A_gd0, const float *ref_A_gd0_noopt,
                   const float *W11r, const float *W11i) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024], h95[95], out512[512];

    /* 1. Test Mix=0%, Tukey=1.0, gd=0% (PURE DC NORM TEST!) */
    printf("=== TEST 1: Mix=0%%, Tukey=1.0, gd=0%% (Pure DC norm without W!) ===\n");
    printf("  Oracle taps 0..5: %.9e %.9e %.9e %.9e %.9e %.9e\n",
           ref_tuk1_gd0[256], ref_tuk1_gd0[257], ref_tuk1_gd0[258], ref_tuk1_gd0[259], ref_tuk1_gd0[260], ref_tuk1_gd0[261]);
    printf("  1/95.0f = %.9e\n", 1.0f / 95.0f);
    double s_t1 = 0; for(int i=0;i<95;i++) s_t1 += ref_tuk1_gd0[256+i];
    printf("  Oracle sum(h[0..94]) = %.9f\n", s_t1);

    /* Synthesize Mix=0%, Tukey=1.0, gd=0% */
    for (int k = 0; k < 512; k++) { r512[k] = 1.0f; i512[k] = 0.0f; }
    i512[0] = 1.0f;
    vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
    DSPSplitComplex O = {o512r, o512i}; vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
    float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
    for (int n = 0; n < 95; n++) {
        double per = 94.0 / 2.0;
        double w = (n < per) ? 0.5*(1.0 - cos(M_PI*n/per)) : (n > 94.0-per ? 0.5*(1.0 - cos(M_PI*(94.0-n)/per)) : 1.0);
        h95[n] = h1k[n] * (float)w;
    }
    float s = 0; vDSP_sve(h95, 1, &s, 95);
    float dc = (1.0f - s) / 95.0f; vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
    conv640_sh256(h95, out512);
    int eq = 0, mu = 0; float mx = 0;
    for (int i = 193; i < 512; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref_tuk1_gd0[i], 4); memcpy(&ub, &out512[i], 4);
        if (ua == ub) eq++;
        else { float d = fabsf(ref_tuk1_gd0[i]-out512[i]); if(d>mx)mx=d; int u=abs((int)ua-(int)ub); if(u>mu)mu=u; }
    }
    printf("  Mix=0%%, Tukey=1.0, gd=0%% vs ours: eq=%d/319 mu=%d mx=%.2e\n", eq, mu, mx);

    /* 2. Test Mix=0%, Tukey=0.1988, gd=10.48% (PURE TUKEY TEST!) */
    printf("\n=== TEST 2: Mix=0%%, Tukey=0.1988, gd=10.48%% (Pure Tukey without W!) ===\n");
    r512[0] = 1.0f; i512[0] = 1.0f;
    for (int k = 1; k < 512; k++) {
        double ang = -2.0 * M_PI * k * 10.0 / 1024.0;
        r512[k] = (float)cos(ang); i512[k] = (float)sin(ang);
    }
    vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
    vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
    vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
    for (int tmode = 0; tmode < 2; tmode++) {
        for (int n = 0; n < 95; n++) {
            float w = 1.0f;
            if (tmode == 0) {
                double per = 0.19882813096046448 * 94.0 / 2.0;
                if (n < per) w = (float)(0.5*(1.0 - cos(M_PI*n/per)));
                else if (n > 94.0 - per) w = (float)(0.5*(1.0 - cos(M_PI*(94.0-n)/per)));
            } else {
                float per = 0.19882813096046448f * 94.0f / 2.0f;
                if (n < per) w = 0.5f*(1.0f - cosf((float)M_PI*n/per));
                else if (n > 94.0f - per) w = 0.5f*(1.0f - cosf((float)M_PI*(94.0f-n)/per));
            }
            h95[n] = h1k[n] * w;
        }
        vDSP_sve(h95, 1, &s, 95); dc = (1.0f - s) / 95.0f; vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
        conv640_sh256(h95, out512);
        eq = 0; mu = 0; mx = 0;
        for (int i = 193; i < 512; i++) {
            uint32_t ua, ub; memcpy(&ua, &ref_tuk019_gd10[i], 4); memcpy(&ub, &out512[i], 4);
            if (ua == ub) eq++;
            else { float d = fabsf(ref_tuk019_gd10[i]-out512[i]); if(d>mx)mx=d; int u=abs((int)ua-(int)ub); if(u>mu)mu=u; }
        }
        printf("  Mix=0%%, Tukey=0.1988 (%s): eq=%d/319 mu=%d mx=%.2e\n", tmode?"f32":"f64", eq, mu, mx);
    }

    /* 3. What DOES Bypass FIR optimizer = 1 do?! */
    printf("\n=== TEST 3: Bypass FIR optimizer = 1 ===\n");
    printf("  Mix=0%% gd=10.48%% noopt: peak at ");
    int pk = 0; for (int i=256; i<512; i++) if (fabsf(ref_mix0_gd10_noopt[i]) > fabsf(ref_mix0_gd10_noopt[pk])) pk = i;
    printf("tap %d (val=%.9f), tap10=%.9e\n", pk-256, ref_mix0_gd10_noopt[pk], ref_mix0_gd10_noopt[266]);
    /* Check if Stage A noopt matches un-DC-normed inv1k(W) or longer taps! */
    printf("  Stage A gd=0%% noopt: taps[0..4] = %+.6f %+.6f %+.6f %+.6f %+.6f\n",
           ref_A_gd0_noopt[256], ref_A_gd0_noopt[257], ref_A_gd0_noopt[258], ref_A_gd0_noopt[259], ref_A_gd0_noopt[260]);
    printf("  Stage A gd=0%% noopt: taps[95..99] = %+.6f %+.6f %+.6f %+.6f %+.6f\n",
           ref_A_gd0_noopt[351], ref_A_gd0_noopt[352], ref_A_gd0_noopt[353], ref_A_gd0_noopt[354], ref_A_gd0_noopt[355]);
    /* Compare Stage A gd=0% noopt directly against raw h1k[0..94] (NO DC norm!) */
    memcpy(r512, W11r, 512*4); memcpy(i512, W11i, 512*4);
    i512[0] = -hypotf(W11r[511], W11i[511]);
    vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
    vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
    vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
    printf("  Raw h1k[0..4]                    = %+.6f %+.6f %+.6f %+.6f %+.6f\n",
           h1k[0], h1k[1], h1k[2], h1k[3], h1k[4]);
    double s_noopt = 0; for (int i=0;i<95;i++) s_noopt += ref_A_gd0_noopt[256+i];
    printf("  Stage A gd=0%% noopt sum(0..94) = %.9f (vs raw h1k sum = %.9f)\n", s_noopt, ({float ss=0; vDSP_sve(h1k,1,&ss,95); ss;}));

    /* 4. Spectrum of Stage A gd=0% residual (ref_A_gd0 - ours) */
    printf("\n=== TEST 4: 1024-pt FFT spectrum of Stage A (gd=0%%) residual ===\n");
    memcpy(h95, h1k, 95*4);
    vDSP_sve(h95, 1, &s, 95); dc = (1.0f - s) / 95.0f; vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
    conv640_sh256(h95, out512);
    double diff95[95];
    for (int n=0;n<95;n++) diff95[n] = (double)ref_A_gd0[256+n] - (double)out512[256+n];
    /* Compute DFT magnitudes at 16 evenly spaced frequency bands across 0..512 */
    for (int band = 0; band < 16; band++) {
        double pwr = 0;
        for (int k = band*32; k < (band+1)*32; k++) {
            double re=0, im=0;
            for (int n=0; n<95; n++) {
                double a = -2.0*M_PI*k*n/1024.0;
                re += diff95[n]*cos(a); im += diff95[n]*sin(a);
            }
            pwr += re*re + im*im;
        }
        printf("  bins [%3d..%3d] (%5.0f..%5.0f Hz): rms_mag = %.3e\n",
               band*32, (band+1)*32-1, band*32*48000.0/1024.0, ((band+1)*32-1)*48000.0/1024.0, sqrt(pwr/32.0));
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step52.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step52.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep52.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep52.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_isolated.argtypes = [_fp]*7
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

N = 16384
pos = 29 * 512 + 256
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0
def run_ov(ov, check_r0=False):
    for _ in range(5):
        L, R = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov), 2)
        if not check_r0 or max(abs(v) for v in R[29*512:30*512]) == 0.0:
            return array.array("f", L[29*512:30*512])
    raise RuntimeError("Failed")

ref_tuk1_gd0        = run_ov([("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, 1.0), ("XTC", 14, 0.0)], True)
ref_tuk019_gd10     = run_ov([("XTC", 18, 0.0), ("XTC", 20, 0.0)], True)
ref_mix0_gd10_noopt = run_ov([("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, 0.0), ("XTC", 3, 1.0)], False)
ref_A_gd0           = run_ov([("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)])
ref_A_gd0_noopt     = run_ov([("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)])

lib.test_isolated(ptr(ref_tuk1_gd0), ptr(ref_tuk019_gd10), ptr(ref_mix0_gd10_noopt),
                  ptr(ref_A_gd0), ptr(ref_A_gd0_noopt), ptr(W11r), ptr(W11i))
