"""Step 50: Probe Stage A at gd = 0% (delay = 0, ZERO phase mul!) and check exact residual!
Also test if Stage A (gd=0% and gd=10.48%) uses a different DC norm or Nyquist or FFT/IFFT!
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

void probe_gd0(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
               const float *refL0, const float *refR0, const float *refL10, const float *refR10) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024], h95[95], out512[512];

    printf("=== Stage A at gd=0%% (delay=0, NO phase shift!) ===\n");
    for (int ch = 0; ch < 2; ch++) {
        const float *Wr = ch ? W12r : W11r;
        const float *Wi = ch ? W12i : W11i;
        const float *ref = ch ? refR0 : refL0;
        float nyq_sgn = ch ? +1.0f : -1.0f;
        float tgt = ch ? 0.0f : 1.0f;

        /* Test 4 Nyquist/DC combos at gd=0 */
        for (int v = 0; v < 4; v++) {
            memcpy(r512, Wr, 512*4); memcpy(i512, Wi, 512*4);
            if (v == 0) i512[0] = nyq_sgn * hypotf(Wr[511], Wi[511]);
            else if (v == 1) i512[0] = -nyq_sgn * hypotf(Wr[511], Wi[511]);
            else if (v == 2) i512[0] = Wr[511];
            else if (v == 3) i512[0] = 0.0f;
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            DSPSplitComplex O = {o512r, o512i}; vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
            float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            memcpy(h95, h1k, 95*4);
            float s = 0; vDSP_sve(h95, 1, &s, 95);
            float dc = (tgt - s) / 95.0f; vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
            conv640_sh256(h95, out512);
            int eq_t = 0, eq_all = 0, mu = 0; float mx = 0;
            for (int i = 193; i < 512; i++) {
                uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &out512[i], 4);
                if (ua == ub) { eq_all++; if (i>=256 && i<351) eq_t++; }
                else {
                    float d = fabsf(ref[i] - out512[i]); if (d > mx) mx = d;
                    if (i>=256 && i<351 && (ua>>31)==(ub>>31)) { int u=abs((int)ua-(int)ub); if(u>mu) mu=u; }
                }
            }
            printf("  %s v=%d | taps=%2d/95(u=%5d) all=%3d/319 mx=%.2e\n", ch?"R":"L", v, eq_t, mu, eq_all, mx);
            if (v == 0) {
                printf("    First 12 taps of %s (gd=0):\n", ch?"R":"L");
                for (int n = 0; n < 12; n++) {
                    printf("      tap %2d: oracle=%+.9f ours=%+.9f diff=%+.3e\n", n, ref[256+n], out512[256+n], ref[256+n]-out512[256+n]);
                }
            }
        }
    }

    /* ALSO CHECK: What if we scale r512, i512 by 1/1024 BEFORE inv1k vs AFTER inv1k?
     * AND what if we use vDSP_DFT_zrop(inv1k) with r512[0] = 1.0/0.0 BEFORE DC norm,
     * AND what if DC norm is DONE BY SCALING (h *= 1/sum) vs ADDING (h += (1-sum)/95)??
     * Wait: check what sum(h95) BEFORE DC norm is!
     */
    printf("\n=== Check pre-DC-norm h95 sum & DC/Nyq at gd=0 ===\n");
    memcpy(r512, W11r, 512*4); memcpy(i512, W11i, 512*4);
    i512[0] = -hypotf(W11r[511], W11i[511]);
    vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
    DSPSplitComplex O = {o512r, o512i}; vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
    float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
    float s95 = 0; vDSP_sve(h1k, 1, &s95, 95);
    printf("  L gd=0 pre-DC sum(h[0..94]) = %.9f (1-s = %+.9f, dc = %+.9f)\n", s95, 1.0f-s95, (1.0f-s95)/95.0f);
    double s_or = 0; for(int i=0;i<95;i++) s_or += refL0[256+i];
    printf("  L gd=0 Oracle sum(h[0..94]) = %.9f (1-s = %+.3e)\n", s_or, 1.0 - s_or);

    /* WAIT A SECOND! Check h95 WITHOUT DC norm vs Oracle at gd=0! */
    conv640_sh256(h1k, out512);
    printf("  L gd=0 NO DC norm: tap0 oracle=%+.9f raw=%+.9f diff=%+.9f (vs dc=%+.9f)\n",
           refL0[256], out512[256], refL0[256]-out512[256], (1.0f-s95)/95.0f);
    printf("  L gd=0 NO DC norm: tap1 oracle=%+.9f raw=%+.9f diff=%+.9f\n",
           refL0[257], out512[257], refL0[257]-out512[257]);
    printf("  L gd=0 NO DC norm: tap50 oracle=%+.9f raw=%+.9f diff=%+.9f\n",
           refL0[306], out512[306], refL0[306]-out512[306]);

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step50.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step50.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep50.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep50.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.probe_gd0.argtypes = [_fp]*8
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

ov0 = [("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]
L0, R0 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov0), 2)

ov10 = [("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]
L10, R10 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov10), 2)

lib.probe_gd0(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
              ptr(array.array("f", L0[29*512:30*512])), ptr(array.array("f", R0[29*512:30*512])),
              ptr(array.array("f", L10[29*512:30*512])), ptr(array.array("f", R10[29*512:30*512])))
