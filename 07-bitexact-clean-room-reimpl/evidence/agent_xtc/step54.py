"""Step 54: Compare Stage A (gd=0%, BypassFIRopt=1) taps[0..255] (NO crossfade, blk 29 [256..511])
directly against raw inv1k(W11, r0=1.0, nyq=-|W511|) and Conv2048!
AND check Stage A (gd=0%, opt=ON) with r0 = 1.0 vs r0 = 0.0!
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

void test_noopt_clean(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                      const float *refL_no, const float *refR_no) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    vDSP_DFT_Setup fwd2k = vDSP_DFT_zrop_CreateSetup(NULL, 2048, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv2k = vDSP_DFT_zrop_CreateSetup(fwd2k, 2048, vDSP_DFT_INVERSE);

    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024];

    for (int ch = 0; ch < 2; ch++) {
        const float *Wr = ch ? W12r : W11r;
        const float *Wi = ch ? W12i : W11i;
        const float *ref = ch ? refR_no : refL_no;
        float nyq = (ch ? +1.0f : -1.0f) * hypotf(Wr[511], Wi[511]);
        float r0 = ch ? 0.0f : 1.0f;

        memcpy(r512, Wr, 512*4); memcpy(i512, Wi, 512*4);
        r512[0] = r0; i512[0] = nyq;
        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        DSPSplitComplex O = {o512r, o512i}; vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
        float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);

        /* Also run through Conv2048 (Ntaps=1023, hoff=512? wait: 2048-512=1536, hoff=512, x[1536+256=1792]=1!) */
        float *tmp = a64(2048), *out = a64(2048);
        float *hr = a64(1024), *hi = a64(1024), *Hr = a64(1024), *Hi = a64(1024);
        float *xr = a64(1024), *xi = a64(1024), *Xr = a64(1024), *Xi = a64(1024);
        float *Yr = a64(1024), *Yi = a64(1024), *yr = a64(1024), *yi = a64(1024);
        DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};
        memcpy(tmp + 512, h1k, 1023*4);
        vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 1024);
        vDSP_DFT_Execute(fwd2k, hr, hi, Hr, Hi);
        float sc8k = 1.0f / 8192.0f;
        vDSP_vsmul(Hr, 1, &sc8k, Hr, 1, 1024); vDSP_vsmul(Hi, 1, &sc8k, Hi, 1, 1024);

        memset(tmp, 0, 2048*4); tmp[1536 + 256] = 1.0f; /* xoff = 2048 - 512 = 1536, sh=256 */
        vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 1024);
        vDSP_DFT_Execute(fwd2k, xr, xi, Xr, Xi);
        vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 1024, 1);
        Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
        vDSP_DFT_Execute(inv2k, Yr, Yi, yr, yi);
        vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, 1024);

        int eq_raw = 0, eq_conv = 0, eq_all = 0; float mx_raw = 0, mx_conv = 0, mx_all = 0;
        for (int n = 0; n < 256; n++) {
            uint32_t ua, ub, uc;
            memcpy(&ua, &ref[256+n], 4); memcpy(&ub, &h1k[n], 4); memcpy(&uc, &out[256+n], 4);
            if (ua == ub) eq_raw++;
            if (ua == uc) eq_conv++;
            float d1 = fabsf(ref[256+n] - h1k[n]); if (d1 > mx_raw) mx_raw = d1;
            float d2 = fabsf(ref[256+n] - out[256+n]); if (d2 > mx_conv) mx_conv = d2;
        }
        for (int i = 193; i < 512; i++) {
            uint32_t ua, uc; memcpy(&ua, &ref[i], 4); memcpy(&uc, &out[i], 4);
            if (ua == uc) eq_all++;
            float d = fabsf(ref[i] - out[i]); if (d > mx_all) mx_all = d;
        }
        printf("=== %s BypassFIRopt=1 (blk29 sh=256, NO CF!) ===\n", ch ? "R (W12)" : "L (W11)");
        printf("  vs raw h1k[0..255]:       eq=%3d/256 mx=%.3e\n", eq_raw, mx_raw);
        printf("  vs Conv2048[256..511]:    eq=%3d/256 mx=%.3e\n", eq_conv, mx_conv);
        printf("  vs Conv2048[193..511]:    eq=%3d/319 mx=%.3e\n", eq_all, mx_all);
        for (int n = 0; n < 12; n++) {
            printf("    tap %2d: oracle=%+.9f conv2k=%+.9f diff=%+.3e\n", n, ref[256+n], out[256+n], ref[256+n]-out[256+n]);
        }
        free(tmp); free(out); free(hr); free(hi); free(Hr); free(Hi);
        free(xr); free(xi); free(Xr); free(Xi); free(Yr); free(Yi); free(yr); free(yi);
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv2k); vDSP_DFT_DestroySetup(fwd2k); vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step54.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step54.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep54.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep54.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_noopt_clean.argtypes = [_fp]*6
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
pos = 29 * 512 + 256
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0
ov = [("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]
L, R = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov), 2)

lib.test_noopt_clean(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                     ptr(array.array("f", L[29*512:30*512])), ptr(array.array("f", R[29*512:30*512])))
