"""Step 55: CRITICAL ISOLATION TEST!
1. Feed Oracle's OWN extracted h_same, h_cross (from Stage A gd=0% AND Stock AID37) into our 64B-aligned Conv640!
   Does Conv640 match Oracle on sh=0, sh=256, AND steady-state system_sounds to 0 ULP?!
2. Also test Conv1536 on BypassFIRopt=1!
"""
import array
import ctypes
import subprocess
import sys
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

static void conv640_impulse(const float *h95, int xidx, float *out512) {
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

    memset(tmp, 0, 640*4); tmp[xidx] = 1.0f;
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

static void cmp(const char *tag, const float *ref, const float *out, int s, int e) {
    int eq = 0, mu = 0; float mx = 0; double ss = 0, sn = 0;
    for (int i = s; i < e; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &out[i], 4);
        double d = (double)ref[i] - (double)out[i];
        ss += (double)ref[i]*(double)ref[i]; sn += d*d;
        if (ua == ub) eq++;
        else {
            float fd = fabsf(ref[i] - out[i]); if (fd > mx) mx = fd;
            if ((ua>>31)==(ub>>31)) { int u = abs((int)ua - (int)ub); if (u > mu) mu = u; }
            else mu = 999999;
        }
    }
    double snr = (sn > 0) ? 10.0 * log10(ss / sn) : 999.0;
    printf("  %-52s | eq=%3d/%d mu=%6d mx=%.2e SNR=%6.2f dB\n", tag, eq, e-s, mu, mx, snr);
}

void test_self_conv(const float *refA_L, const float *refA_R,
                    const float *refDef0_L, const float *refDef0_R,
                    const float *refDef256_L, const float *refDef256_R) {
    float out[512];
    printf("=== 1. Feed Oracle's OWN Stage A taps (refA[256..350]) into Conv640 ===\n");
    conv640_impulse(refA_L + 256, 384, out);
    cmp("Stage A L [256..350] (taps)", refA_L, out, 256, 351);
    cmp("Stage A L [193..255] (pre-zero tail)", refA_L, out, 193, 256);
    cmp("Stage A L [351..511] (post-zero tail)", refA_L, out, 351, 512);

    conv640_impulse(refA_R + 256, 384, out);
    cmp("Stage A R [256..350] (taps)", refA_R, out, 256, 351);
    cmp("Stage A R [351..511] (post-zero tail)", refA_R, out, 351, 512);

    printf("\n=== 2. Feed Oracle's OWN Stock AID37 taps (refDef0[0..94]) into Conv640 ===\n");
    conv640_impulse(refDef0_L, 128, out);
    cmp("Stock AID37 sh0 L [0..94] (taps)", refDef0_L, out, 0, 95);
    cmp("Stock AID37 sh0 L [95..511] (zero tail)", refDef0_L, out, 95, 512);

    conv640_impulse(refDef0_L, 384, out);
    cmp("Stock AID37 sh256 L [256..350] (taps)", refDef256_L, out, 256, 351);
    cmp("Stock AID37 sh256 L [0..255] (zero tail)", refDef256_L, out, 0, 256);
    cmp("Stock AID37 sh256 L [351..511] (zero tail)", refDef256_L, out, 351, 512);

    conv640_impulse(refDef0_R, 128, out);
    cmp("Stock AID37 sh0 R [0..94] (taps)", refDef0_R, out, 0, 95);
    cmp("Stock AID37 sh0 R [95..511] (zero tail)", refDef0_R, out, 95, 512);

    conv640_impulse(refDef0_R, 384, out);
    cmp("Stock AID37 sh256 R [256..350] (taps)", refDef256_R, out, 256, 351);
    cmp("Stock AID37 sh256 R [0..255] (zero tail)", refDef256_R, out, 0, 256);
    cmp("Stock AID37 sh256 R [351..511] (zero tail)", refDef256_R, out, 351, 512);

    /* Print first 10 zero-tail diffs of Stock AID37 sh0 L [95..104] */
    conv640_impulse(refDef0_L, 128, out);
    printf("\n  Stock AID37 sh0 L zero-tail [95..104] (oracle vs Conv640(oracle_h)):\n");
    for (int i = 95; i < 105; i++) {
        printf("    i=%3d: oracle=%+.9e ours=%+.9e diff=%+.3e\n", i, refDef0_L[i], out[i], refDef0_L[i]-out[i]);
    }
    fflush(stdout);
}
"""

(SCRATCH / "step55.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step55.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep55.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep55.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_self_conv.argtypes = [_fp]*6
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
# Stage A gd=0% at blk 29 sh=256
impA = array.array("f", [0.0]) * (N * 2); impA[(29*512 + 256) * 2] = 1.0
ovA = [("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]
LA, RA = oracle.deinterleave(oracle.run_box("XTC", impA, in_ch=2, block_size=512, overrides=ovA), 2)

# Stock AID37 (NO overrides!) at blk 20 sh=0 and sh=256
imp0 = array.array("f", [0.0]) * (N * 2); imp0[(20*512) * 2] = 1.0
LD0, RD0 = oracle.deinterleave(oracle.run_box("XTC", imp0, in_ch=2, block_size=512), 2)

imp256 = array.array("f", [0.0]) * (N * 2); imp256[(20*512 + 256) * 2] = 1.0
LD256, RD256 = oracle.deinterleave(oracle.run_box("XTC", imp256, in_ch=2, block_size=512), 2)

lib.test_self_conv(
    ptr(array.array("f", LA[29*512:30*512])), ptr(array.array("f", RA[29*512:30*512])),
    ptr(array.array("f", LD0[20*512:21*512])), ptr(array.array("f", RD0[20*512:21*512])),
    ptr(array.array("f", LD256[20*512:21*512])), ptr(array.array("f", RD256[20*512:21*512])),
)
