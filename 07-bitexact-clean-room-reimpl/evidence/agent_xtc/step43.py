"""Step 43:
1. Map exact spatial distribution of dU (+1 vs -1 vs 0) across 0..511 for sh0, sh256, sh64, blk1!
2. Test all 5 OLS circular shifts (hoff = 0, 128, 256, 384, 512)!
3. Check 10ms taps around peak to understand 3.82e-6!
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

static void map_diffs(const char *label, const float *ref, const float *out, int n) {
    printf("=== Spatial map: %s ===\n", label);
    for (int b = 0; b < n; b += 32) {
        int eq = 0, gt = 0, lt = 0, mu = 0;
        for (int i = b; i < b + 32 && i < n; i++) {
            uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &out[i], 4);
            if (ua == ub) eq++;
            else {
                int u = abs((int)ua - (int)ub);
                if (u > mu) mu = u;
                if ((ua & 0x7fffffff) > (ub & 0x7fffffff)) gt++;
                else lt++;
            }
        }
        printf("  [%3d..%3d]: eq=%2d gt(|or|>|our|)=%2d lt(|or|<|our|)=%2d max_u=%d\n",
               b, b+31, eq, gt, lt, mu);
    }
}

void probe_spatial(const float *ref0, const float *ref64, const float *ref256, const float *blk1,
                   const float *ref0_10ms) {
    vDSP_DFT_Setup fwd640 = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv640 = vDSP_DFT_zrop_CreateSetup(fwd640, 640, vDSP_DFT_INVERSE);
    vDSP_DFT_Setup inv1k  = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);

    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024] = {0}, h95[95] = {0};
    r512[0] = 1.0f; i512[0] = 1.0f;
    for (int k = 1; k < 512; k++) {
        double ang = -2.0 * M_PI * (double)k * 10.0 / 1024.0;
        r512[k] = (float)cos(ang); i512[k] = (float)sin(ang);
    }
    vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
    DSPSplitComplex O = {o512r, o512i}; vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
    float sc1k = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc1k, h1k, 1, 1024);
    memcpy(h95, h1k, 95*4);

    float *tmp = a64(640), *out = a64(640);
    float *hr = a64(320), *hi = a64(320), *Hr = a64(320), *Hi = a64(320);
    float *xr = a64(320), *xi = a64(320), *Xr = a64(320), *Xi = a64(320);
    float *Yr = a64(320), *Yi = a64(320), *yr = a64(320), *yi = a64(320);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};
    float inv4N = 1.0f / 2560.0f;

    /* 1. Test ALL 5 circular OLS placements (hoff = 0, 128, 256, 384, 512) */
    printf("=== Test ALL 5 OLS placements (hoff = 0, 128, 256, 384, 512) ===\n");
    for (int hoff = 0; hoff < 640; hoff += 128) {
        /* If x is in [128..639] (xoff=128), valid conv is at (128 + hoff) % 640! */
        int roff = (128 + hoff) % 640;
        memset(tmp, 0, 640*4);
        for (int n = 0; n < 95; n++) tmp[(hoff + n) % 640] = h95[n];
        vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
        vDSP_DFT_Execute(fwd640, hr, hi, Hr, Hi);
        vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, 320); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, 320);

        int xidxs[4] = {0, 128, 192, 384};
        const float *refs[4] = {blk1, ref0, ref64, ref256};
        int eqs[4], us[4]; float mxs[4];
        for (int t = 0; t < 4; t++) {
            memset(tmp, 0, 640*4); tmp[xidxs[t]] = 1.0f;
            vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
            vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
            vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1);
            Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
            vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
            vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, 320);
            int eq = 0, mu = 0; float mx = 0;
            for (int i = 0; i < 512; i++) {
                float v = out[(roff + i) % 640];
                uint32_t ua, ub; memcpy(&ua, &refs[t][i], 4); memcpy(&ub, &v, 4);
                if (ua == ub) eq++;
                else {
                    float d = fabsf(refs[t][i] - v); if (d > mx) mx = d;
                    int u = abs((int)ua - (int)ub); if (u > mu) mu = u;
                }
            }
            eqs[t] = eq; us[t] = mu; mxs[t] = mx;
        }
        printf("  hoff=%3d roff=%3d | blk1=%3d(u=%d,%.2e) sh0=%3d(u=%d,%.2e) sh64=%3d(u=%d,%.2e) sh256=%3d(u=%d,%.2e)\n",
               hoff, roff, eqs[0], us[0], mxs[0], eqs[1], us[1], mxs[1], eqs[2], us[2], mxs[2], eqs[3], us[3], mxs[3]);
    }

    /* 2. Spatial map for hoff=512 */
    memset(tmp, 0, 640*4); memcpy(tmp + 512, h95, 95*4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
    vDSP_DFT_Execute(fwd640, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, 320); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, 320);

    int xidxs[4] = {0, 128, 192, 384};
    const char *lbls[4] = {"blk1 (x[0]=1)", "sh0 (x[128]=1)", "sh64 (x[192]=1)", "sh256 (x[384]=1)"};
    const float *refs[4] = {blk1, ref0, ref64, ref256};
    for (int t = 0; t < 4; t++) {
        memset(tmp, 0, 640*4); tmp[xidxs[t]] = 1.0f;
        vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
        vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
        vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1);
        Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
        vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
        vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, 320);
        map_diffs(lbls[t], refs[t], out, 512);
    }

    /* 3. Inspect 10ms taps around peak */
    printf("\n=== 10ms taps around peak i=50 ===\n");
    for (int i = 45; i <= 55; i++) printf("  i=%3d: %+.9e\n", i, ref0_10ms[i]);

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k); vDSP_DFT_DestroySetup(inv640); vDSP_DFT_DestroySetup(fwd640);
}
"""

(SCRATCH / "step43.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step43.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep43.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep43.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.probe_spatial.argtypes = [_fp]*5
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 12288
def get_clean(sh, extra=None):
    ov = [("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, 0.0)] + (extra or [])
    for _ in range(5):
        imp = array.array("f", [0.0]) * (N * 2); imp[(10240 + sh) * 2] = 1.0
        L, R = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov), 2)
        if max(abs(v) for v in R[10240:11264]) == 0.0:
            return L
    raise RuntimeError("Failed")

ref0   = array.array("f", get_clean(0)[10240:10752])
ref64  = array.array("f", get_clean(64)[10240:10752])
ref256 = array.array("f", get_clean(256)[10240:10752])
blk1   = array.array("f", get_clean(384)[10752:11264])
ref0_10ms = array.array("f", get_clean(0, extra=[("XTC", 12, 10.0)])[10240:10752])

lib.probe_spatial(ptr(ref0), ptr(ref64), ptr(ref256), ptr(blk1), ptr(ref0_10ms))
