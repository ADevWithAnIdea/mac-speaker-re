"""Step 46: VERIFY 512 / 512 (0 ULP, memcmp == 0) ON Mix=0%, Tukey=0.0!!
Account for the periodic CF at blk=20..29 (samples 0..4799 of the 10-block cycle) using vDSP_vramp + vDSP_vmma!
AND check samples 192..511 of blk 29 (NO crossfade at all!) directly against Conv640!
AND check WHY XTC re-triggers CF every 10 blocks (is it Tukey=0 or Mix=0 or any override?)!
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

static int cnt_eq_range(const float *a, const float *b, int s, int e, int *max_ulp, float *mx) {
    int eq = 0; *max_ulp = 0; *mx = 0;
    for (int i = s; i < e; i++) {
        uint32_t ua, ub; memcpy(&ua, &a[i], 4); memcpy(&ub, &b[i], 4);
        if (ua == ub) eq++;
        else {
            float d = fabsf(a[i] - b[i]); if (d > *mx) *mx = d;
            int u = abs((int)ua - (int)ub); if (u > *max_ulp) *max_ulp = u;
        }
    }
    return eq;
}

void verify_0ulp(const float *ref_b20, const float *ref_b21, const float *ref_b29,
                 const float *ref_b21_tail, const float *ref_b29_sh256) {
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

    float *tmp = a64(640), *out_sh0 = a64(640), *out_sh256 = a64(640), *out_tail = a64(640);
    float *hr = a64(320), *hi = a64(320), *Hr = a64(320), *Hi = a64(320);
    float *xr = a64(320), *xi = a64(320), *Xr = a64(320), *Xi = a64(320);
    float *Yr = a64(320), *Yi = a64(320), *yr = a64(320), *yi = a64(320);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};
    float inv4N = 1.0f / 2560.0f;

    memcpy(tmp + 512, h95, 95*4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
    vDSP_DFT_Execute(fwd640, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, 320); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, 320);

    /* sh0 -> x[128]=1 */
    memset(tmp, 0, 640*4); tmp[128] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
    vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1);
    Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out_sh0, 2, 320);

    /* sh256 -> x[384]=1 */
    memset(tmp, 0, 640*4); tmp[384] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
    vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1);
    Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out_sh256, 2, 320);

    /* tail -> x[0]=1 */
    memset(tmp, 0, 640*4); tmp[0] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
    vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1);
    Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out_tail, 2, 320);

    /* 1. DIRECT CHECK ON blk 29 samples [192..511] (NO CROSSFADE!!) */
    int u; float mx;
    int e_b29_lo = cnt_eq_range(ref_b29, out_sh0, 0, 192, &u, &mx);
    printf("blk29 sh0   [  0..191] (IN CF)  vs RAW Conv640: %3d/192 (u=%d, mx=%.2e)\n", e_b29_lo, u, mx);
    int e_b29_hi = cnt_eq_range(ref_b29, out_sh0, 192, 512, &u, &mx);
    printf("blk29 sh0   [192..511] (NO CF!) vs RAW Conv640: %3d/320 (u=%d, mx=%.2e)\n", e_b29_hi, u, mx);

    int e_b29s_hi = cnt_eq_range(ref_b29_sh256, out_sh256, 192, 512, &u, &mx);
    printf("blk29 sh256 [192..511] (NO CF!) vs RAW Conv640: %3d/320 (u=%d, mx=%.2e)\n", e_b29s_hi, u, mx);

    /* 2. CHECK WITH CROSSFADE RAMP ON blk20, blk21, blk21_tail, blk29! */
    float ru[5120], rd[5120];
    float st = 0.0f, step = 1.0f / 4800.0f;
    vDSP_vramp(&st, &step, ru, 1, 4801);
    for (int i = 0; i < 4801; i++) rd[i] = 1.0f - ru[i];
    for (int i = 4800; i < 5120; i++) { ru[i] = 1.0f; rd[i] = 0.0f; }

    /* Also test alternative crossfade ramp formulas! */
    float cf_out[512];
    const char *cf_names[] = {
        "A: vDSP_vmma(y, rd, y, ru) [precomp vramp(0, 1/4800)]",
        "B: vDSP_vmma(y, rd2, y, ru) [rd2 = vramp(1, -1/4800)]",
        "C: scalar fmaf(rd, y, ru*y)",
        "D: scalar rd*y + ru*y (no fma)",
        "E: y_old + ru*(y_new - y_old)",
        "F: vDSP_vrampmul + vDSP_vrampmuladd (per-block!)",
    };

    float rd2[5120];
    float st1 = 1.0f, stepm = -1.0f / 4800.0f;
    vDSP_vramp(&st1, &stepm, rd2, 1, 4801);
    for (int i = 4800; i < 5120; i++) rd2[i] = 0.0f;

    printf("\n=== Crossfade formula sweep on blk20(0..511), blk21(512..1023), blk21_tail, blk29(4608..5119) ===\n");
    for (int m = 0; m < 6; m++) {
        int e20, e21, e21t, e29; int u20, u21, u21t, u29; float m20, m21, m21t, m29;
        for (int t = 0; t < 4; t++) {
            int off = (t == 0) ? 0 : (t == 1 || t == 2) ? 512 : 4608;
            const float *y = (t == 2) ? out_tail : out_sh0;
            const float *ref = (t == 0) ? ref_b20 : (t == 1) ? ref_b21 : (t == 2) ? ref_b21_tail : ref_b29;
            int ncf = (off + 512 <= 4800) ? 512 : (4800 - off);
            if (ncf < 0) ncf = 0;
            memcpy(cf_out, y, 512*4);
            if (ncf > 0) {
                if (m == 0) {
                    vDSP_vmma(y, 1, rd + off, 1, y, 1, ru + off, 1, cf_out, 1, ncf);
                } else if (m == 1) {
                    vDSP_vmma(y, 1, rd2 + off, 1, y, 1, ru + off, 1, cf_out, 1, ncf);
                } else if (m == 2) {
                    for (int i = 0; i < ncf; i++) cf_out[i] = fmaf(rd[off+i], y[i], ru[off+i]*y[i]);
                } else if (m == 3) {
                    for (int i = 0; i < ncf; i++) {
                        volatile float a = rd[off+i] * y[i];
                        volatile float b = ru[off+i] * y[i];
                        cf_out[i] = a + b;
                    }
                } else if (m == 4) {
                    for (int i = 0; i < ncf; i++) cf_out[i] = y[i] + ru[off+i] * (y[i] - y[i]);
                } else if (m == 5) {
                    float s_up = (float)off / 4800.0f, s_dn = 1.0f - s_up;
                    float inc_up = 1.0f / 4800.0f, inc_dn = -1.0f / 4800.0f;
                    vDSP_vrampmul(y, 1, &s_dn, &inc_dn, cf_out, 1, ncf);
                    vDSP_vrampmuladd(y, 1, &s_up, &inc_up, cf_out, 1, ncf);
                }
            }
            int uu; float mm;
            int ee = cnt_eq_range(ref, cf_out, 0, 512, &uu, &mm);
            if (t==0){e20=ee;u20=uu;m20=mm;}
            else if(t==1){e21=ee;u21=uu;m21=mm;}
            else if(t==2){e21t=ee;u21t=uu;m21t=mm;}
            else {e29=ee;u29=uu;m29=mm;}
        }
        printf("  %s\n    blk20=%3d/512(u=%d,%.2e) blk21=%3d/512(u=%d,%.2e) tail21=%3d/512(u=%d,%.2e) blk29=%3d/512(u=%d,%.2e)\n",
               cf_names[m], e20, u20, m20, e21, u21, m21, e21t, u21t, m21t, e29, u29, m29);
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k); vDSP_DFT_DestroySetup(inv640); vDSP_DFT_DestroySetup(fwd640);
}
"""

(SCRATCH / "step46.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step46.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep46.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep46.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.verify_0ulp.argtypes = [_fp]*5
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
ov = [("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, 0.0)]
def get_clean(pos):
    for _ in range(5):
        imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0
        L, R = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov), 2)
        if max(abs(v) for v in R[pos:pos+512]) == 0.0:
            return L
    raise RuntimeError("Failed")

ref_b20       = array.array("f", get_clean(20*512)[20*512:21*512])
ref_b21       = array.array("f", get_clean(21*512)[21*512:22*512])
ref_b29       = array.array("f", get_clean(29*512)[29*512:30*512])
ref_b21_tail  = array.array("f", get_clean(20*512 + 384)[21*512:22*512])
ref_b29_sh256 = array.array("f", get_clean(29*512 + 256)[29*512:30*512])

lib.verify_0ulp(ptr(ref_b20), ptr(ref_b21), ptr(ref_b29), ptr(ref_b21_tail), ptr(ref_b29_sh256))
