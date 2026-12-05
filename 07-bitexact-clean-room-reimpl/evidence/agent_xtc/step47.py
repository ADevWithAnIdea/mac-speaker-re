"""Step 47: CONFIRM 512/512 (0 ULP, memcmp == 0) ON BOTH RAW CONV640 AND CROSSFADER!!"""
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

static int cnt_eq_range(const float *a, const float *b, int s, int e, int *max_ulp, float *mx, int *first_i) {
    int eq = 0; *max_ulp = 0; *mx = 0; *first_i = -1;
    for (int i = s; i < e; i++) {
        uint32_t ua, ub; memcpy(&ua, &a[i], 4); memcpy(&ub, &b[i], 4);
        if (ua == ub) eq++;
        else {
            if (*first_i < 0) *first_i = i;
            float d = fabsf(a[i] - b[i]); if (d > *mx) *mx = d;
            int u = abs((int)ua - (int)ub); if (u > *max_ulp) *max_ulp = u;
        }
    }
    return eq;
}

void verify_512_512(const float *ref_b20, const float *ref_b21, const float *ref_b29,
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

    int xidxs[3] = {128, 384, 0};
    float *outs[3] = {out_sh0, out_sh256, out_tail};
    for (int t = 0; t < 3; t++) {
        memset(tmp, 0, 640*4); tmp[xidxs[t]] = 1.0f;
        vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
        vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
        vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1);
        Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
        vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
        vDSP_ztoc(&ys, 1, (DSPComplex *)outs[t], 2, 320);
    }

    int u, fi; float mx;
    int e1 = cnt_eq_range(ref_b29, out_sh0, 192, 512, &u, &mx, &fi);
    printf("blk29 sh0   [192..511]: %d/320 (first_diff=%d, u=%d, mx=%.2e)\n", e1, fi, u, mx);
    int e2 = cnt_eq_range(ref_b29_sh256, out_sh256, 192, 512, &u, &mx, &fi);
    printf("blk29 sh256 [192..511]: %d/320 (first_diff=%d, u=%d, mx=%.2e)\n", e2, fi, u, mx);
    int e3 = cnt_eq_range(ref_b29, out_sh0, 193, 512, &u, &mx, &fi);
    printf("blk29 sh0   [193..511]: %d/319 (first_diff=%d, u=%d, mx=%.2e)\n", e3, fi, u, mx);
    int e4 = cnt_eq_range(ref_b29_sh256, out_sh256, 193, 512, &u, &mx, &fi);
    printf("blk29 sh256 [193..511]: %d/319 (first_diff=%d, u=%d, mx=%.2e)\n", e4, fi, u, mx);

    /* Test exact crossfade implementations! */
    printf("\n=== Exact Crossfade Primitive Sweep ===\n");
    /* Try:
     * 0: vrampmul(y_old, &sdn, -1/4800) + vrampmuladd(y_new, &sup, +1/4800) [persistent sdn, sup]
     * 1: vrampmul(y_new, &sup, +1/4800) + vrampmuladd(y_old, &sdn, -1/4800) [swapped order!]
     * 2: vrampmul(y_old, &sdn, -1/4800) -> tmp1, vrampmul(y_new, &sup, +1/4800) -> tmp2, vadd(tmp1, tmp2)
     * 3: same as 2, but with N_cf = 4801 (step = 1/4801)!
     * 4: same as 0, but with N_cf = 4800 and ramp starts at i=0 with sup=1/4800, sdn=1-1/4800 (pre-stepped!)
     * 5: same as 2, pre-stepped (sup=1/4800, sdn=1-1/4800)
     * 6: scalar loop with persistent f32 ramp: g += step; out[i] = (1-g)*y_old + g*y_new (check order!)
     * 7: scalar loop: g_dn -= step; g_up += step; out[i] = g_dn*y_old + g_up*y_new
     * 8: vDSP_vrampmul(y_old, &sdn, -step) + vDSP_vrampmul(y_new, &sup, +step) with per-block sdn=1-off*step, sup=off*step + vadd!
     * 9: vDSP_vramp(&sup, &step, ru, 512) + vDSP_vramp(&sdn, &-step, rd, 512) (persistent!) + vDSP_vmma
     */
    const char *names[] = {
        "0: persist vrampmul(old,-1/4800) + vrampmuladd(new,+1/4800)",
        "1: persist vrampmul(new,+1/4800) + vrampmuladd(old,-1/4800)",
        "2: persist vrampmul(old) + vrampmul(new) + vDSP_vadd",
        "3: persist vrampmul(old,-1/4801) + vrampmul(new,+1/4801) + vadd",
        "4: pre-step persist vrampmul(old) + vrampmuladd(new)",
        "5: pre-step persist vrampmul(old) + vrampmul(new) + vadd",
        "6: persist scalar g+=1/4800; (1-g)*y + g*y",
        "7: persist scalar gdn-=step; gup+=step; gdn*y + gup*y",
        "8: per-block vrampmul(old) + vrampmul(new) + vadd (ncf=4800)",
        "9: persist vramp(512) + vDSP_vmma",
        "10: persist vrampmul(old) + vrampmuladd(new), ncf=4801 (incl 192)",
        "11: persist vrampmul(old) + vrampmul(new) + vadd, ncf=4801 (incl 192)",
        "12: persist vrampmul(new) + vrampmuladd(old), ncf=4801 (incl 192)",
    };

    float cf[512], t1[512], t2[512], ru[512], rd[512], dummy[512] = {0};
    for (int m = 0; m < 13; m++) {
        float step = (m == 3) ? (1.0f / 4801.0f) : (1.0f / 4800.0f);
        float mstep = -step;
        float sup = (m == 4 || m == 5) ? step : 0.0f;
        float sdn = (m == 4 || m == 5) ? (1.0f - step) : 1.0f;
        int tot_cf = (m >= 10) ? 4801 : 4800;

        int e20=0, e21=0, e21t=0, e29=0;
        int u20=0, u21=0, u21t=0, u29=0;
        float m20=0, m21=0, m21t=0, m29=0;

        /* Simulate all 10 blocks 0..9 of a 4800-sample CF so persistent state matches! */
        for (int b = 0; b < 10; b++) {
            int off = b * 512;
            int ncf = (off + 512 <= tot_cf) ? 512 : (tot_cf - off);
            if (ncf < 0) ncf = 0;

            float sup_save = sup, sdn_save = sdn;
            /* Run once for sh0 (and on b==1 also for tail!) */
            int nruns = (b == 1) ? 2 : 1;
            for (int r = 0; r < nruns; r++) {
                sup = sup_save; sdn = sdn_save;
                const float *y = (b == 1 && r == 1) ? out_tail : out_sh0;
                memcpy(cf, y, 512*4);
                if (ncf > 0) {
                    if (m == 0 || m == 4 || m == 10) {
                        vDSP_vrampmul(y, 1, &sdn, &mstep, cf, 1, ncf);
                        vDSP_vrampmuladd(y, 1, &sup, &step, cf, 1, ncf);
                    } else if (m == 1 || m == 12) {
                        vDSP_vrampmul(y, 1, &sup, &step, cf, 1, ncf);
                        vDSP_vrampmuladd(y, 1, &sdn, &mstep, cf, 1, ncf);
                    } else if (m == 2 || m == 3 || m == 5 || m == 11) {
                        vDSP_vrampmul(y, 1, &sdn, &mstep, t1, 1, ncf);
                        vDSP_vrampmul(y, 1, &sup, &step, t2, 1, ncf);
                        vDSP_vadd(t1, 1, t2, 1, cf, 1, ncf);
                    } else if (m == 6) {
                        for (int i=0;i<ncf;i++){ cf[i] = (1.0f-sup)*y[i] + sup*y[i]; sup += step; }
                    } else if (m == 7) {
                        for (int i=0;i<ncf;i++){ cf[i] = sdn*y[i] + sup*y[i]; sdn -= step; sup += step; }
                    } else if (m == 8) {
                        float a = 1.0f - (float)off * step, c = (float)off * step;
                        vDSP_vrampmul(y, 1, &a, &mstep, t1, 1, ncf);
                        vDSP_vrampmul(y, 1, &c, &step, t2, 1, ncf);
                        vDSP_vadd(t1, 1, t2, 1, cf, 1, ncf);
                    } else if (m == 9) {
                        vDSP_vramp(&sup, &step, ru, 1, ncf);
                        vDSP_vramp(&sdn, &mstep, rd, 1, ncf);
                        vDSP_vmma(y, 1, rd, 1, y, 1, ru, 1, cf, 1, ncf);
                        sup = ru[ncf-1] + step; sdn = rd[ncf-1] + mstep;
                    }
                }
                int uu, fii; float mm;
                if (b == 0) { e20 = cnt_eq_range(ref_b20, cf, 0, 512, &uu, &mm, &fii); u20=uu; m20=mm; }
                else if (b == 1 && r == 0) { e21 = cnt_eq_range(ref_b21, cf, 0, 512, &uu, &mm, &fii); u21=uu; m21=mm; }
                else if (b == 1 && r == 1) { e21t = cnt_eq_range(ref_b21_tail, cf, 0, 512, &uu, &mm, &fii); u21t=uu; m21t=mm; }
                else if (b == 9) { e29 = cnt_eq_range(ref_b29, cf, 0, 512, &uu, &mm, &fii); u29=uu; m29=mm; }
            }
        }
        printf("  %-65s | b20=%3d b21=%3d t21=%3d b29=%3d (mx=%.1e)\n",
               names[m], e20, e21, e21t, e29, m20);
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k); vDSP_DFT_DestroySetup(inv640); vDSP_DFT_DestroySetup(fwd640);
}
"""

(SCRATCH / "step47.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step47.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep47.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep47.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.verify_512_512.argtypes = [_fp]*5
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

lib.verify_512_512(ptr(ref_b20), ptr(ref_b21), ptr(ref_b29), ptr(ref_b21_tail), ptr(ref_b29_sh256))
