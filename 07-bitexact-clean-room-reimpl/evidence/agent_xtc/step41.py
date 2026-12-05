"""Step 41: Nail the EXACT 512/512 (0 ULP) scaling/fdiv/post-scale on Mix=0%, Tukey=0.0!"""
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
    void *p = NULL; posix_memalign(&p, 4096, (n + 64)*4); memset(p, 0, (n + 64)*4);
    return (float *)p;
}

static int cnt_eq(const float *a, const float *b, int n, int *max_ulp, float *mx, int *n_lt, int *n_gt) {
    int eq = 0; *max_ulp = 0; *mx = 0; *n_lt = 0; *n_gt = 0;
    for (int i = 0; i < n; i++) {
        uint32_t ua, ub; memcpy(&ua, &a[i], 4); memcpy(&ub, &b[i], 4);
        if (ua == ub) eq++;
        else {
            float d = fabsf(a[i] - b[i]); if (d > *mx) *mx = d;
            if ((ua >> 31) == (ub >> 31)) {
                int u = abs((int)ua - (int)ub);
                if (u > *max_ulp) *max_ulp = u;
                /* Compare magnitudes: */
                if ((ua & 0x7fffffff) < (ub & 0x7fffffff)) (*n_lt)++;
                else (*n_gt)++;
            } else {
                *max_ulp = 999999;
            }
        }
    }
    return eq;
}

void test_scaling_exact(const float *ref0, const float *ref256, const float *blk1) {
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

    const char *names[] = {
        "0: H *= 1/2560 (vsmul)",
        "1: H /= 2560.0f (scalar fdiv)",
        "2: H = (float)((double)H / 2560.0)",
        "3: H *= nextafterf(1/2560, 0) [0x39cccccc]",
        "4: out *= 1/2560 (vsmul AFTER inv640)",
        "5: out /= 2560.0f (scalar fdiv AFTER inv640)",
        "6: out *= 1/640 AFTER inv, H *= 0.25",
        "7: out /= 640.0f AFTER inv, H *= 0.25",
        "8: Y *= 1/2560 (vsmul AFTER zvmul)",
        "9: Y /= 2560.0f (scalar fdiv AFTER zvmul)",
        "10: yr,yi *= 1/2560 BEFORE ztoc",
        "11: yr,yi /= 2560.0f BEFORE ztoc",
        "12: h95 *= 1/2560 BEFORE fwd640 (vsmul)",
        "13: h95 /= 2560.0f BEFORE fwd640 (fdiv)",
        "14: X *= 1/2560 (vsmul)",
        "15: X /= 2560.0f (scalar fdiv)",
        "16: H *= 1/2560, zvmul(X,H) + NO Y0 fix (check!)",
        "17: H *= 1/5.0f then * 1/512.0f",
        "18: H /= 5.0f (fdiv) then * 1/512.0f",
        "19: out *= 1/2560 (vsmul), vDSP_vsdiv(out, 2560)",
    };

    float inv4N = 1.0f / 2560.0f;
    float inv4N_dn = nextafterf(inv4N, 0.0f);
    float f_inv640 = 1.0f / 640.0f, qtr = 0.25f, inv5 = 1.0f / 5.0f, inv512 = 1.0f / 512.0f, d2560 = 2560.0f;

    for (int m = 0; m < 20; m++) {
        memset(tmp, 0, 640*4);
        if (m == 12) vDSP_vsmul(h95, 1, &inv4N, tmp + 512, 1, 95);
        else if (m == 13) { for (int i=0;i<95;i++) tmp[512+i] = h95[i] / 2560.0f; }
        else memcpy(tmp + 512, h95, 95*4);

        vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
        vDSP_DFT_Execute(fwd640, hr, hi, Hr, Hi);

        if (m == 0 || m == 16) { vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, 320); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, 320); }
        else if (m == 1) { for(int k=0;k<320;k++){ Hr[k] /= 2560.0f; Hi[k] /= 2560.0f; } }
        else if (m == 2) { for(int k=0;k<320;k++){ Hr[k] = (float)((double)Hr[k]/2560.0); Hi[k] = (float)((double)Hi[k]/2560.0); } }
        else if (m == 3) { vDSP_vsmul(Hr, 1, &inv4N_dn, Hr, 1, 320); vDSP_vsmul(Hi, 1, &inv4N_dn, Hi, 1, 320); }
        else if (m == 6 || m == 7) { vDSP_vsmul(Hr, 1, &qtr, Hr, 1, 320); vDSP_vsmul(Hi, 1, &qtr, Hi, 1, 320); }
        else if (m == 17) {
            vDSP_vsmul(Hr, 1, &inv5, Hr, 1, 320); vDSP_vsmul(Hi, 1, &inv5, Hi, 1, 320);
            vDSP_vsmul(Hr, 1, &inv512, Hr, 1, 320); vDSP_vsmul(Hi, 1, &inv512, Hi, 1, 320);
        } else if (m == 18) {
            for(int k=0;k<320;k++){ Hr[k] = (Hr[k]/5.0f)*inv512; Hi[k] = (Hi[k]/5.0f)*inv512; }
        }

        int xidxs[3] = {0, 128, 384};
        const float *refs[3] = {blk1, ref0, ref256};
        int eqs[3], us[3], lt[3], gt[3]; float mxs[3];
        for (int t = 0; t < 3; t++) {
            memset(tmp, 0, 640*4); tmp[xidxs[t]] = 1.0f;
            vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
            vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
            if (m == 14) { vDSP_vsmul(Xr, 1, &inv4N, Xr, 1, 320); vDSP_vsmul(Xi, 1, &inv4N, Xi, 1, 320); }
            else if (m == 15) { for(int k=0;k<320;k++){ Xr[k] /= 2560.0f; Xi[k] /= 2560.0f; } }

            vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1);
            if (m != 16) { Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0]; }

            if (m == 8) { vDSP_vsmul(Yr, 1, &inv4N, Yr, 1, 320); vDSP_vsmul(Yi, 1, &inv4N, Yi, 1, 320); }
            else if (m == 9) { for(int k=0;k<320;k++){ Yr[k] /= 2560.0f; Yi[k] /= 2560.0f; } }

            vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
            if (m == 10) { vDSP_vsmul(yr, 1, &inv4N, yr, 1, 320); vDSP_vsmul(yi, 1, &inv4N, yi, 1, 320); }
            else if (m == 11) { for(int k=0;k<320;k++){ yr[k] /= 2560.0f; yi[k] /= 2560.0f; } }

            vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, 320);
            if (m == 4) vDSP_vsmul(out, 1, &inv4N, out, 1, 640);
            else if (m == 5) { for(int i=0;i<640;i++) out[i] /= 2560.0f; }
            else if (m == 6) vDSP_vsmul(out, 1, &f_inv640, out, 1, 640);
            else if (m == 7) { for(int i=0;i<640;i++) out[i] /= 640.0f; }
            else if (m == 19) vDSP_vsdiv(out, 1, &d2560, out, 1, 640);

            eqs[t] = cnt_eq(refs[t], out, 512, &us[t], &mxs[t], &lt[t], &gt[t]);
        }
        printf("  %-45s | blk1=%3d(u=%d,lt=%2d,gt=%2d) sh0=%3d(u=%d,lt=%3d,gt=%3d) sh256=%3d(u=%d) mx=%.2e\n",
               names[m], eqs[0], us[0], lt[0], gt[0], eqs[1], us[1], lt[1], gt[1], eqs[2], us[2], mxs[1]);
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k); vDSP_DFT_DestroySetup(inv640); vDSP_DFT_DestroySetup(fwd640);
}
"""

(SCRATCH / "step41.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step41.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep41.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep41.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_scaling_exact.argtypes = [_fp]*3
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 12288
def get_clean(sh):
    ov = [("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, 0.0)]
    for _ in range(5):
        imp = array.array("f", [0.0]) * (N * 2); imp[(10240 + sh) * 2] = 1.0
        L, R = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov), 2)
        if max(abs(v) for v in R[10240:11264]) == 0.0:
            return L
    raise RuntimeError("Failed")

ref0   = array.array("f", get_clean(0)[10240:10752])
ref256 = array.array("f", get_clean(256)[10240:10752])
blk1   = array.array("f", get_clean(384)[10752:11264])
lib.test_scaling_exact(ptr(ref0), ptr(ref256), ptr(blk1))
