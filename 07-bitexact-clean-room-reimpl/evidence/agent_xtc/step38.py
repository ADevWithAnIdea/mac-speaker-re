"""Step 38: Turn 437/512 (rms=1.57e-16) into LITERAL 512/512 (0 ULP) on Mix=0%,
AND crack 0 ULP on W -> h_same, h_cross AND full system_sounds!"""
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
    void *p = NULL; posix_memalign(&p, 4096, (n + 64)*4); memset(p, 0, (n + 64)*4);
    return (float *)p;
}

static int cnt_eq(const float *a, const float *b, int n, int *max_ulp, float *mx) {
    int eq = 0; *max_ulp = 0; *mx = 0;
    for (int i = 0; i < n; i++) {
        uint32_t ua, ub; memcpy(&ua, &a[i], 4); memcpy(&ub, &b[i], 4);
        if (ua == ub) eq++;
        else {
            float d = fabsf(a[i] - b[i]); if (d > *mx) *mx = d;
            if ((ua >> 31) == (ub >> 31)) {
                int u = abs((int)ua - (int)ub);
                if (u > *max_ulp) *max_ulp = u;
            }
        }
    }
    return eq;
}

void crack_512_of_512(const float *ref0_t0, const float *ref256_t0, const float *blk1_t0,
                      const float *ref0_tk, const float *ref256_tk, const float *blk1_tk) {
    vDSP_DFT_Setup fwd640 = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv640 = vDSP_DFT_zrop_CreateSetup(fwd640, 640, vDSP_DFT_INVERSE);
    vDSP_DFT_Setup inv1k  = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);

    float *tmp = a64(640), *out = a64(640);
    float *hr = a64(320), *hi = a64(320), *Hr = a64(320), *Hi = a64(320);
    float *xr = a64(320), *xi = a64(320), *Xr = a64(320), *Xi = a64(320);
    float *Yr = a64(320), *Yi = a64(320), *yr = a64(320), *yi = a64(320);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};
    float inv4N = 1.0f / (float)(4*640);
    float inv2N = 1.0f / (float)(2*640);
    float half  = 0.5f;

    /* Test DC corr modes & scaling modes on Mix=0%, Tukey=0.0:
     *   dc_m: 0=no DC corr, 1=scalar f32 sum + (1-sum)/95, 2=vDSP_sve + vDSP_vsadd,
     *         3=f64 sum + (1-sum)/95, 4=no DC corr + 1024-pt sc=1/2048 (pre-scaled by 2)
     *   sc_m: 0=H/(4N), 1=H/(2N) & X*0.5, 2=H/(2N) & out*0.5, 3=Y/(4N) before inv,
     *         4=H*inv4N via scalar loop, 5=H*inv2N & Y*0.5
     *   inv1k_sc: 0=vsmul(h1k, 1/1024), 1=scale spectrum by 1/1024 before inv1k
     */
    printf("=== Cracking 512/512 on Mix=0%, Tukey=0.0 ===\n");
    for (int inv1k_sc = 0; inv1k_sc < 2; inv1k_sc++) {
        for (int dc_m = 0; dc_m < 4; dc_m++) {
            float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
            float h1k[1024] = {0};
            double sc1 = inv1k_sc ? (1.0 / 1024.0) : 1.0;
            r512[0] = (float)sc1; i512[0] = (float)sc1;
            for (int k = 1; k < 512; k++) {
                double ang = -2.0 * M_PI * (double)k * 10.0 / 1024.0;
                r512[k] = (float)(cos(ang) * sc1);
                i512[k] = (float)(sin(ang) * sc1);
            }
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            DSPSplitComplex O = {o512r, o512i};
            vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
            if (!inv1k_sc) {
                float sc = 1.0f / 1024.0f;
                vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            }
            free(r512); free(i512); free(o512r); free(o512i);

            float h95[95];
            memcpy(h95, h1k, 95 * 4);
            if (dc_m == 1) {
                float s = 0.0f; for (int i=0;i<95;i++) s += h95[i];
                float dc = (1.0f - s) / 95.0f;
                for (int i=0;i<95;i++) h95[i] += dc;
            } else if (dc_m == 2) {
                float s = 0.0f; vDSP_sve(h95, 1, &s, 95);
                float dc = (1.0f - s) / 95.0f;
                vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
            } else if (dc_m == 3) {
                double s = 0.0; for (int i=0;i<95;i++) s += h95[i];
                float dc = (float)((1.0 - s) / 95.0);
                for (int i=0;i<95;i++) h95[i] += dc;
            }

            /* Test sc_m = 0..2 on blk1, sh=0, sh=256 */
            for (int sc_m = 0; sc_m < 3; sc_m++) {
                memset(tmp, 0, 640*4); memcpy(tmp + 512, h95, 95*4);
                vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
                vDSP_DFT_Execute(fwd640, hr, hi, Hr, Hi);
                if (sc_m == 0) { vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, 320); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, 320); }
                else if (sc_m == 1) { vDSP_vsmul(Hr, 1, &inv2N, Hr, 1, 320); vDSP_vsmul(Hi, 1, &inv2N, Hi, 1, 320); }
                else { /* sc_m == 2: scale Y by inv4N before inv */ }

                int eq_b1, u_b1, eq_0, u_0, eq_256, u_256;
                float mx_b1, mx_0, mx_256;
                int xidxs[3] = {0, 128, 384};
                const float *refs[3] = {blk1_t0, ref0_t0, ref256_t0};
                int eqs[3], us[3]; float mxs[3];
                for (int t = 0; t < 3; t++) {
                    memset(tmp, 0, 640*4); tmp[xidxs[t]] = 1.0f;
                    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
                    vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
                    if (sc_m == 1) { vDSP_vsmul(Xr, 1, &half, Xr, 1, 320); vDSP_vsmul(Xi, 1, &half, Xi, 1, 320); }
                    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
                    if (sc_m == 2) { vDSP_vsmul(Yr, 1, &inv4N, Yr, 1, 320); vDSP_vsmul(Yi, 1, &inv4N, Yi, 1, 320); }
                    vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
                    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, 320);
                    eqs[t] = cnt_eq(refs[t], out, 512, &us[t], &mxs[t]);
                }
                if (eqs[0] >= 400 || eqs[1] >= 400 || eqs[2] >= 400) {
                    printf("  inv1k_sc=%d dc_m=%d sc_m=%d | blk1=%3d/512(u=%d) sh0=%3d/512(u=%d) sh256=%3d/512(u=%d) mx=%.2e\n",
                           inv1k_sc, dc_m, sc_m, eqs[0], us[0], eqs[1], us[1], eqs[2], us[2], mxs[1]);
                }
            }
        }
    }

    /* Also test Tukey=0.1988 with f32 vs f64 Tukey window! */
    printf("\n=== Cracking 512/512 on Mix=0%, Tukey=0.1988 ===\n");
    for (int tuk_f32 = 0; tuk_f32 < 2; tuk_f32++) {
        for (int dc_m = 0; dc_m < 3; dc_m++) {
            float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
            float h1k[1024] = {0};
            r512[0] = 1.0f; i512[0] = 1.0f;
            for (int k = 1; k < 512; k++) {
                double ang = -2.0 * M_PI * (double)k * 10.0 / 1024.0;
                r512[k] = (float)cos(ang); i512[k] = (float)sin(ang);
            }
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            DSPSplitComplex O = {o512r, o512i};
            vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
            float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            free(r512); free(i512); free(o512r); free(o512i);

            float alpha = 0.19882813096046448f;
            float h95[95];
            for (int n = 0; n < 95; n++) {
                float w = 1.0f;
                if (tuk_f32) {
                    float per = alpha * 94.0f / 2.0f;
                    if ((float)n < per) w = 0.5f * (1.0f - cosf((float)M_PI * (float)n / per));
                    else if ((float)n > 94.0f - per) w = 0.5f * (1.0f - cosf((float)M_PI * (94.0f - (float)n) / per));
                } else {
                    double per = (double)alpha * 94.0 / 2.0;
                    if ((double)n < per) w = (float)(0.5 * (1.0 - cos(M_PI * (double)n / per)));
                    else if ((double)n > 94.0 - per) w = (float)(0.5 * (1.0 - cos(M_PI * (94.0 - (double)n) / per)));
                }
                h95[n] = h1k[n] * w;
            }
            if (dc_m == 1) {
                float s = 0.0f; vDSP_sve(h95, 1, &s, 95);
                float dc = (1.0f - s) / 95.0f;
                vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
            } else if (dc_m == 2) {
                double s = 0.0; for (int i=0;i<95;i++) s += h95[i];
                float dc = (float)((1.0 - s) / 95.0);
                for (int i=0;i<95;i++) h95[i] += dc;
            }
            memset(tmp, 0, 640*4); memcpy(tmp + 512, h95, 95*4);
            vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
            vDSP_DFT_Execute(fwd640, hr, hi, Hr, Hi);
            vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, 320); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, 320);

            int xidxs[3] = {0, 128, 384};
            const float *refs[3] = {blk1_tk, ref0_tk, ref256_tk};
            int eqs[3], us[3]; float mxs[3];
            for (int t = 0; t < 3; t++) {
                memset(tmp, 0, 640*4); tmp[xidxs[t]] = 1.0f;
                vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
                vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
                vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
                vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
                vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, 320);
                eqs[t] = cnt_eq(refs[t], out, 512, &us[t], &mxs[t]);
            }
            printf("  tuk_f32=%d dc_m=%d | blk1=%3d/512(u=%d) sh0=%3d/512(u=%d) sh256=%3d/512(u=%d) mx=%.2e\n",
                   tuk_f32, dc_m, eqs[0], us[0], eqs[1], us[1], eqs[2], us[2], mxs[1]);
        }
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
    vDSP_DFT_DestroySetup(inv640); vDSP_DFT_DestroySetup(fwd640);
}
"""
(SCRATCH / "step38.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step38.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep38.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep38.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.crack_512_of_512.argtypes = [_fp]*6
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 12288
def get_clean(sh, tuk):
    ov = [("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, tuk)]
    imp = array.array("f", [0.0]) * (N * 2); imp[(10240 + sh) * 2] = 1.0
    L, R = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov), 2)
    assert max(abs(v) for v in R[10240:11264]) == 0.0
    return L

ref0_t0   = array.array("f", get_clean(0, 0.0)[10240:10752])
ref256_t0 = array.array("f", get_clean(256, 0.0)[10240:10752])
blk1_t0   = array.array("f", get_clean(384, 0.0)[10752:11264])
ref0_tk   = array.array("f", get_clean(0, 0.19882813096046448)[10240:10752])
ref256_tk = array.array("f", get_clean(256, 0.19882813096046448)[10240:10752])
blk1_tk   = array.array("f", get_clean(384, 0.19882813096046448)[10752:11264])

lib.crack_512_of_512(ptr(ref0_t0), ptr(ref256_t0), ptr(blk1_t0), ptr(ref0_tk), ptr(ref256_tk), ptr(blk1_tk))
