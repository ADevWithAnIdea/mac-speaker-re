"""Step 40:
1. Inspect exact 75 diffs on Mix=0% blk1_sh384 (437/512) and sh0[0..94] vs sh0[95..511]!
2. Test every micro-variant of 1024-pt phase synthesis & 640-pt conv to reach 512/512 (0 ULP)!
3. Also test Stage A (BypassXover=1, Tukey=0, Mix=100%) to diagnose the 5.22e-8 residual on AID37 W!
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
    void *p = NULL; posix_memalign(&p, 4096, (n + 64)*4); memset(p, 0, (n + 64)*4);
    return (float *)p;
}

static int cnt_eq_range(const float *a, const float *b, int s, int e, int *max_ulp, float *mx) {
    int eq = 0; *max_ulp = 0; *mx = 0;
    for (int i = s; i < e; i++) {
        uint32_t ua, ub; memcpy(&ua, &a[i], 4); memcpy(&ub, &b[i], 4);
        if (ua == ub) eq++;
        else {
            float d = fabsf(a[i] - b[i]); if (d > *mx) *mx = d;
            if ((ua >> 31) == (ub >> 31)) {
                int u = abs((int)ua - (int)ub);
                if (u > *max_ulp) *max_ulp = u;
            } else {
                *max_ulp = 999999;
            }
        }
    }
    return eq;
}

static void run_conv640(const float *h95, int xidx, float *out,
                        int setup_mode, int dc_nyq_mode, int scale_mode) {
    vDSP_DFT_Setup fwd640 = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv640 = vDSP_DFT_zrop_CreateSetup(setup_mode ? NULL : fwd640, 640, vDSP_DFT_INVERSE);

    float *tmp = a64(640);
    float *hr = a64(320), *hi = a64(320), *Hr = a64(320), *Hi = a64(320);
    float *xr = a64(320), *xi = a64(320), *Xr = a64(320), *Xi = a64(320);
    float *Yr = a64(320), *Yi = a64(320), *yr = a64(320), *yi = a64(320);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};

    memcpy(tmp + 512, h95, 95*4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
    vDSP_DFT_Execute(fwd640, hr, hi, Hr, Hi);

    if (scale_mode == 0) {
        float sc = 1.0f / 2560.0f;
        vDSP_vsmul(Hr, 1, &sc, Hr, 1, 320); vDSP_vsmul(Hi, 1, &sc, Hi, 1, 320);
    } else if (scale_mode == 1) {
        /* 1/640 then 1/4 */
        float sc1 = 1.0f / 640.0f, sc2 = 0.25f;
        vDSP_vsmul(Hr, 1, &sc1, Hr, 1, 320); vDSP_vsmul(Hi, 1, &sc1, Hi, 1, 320);
        vDSP_vsmul(Hr, 1, &sc2, Hr, 1, 320); vDSP_vsmul(Hi, 1, &sc2, Hi, 1, 320);
    } else if (scale_mode == 2) {
        /* vDSP_vsmul(H, 1/640) and scale X by 0.25 */
        float sc1 = 1.0f / 640.0f;
        vDSP_vsmul(Hr, 1, &sc1, Hr, 1, 320); vDSP_vsmul(Hi, 1, &sc1, Hi, 1, 320);
    } else if (scale_mode == 3) {
        /* scale h95 by 1/2560 BEFORE fwd640! */
        memset(tmp, 0, 640*4);
        float sc = 1.0f / 2560.0f;
        vDSP_vsmul(h95, 1, &sc, tmp + 512, 1, 95);
        vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
        vDSP_DFT_Execute(fwd640, hr, hi, Hr, Hi);
    } else if (scale_mode == 4) {
        /* scale h95 by 1/640 before fwd640, then 0.25 after inv640 */
        memset(tmp, 0, 640*4);
        float sc = 1.0f / 640.0f;
        vDSP_vsmul(h95, 1, &sc, tmp + 512, 1, 95);
        vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
        vDSP_DFT_Execute(fwd640, hr, hi, Hr, Hi);
    } else if (scale_mode == 5) {
        /* vDSP_vsmul(Y, 1/2560) AFTER zvmul */
    }

    memset(tmp, 0, 640*4); tmp[xidx] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
    vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
    if (scale_mode == 2) {
        float sc2 = 0.25f;
        vDSP_vsmul(Xr, 1, &sc2, Xr, 1, 320); vDSP_vsmul(Xi, 1, &sc2, Xi, 1, 320);
    }

    if (dc_nyq_mode == 0) {
        vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1);
        Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    } else if (dc_nyq_mode == 1) {
        /* zvmul on k=1..319 only */
        DSPSplitComplex Xs1={Xr+1,Xi+1}, Hs1={Hr+1,Hi+1}, Ys1={Yr+1,Yi+1};
        Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
        vDSP_zvmul(&Xs1, 1, &Hs1, 1, &Ys1, 1, 319, 1);
    } else if (dc_nyq_mode == 2) {
        /* zvmul on 0..319 WITHOUT fixing bin 0 */
        vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1);
    }

    if (scale_mode == 5) {
        float sc = 1.0f / 2560.0f;
        vDSP_vsmul(Yr, 1, &sc, Yr, 1, 320); vDSP_vsmul(Yi, 1, &sc, Yi, 1, 320);
    }

    vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, 320);
    if (scale_mode == 4) {
        float sc2 = 0.25f;
        vDSP_vsmul(out, 1, &sc2, out, 1, 640);
    }

    free(tmp); free(hr); free(hi); free(Hr); free(Hi);
    free(xr); free(xi); free(Xr); free(Xi); free(Yr); free(Yi); free(yr); free(yi);
    vDSP_DFT_DestroySetup(inv640); vDSP_DFT_DestroySetup(fwd640);
}

void inspect_mix0(const float *ref0, const float *ref256, const float *blk1, const float *mute_blk1) {
    /* First synthesize h95 using different phase / inv1k / dc variants */
    const char *hnames[] = {
        "0: f64 cos/sin(-2pi*k*10/1024), inv1k(NULL), sc=1/1024, sve+vsadd",
        "1: f64 cos/sin, NO dc norm",
        "2: f64 cos/sin, f64 sum dc norm",
        "3: f64 cos/sin, (1-s)*(1/95.0f) dc norm",
        "4: f64 cos/sin(-2pi*k*(10/1024)), inv1k(fwd1k)",
        "5: f64 ang = k * (-2pi*10/1024) step",
        "6: f32 cosf/sinf(-2pi*k*10/1024)",
        "7: __cospi/__sinpi(-2*k*10/1024)",
        "8: vDSP_DFT_zropD(1024) f64 -> f32",
        "9: vDSP_fft_zrip(1024) (radix-2 FFT!) instead of DFT_zrop(1024)!",
        "10: vDSP_fft_zrop(1024) (out-of-place radix-2 FFT!)",
        "11: vDSP_DFT_zrop(1024) + vDSP_vsmul BEFORE ztoc (sc=1/1024)",
        "12: f64 cos/sin, i512[0]=1.0f, h95[k] from vDSP_vsmul(0.5/512)",
        "13: exact delta h95[10]=1.0f (baseline)",
        "14: f64 cos/sin, k*dphi in f32 -> cosf/sinf",
        "15: vDSP_fft_zrip(1024) + NO dc norm",
    };

    vDSP_DFT_Setup fwd1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv1k_n = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    vDSP_DFT_Setup inv1k_f = vDSP_DFT_zrop_CreateSetup(fwd1k, 1024, vDSP_DFT_INVERSE);
    FFTSetup fft1k = vDSP_create_fftsetup(10, kFFTRadix2);

    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float *out0 = a64(640), *out256 = a64(640), *outb1 = a64(640);

    for (int hm = 0; hm < 16; hm++) {
        float h1k[1024] = {0}, h95[95] = {0};
        r512[0] = 1.0f; i512[0] = 1.0f;
        double dphi = -2.0 * M_PI * 10.0 / 1024.0;
        for (int k = 1; k < 512; k++) {
            double ang;
            if (hm == 5) ang = (double)k * dphi;
            else ang = -2.0 * M_PI * (double)k * 10.0 / 1024.0;
            if (hm == 6) {
                float af = -2.0f * (float)M_PI * (float)k * 10.0f / 1024.0f;
                r512[k] = cosf(af); i512[k] = sinf(af);
            } else if (hm == 7) {
                double a = -2.0 * (double)k * 10.0 / 1024.0;
                r512[k] = (float)__cospi(a); i512[k] = (float)__sinpi(a);
            } else if (hm == 14) {
                float af = (float)k * (-2.0f * (float)M_PI * 10.0f / 1024.0f);
                r512[k] = cosf(af); i512[k] = sinf(af);
            } else {
                r512[k] = (float)cos(ang); i512[k] = (float)sin(ang);
            }
        }

        if (hm == 13) {
            h95[10] = 1.0f;
        } else if (hm == 8) {
            vDSP_DFT_SetupD invD = vDSP_DFT_zrop_CreateSetupD(NULL, 1024, vDSP_DFT_INVERSE);
            double rd[512], id[512], ord[512], oid[512], hd[1024];
            rd[0]=1.0; id[0]=1.0;
            for(int k=1;k<512;k++){ double a=-2.0*M_PI*k*10.0/1024.0; rd[k]=cos(a); id[k]=sin(a); }
            vDSP_DFT_ExecuteD(invD, rd, id, ord, oid);
            DSPDoubleSplitComplex OD={ord, oid};
            vDSP_ztocD(&OD, 1, (DSPDoubleComplex *)hd, 2, 512);
            for(int n=0;n<95;n++) h95[n] = (float)(hd[n] / 1024.0);
            vDSP_DFT_DestroySetupD(invD);
        } else if (hm == 9 || hm == 15) {
            DSPSplitComplex A = {r512, i512};
            vDSP_fft_zrip(fft1k, &A, 1, 10, kFFTDirection_Inverse);
            vDSP_ztoc(&A, 1, (DSPComplex *)h1k, 2, 512);
            float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            memcpy(h95, h1k, 95*4);
        } else if (hm == 10) {
            DSPSplitComplex A = {r512, i512}, O = {o512r, o512i};
            vDSP_fft_zrop(fft1k, &A, 1, &O, 1, 10, kFFTDirection_Inverse);
            vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
            float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            memcpy(h95, h1k, 95*4);
        } else {
            vDSP_DFT_Execute(hm == 4 ? inv1k_f : inv1k_n, r512, i512, o512r, o512i);
            if (hm == 11) {
                float sc = 1.0f / 1024.0f;
                vDSP_vsmul(o512r, 1, &sc, o512r, 1, 512);
                vDSP_vsmul(o512i, 1, &sc, o512i, 1, 512);
                DSPSplitComplex O = {o512r, o512i};
                vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
            } else {
                DSPSplitComplex O = {o512r, o512i};
                vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
                float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            }
            memcpy(h95, h1k, 95*4);
        }

        if (hm != 1 && hm != 13 && hm != 15) {
            if (hm == 2) {
                double s = 0; for (int n=0;n<95;n++) s += h95[n];
                float dc = (float)((1.0 - s)/95.0);
                for (int n=0;n<95;n++) h95[n] += dc;
            } else if (hm == 3) {
                float s = 0; vDSP_sve(h95, 1, &s, 95);
                float dc = (1.0f - s) * (1.0f / 95.0f);
                vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
            } else {
                float s = 0; vDSP_sve(h95, 1, &s, 95);
                float dc = (1.0f - s) / 95.0f;
                vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
            }
        }

        run_conv640(h95, 0,   outb1,  0, 0, 0);
        run_conv640(h95, 128, out0,   0, 0, 0);
        run_conv640(h95, 384, out256, 0, 0, 0);

        int ub1, u0t, u0z, u256; float mb1, m0t, m0z, m256;
        int eb1  = cnt_eq_range(blk1,   outb1,  0, 512, &ub1,  &mb1);
        int e0t  = cnt_eq_range(ref0,   out0,   0,  95, &u0t,  &m0t);
        int e0z  = cnt_eq_range(ref0,   out0,  95, 512, &u0z,  &m0z);
        int e256 = cnt_eq_range(ref256, out256, 0, 512, &u256, &m256);
        printf("  hm=%2d | blk1=%3d/512(u=%d,%.2e) | sh0[0:95]=%2d/95(u=%d,%.2e) sh0[95:]=%3d/417(u=%d) | sh256=%3d/512 | %s\n",
               hm, eb1, ub1, mb1, e0t, u0t, m0t, e0z, u0z, e256, hnames[hm]);

        if (hm == 0) {
            printf("    [DETAIL hm=0] h95[0..3]=%.9e %.9e %.9e %.9e, h95[10]=%.9f (err=%.2e)\n",
                   h95[0], h95[1], h95[2], h95[3], h95[10], h95[10]-1.0f);
            float s=0; vDSP_sve(h95, 1, &s, 95);
            printf("    [DETAIL hm=0] sum(h95)=%.9f, (1-s)=%.3e\n", s, 1.0f-s);
            int p=0;
            printf("    [DETAIL hm=0] First 15 diffs in blk1:\n");
            for (int i=0; i<512 && p<15; i++) {
                uint32_t ua, ub; memcpy(&ua, &blk1[i], 4); memcpy(&ub, &outb1[i], 4);
                if (ua != ub) {
                    int du = (int)ua - (int)ub;
                    printf("      i=%3d: oracle=%+.9e (0x%08x) ours=%+.9e (0x%08x) dU=%+d diff=%+.3e\n",
                           i, blk1[i], ua, outb1[i], ub, du, blk1[i]-outb1[i]);
                    p++;
                }
            }
            p=0;
            printf("    [DETAIL hm=0] First 10 diffs in sh0[0..94]:\n");
            for (int i=0; i<95 && p<10; i++) {
                uint32_t ua, ub; memcpy(&ua, &ref0[i], 4); memcpy(&ub, &out0[i], 4);
                if (ua != ub) {
                    int du = (int)ua - (int)ub;
                    printf("      i=%3d: oracle=%+.9e (0x%08x) ours=%+.9e (0x%08x) dU=%+d diff=%+.3e\n",
                           i, ref0[i], ua, out0[i], ub, du, ref0[i]-out0[i]);
                    p++;
                }
            }
            /* Also compare 0.5*blk1 vs mute_blk1 */
            int em = 0, um = 0; float mm = 0;
            float half_b1[512];
            for(int i=0;i<512;i++) half_b1[i] = 0.5f * blk1[i];
            em = cnt_eq_range(mute_blk1, half_b1, 0, 512, &um, &mm);
            printf("    [DETAIL] mute_blk1 vs 0.5*blk1: eq=%d/512 max_ulp=%d max_abs=%.3e\n", em, um, mm);
            for (int i=0, q=0; i<512 && q<8; i++) {
                uint32_t ua, ub; memcpy(&ua, &mute_blk1[i], 4); memcpy(&ub, &half_b1[i], 4);
                if (ua != ub) {
                    printf("      mute i=%3d: mute=%+.9e 0.5*mix0=%+.9e diff=%+.3e\n",
                           i, mute_blk1[i], half_b1[i], mute_blk1[i]-half_b1[i]);
                    q++;
                }
            }
        }
    }

    /* Also test conv640 setup_mode / dc_nyq_mode / scale_mode with hm=0! */
    printf("\n=== Conv640 micro-variants on hm=0 ===\n");
    float h1k[1024]={0}, h95[95]={0};
    r512[0]=1.0f; i512[0]=1.0f;
    for(int k=1;k<512;k++){ double a=-2.0*M_PI*k*10.0/1024.0; r512[k]=(float)cos(a); i512[k]=(float)sin(a); }
    vDSP_DFT_Execute(inv1k_n, r512, i512, o512r, o512i);
    DSPSplitComplex O={o512r,o512i}; vDSP_ztoc(&O,1,(DSPComplex*)h1k,2,512);
    float sc=1.0f/1024.0f; vDSP_vsmul(h1k,1,&sc,h1k,1,1024);
    memcpy(h95,h1k,95*4);
    float s=0; vDSP_sve(h95,1,&s,95); float dc=(1.0f-s)/95.0f; vDSP_vsadd(h95,1,&dc,h95,1,95);

    for (int sm = 0; sm < 6; sm++) {
        for (int dm = 0; dm < 3; dm++) {
            for (int st = 0; st < 2; st++) {
                run_conv640(h95, 0, outb1, st, dm, sm);
                run_conv640(h95, 128, out0, st, dm, sm);
                int ub1, u0; float mb1, m0;
                int eb1 = cnt_eq_range(blk1, outb1, 0, 512, &ub1, &mb1);
                int e0  = cnt_eq_range(ref0, out0,  0, 512, &u0,  &m0);
                if (eb1 >= 437 || e0 >= 250) {
                    printf("  scale=%d dc_nyq=%d setup_null=%d | blk1=%3d/512(u=%d,%.2e) sh0=%3d/512(u=%d,%.2e)\n",
                           sm, dm, st, eb1, ub1, mb1, e0, u0, m0);
                }
            }
        }
    }

    fflush(stdout);
    vDSP_destroy_fftsetup(fft1k);
    vDSP_DFT_DestroySetup(inv1k_f); vDSP_DFT_DestroySetup(inv1k_n); vDSP_DFT_DestroySetup(fwd1k);
    free(r512); free(i512); free(o512r); free(o512i); free(out0); free(out256); free(outb1);
}
"""

(SCRATCH / "step40.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step40.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep40.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep40.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.inspect_mix0.argtypes = [_fp]*4
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 12288
def get_clean(sh, ov=None):
    if ov is None:
        ov = [("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, 0.0)]
    for _ in range(5):
        imp = array.array("f", [0.0]) * (N * 2); imp[(10240 + sh) * 2] = 1.0
        L, R = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov), 2)
        if max(abs(v) for v in R[10240:11264]) == 0.0:
            return L
    raise RuntimeError("Failed to get clean Mix=0% run")

ref0   = array.array("f", get_clean(0)[10240:10752])
ref256 = array.array("f", get_clean(256)[10240:10752])
blk1   = array.array("f", get_clean(384)[10752:11264])
# MuteEffect=1 (param 8 = 1.0, Mix=50% default -> direct=0.5, wet=0.0!)
ov_mute = [("XTC", 8, 1.0), ("XTC", 13, 0.0)]
mute_blk1 = array.array("f", get_clean(384, ov=ov_mute)[10752:11264])

lib.inspect_mix0(ptr(ref0), ptr(ref256), ptr(blk1), ptr(mute_blk1))
