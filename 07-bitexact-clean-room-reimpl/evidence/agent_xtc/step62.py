"""Step 62:
1. VERIFY dc = (sum(h1k[0..1023]) - sum(h_kept)) / ntaps (and sum_tail / ntaps) on Stage A gd=0% & gd=10.48%!!
2. Crack M[k] on Stage B noopt R (order=1 & order=4) by testing HP-only vs LP-only and dB/vDSP/etc. formulas!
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

static void convN_sh256(int Ndft, const float *h, int ntaps, float *out512) {
    int N2 = Ndft / 2;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, Ndft, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, Ndft, vDSP_DFT_INVERSE);
    float *tmp = a64(Ndft), *out = a64(Ndft);
    float *hr = a64(N2), *hi = a64(N2), *Hr = a64(N2), *Hi = a64(N2);
    float *xr = a64(N2), *xi = a64(N2), *Xr = a64(N2), *Xi = a64(N2);
    float *Yr = a64(N2), *Yi = a64(N2), *yr = a64(N2), *yi = a64(N2);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};
    float inv4N = 1.0f / (float)(4 * Ndft);
    memcpy(tmp + 512, h, ntaps * 4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);
    memset(tmp, 0, Ndft * 4); tmp[(Ndft - 512) + 256] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1);
    Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    memcpy(out512, out, 512 * 4);
    free(tmp); free(out); free(hr); free(hi); free(Hr); free(Hi);
    free(xr); free(xi); free(Xr); free(Xi); free(Yr); free(Yi); free(yr); free(yi);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}

static int cnt_eq(const float *ref, const float *out, float *mx) {
    int eq = 0; *mx = 0;
    for (int i = 193; i < 512; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &out[i], 4);
        if (ua == ub) eq++;
        float d = fabsf(ref[i] - out[i]); if (d > *mx) *mx = d;
    }
    return eq;
}

void verify_dc_formula(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                       const float *ref20L, const float *ref20R, const float *ref2L, const float *ref2R,
                       const float *ref2L_d10, const float *ref2R_d10) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float *ph_r = a64(512), *ph_i = a64(512);
    float h1k[1024], h[1024], out512[512];
    DSPSplitComplex O = {o512r, o512i};
    float sc = 1.0f / 1024.0f;

    const char *dnames[] = {
        "d0: (sve(h1k,1024) - sve(h,nt)) / nt",
        "d1: sve(h1k+nt, 1024-nt) / nt",
        "d2: (sum_loop(h1k,1024) - sum_loop(h,nt)) / nt",
        "d3: sum_loop(h1k+nt, 1024-nt) / nt",
        "d4: (sum_f64(h1k,1024) - sum_f64(h,nt)) / nt",
        "d5: (sve(h1k,1023) - sve(h,nt)) / nt",
        "d6: (sve(h1k,1024) - sve(h,nt)) * (1.0f/nt)",
    };

    printf("=== PART 1: Verify exact DC norm formula on Stage A gd=0%% (959 & 95 taps)! ===\n");
    for (int len_case = 0; len_case < 2; len_case++) {
        int ntaps = len_case ? 95 : 959;
        int ndft  = len_case ? 640 : 1536;
        for (int ch = 0; ch < 2; ch++) {
            const float *Wr = ch ? W12r : W11r;
            const float *Wi = ch ? W12i : W11i;
            const float *ref = len_case ? (ch ? ref2R : ref2L) : (ch ? ref20R : ref20L);
            float tgt = ch ? 0.0f : 1.0f;
            memcpy(r512, Wr, 512*4); memcpy(i512, Wi, 512*4);
            r512[0] = tgt; i512[0] = (ch ? +1.0f : -1.0f) * hypotf(Wr[511], Wi[511]);
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
            vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);

            float sf_sve=0, sk_sve=0, st_sve=0, sf1023=0;
            vDSP_sve(h1k, 1, &sf_sve, 1024);
            vDSP_sve(h1k, 1, &sf1023, 1023);
            vDSP_sve(h1k, 1, &sk_sve, ntaps);
            vDSP_sve(h1k + ntaps, 1, &st_sve, 1024 - ntaps);
            float sf_lp=0, sk_lp=0, st_lp=0;
            for (int n=0;n<1024;n++) sf_lp += h1k[n];
            for (int n=0;n<ntaps;n++) sk_lp += h1k[n];
            for (int n=ntaps;n<1024;n++) st_lp += h1k[n];
            double sf_64=0, sk_64=0;
            for (int n=0;n<1024;n++) sf_64 += h1k[n];
            for (int n=0;n<ntaps;n++) sk_64 += h1k[n];
            printf("  [ntaps=%3d %s] sf_sve=%.9f (sf_sve-tgt=%+.3e) sf_64-tgt=%+.3e\n",
                   ntaps, ch?"R":"L", sf_sve, sf_sve-tgt, sf_64-tgt);

            float dcs[7] = {
                (sf_sve - sk_sve) / (float)ntaps,
                st_sve / (float)ntaps,
                (sf_lp - sk_lp) / (float)ntaps,
                st_lp / (float)ntaps,
                (float)((sf_64 - sk_64) / (double)ntaps),
                (sf1023 - sk_sve) / (float)ntaps,
                (sf_sve - sk_sve) * (1.0f / (float)ntaps),
            };
            for (int d = 0; d < 7; d++) {
                memcpy(h, h1k, ntaps*4);
                vDSP_vsadd(h, 1, &dcs[d], h, 1, ntaps);
                convN_sh256(ndft, h, ntaps, out512);
                float mx; int eq = cnt_eq(ref, out512, &mx);
                if (eq >= 200 || d < 2)
                    printf("    %-46s | dc=%+.9f eq=%3d/319 mx=%.2e\n", dnames[d], dcs[d], eq, mx);
            }
        }
    }

    printf("\n=== PART 2: Test Stage A delay=10 with exact DC norm! ===\n");
    ph_r[0] = 1.0f; ph_i[0] = 1.0f;
    for (int k = 1; k < 512; k++) {
        double ang = -2.0 * M_PI * (double)k * 10.0 / 1024.0;
        ph_r[k] = (float)cos(ang); ph_i[k] = (float)sin(ang);
    }
    for (int ch = 0; ch < 2; ch++) {
        const float *Wr = ch ? W12r : W11r;
        const float *Wi = ch ? W12i : W11i;
        const float *ref = ch ? ref2R_d10 : ref2L_d10;
        float tgt = ch ? 0.0f : 1.0f;
        /* Test 4 phase-mul orders with (sf_sve - sk_sve)/95 AND (sf_lp - sk_lp)/95! */
        const char *pnames[] = {"zvmul(W,ph)", "zvmul(ph,W)", "f64 W*ph -> f32", "scalar fmaf", "scalar no-fma"};
        for (int pm = 0; pm < 5; pm++) {
            if (pm == 0 || pm == 1) {
                DSPSplitComplex A={(float*)Wr,(float*)Wi}, B={ph_r,ph_i}, C={r512,i512};
                if (pm == 0) vDSP_zvmul(&A, 1, &B, 1, &C, 1, 512, 1);
                else vDSP_zvmul(&B, 1, &A, 1, &C, 1, 512, 1);
            } else if (pm == 2) {
                for (int k = 1; k < 512; k++) {
                    double ang = -2.0 * M_PI * k * 10.0 / 1024.0;
                    double c = cos(ang), s = sin(ang);
                    r512[k] = (float)((double)Wr[k]*c - (double)Wi[k]*s);
                    i512[k] = (float)((double)Wr[k]*s + (double)Wi[k]*c);
                }
            } else if (pm == 3) {
                for (int k = 1; k < 512; k++) {
                    r512[k] = fmaf(Wr[k], ph_r[k], -(Wi[k]*ph_i[k]));
                    i512[k] = fmaf(Wr[k], ph_i[k], Wi[k]*ph_r[k]);
                }
            } else if (pm == 4) {
                for (int k = 1; k < 512; k++) {
                    volatile float a=Wr[k]*ph_r[k], b=Wi[k]*ph_i[k], c=Wr[k]*ph_i[k], d=Wi[k]*ph_r[k];
                    r512[k] = a - b; i512[k] = c + d;
                }
            }
            r512[0] = tgt;
            i512[0] = (i512[511] < 0.0f ? -1.0f : +1.0f) * hypotf(Wr[511], Wi[511]);
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
            vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);

            for (int dm = 0; dm < 2; dm++) {
                float sf=0, sk=0;
                if (dm == 0) { vDSP_sve(h1k, 1, &sf, 1024); vDSP_sve(h1k, 1, &sk, 95); }
                else { for(int n=0;n<1024;n++) sf+=h1k[n]; for(int n=0;n<95;n++) sk+=h1k[n]; }
                float dc = (sf - sk) / 95.0f;
                memcpy(h, h1k, 95*4); vDSP_vsadd(h, 1, &dc, h, 1, 95);
                convN_sh256(640, h, 95, out512);
                float mx; int eq = cnt_eq(ref, out512, &mx);
                printf("  %s d=10 %-16s %s | eq=%3d/319 mx=%.2e\n", ch?"R":"L", pnames[pm], dm?"loop":"sve ", eq, mx);
            }
        }
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step62.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step62.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep62.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep62.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.verify_dc_formula.argtypes = [_fp]*10
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
pos = 29 * 512 + 256
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0

L20, R20 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 12, 20.0)]), 2)
L2, R2 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]), 2)
L2_10, R2_10 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]), 2)

lib.verify_dc_formula(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                      ptr(array.array("f", L20[29*512:30*512])), ptr(array.array("f", R20[29*512:30*512])),
                      ptr(array.array("f", L2[29*512:30*512])), ptr(array.array("f", R2[29*512:30*512])),
                      ptr(array.array("f", L2_10[29*512:30*512])), ptr(array.array("f", R2_10[29*512:30*512])))
