"""Step 65:
1. Read ALL 1024 taps of Stage B noopt R (with ZERO crossfade using block_size=4096, pos=5120!!),
   take 1024-pt FFT, divide by W12[k], and PRINT exact M_oracle[k] vs M_ours[k] bin-by-bin!!
2. Sweep 12 Tukey window implementations on Stage A + Tukey=0.1988 to hit 319/319 (0 ULP)!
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

void xray_M(const float *hR_1024, const float *hR_noX_1024, const float *W12r, const float *W12i) {
    /* First verify hR_noX_1024 has ZERO crossfade by checking tap 1022 vs 1023 and FFT vs W12! */
    vDSP_DFT_SetupD fwdD = vDSP_DFT_zrop_CreateSetupD(NULL, 1024, vDSP_DFT_FORWARD);
    double hr[512], hi[512], Hr[512], Hi[512], Hr0[512], Hi0[512];

    for (int n = 0; n < 512; n++) { hr[n] = hR_noX_1024[2*n]; hi[n] = hR_noX_1024[2*n+1]; }
    vDSP_DFT_ExecuteD(fwdD, hr, hi, Hr0, Hi0);
    for (int k = 0; k < 512; k++) { Hr0[k] *= 0.5; Hi0[k] *= 0.5; }
    printf("=== Sanity check: BypassXover=1 noopt at bs=4096 pos=5120 ===\n");
    printf("  tap 1022=%.6f tap 1023=%.3e | H0[10]=(%.6f,%.6f) W12[10]=(%.6f,%.6f)\n",
           hR_noX_1024[1022], hR_noX_1024[1023], Hr0[10], Hi0[10], W12r[10], W12i[10]);

    for (int n = 0; n < 512; n++) { hr[n] = hR_1024[2*n]; hi[n] = hR_1024[2*n+1]; }
    vDSP_DFT_ExecuteD(fwdD, hr, hi, Hr, Hi);
    for (int k = 0; k < 512; k++) { Hr[k] *= 0.5; Hi[k] *= 0.5; }

    printf("\n=== X-RAY M_oracle[k] = H_B[k] / H_A[k] vs M_ours[k] ===\n");
    double max_err = 0; int max_k = 0;
    for (int k = 1; k < 512; k++) {
        double f = (double)k * 48000.0 / 1024.0;
        double M_ours = (1.0 / (1.0 + pow(800.0 / f, 4.0))) * (1.0 / (1.0 + pow(f / 9000.0, 4.0)));
        /* Use complex ratio H_B / W12 (weighted by |W12|^2) */
        double wr = W12r[k], wi = W12i[k];
        double den = wr*wr + wi*wi;
        double mr = (Hr[k]*wr + Hi[k]*wi) / den;
        double mi = (Hi[k]*wr - Hr[k]*wi) / den;
        double dm = mr - M_ours;
        if (fabs(dm) > max_err && den > 1e-4) { max_err = fabs(dm); max_k = k; }
        if (k <= 25 || k == 50 || k == 100 || k == 192 || k == 256 || k == 465 || k == 488 || k >= 505) {
            printf("  k=%3d (f=%8.2f): M_or=%+.9f (im=%+.2e) M_ours=%+.9f diff=%+.3e rel=%+.3e |W|=%.2f\n",
                   k, f, mr, mi, M_ours, dm, dm/(M_ours+1e-30), sqrt(den));
        }
    }
    printf("  MAX |M_or - M_ours| = %.3e at k=%d (f=%.2f Hz)\n", max_err, max_k, max_k*48000.0/1024.0);
    fflush(stdout);
    vDSP_DFT_DestroySetupD(fwdD);
}

static void conv640_sh256(const float *h95, float *out512) {
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, 640, vDSP_DFT_INVERSE);
    float *tmp = a64(640), *out = a64(640);
    float *hr = a64(320), *hi = a64(320), *Hr = a64(320), *Hi = a64(320);
    float *xr = a64(320), *xi = a64(320), *Xr = a64(320), *Xi = a64(320);
    float *Yr = a64(320), *Yi = a64(320), *yr = a64(320), *yi = a64(320);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};
    float inv4N = 1.0f / 2560.0f;
    memcpy(tmp + 512, h95, 95 * 4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, 320); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, 320);
    memset(tmp, 0, 640 * 4); tmp[384] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1);
    Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, 320);
    memcpy(out512, out, 512 * 4);
    free(tmp); free(out); free(hr); free(hi); free(Hr); free(Hi);
    free(xr); free(xi); free(Xr); free(Xi); free(Yr); free(Yi); free(yr); free(yi);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}

void crack_tukey(const float *W11r, const float *W11i, const float *ref_tukL) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float *ph_r = a64(512), *ph_i = a64(512);
    float h1k[1024], h95[95], out512[512];
    DSPSplitComplex O = {o512r, o512i};
    float sc = 1.0f / 1024.0f;

    ph_r[0] = 1.0f; ph_i[0] = 1.0f;
    for (int k = 1; k < 512; k++) {
        double ang = -2.0 * M_PI * (double)k * 10.0 / 1024.0;
        ph_r[k] = (float)cos(ang); ph_i[k] = (float)sin(ang);
    }
    DSPSplitComplex A={(float*)W11r,(float*)W11i}, B={ph_r,ph_i}, C={r512,i512};
    vDSP_zvmul(&A, 1, &B, 1, &C, 1, 512, 1);
    r512[0] = 1.0f; i512[0] = -hypotf(W11r[511], W11i[511]);
    vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
    vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
    vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
    float sf = 0; vDSP_sve(h1k, 1, &sf, 1024);

    printf("\n=== Crack Tukey=0.19882813 (Stage A delay=10 L) ===\n");
    double alpha = 0.19882813096046448;
    float af = (float)alpha;
    const char *names[] = {
        "0: f64 0.5*(1-cos(pi*n/per)), sve",
        "1: f64 sin(pi*n/(2*per))^2",
        "2: f32 sinf(pi*n/(2*per))^2",
        "3: f64 0.5*(1-cos(2*pi*n/(alpha*94)))",
        "4: f32 0.5f*(1-cosf(2*pi*n/(af*94)))",
        "5: f64 0.5+0.5*cos(pi*(2*n/(alpha*94)-1))",
        "6: f32 0.5f+0.5f*cosf(pi*(2*n/(af*94)-1))",
        "7: f64 w, applied in f64 (float)((double)h1k[n]*w[n])",
        "8: f64 w, DC norm = (1.0f - sk)/95 [NOT sf!]",
        "9: f64 w, DC norm = (sf - sk)/sum(w) * w[n]?",
        "10: f64 w, per = floor(alpha*94/2) = 9 (int!)",
        "11: f64 w, per = round(alpha*94/2) = 9 (int!)",
        "12: f64 w, vvcosf",
        "13: f64 w, DC norm BEFORE Tukey?! (test!)",
    };
    for (int m = 0; m < 14; m++) {
        float w[95]; double wd[95];
        for (int n = 0; n < 95; n++) { w[n] = 1.0f; wd[n] = 1.0; }
        double per = (m == 10 || m == 11) ? 9.0 : (alpha * 94.0 / 2.0);
        float perf = af * 94.0f / 2.0f;
        for (int n = 0; n < 95; n++) {
            double nn = (n < per) ? (double)n : (n > 94.0 - per ? (94.0 - (double)n) : -1.0);
            if (nn >= 0.0) {
                if (m == 1) wd[n] = pow(sin(M_PI * nn / (2.0 * per)), 2.0);
                else if (m == 2) { float s = sinf((float)M_PI * (float)nn / (2.0f * perf)); wd[n] = s*s; }
                else if (m == 3) wd[n] = 0.5 * (1.0 - cos(2.0 * M_PI * nn / (alpha * 94.0)));
                else if (m == 4) wd[n] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)nn / (af * 94.0f)));
                else if (m == 5) wd[n] = 0.5 + 0.5 * cos(M_PI * (2.0 * nn / (alpha * 94.0) - 1.0));
                else if (m == 6) wd[n] = 0.5f + 0.5f * cosf((float)M_PI * (2.0f * (float)nn / (af * 94.0f) - 1.0f));
                else wd[n] = 0.5 * (1.0 - cos(M_PI * nn / per));
                w[n] = (float)wd[n];
            }
        }
        if (m == 12) {
            float angs[10], cs[10]; int n10 = 10;
            for (int n=0;n<10;n++) angs[n] = (float)(M_PI * n / per);
            vvcosf(cs, angs, &n10);
            for (int n=0;n<10;n++) { w[n] = 0.5f*(1.0f - cs[n]); w[94-n] = w[n]; }
        }
        if (m == 7) {
            for (int n=0;n<95;n++) h95[n] = (float)((double)h1k[n] * wd[n]);
        } else if (m == 13) {
            memcpy(h95, h1k, 95*4);
            float sk=0; vDSP_sve(h95,1,&sk,95); float dc=(sf-sk)/95.0f; vDSP_vsadd(h95,1,&dc,h95,1,95);
            vDSP_vmul(h95, 1, w, 1, h95, 1, 95);
        } else {
            vDSP_vmul(h1k, 1, w, 1, h95, 1, 95);
        }
        if (m != 13) {
            float sk = 0; vDSP_sve(h95, 1, &sk, 95);
            float dc = (m == 8) ? ((1.0f - sk) / 95.0f) : ((sf - sk) / 95.0f);
            if (m == 9) {
                float sw = 0; vDSP_sve(w, 1, &sw, 95);
                for (int n=0;n<95;n++) h95[n] += ((sf - sk) / sw) * w[n];
            } else {
                vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
            }
        }
        conv640_sh256(h95, out512);
        int eq = 0; float mx = 0;
        for (int i = 193; i < 512; i++) {
            uint32_t ua, ub; memcpy(&ua,&ref_tukL[i],4); memcpy(&ub,&out512[i],4);
            if (ua == ub) eq++;
            float d = fabsf(ref_tukL[i]-out512[i]); if (d > mx) mx = d;
        }
        printf("  %-52s | eq=%3d/319 mx=%.2e\n", names[m], eq, mx);
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step65.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step65.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep65.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep65.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.xray_M.argtypes = [_fp]*4
lib.crack_tukey.argtypes = [_fp]*3
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

# 1. Read ALL 1024 taps of Stage B noopt R using bs=4096, pos=5120 (ZERO crossfade in 4801..8191!)
# Wait: check if CF2 starts at ceil(4800/4096)*4096 = 8192! So 5120..6144 is between CF1(0..4800) and CF2(8192..12992)!!
N = 16384
pos = 5120
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0
_, RB_4k = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=4096,
    overrides=[("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)
_, RA_4k = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=4096,
    overrides=[("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)

lib.xray_M(ptr(array.array("f", RB_4k[pos:pos+1024])), ptr(array.array("f", RA_4k[pos:pos+1024])),
           ptr(W12r), ptr(W12i))

# 2. Tukey check (bs=512, blk 29 sh=256)
imp2 = array.array("f", [0.0]) * (N * 2); imp2[(29*512+256)*2] = 1.0
Ltuk, _ = oracle.deinterleave(oracle.run_box("XTC", imp2, in_ch=2, block_size=512,
    overrides=[("XTC", 2, 1.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]), 2)
lib.crack_tukey(ptr(W11r), ptr(W11i), ptr(array.array("f", Ltuk[29*512:30*512])))
