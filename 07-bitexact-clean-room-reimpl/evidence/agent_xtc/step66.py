"""Step 66:
1. 4-run clean stitch (ALL reads from blk 29 [256..511] = ZERO CF!) of ALL 1024 taps of Stage B noopt R!
   X-RAY M_oracle[k] vs M_ours[k] bin-by-bin to find the EXACT 0-ULP crossover formula!
2. Test Stage A (delay=10) + Tukey = 1.0 (pure Hann, per=47!) to crack Tukey to 319/319 (0 ULP)!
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

void xray_M_clean(const float *hB_1024, const float *hA_1024, const float *W12r, const float *W12i) {
    vDSP_DFT_SetupD fwdD = vDSP_DFT_zrop_CreateSetupD(NULL, 1024, vDSP_DFT_FORWARD);
    double hr[512], hi[512], HrA[512], HiA[512], HrB[512], HiB[512];

    for (int n = 0; n < 512; n++) { hr[n] = hA_1024[2*n]; hi[n] = hA_1024[2*n+1]; }
    vDSP_DFT_ExecuteD(fwdD, hr, hi, HrA, HiA);
    for (int k = 0; k < 512; k++) { HrA[k] *= 0.5; HiA[k] *= 0.5; }

    for (int n = 0; n < 512; n++) { hr[n] = hB_1024[2*n]; hi[n] = hB_1024[2*n+1]; }
    vDSP_DFT_ExecuteD(fwdD, hr, hi, HrB, HiB);
    for (int k = 0; k < 512; k++) { HrB[k] *= 0.5; HiB[k] *= 0.5; }

    /* Note: tap 1023 was truncated to 0 in Conv1536 (1023 taps), so compare H_B to FFT(inv1k(M*W12)[0..1022])!
     * Wait: even simpler! Subtract hA_1024[1023] effect? No, hB_1024[1023] is already 0, AND we can compute
     * our exact hB_ours[0..1022] and take FFT(hB_1024 - hB_ours) directly!! That cancels the tap-1023 truncation 100%! */
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024];
    DSPSplitComplex O = {o512r, o512i};
    r512[0] = 0.0f;
    for (int k = 1; k < 512; k++) {
        double f = (double)k * 48000.0 / 1024.0;
        double M = (1.0 / (1.0 + pow(800.0 / f, 4.0))) * (1.0 / (1.0 + pow(f / 9000.0, 4.0)));
        r512[k] = (float)(M * (double)W12r[k]);
        i512[k] = (float)(M * (double)W12i[k]);
    }
    i512[0] = +hypotf(r512[511], i512[511]);
    vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
    vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
    float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
    h1k[1023] = 0.0f;

    /* Take 1024-pt FFT of (hB_1024 - h1k) to see EXACT delta_H[k] = delta_M[k] * W12[k]!! */
    double dHr[512], dHi[512];
    for (int n = 0; n < 512; n++) {
        hr[n] = (double)hB_1024[2*n]   - (double)h1k[2*n];
        hi[n] = (double)hB_1024[2*n+1] - (double)h1k[2*n+1];
    }
    vDSP_DFT_ExecuteD(fwdD, hr, hi, dHr, dHi);
    for (int k = 0; k < 512; k++) { dHr[k] *= 0.5; dHi[k] *= 0.5; }

    printf("=== X-RAY delta_M[k] = (H_oracle[k] - H_ours[k]) / W12[k] (CLEAN 1024-tap stitch!) ===\n");
    printf("  Sanity Stage A tap 1022=%.6f tap 1023=%.3e | Stage B tap 1022=%.6f tap 1023=%.3e\n",
           hA_1024[1022], hA_1024[1023], hB_1024[1022], hB_1024[1023]);
    printf("  DC  dH[0]  = %+.3e\n", dHr[0]);
    printf("  Nyq dH[512]= %+.3e\n", dHi[0]);
    int n_big = 0;
    for (int k = 1; k < 512; k++) {
        double wr = W12r[k], wi = W12i[k];
        double den = wr*wr + wi*wi;
        double dmr = (dHr[k]*wr + dHi[k]*wi) / den;
        double dmi = (dHi[k]*wr - dHr[k]*wi) / den;
        double eH = hypot(dHr[k], dHi[k]);
        double f = (double)k * 48000.0 / 1024.0;
        double M = (1.0 / (1.0 + pow(800.0 / f, 4.0))) * (1.0 / (1.0 + pow(f / 9000.0, 4.0)));
        if (eH > 4e-6 || k <= 12 || k == 17 || k == 18 || k == 192 || k == 465 || k == 488 || k == 511) {
            if (eH > 4e-6) n_big++;
            printf("  k=%3d (f=%8.2f) M=%.7f |W|=%.2f | dH=(%+.2e,%+.2e) | dM=(%+.3e, im=%+.2e) rel=%+.2e\n",
                   k, f, M, sqrt(den), dHr[k], dHi[k], dmr, dmi, dmr/(M+1e-30));
        }
    }
    printf("  Total bins with |dH| > 4e-6: %d / 511\n", n_big);
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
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

void crack_hann_tukey(const float *W11r, const float *W11i, const float *ref_tuk1, const float *ref_tuk05) {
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

    printf("\n=== Crack Tukey = 1.0 (Hann) and Tukey = 0.5 (Stage A delay=10 L) ===\n");
    double alphas[2] = {1.0, 0.5};
    const float *refs[2] = {ref_tuk1, ref_tuk05};
    const char *names[] = {
        "0: f64 0.5*(1 - cos(pi*n/per))",
        "1: f32 0.5f*(1 - cosf(pi*n/per))",
        "2: f32 0.5f*(1 + cosf(pi*(2n/(a*94)-1)))",
        "3: f64 0.5*(1 + cos(pi*(2n/(a*94)-1)))",
        "4: vDSP_hann_window (DENORM, full 95) [for alpha=1]",
        "5: f32 vDSP_hann_window of len 2*per [test]",
        "6: f64 w, applied with vDSP_vmul + dc=(sf-sk)/95",
        "7: f64 w, applied with scalar f64 h*w -> f32",
    };
    for (int ai = 0; ai < 2; ai++) {
        double alpha = alphas[ai];
        double per = alpha * 94.0 / 2.0;
        printf("--- alpha = %.1f (per = %.2f) ---\n", alpha, per);
        for (int m = 0; m < 6; m++) {
            float w[95]; for (int n=0;n<95;n++) w[n] = 1.0f;
            if (m == 4 && ai == 0) {
                vDSP_hann_window(w, 95, vDSP_HANN_DENORM);
            } else if (m == 5) {
                /* Check 0.5f * (1.0f - cosf(2*pi*n/(94*a))) with M_PIf */
                float af = (float)alpha;
                float perf = af * 94.0f / 2.0f;
                for (int n=0;n<95;n++) {
                    if (n < perf) w[n] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)n / (af * 94.0f)));
                    else if (n > 94.0f - perf) w[n] = w[94 - n];
                }
            } else {
                for (int n = 0; n < 95; n++) {
                    double nn = (n < per) ? (double)n : (n > 94.0 - per ? (94.0 - (double)n) : -1.0);
                    if (nn >= 0.0) {
                        if (m == 0) w[n] = (float)(0.5 * (1.0 - cos(M_PI * nn / per)));
                        else if (m == 1) w[n] = 0.5f * (1.0f - cosf((float)M_PI * (float)nn / (float)per));
                        else if (m == 2) w[n] = 0.5f * (1.0f + cosf((float)M_PI * (2.0f*(float)nn/((float)alpha*94.0f) - 1.0f)));
                        else if (m == 3) w[n] = (float)(0.5 * (1.0 + cos(M_PI * (2.0*nn/(alpha*94.0) - 1.0))));
                    }
                }
            }
            vDSP_vmul(h1k, 1, w, 1, h95, 1, 95);
            float sk = 0; vDSP_sve(h95, 1, &sk, 95);
            float dc = (sf - sk) / 95.0f;
            vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
            conv640_sh256(h95, out512);
            int eq = 0; float mx = 0;
            for (int i = 193; i < 512; i++) {
                uint32_t ua, ub; memcpy(&ua,&refs[ai][i],4); memcpy(&ub,&out512[i],4);
                if (ua == ub) eq++;
                float d = fabsf(refs[ai][i]-out512[i]); if (d > mx) mx = d;
            }
            printf("  %-52s | eq=%3d/319 mx=%.2e\n", names[m], eq, mx);
        }
        /* Print first 5 tap diffs for m=0 on alpha=1.0! */
        if (ai == 0) {
            float w[95]; for (int n=0;n<95;n++) w[n] = (float)(0.5*(1.0 - cos(M_PI*n/47.0)));
            vDSP_vmul(h1k, 1, w, 1, h95, 1, 95);
            float sk = 0; vDSP_sve(h95, 1, &sk, 95);
            float dc = (sf - sk) / 95.0f; vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
            conv640_sh256(h95, out512);
            for (int n = 0; n < 12; n++)
                printf("    alpha=1 tap %2d: or=%+.9f our=%+.9f diff=%+.3e\n", n, refs[0][256+n], out512[256+n], refs[0][256+n]-out512[256+n]);
        }
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step66.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step66.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep66.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep66.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.xray_M_clean.argtypes = [_fp]*4
lib.crack_hann_tukey.argtypes = [_fp]*4
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
def stitch_1024_R(ov):
    h = array.array("f", [0.0]) * 1024
    # Read blk 29 [256..511] (frames 15104..15359) for impulse at 15104 - k*256!
    read_start = 29 * 512 + 256
    for chunk in range(4):
        imp_pos = read_start - chunk * 256
        imp = array.array("f", [0.0]) * (N * 2); imp[imp_pos * 2] = 1.0
        _, R = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov), 2)
        h[chunk*256:(chunk+1)*256] = R[read_start:read_start+256]
    return h

ovB = [("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]
ovA = [("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]
hB = stitch_1024_R(ovB)
hA = stitch_1024_R(ovA)
lib.xray_M_clean(ptr(hB), ptr(hA), ptr(W12r), ptr(W12i))

imp2 = array.array("f", [0.0]) * (N * 2); imp2[(29*512+256)*2] = 1.0
Lt1, _ = oracle.deinterleave(oracle.run_box("XTC", imp2, in_ch=2, block_size=512,
    overrides=[("XTC", 2, 1.0), ("XTC", 13, 1.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]), 2)
Lt05, _ = oracle.deinterleave(oracle.run_box("XTC", imp2, in_ch=2, block_size=512,
    overrides=[("XTC", 2, 1.0), ("XTC", 13, 0.5), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]), 2)
lib.crack_hann_tukey(ptr(W11r), ptr(W11i),
                     ptr(array.array("f", Lt1[29*512:30*512])), ptr(array.array("f", Lt05[29*512:30*512])))
