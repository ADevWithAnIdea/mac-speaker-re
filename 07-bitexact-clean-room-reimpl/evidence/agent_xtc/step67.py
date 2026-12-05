"""Step 67:
1. Plot exact dM[k] = M_oracle[k] - M_ours[k] across k=455..500 (where |W12| is huge -> 10^-9 precision!)
   for BOTH order=4 and order=1!
2. Test 16 exact Wikipedia/MATLAB float32 Tukey formulas on Stage A (delay=10) at alpha=1.0 & alpha=0.1988!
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

void plot_dM(const float *hB4, const float *hB1, const float *W12r, const float *W12i) {
    vDSP_DFT_SetupD fwdD = vDSP_DFT_zrop_CreateSetupD(NULL, 1024, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024]; DSPSplitComplex O = {o512r, o512i}; float sc = 1.0f / 1024.0f;
    double hr[512], hi[512], dHr[512], dHi[512];

    for (int oi = 0; oi < 2; oi++) {
        int ord = oi ? 1 : 4;
        const float *hB = oi ? hB1 : hB4;
        r512[0] = 0.0f;
        for (int k = 1; k < 512; k++) {
            double f = (double)k * 48000.0 / 1024.0;
            double M = (1.0 / (1.0 + pow(800.0 / f, ord))) * (1.0 / (1.0 + pow(f / 9000.0, ord)));
            r512[k] = (float)(M * (double)W12r[k]); i512[k] = (float)(M * (double)W12i[k]);
        }
        i512[0] = +hypotf(r512[511], i512[511]);
        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
        vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
        h1k[1023] = 0.0f;

        for (int n = 0; n < 512; n++) {
            hr[n] = (double)hB[2*n]   - (double)h1k[2*n];
            hi[n] = (double)hB[2*n+1] - (double)h1k[2*n+1];
        }
        vDSP_DFT_ExecuteD(fwdD, hr, hi, dHr, dHi);
        for (int k = 0; k < 512; k++) { dHr[k] *= 0.5; dHi[k] *= 0.5; }

        printf("=== dM[k] for order=%d on high-|W12| bins (|W12| > 5.0) ===\n", ord);
        for (int k = 1; k < 512; k++) {
            double wr = W12r[k], wi = W12i[k], den = wr*wr + wi*wi;
            if (den > 25.0) {
                double f = (double)k * 48000.0 / 1024.0;
                double M = (1.0 / (1.0 + pow(800.0 / f, ord))) * (1.0 / (1.0 + pow(f / 9000.0, ord)));
                double dmr = (dHr[k]*wr + dHi[k]*wi) / den;
                double dmi = (dHi[k]*wr - dHr[k]*wi) / den;
                printf("  k=%3d (f=%8.2f) |W|=%5.1f M=%.7f | dM=(%+.3e, im=%+.2e) rel=%+.3e\n",
                       k, f, sqrt(den), M, dmr, dmi, dmr/M);
            }
        }
    }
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

void sweep_tukey_exact(const float *W11r, const float *W11i, const float *ref1, const float *ref019) {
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

    printf("\n=== Sweep 12 exact Tukey formulas (alpha=1.0 AND alpha=0.1988) ===\n");
    const char *names[] = {
        "0: f32 0.5*(1 + cosf(2pi/a * (x - a/2))) [x=n/94.0f, right=mirror]",
        "1: f32 0.5*(1 + cosf(2pi/a * (x - a/2))) [x=n/94.0f, right=2pi/a*(x-1+a/2)]",
        "2: f32 0.5*(1 + cosf(2pi/a * (x - a/2))) [x=vramp(0,1/94.0f)]",
        "3: f64 0.5*(1 + cos(2pi/a * (x - a/2)))  [x=n/94.0, right=2pi/a*(x-1+a/2)]",
        "4: f32 0.5*(1 + cosf(pi*(2n/(a*94) - 1))) [right=pi*(2n/(a*94)-2/a+1)]",
        "5: f32 0.5f - 0.5f*cosf(2pi*n/(a*94)) [right=mirror]",
        "6: f32 0.5f + 0.5f*cosf(pi*(2n/(a*94) - 1)) [right=mirror]",
        "7: f32 0.5f * (1.0f + cosf(2*pi*(x/a - 0.5f))) [x=n/94.0f]",
        "8: f64 0.5 * (1.0 - cos(2*pi*n/(a*94))) [right=2pi*(94-n)/(a*94)]",
        "9: f32 0.5f*(1 - cosf(2*pi*n/(a*94))) using double cos -> float",
        "10: f32 x = (n - 47)/94 [centered!], 0.5*(1+cosf(...))",
        "11: f32 0.5f*(1 + cosf(pi*(n/per - 1))) [per=a*94/2, right=pi*((94-n)/per-1)]",
    };

    double alphas[2] = {1.0, 0.19882813096046448};
    const float *refs[2] = {ref1, ref019};
    for (int m = 0; m < 12; m++) {
        int eqs[2]; float mxs[2];
        for (int ai = 0; ai < 2; ai++) {
            double ad = alphas[ai]; float af = (float)ad;
            float w[95]; for (int n=0;n<95;n++) w[n] = 1.0f;
            float xs[95]; float x0=0.0f, dx=1.0f/94.0f; vDSP_vramp(&x0, &dx, xs, 1, 95);
            float per = af * 94.0f / 2.0f;
            double perd = ad * 94.0 / 2.0;
            for (int n = 0; n < 95; n++) {
                float xf = (m == 2) ? xs[n] : ((float)n / 94.0f);
                double xd = (double)n / 94.0;
                if (m == 0) {
                    if (xf < af*0.5f) w[n] = 0.5f*(1.0f + cosf((2.0f*(float)M_PI/af)*(xf - af*0.5f)));
                    else if (n > 94 - per) w[n] = w[94-n];
                } else if (m == 1 || m == 2) {
                    if (xf < af*0.5f) w[n] = 0.5f*(1.0f + cosf((2.0f*(float)M_PI/af)*(xf - af*0.5f)));
                    else if (xf > 1.0f - af*0.5f) w[n] = 0.5f*(1.0f + cosf((2.0f*(float)M_PI/af)*(xf - 1.0f + af*0.5f)));
                } else if (m == 3) {
                    if (xd < ad*0.5) w[n] = (float)(0.5*(1.0 + cos((2.0*M_PI/ad)*(xd - ad*0.5))));
                    else if (xd > 1.0 - ad*0.5) w[n] = (float)(0.5*(1.0 + cos((2.0*M_PI/ad)*(xd - 1.0 + ad*0.5))));
                } else if (m == 4) {
                    if ((float)n < per) w[n] = 0.5f*(1.0f + cosf((float)M_PI*(2.0f*(float)n/(af*94.0f) - 1.0f)));
                    else if ((float)n > 94.0f - per) w[n] = 0.5f*(1.0f + cosf((float)M_PI*(2.0f*(float)n/(af*94.0f) - 2.0f/af + 1.0f)));
                } else if (m == 5) {
                    if ((float)n < per) w[n] = 0.5f - 0.5f*cosf(2.0f*(float)M_PI*(float)n/(af*94.0f));
                    else if ((float)n > 94.0f - per) w[n] = w[94-n];
                } else if (m == 6) {
                    if ((float)n < per) w[n] = 0.5f + 0.5f*cosf((float)M_PI*(2.0f*(float)n/(af*94.0f) - 1.0f));
                    else if ((float)n > 94.0f - per) w[n] = w[94-n];
                } else if (m == 7) {
                    if (xf < af*0.5f) w[n] = 0.5f*(1.0f + cosf(2.0f*(float)M_PI*(xf/af - 0.5f)));
                    else if (xf > 1.0f - af*0.5f) w[n] = 0.5f*(1.0f + cosf(2.0f*(float)M_PI*((xf - 1.0f)/af + 0.5f)));
                } else if (m == 8) {
                    if ((double)n < perd) w[n] = (float)(0.5*(1.0 - cos(2.0*M_PI*(double)n/(ad*94.0))));
                    else if ((double)n > 94.0 - perd) w[n] = (float)(0.5*(1.0 - cos(2.0*M_PI*(94.0-(double)n)/(ad*94.0))));
                } else if (m == 9) {
                    if ((float)n < per) w[n] = 0.5f*(1.0f - (float)cos((double)(2.0f*(float)M_PI*(float)n/(af*94.0f))));
                    else if ((float)n > 94.0f - per) w[n] = w[94-n];
                } else if (m == 10) {
                    /* cos((n - 47) ...) */
                    float u = fabsf((float)n - 47.0f) - (1.0f - af)*47.0f;
                    if (u > 0.0f) w[n] = 0.5f*(1.0f + cosf((float)M_PI * u / (af * 47.0f)));
                } else if (m == 11) {
                    if ((float)n < per) w[n] = 0.5f*(1.0f + cosf((float)M_PI*((float)n/per - 1.0f)));
                    else if ((float)n > 94.0f - per) w[n] = 0.5f*(1.0f + cosf((float)M_PI*((94.0f-(float)n)/per - 1.0f)));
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
            eqs[ai] = eq; mxs[ai] = mx;
        }
        printf("  %-68s | a1=%3d(%.1e) a019=%3d(%.1e)\n", names[m], eqs[0], mxs[0], eqs[1], mxs[1]);
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step67.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step67.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep67.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep67.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.plot_dM.argtypes = [_fp]*4
lib.sweep_tukey_exact.argtypes = [_fp]*4
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
def stitch_1024_R(ov):
    h = array.array("f", [0.0]) * 1024
    read_start = 29 * 512 + 256
    for chunk in range(4):
        imp_pos = read_start - chunk * 256
        imp = array.array("f", [0.0]) * (N * 2); imp[imp_pos * 2] = 1.0
        _, R = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov), 2)
        h[chunk*256:(chunk+1)*256] = R[read_start:read_start+256]
    return h

hB4 = stitch_1024_R([("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)])
hB1 = stitch_1024_R([("XTC", 5, 1.0), ("XTC", 7, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)])
lib.plot_dM(ptr(hB4), ptr(hB1), ptr(W12r), ptr(W12i))

imp2 = array.array("f", [0.0]) * (N * 2); imp2[(29*512+256)*2] = 1.0
Lt1, _ = oracle.deinterleave(oracle.run_box("XTC", imp2, in_ch=2, block_size=512,
    overrides=[("XTC", 2, 1.0), ("XTC", 13, 1.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]), 2)
Lt019, _ = oracle.deinterleave(oracle.run_box("XTC", imp2, in_ch=2, block_size=512,
    overrides=[("XTC", 2, 1.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]), 2)
lib.sweep_tukey_exact(ptr(W11r), ptr(W11i),
                      ptr(array.array("f", Lt1[29*512:30*512])), ptr(array.array("f", Lt019[29*512:30*512])))
