"""Step 64:
1. Inspect ref_tuk - ours on Stage A + Tukey=0.1988 (n=0..15, 45..55, 80..94) to see EXACT Tukey weights w[0..9]!
2. Test Polar/Rect (and f32/f64/vDSP_polar/vDSP_rect) on Stage B noopt R (order=1 & order=4)!!
   AND test HP=20Hz/LP=22000Hz (near M=1!) on Stage B noopt R to see if error is in M or in how M is applied to W!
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

void probe_both(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                const float *ref_tukL, const float *ref_tukR,
                const float *refBR_o4, const float *refBR_wide) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float *ph_r = a64(512), *ph_i = a64(512);
    float h1k[1024], h95[95], out512[512];
    DSPSplitComplex O = {o512r, o512i};
    float sc = 1.0f / 1024.0f;

    /* === 1. Inspect Tukey=0.1988 diffs tap-by-tap! === */
    printf("=== 1. Inspect Stage A (delay=10) + Tukey=0.1988 tap-by-tap ===\n");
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

    double alpha = 0.19882813096046448;
    double per = alpha * 94.0 / 2.0;
    float w[95];
    for (int n = 0; n < 95; n++) {
        if (n < per) w[n] = (float)(0.5 * (1.0 - cos(M_PI * n / per)));
        else if (n > 94.0 - per) w[n] = (float)(0.5 * (1.0 - cos(M_PI * (94.0 - n) / per)));
        else w[n] = 1.0f;
    }
    vDSP_vmul(h1k, 1, w, 1, h95, 1, 95);
    float sk = 0; vDSP_sve(h95, 1, &sk, 95);
    float dc = (sf - sk) / 95.0f;
    vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
    convN_sh256(640, h95, 95, out512);

    printf("  per = %.12f\n", per);
    for (int n = 0; n < 15; n++) {
        printf("  L tap %2d (w=%.7f): oracle=%+.9f ours=%+.9f diff=%+.3e\n", n, w[n], ref_tukL[256+n], out512[256+n], ref_tukL[256+n]-out512[256+n]);
    }
    for (int n = 83; n < 95; n++) {
        printf("  L tap %2d (w=%.7f): oracle=%+.9f ours=%+.9f diff=%+.3e\n", n, w[n], ref_tukL[256+n], out512[256+n], ref_tukL[256+n]-out512[256+n]);
    }
    /* WAIT A SECOND! Check if Tukey is applied with vDSP_hann_window / vDSP_blkman_window / cos(2*pi*n/(M-1)/alpha)
     * OR check dc_sweep on Tukey!! */
    int best_eq = -1, best_u = 0; float best_mx = 1e9;
    for (int u = -30; u <= 30; u++) {
        float dct = dc; uint32_t ui; memcpy(&ui,&dct,4); ui = (uint32_t)((int32_t)ui + (dct<0?-u:u)); memcpy(&dct,&ui,4);
        vDSP_vmul(h1k, 1, w, 1, h95, 1, 95);
        vDSP_vsadd(h95, 1, &dct, h95, 1, 95);
        convN_sh256(640, h95, 95, out512);
        float mx; int eq = cnt_eq(ref_tukL, out512, &mx);
        if (eq > best_eq) { best_eq = eq; best_u = u; best_mx = mx; }
    }
    printf("  Tukey L dc ULP sweep: best_u=%+d -> eq=%d/319 mx=%.2e\n", best_u, best_eq, best_mx);

    /* === 2. Check Stage B noopt R: wide (HP=20Hz o=10, LP=22000Hz o=10, so M~1.000 everywhere!) === */
    printf("\n=== 2. Stage B noopt R with WIDE Xover (HP=20Hz o=10, LP=22000Hz o=10) ===\n");
    for (int m = 0; m < 4; m++) {
        r512[0] = 0.0f;
        for (int k = 1; k < 512; k++) {
            double fd = (double)k * 48000.0 / 1024.0;
            double hp = 1.0 / (1.0 + pow(20.0 / fd, 10.0));
            double lp = 1.0 / (1.0 + pow(fd / 22000.0, 10.0));
            double M = hp * lp;
            if (m == 0) {
                r512[k] = (float)(M * (double)W12r[k]); i512[k] = (float)(M * (double)W12i[k]);
            } else if (m == 1) {
                float Mf = (float)M;
                r512[k] = Mf * W12r[k]; i512[k] = Mf * W12i[k];
            } else if (m == 2) {
                /* Polar round-trip f64 -> f32! */
                double mag = hypot((double)W12r[k], (double)W12i[k]) * M;
                double ang = atan2((double)W12i[k], (double)W12r[k]);
                r512[k] = (float)(mag * cos(ang)); i512[k] = (float)(mag * sin(ang));
            } else if (m == 3) {
                /* Polar round-trip f32 (vDSP_polar/rect)! */
                float inter[2] = {W12r[k], W12i[k]}, pol[2], rec[2];
                vDSP_polar(inter, 2, pol, 2, 1);
                pol[0] *= (float)M;
                vDSP_rect(pol, 2, rec, 2, 1);
                r512[k] = rec[0]; i512[k] = rec[1];
            }
        }
        i512[0] = +hypotf(r512[511], i512[511]);
        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
        vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
        convN_sh256(1536, h1k, 1023, out512);
        float mx; int eq = cnt_eq(refBR_wide, out512, &mx);
        printf("  WIDE m=%d | eq=%3d/319 mx=%.2e\n", m, eq, mx);
    }

    /* Check polar round-trip on normal Stage B noopt R (800/4, 9000/4) too! */
    printf("\n=== 3. Polar / complex crossover checks on normal Stage B noopt R (800/4, 9000/4) ===\n");
    for (int m = 0; m < 4; m++) {
        r512[0] = 0.0f;
        for (int k = 1; k < 512; k++) {
            double fd = (double)k * 48000.0 / 1024.0;
            double M = (1.0 / (1.0 + pow(800.0 / fd, 4.0))) * (1.0 / (1.0 + pow(fd / 9000.0, 4.0)));
            if (m == 0) {
                /* M computed as magnitude of complex Butterworth filter? No, 1/(1+(f/fc)^4) IS |H|^2 of 2nd order! */
                /* Wait: what if M = 1/(1+(hp/f)^4) is computed via 2nd-order complex H(jw)*conj(H(jw))? Same math! */
                /* Test vDSP_polar + vDSP_rect! */
                float inter[2] = {W12r[k], W12i[k]}, pol[2], rec[2];
                vDSP_polar(inter, 2, pol, 2, 1);
                pol[0] *= (float)M;
                vDSP_rect(pol, 2, rec, 2, 1);
                r512[k] = rec[0]; i512[k] = rec[1];
            } else if (m == 1) {
                /* Test f64 polar */
                double mag = hypot((double)W12r[k], (double)W12i[k]) * M;
                double ang = atan2((double)W12i[k], (double)W12r[k]);
                r512[k] = (float)(mag * cos(ang)); i512[k] = (float)(mag * sin(ang));
            } else if (m == 2) {
                /* Test M_hp = 1/(1+(hp/f)^4) in f64 with W12 multiplied in f32 via vDSP_vmul */
                float Mf = (float)M;
                r512[k] = W12r[k] * Mf; i512[k] = W12i[k] * Mf;
            } else if (m == 3) {
                /* WAIT A SECOND!! What if M[k] uses f = (k) * 48000 / 1024 AND hp/lp are rounded or something?
                 * No, check: what if M[k] is smoothed or computed with float32 `1.0f / (1.0f + powf(f/lp, 4))`
                 * AND `M_hp` is `powf(f/hp, 4) / (1 + powf(f/hp, 4))` with `vDSP_vdiv`? */
                float ff = (float)k * (48000.0f / 1024.0f);
                float a = powf(ff / 800.0f, 4.0f);
                float b = powf(ff / 9000.0f, 4.0f);
                float Mf = (a / (1.0f + a)) / (1.0f + b);
                r512[k] = W12r[k] * Mf; i512[k] = W12i[k] * Mf;
            }
        }
        i512[0] = +hypotf(r512[511], i512[511]);
        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
        vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
        convN_sh256(1536, h1k, 1023, out512);
        float mx; int eq = cnt_eq(refBR_o4, out512, &mx);
        printf("  NORMAL m=%d | eq=%3d/319 mx=%.2e\n", m, eq, mx);
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step64.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step64.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep64.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep64.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.probe_both.argtypes = [_fp]*8
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
pos = 29 * 512 + 256
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0

Ltuk, Rtuk = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 2, 1.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]), 2)
_, RBo4 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)
_, RBwide = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 4, 22000.0), ("XTC", 5, 10.0), ("XTC", 6, 20.0), ("XTC", 7, 10.0),
               ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)

lib.probe_both(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
               ptr(array.array("f", Ltuk[29*512:30*512])), ptr(array.array("f", Rtuk[29*512:30*512])),
               ptr(array.array("f", RBo4[29*512:30*512])), ptr(array.array("f", RBwide[29*512:30*512])))
