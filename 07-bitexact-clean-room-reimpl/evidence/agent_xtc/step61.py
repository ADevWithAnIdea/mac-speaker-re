"""Step 61:
1. Sweep dc by -40..+40 ULP on Stage A gd=0% opt=ON (len=20ms AND len=2ms) -> check if ONE scalar dc hits 319/319 (0 ULP)!!
2. Sweep M[k] float32/vDSP/normalized-freq variants on Stage B noopt R (order=1 and order=4) -> crack M[k] to 319/319 (0 ULP)!!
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

void sweep_dc(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
              const float *ref20L, const float *ref20R, const float *ref2L, const float *ref2R) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024], h[1024], out512[512];
    DSPSplitComplex O = {o512r, o512i};
    float sc = 1.0f / 1024.0f;

    printf("=== PART 1: Sweep dc ULP offset on Stage A gd=0%% opt=ON (len=20ms and len=2ms) ===\n");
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

            float s = 0; vDSP_sve(h1k, 1, &s, ntaps);
            float dc0 = (tgt - s) / (float)ntaps;

            int best_eq = -1, best_u = 0; float best_mx = 1e9, best_dc = dc0;
            for (int u = -60; u <= 60; u++) {
                float dc = dc0;
                uint32_t ui; memcpy(&ui, &dc, 4);
                /* Move signed float value by u ULPs */
                int32_t step = (dc < 0) ? -u : u;
                ui = (uint32_t)((int32_t)ui + step);
                memcpy(&dc, &ui, 4);
                memcpy(h, h1k, ntaps*4);
                vDSP_vsadd(h, 1, &dc, h, 1, ntaps);
                convN_sh256(ndft, h, ntaps, out512);
                int eq = 0; float mx = 0;
                for (int i = 193; i < 512; i++) {
                    uint32_t ua, ub; memcpy(&ua,&ref[i],4); memcpy(&ub,&out512[i],4);
                    if (ua == ub) eq++;
                    float d = fabsf(ref[i]-out512[i]); if (d > mx) mx = d;
                }
                if (eq > best_eq || (eq == best_eq && mx < best_mx)) {
                    best_eq = eq; best_u = u; best_mx = mx; best_dc = dc;
                }
            }
            /* Also test exact dc = (tgt - s_scalar_loop) / ntaps, and test r0 = 0.0f! */
            float s_loop = 0; for(int n=0;n<ntaps;n++) s_loop += h1k[n];
            float dc_loop = (tgt - s_loop) / (float)ntaps;
            printf("  ntaps=%3d %s | dc0=%+.9f best_u=%+3d best_dc=%+.9f | best_eq=%3d/319 mx=%.2e | dc_loop=%+.9f\n",
                   ntaps, ch?"R":"L", dc0, best_u, best_dc, best_eq, best_mx, dc_loop);
        }
    }

    printf("\n=== PART 2: Sweep M[k] variants on Stage B noopt R (order=1, NO pow!) ===\n");
    /* Wait: for order=1, M[k] = 1/(1 + 800/f) * 1/(1 + f/9000) = (f/(f+800)) * (9000/(f+9000))! */
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}

void sweep_xover_o1(const float *W12r, const float *W12i, const float *refBR_o1, const float *refBR_o4) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024], out512[512];
    DSPSplitComplex O = {o512r, o512i};
    float sc = 1.0f / 1024.0f;

    const char *names[] = {
        "0: f64 1/(1+hp/f) * 1/(1+f/lp), nyq=+|E511|",
        "1: f32 1/(1+hp/f) * 1/(1+f/lp), nyq=+|E511|",
        "2: f32 (f/(f+hp)) * (lp/(f+lp))",
        "3: f32 1/(1 + f/lp) * (1 - 1/(1 + f/hp))",
        "4: f32 norm freq w=k/1024, wh=800/48000, wl=9000/48000",
        "5: f32 1/(1+powf(hp/f,o)) * 1/(1+powf(f/lp,o)) [via expf]",
        "6: f32 M_hp*M_lp using 1/hp and 1/lp precomp",
        "7: f32 bilinear tan(pi*f/48000)? (check mag)",
        "8: f64 M, but W12 * M computed in f32 via vDSP_vmul!",
        "9: f32 M, nyq = M(24000) * |W12[511]|",
        "10: f32 M, nyq = M[511] * |W12[511]|",
        "11: f32 M = 1/(1+(hp/f)^o) * 1/(1+(f/lp)^o), f=k*48000/1024, check r512[511] nyq=-/+",
        "12: f32 M = sqrt(1/(1+(hp/f)^(2o))) * sqrt(1/(1+(f/lp)^(2o))) (Butterworth mag!)",
        "13: f64 Butterworth mag sqrt(1/(1+(hp/f)^(2o)))",
    };

    for (int ord_i = 0; ord_i < 2; ord_i++) {
        int ord = ord_i ? 4 : 1;
        const float *ref = ord_i ? refBR_o4 : refBR_o1;
        printf("\n--- Stage B noopt R (order = %d) ---\n", ord);
        for (int m = 0; m < 14; m++) {
            r512[0] = 0.0f;
            float M511 = 0, M512 = 0;
            for (int k = 1; k < 512; k++) {
                double fd = (double)k * 48000.0 / 1024.0;
                float ff = (float)k * 48000.0f / 1024.0f;
                float M = 0;
                if (m == 0) {
                    double Md = (1.0/(1.0+pow(800.0/fd, ord))) * (1.0/(1.0+pow(fd/9000.0, ord)));
                    r512[k] = (float)(Md * (double)W12r[k]); i512[k] = (float)(Md * (double)W12i[k]);
                    if (k == 511) M511 = (float)Md;
                    continue;
                } else if (m == 1 || m == 9 || m == 10 || m == 11) {
                    M = (1.0f/(1.0f+powf(800.0f/ff, (float)ord))) * (1.0f/(1.0f+powf(ff/9000.0f, (float)ord)));
                } else if (m == 2) {
                    float a = powf(ff, (float)ord), ah = powf(800.0f, (float)ord), al = powf(9000.0f, (float)ord);
                    M = (a / (a + ah)) * (al / (a + al));
                } else if (m == 3) {
                    M = (1.0f - 1.0f/(1.0f+powf(ff/800.0f, (float)ord))) * (1.0f/(1.0f+powf(ff/9000.0f, (float)ord)));
                } else if (m == 4) {
                    float w = (float)k / 1024.0f, wh = 800.0f / 48000.0f, wl = 9000.0f / 48000.0f;
                    M = (1.0f/(1.0f+powf(wh/w, (float)ord))) * (1.0f/(1.0f+powf(w/wl, (float)ord)));
                } else if (m == 5) {
                    M = (1.0f/(1.0f+expf((float)ord*logf(800.0f/ff)))) * (1.0f/(1.0f+expf((float)ord*logf(ff/9000.0f))));
                } else if (m == 6) {
                    float ihp = 1.0f / 800.0f, ilp = 1.0f / 9000.0f;
                    M = (1.0f/(1.0f+powf(1.0f/(ff*ihp), (float)ord))) * (1.0f/(1.0f+powf(ff*ilp, (float)ord)));
                } else if (m == 7) {
                    double w = tan(M_PI * fd / 48000.0), wh = tan(M_PI * 800.0 / 48000.0), wl = tan(M_PI * 9000.0 / 48000.0);
                    M = (float)((1.0/(1.0+pow(wh/w, ord))) * (1.0/(1.0+pow(w/wl, ord))));
                } else if (m == 8) {
                    double Md = (1.0/(1.0+pow(800.0/fd, ord))) * (1.0/(1.0+pow(fd/9000.0, ord)));
                    M = (float)Md;
                } else if (m == 12) {
                    M = sqrtf(1.0f/(1.0f+powf(800.0f/ff, (float)(2*ord)))) * sqrtf(1.0f/(1.0f+powf(ff/9000.0f, (float)(2*ord))));
                } else if (m == 13) {
                    double Md = sqrt(1.0/(1.0+pow(800.0/fd, 2*ord))) * sqrt(1.0/(1.0+pow(fd/9000.0, 2*ord)));
                    r512[k] = (float)(Md * (double)W12r[k]); i512[k] = (float)(Md * (double)W12i[k]);
                    continue;
                }
                r512[k] = M * W12r[k]; i512[k] = M * W12i[k];
                if (k == 511) M511 = M;
            }
            M512 = (1.0f/(1.0f+powf(800.0f/24000.0f, (float)ord))) * (1.0f/(1.0f+powf(24000.0f/9000.0f, (float)ord)));
            if (m == 9) i512[0] = M512 * hypotf(W12r[511], W12i[511]);
            else if (m == 10) i512[0] = M511 * hypotf(W12r[511], W12i[511]);
            else i512[0] = hypotf(r512[511], i512[511]);

            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
            vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            convN_sh256(1536, h1k, 1023, out512);
            int eq = 0; float mx = 0;
            for (int i = 193; i < 512; i++) {
                uint32_t ua, ub; memcpy(&ua,&ref[i],4); memcpy(&ub,&out512[i],4);
                if (ua == ub) eq++;
                float d = fabsf(ref[i]-out512[i]); if (d > mx) mx = d;
            }
            if (mx < 1e-4)
                printf("  %-58s | eq=%3d/319 mx=%.2e\n", names[m], eq, mx);
            else
                printf("  %-58s | (FAR: mx=%.2e)\n", names[m], mx);
        }
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step61.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step61.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep61.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep61.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.sweep_dc.argtypes = [_fp]*8
lib.sweep_xover_o1.argtypes = [_fp]*4
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
pos = 29 * 512 + 256
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0

L20, R20 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 12, 20.0)]), 2)
L2, R2 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]), 2)
_, RBo1 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 5, 1.0), ("XTC", 7, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)
_, RBo4 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)

lib.sweep_dc(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
             ptr(array.array("f", L20[29*512:30*512])), ptr(array.array("f", R20[29*512:30*512])),
             ptr(array.array("f", L2[29*512:30*512])), ptr(array.array("f", R2[29*512:30*512])))
lib.sweep_xover_o1(ptr(W12r), ptr(W12i),
                   ptr(array.array("f", RBo1[29*512:30*512])), ptr(array.array("f", RBo4[29*512:30*512])))
