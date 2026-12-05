"""Step 58:
1. Test BypassFIRopt=1 (Conv1536, already 319/319 0-ULP on Stage A!) on Stage B (Xover=ON) & Stage D (Mix=50%)
   to crack the EXACT 0-ULP Xover and Mix formulas!
2. Sweep FIR Filter Length = 1, 2, 3, 5, 10, 20 ms on Stage A (gd=0%, opt=ON) to diagnose the exact 4.47e-8
   difference inside the FIR optimizer!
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

static int next_vdsp_dft(int min_n) {
    /* Smallest f * 2^p >= min_n with f in {1, 3, 5, 15} */
    int best = 1 << 30;
    int fs[4] = {1, 3, 5, 15};
    for (int i = 0; i < 4; i++) {
        int n = fs[i];
        while (n < min_n) n <<= 1;
        if (n < best) best = n;
    }
    return best;
}

static void convN_sh256(int Ndft, const float *h, int Ntaps, float *out512) {
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, Ndft, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, Ndft, vDSP_DFT_INVERSE);
    int N2 = Ndft / 2;
    float *tmp = a64(Ndft), *out = a64(Ndft);
    float *hr = a64(N2), *hi = a64(N2), *Hr = a64(N2), *Hi = a64(N2);
    float *xr = a64(N2), *xi = a64(N2), *Xr = a64(N2), *Xi = a64(N2);
    float *Yr = a64(N2), *Yi = a64(N2), *yr = a64(N2), *yi = a64(N2);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};
    float inv4N = 1.0f / (float)(4 * Ndft);

    memcpy(tmp + 512, h, Ntaps * 4);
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

static void cmp(const char *tag, const float *ref, const float *out, int s, int e) {
    int eq = 0, mu = 0; float mx = 0; double ss=0, sn=0;
    for (int i = s; i < e; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &out[i], 4);
        double d = (double)ref[i] - (double)out[i];
        ss += (double)ref[i]*(double)ref[i]; sn += d*d;
        if (ua == ub) eq++;
        else {
            float fd = fabsf(ref[i] - out[i]); if (fd > mx) mx = fd;
            if ((ua>>31)==(ub>>31)) { int u = abs((int)ua - (int)ub); if (u > mu) mu = u; }
            else mu = 999999;
        }
    }
    double snr = (sn > 0) ? 10.0 * log10(ss / sn) : 999.0;
    printf("  %-52s | eq=%3d/%d mu=%6d mx=%.2e SNR=%6.2f\n", tag, eq, e-s, mu, mx, snr);
}

void test_xover_noopt(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                      const float *refBL, const float *refBR, const float *refDL, const float *refDR) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024], out512[512];

    printf("=== PART 1: Stage B (Xover=ON, Mix=100%%, BypassFIRopt=1, Conv1536) ===\n");
    const char *xnames[] = {
        "x0: f64 M = 1/(1+(hp/f)^4)*1/(1+(f/lp)^4), M*(W-1)+1",
        "x1: f32 M = powf, M*(W-1)+1",
        "x2: f64 M, M*W + (1-M)",
        "x3: f32 M, M*W + (1-M)",
        "x4: f32 M = (1/(1+x^4)) using x*x*x*x (no powf!), M*(W-1)+1",
        "x5: f32 M = (1/(1+x^4)) using x*x*x*x, M*W + (1-M)",
        "x6: f64 M, nyq = +|E[511]| (vs E[511].r)",
        "x7: f32 M = 1/(1+(hp/f)^4 + (f/lp)^4)? (test!)",
        "x8: f32 M = powf, nyq = E[511].r",
    };
    for (int ch = 0; ch < 2; ch++) {
        const float *Wr = ch ? W12r : W11r;
        const float *Wi = ch ? W12i : W11i;
        const float *ref = ch ? refBR : refBL;
        printf("--- Stage B noopt %s ---\n", ch ? "R" : "L");
        for (int xm = 0; xm < 7; xm++) {
            r512[0] = ch ? 0.0f : 1.0f;
            for (int k = 1; k < 512; k++) {
                if (xm == 0 || xm == 2 || xm == 6) {
                    double f = (double)k * 48000.0 / 1024.0;
                    double M = (1.0 / (1.0 + pow(800.0 / f, 4.0))) * (1.0 / (1.0 + pow(f / 9000.0, 4.0)));
                    if (ch == 0) {
                        r512[k] = (float)((xm == 2) ? (M * (double)Wr[k] + (1.0 - M)) : (M * ((double)Wr[k] - 1.0) + 1.0));
                        i512[k] = (float)(M * (double)Wi[k]);
                    } else {
                        r512[k] = (float)(M * (double)Wr[k]);
                        i512[k] = (float)(M * (double)Wi[k]);
                    }
                } else {
                    float f = (float)k * 48000.0f / 1024.0f;
                    float M;
                    if (xm == 4 || xm == 5) {
                        float a = 800.0f / f; float a4 = (a*a)*(a*a);
                        float b = f / 9000.0f; float b4 = (b*b)*(b*b);
                        M = (1.0f / (1.0f + a4)) * (1.0f / (1.0f + b4));
                    } else {
                        M = (1.0f / (1.0f + powf(800.0f / f, 4.0f))) * (1.0f / (1.0f + powf(f / 9000.0f, 4.0f)));
                    }
                    if (ch == 0) {
                        r512[k] = (xm == 3 || xm == 5) ? (M * Wr[k] + (1.0f - M)) : (M * (Wr[k] - 1.0f) + 1.0f);
                        i512[k] = M * Wi[k];
                    } else {
                        r512[k] = M * Wr[k];
                        i512[k] = M * Wi[k];
                    }
                }
            }
            if (xm == 6) i512[0] = r512[511];
            else i512[0] = hypotf(r512[511], i512[511]) * (ch ? -1.0f : +1.0f); /* check sign of R nyq! */
            /* Wait: for R with Xover, M[511]~0.019, W12[511].r<0 -> check + vs -! */
            if (ch == 1 && xm == 0) {
                for (int sgn = -1; sgn <= 1; sgn += 2) {
                    i512[0] = (float)sgn * hypotf(r512[511], i512[511]);
                    vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
                    DSPSplitComplex O={o512r,o512i}; vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
                    float sc=1.0f/1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
                    convN_sh256(1536, h1k, 1023, out512);
                    char tag[64]; snprintf(tag, sizeof(tag), "R x0 nyq_sgn=%+d", sgn);
                    cmp(tag, ref, out512, 193, 512);
                }
            }
            if (ch == 1) i512[0] = +hypotf(r512[511], i512[511]); /* wait let's see which sgn won! */
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            DSPSplitComplex O={o512r,o512i}; vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
            float sc=1.0f/1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            convN_sh256(1536, h1k, 1023, out512);
            cmp(xnames[xm], ref, out512, 193, 512);
        }
    }

    printf("\n=== PART 2: Stage D (Xover=ON, Mix=50%%, BypassFIRopt=1, Conv1536) ===\n");
    for (int ch = 0; ch < 2; ch++) {
        const float *Wr = ch ? W12r : W11r;
        const float *Wi = ch ? W12i : W11i;
        const float *ref = ch ? refDR : refDL;
        for (int mm = 0; mm < 2; mm++) { /* 0: f64 mix, 1: f32 mix */
            r512[0] = ch ? 0.0f : 1.0f;
            for (int k = 1; k < 512; k++) {
                double f = (double)k * 48000.0 / 1024.0;
                double M = (1.0 / (1.0 + pow(800.0 / f, 4.0))) * (1.0 / (1.0 + pow(f / 9000.0, 4.0)));
                if (mm == 0) {
                    if (ch == 0) {
                        double er = M * ((double)Wr[k] - 1.0) + 1.0;
                        r512[k] = (float)(0.5 * er + 0.5);
                        i512[k] = (float)(0.5 * M * (double)Wi[k]);
                    } else {
                        r512[k] = (float)(0.5 * M * (double)Wr[k]);
                        i512[k] = (float)(0.5 * M * (double)Wi[k]);
                    }
                } else {
                    float ff = (float)k * 48000.0f / 1024.0f;
                    float Mf = (1.0f / (1.0f + powf(800.0f / ff, 4.0f))) * (1.0f / (1.0f + powf(ff / 9000.0f, 4.0f)));
                    if (ch == 0) {
                        float er = Mf * (Wr[k] - 1.0f) + 1.0f;
                        r512[k] = 0.5f * er + 0.5f;
                        i512[k] = 0.5f * Mf * Wi[k];
                    } else {
                        r512[k] = 0.5f * Mf * Wr[k];
                        i512[k] = 0.5f * Mf * Wi[k];
                    }
                }
            }
            i512[0] = hypotf(r512[511], i512[511]);
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            DSPSplitComplex O={o512r,o512i}; vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
            float sc=1.0f/1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            convN_sh256(1536, h1k, 1023, out512);
            char tag[64]; snprintf(tag, sizeof(tag), "Stage D noopt %s %s", ch?"R":"L", mm?"f32":"f64");
            cmp(tag, ref, out512, 193, 512);
        }
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}

void test_len_sweep(const float *W11r, const float *W11i, const float *ref_len, int ms) {
    int Ntaps = ms * 48 - 1;
    int Ndft = next_vdsp_dft(512 + Ntaps);
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024], h[1024], out512[512];
    memcpy(r512, W11r, 512*4); memcpy(i512, W11i, 512*4);
    r512[0] = 1.0f; i512[0] = -hypotf(W11r[511], W11i[511]);
    vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
    DSPSplitComplex O={o512r,o512i}; vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
    float sc=1.0f/1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
    memcpy(h, h1k, Ntaps*4);
    float s = 0; vDSP_sve(h, 1, &s, Ntaps);
    float dc = (1.0f - s) / (float)Ntaps;
    vDSP_vsadd(h, 1, &dc, h, 1, Ntaps);
    convN_sh256(Ndft, h, Ntaps, out512);
    char tag[64]; snprintf(tag, sizeof(tag), "Stage A gd=0%% opt=ON len=%2dms (Ntaps=%3d, Ndft=%4d)", ms, Ntaps, Ndft);
    cmp(tag, ref_len, out512, 193, 512);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step58.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step58.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep58.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep58.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_xover_noopt.argtypes = [_fp]*8
lib.test_len_sweep.argtypes = [_fp, _fp, _fp, ctypes.c_int]
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
pos = 29 * 512 + 256
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0

# Stage B noopt: Xover=ON (default 800/4, 9000/4), Mix=100%, BypassFIRopt=1
LB, RB = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)

# Stage D noopt: Stock AID37 Xover + Mix=50%, BypassFIRopt=1
LD, RD = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 3, 1.0)]), 2)

lib.test_xover_noopt(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                     ptr(array.array("f", LB[29*512:30*512])), ptr(array.array("f", RB[29*512:30*512])),
                     ptr(array.array("f", LD[29*512:30*512])), ptr(array.array("f", RD[29*512:30*512])))

print("\n=== PART 3: Stage A gd=0% opt=ON length sweep (1, 2, 3, 5, 10, 20 ms) ===")
for ms in [1, 2, 3, 5, 10, 20]:
    Ll, _ = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
        overrides=[("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 12, float(ms))]), 2)
    lib.test_len_sweep(ptr(W11r), ptr(W11i), ptr(array.array("f", Ll[29*512:30*512])), ms)
