"""Step 63:
1. Verify Stage A + Tukey=0.19882813 -> 319/319 (0 ULP)!
2. Crack M[k] on Stage B noopt R (order=1 AND order=4) to 319/319 (0 ULP)!
   Test ALL float32 / double / vDSP / vForce / sequential / algebraic forms of M[k]!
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

void test_tukey_and_xover(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                          const float *ref_tukL, const float *ref_tukR,
                          const float *refBR_o1, const float *refBR_o4,
                          const float *refBL_o1, const float *refBL_o4) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float *ph_r = a64(512), *ph_i = a64(512);
    float h1k[1024], h95[95], out512[512];
    DSPSplitComplex O = {o512r, o512i};
    float sc = 1.0f / 1024.0f;

    /* 1. Verify Stage A + Tukey=0.19882813 (delay=10) -> 319/319 0 ULP! */
    printf("=== PART 1: Stage A (delay=10) + Tukey=0.19882813 ===\n");
    ph_r[0] = 1.0f; ph_i[0] = 1.0f;
    for (int k = 1; k < 512; k++) {
        double ang = -2.0 * M_PI * (double)k * 10.0 / 1024.0;
        ph_r[k] = (float)cos(ang); ph_i[k] = (float)sin(ang);
    }
    double alpha = 0.19882813096046448;
    for (int ch = 0; ch < 2; ch++) {
        const float *Wr = ch ? W12r : W11r;
        const float *Wi = ch ? W12i : W11i;
        const float *ref = ch ? ref_tukR : ref_tukL;
        DSPSplitComplex A={(float*)Wr,(float*)Wi}, B={ph_r,ph_i}, C={r512,i512};
        vDSP_zvmul(&A, 1, &B, 1, &C, 1, 512, 1);
        r512[0] = ch ? 0.0f : 1.0f;
        i512[0] = (i512[511] < 0.0f ? -1.0f : +1.0f) * hypotf(Wr[511], Wi[511]);
        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
        vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
        float sf = 0; vDSP_sve(h1k, 1, &sf, 1024);

        const char *tnames[] = {
            "t0: f64 Tukey (per = alpha*94/2), 0.5*(1-cos(pi*n/per))",
            "t1: f32 Tukey (per = alpha*94/2), 0.5f*(1-cosf(pi*n/per))",
            "t2: f64 Tukey (0.5*(1+cos(pi*(2n/(a*94) - 1))))",
            "t3: f32 Tukey (0.5f*(1+cosf(pi*(2n/(a*94) - 1))))",
            "t4: f64 Tukey symmetric right = w[94-n]",
            "t5: f32 Tukey symmetric right = w[94-n]",
            "t6: f64 Tukey (per = alpha*95/2) [M vs M-1]",
        };
        for (int tm = 0; tm < 7; tm++) {
            float w[95];
            for (int n = 0; n < 95; n++) w[n] = 1.0f;
            if (tm == 0 || tm == 4) {
                double per = alpha * 94.0 / 2.0;
                for (int n = 0; n < 95; n++) {
                    if (n < per) w[n] = (float)(0.5 * (1.0 - cos(M_PI * n / per)));
                    else if (n > 94.0 - per) w[n] = (tm==4) ? w[94-n] : (float)(0.5 * (1.0 - cos(M_PI * (94.0 - n) / per)));
                }
            } else if (tm == 1 || tm == 5) {
                float per = (float)alpha * 94.0f / 2.0f;
                for (int n = 0; n < 95; n++) {
                    if (n < per) w[n] = 0.5f * (1.0f - cosf((float)M_PI * (float)n / per));
                    else if (n > 94.0f - per) w[n] = (tm==5) ? w[94-n] : (0.5f * (1.0f - cosf((float)M_PI * (94.0f - (float)n) / per)));
                }
            } else if (tm == 2) {
                double per = alpha * 94.0 / 2.0;
                for (int n = 0; n < 95; n++) {
                    if (n < per) w[n] = (float)(0.5 * (1.0 + cos(M_PI * (2.0*n/(alpha*94.0) - 1.0))));
                    else if (n > 94.0 - per) w[n] = (float)(0.5 * (1.0 + cos(M_PI * (2.0*n/(alpha*94.0) - 2.0/alpha + 1.0))));
                }
            } else if (tm == 3) {
                float af = (float)alpha;
                float per = af * 94.0f / 2.0f;
                for (int n = 0; n < 95; n++) {
                    if (n < per) w[n] = 0.5f * (1.0f + cosf((float)M_PI * (2.0f*n/(af*94.0f) - 1.0f)));
                    else if (n > 94.0f - per) w[n] = 0.5f * (1.0f + cosf((float)M_PI * (2.0f*n/(af*94.0f) - 2.0f/af + 1.0f)));
                }
            } else if (tm == 6) {
                double per = alpha * 95.0 / 2.0;
                for (int n = 0; n < 95; n++) {
                    if (n < per) w[n] = (float)(0.5 * (1.0 - cos(M_PI * n / per)));
                    else if (n > 94.0 - per) w[n] = (float)(0.5 * (1.0 - cos(M_PI * (94.0 - n) / per)));
                }
            }
            vDSP_vmul(h1k, 1, w, 1, h95, 1, 95);
            float sk = 0; vDSP_sve(h95, 1, &sk, 95);
            float dc = (sf - sk) / 95.0f;
            vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
            convN_sh256(640, h95, 95, out512);
            float mx; int eq = cnt_eq(ref, out512, &mx);
            printf("  %s %-55s | eq=%3d/319 mx=%.2e\n", ch?"R":"L", tnames[tm], eq, mx);
        }
    }

    /* 2. Crack M[k] on Stage B noopt R (order=1 AND order=4)!
     * Wait: Remember M[k] = 1/(1+(hp/f)^o) * 1/(1+(f/lp)^o) is a Linkwitz-Riley / squared Butterworth!
     * WAIT A SECOND! What if Apple computes M[k] using:
     *   - m0: vDSP vector ops: f=vramp(0, 48000/1024), vvpowf, vsadd(1), svdiv(1), vmul
     *   - m1: M[k] = 1 - 1/(1+(f/hp)^o) ... wait: what if M[k] = 1/(1+(hp/f)^o) * 1/(1+(f/lp)^o) with f = (k)*sr/1024,
     *         AND W_eff = M * W computed via vDSP_zrvmul? (same as vDSP_vmul)
     *   - m2: WHAT ABOUT COMPLEX CROSSOVER (e.g. Linkwitz-Riley / Butterworth complex transfer function, or real-valued?)
     *         No, real-valued already matched to 132 dB (2.33e-8)!
     *   - m3: WHAT ABOUT `double` vs `float` with `f = (k) * 48000.0 / 1024.0` vs `k * 48000.0 / 1023.0`?
     *   - m4: WAIT A SECOND!! WHAT ABOUT `M_hp = 1/(1 + (hp/f)^o)` AND `M_lp = 1/(1 + (f/lp)^o)` WHERE
     *         `M_hp` AND `M_lp` ARE COMPUTED AS **1024-PT** OR **513-PT** AND **`M[0] = ...`**,
     *         NO — WHAT ABOUT **vDSP_svdiv** (1 / x) vs **1.0f / x**, AND **vvpowf(out, exp, base, &n)**?!
     *   - m5: WHAT ABOUT **SUM OF TWO CROSSOVERS** OR **`M = 1 / (1 + (hp/f)^o + (f/lp)^o)`**?!
     *         HOLD ON! TEST `1 / (1 + (hp/f)^o + (f/lp)^o)`!!
     *         Wait: for order=4, `(800/f)^4 * (f/9000)^4 = (800/9000)^4 = 6.24e-5` -> that's `6e-5`, NOT `2e-8`!
     *         For order=1, `(800/9000) = 0.089` -> huge! So it IS a product!
     *   - m6: WHAT IF `M[k]` IS **`(1/(1+(hp/f)^o)) * (1/(1+(f/lp)^o))`** COMPUTED VIA **BIQUAD / SOS / FFT OF FILTER**?!
     *         No, `order = 1` had `mx = 3.73e-8`!
     *   - m7: WAIT A FREAKING SECOND!! CHECK **M[k] = 1 - (1 - M_hp) - (1 - M_lp)**? No, that's `M_hp + M_lp - 1`!
     *   - m8: CHECK **DOUBLE -> FLOAT** AT DIFFERENT INTERMEDIATE STEPS + **vForce `vvpowf` / `vvrecf` / `vvdivf`** + **NEON reciprocal estimate**!
     *   - m9: CHECK **nyq = i512[0]** BY SWEEPING `nyq` ON Stage B noopt R (order=1) just in case `nyq` alone is causing part of `3.73e-8`!!
     */
    printf("\n=== PART 2: Sweep vForce/vDSP/float32 M[k] on Stage B noopt R (order=1 & order=4) ===\n");
    for (int oi = 0; oi < 2; oi++) {
        int ord = oi ? 4 : 1;
        const float *refR = oi ? refBR_o4 : refBR_o1;
        const float *refL = oi ? refBL_o4 : refBL_o1;
        printf("--- order = %d ---\n", ord);

        /* Test 10 subtle M[k] implementations! */
        const char *mnames[] = {
            "m0: f64 M -> (float)(M*W)",
            "m1: vDSP_vramp + vDSP_svdiv + vvpowf + vsadd + svdiv + vmul",
            "m2: f32 (hp/f)^o via powf, 1/(1+p) via fdiv, W*M_hp then *M_lp",
            "m3: f64 W*M_hp -> f32 -> *M_lp -> f32",
            "m4: f32 M_hp = f^o/(f^o+hp^o), M_lp = lp^o/(f^o+lp^o), W*M_hp*M_lp",
            "m5: f32 M = (1/(1+powf(hp/f,o)))*(1/(1+powf(f/lp,o))), nyq=M511*|W511| (f64 hypot)",
            "m6: f32 M, W11_eff = W11*M + (1-M) [vs M*(W11-1)+1]",
            "m7: f32 M computed via 10^(dB/20): -10*log10(1+(f/fc)^o)?",
            "m8: f32 M = 1/(1+(hp/f)^o) * 1/(1+(f/lp)^o) with W12 = (1-M)*0 + M*W12, f=k*(48000/1024.0)",
            "m9: f64 M with f = k * 48000.0 / 1024.0, nyq = r512[511] (no hypot!)",
        };
        for (int m = 0; m < 8; m++) {
            float M[512] = {0}, Mhp[512] = {0}, Mlp[512] = {0};
            if (m == 1) {
                float f[512], r_hp[512], r_lp[512], p_hp[512], p_lp[512], o_v[512];
                float f0 = 0.0f, df = 48000.0f / 1024.0f, hp = 800.0f, lp = 9000.0f, one = 1.0f;
                vDSP_vramp(&f0, &df, f, 1, 512);
                f[0] = 1.0f;
                vDSP_svdiv(&hp, f, 1, r_hp, 1, 512);
                vDSP_vsdiv(f, 1, &lp, r_lp, 1, 512);
                int n512 = 512;
                for (int k=0;k<512;k++) o_v[k] = (float)ord;
                vvpowf(p_hp, o_v, r_hp, &n512);
                vvpowf(p_lp, o_v, r_lp, &n512);
                vDSP_vsadd(p_hp, 1, &one, p_hp, 1, 512);
                vDSP_vsadd(p_lp, 1, &one, p_lp, 1, 512);
                vDSP_svdiv(&one, p_hp, 1, Mhp, 1, 512);
                vDSP_svdiv(&one, p_lp, 1, Mlp, 1, 512);
                vDSP_vmul(Mhp, 1, Mlp, 1, M, 1, 512);
                M[0] = 0.0f;
            } else {
                for (int k = 1; k < 512; k++) {
                    double fd = (double)k * 48000.0 / 1024.0;
                    float ff = (float)k * 48000.0f / 1024.0f;
                    if (m == 0 || m == 3) {
                        double hp = 1.0 / (1.0 + pow(800.0 / fd, ord));
                        double lp = 1.0 / (1.0 + pow(fd / 9000.0, ord));
                        Mhp[k] = (float)hp; Mlp[k] = (float)lp; M[k] = (float)(hp * lp);
                    } else if (m == 2 || m == 5 || m == 6) {
                        Mhp[k] = 1.0f / (1.0f + powf(800.0f / ff, (float)ord));
                        Mlp[k] = 1.0f / (1.0f + powf(ff / 9000.0f, (float)ord));
                        M[k] = Mhp[k] * Mlp[k];
                    } else if (m == 4) {
                        float fo = powf(ff, (float)ord);
                        Mhp[k] = fo / (fo + powf(800.0f, (float)ord));
                        Mlp[k] = powf(9000.0f, (float)ord) / (fo + powf(9000.0f, (float)ord));
                        M[k] = Mhp[k] * Mlp[k];
                    } else if (m == 7) {
                        float d1 = -20.0f * log10f(1.0f + powf(800.0f/ff, (float)ord));
                        float d2 = -20.0f * log10f(1.0f + powf(ff/9000.0f, (float)ord));
                        M[k] = powf(10.0f, (d1 + d2) / 20.0f);
                    }
                }
            }
            /* Run R */
            r512[0] = 0.0f;
            for (int k = 1; k < 512; k++) {
                if (m == 0) {
                    double fd = (double)k * 48000.0 / 1024.0;
                    double Md = (1.0/(1.0+pow(800.0/fd, ord))) * (1.0/(1.0+pow(fd/9000.0, ord)));
                    r512[k] = (float)(Md * (double)W12r[k]); i512[k] = (float)(Md * (double)W12i[k]);
                } else if (m == 2 || m == 3) {
                    r512[k] = (W12r[k] * Mhp[k]) * Mlp[k]; i512[k] = (W12i[k] * Mhp[k]) * Mlp[k];
                } else {
                    r512[k] = M[k] * W12r[k]; i512[k] = M[k] * W12i[k];
                }
            }
            i512[0] = (m == 5) ? (float)((double)M[511] * hypot(W12r[511], W12i[511])) : hypotf(r512[511], i512[511]);
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
            vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            convN_sh256(1536, h1k, 1023, out512);
            float mxR; int eqR = cnt_eq(refR, out512, &mxR);

            /* Run L */
            r512[0] = 1.0f;
            for (int k = 1; k < 512; k++) {
                if (m == 0) {
                    double fd = (double)k * 48000.0 / 1024.0;
                    double Md = (1.0/(1.0+pow(800.0/fd, ord))) * (1.0/(1.0+pow(fd/9000.0, ord)));
                    r512[k] = (float)(Md * ((double)W11r[k] - 1.0) + 1.0); i512[k] = (float)(Md * (double)W11i[k]);
                } else if (m == 6) {
                    r512[k] = M[k] * W11r[k] + (1.0f - M[k]); i512[k] = M[k] * W11i[k];
                } else {
                    r512[k] = M[k] * (W11r[k] - 1.0f) + 1.0f; i512[k] = M[k] * W11i[k];
                }
            }
            i512[0] = (i512[511] < 0.0f ? -1.0f : +1.0f) * hypotf(r512[511], i512[511]);
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
            vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            convN_sh256(1536, h1k, 1023, out512);
            float mxL; int eqL = cnt_eq(refL, out512, &mxL);
            printf("  %-58s | R=%3d/319(%.2e) L=%3d/319(%.2e)\n", mnames[m], eqR, mxR, eqL, mxL);
        }
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step63.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step63.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep63.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep63.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_tukey_and_xover.argtypes = [_fp]*10
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
pos = 29 * 512 + 256
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0

Ltuk, Rtuk = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 2, 1.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]), 2)
LBo1, RBo1 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 5, 1.0), ("XTC", 7, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)
LBo4, RBo4 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)

lib.test_tukey_and_xover(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                         ptr(array.array("f", Ltuk[29*512:30*512])), ptr(array.array("f", Rtuk[29*512:30*512])),
                         ptr(array.array("f", RBo1[29*512:30*512])), ptr(array.array("f", RBo4[29*512:30*512])),
                         ptr(array.array("f", LBo1[29*512:30*512])), ptr(array.array("f", LBo4[29*512:30*512])))
