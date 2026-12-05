"""Step 70: Crack the LAST 1 ULP on M[k] (already r=+0.985 on 5/6 high-|W12| bins with LP = 1 - 1/(1+(lp/f)^4)!)
Test 24 subtle variants of LP = 1 - 1/(1+(lp/f)^o) & HP on Stage B noopt R & L (order=1 and order=4)!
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

static void conv1536_sh256(const float *h1023, float *out512) {
    int Ndft = 1536, N2 = 768;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, Ndft, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, Ndft, vDSP_DFT_INVERSE);
    float *tmp = a64(Ndft), *out = a64(Ndft);
    float *hr = a64(N2), *hi = a64(N2), *Hr = a64(N2), *Hi = a64(N2);
    float *xr = a64(N2), *xi = a64(N2), *Xr = a64(N2), *Xi = a64(N2);
    float *Yr = a64(N2), *Yi = a64(N2), *yr = a64(N2), *yi = a64(N2);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};
    float inv4N = 1.0f / (float)(4 * Ndft);
    memcpy(tmp + 512, h1023, 1023 * 4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);
    memset(tmp, 0, Ndft * 4); tmp[1024 + 256] = 1.0f;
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

void crack_M_last_ulp(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                      const float *refBL_o1, const float *refBR_o1,
                      const float *refBL_o4, const float *refBR_o4,
                      const float *refBR_lp_only, const float *refBR_hp_only) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024], out512[512];
    DSPSplitComplex O = {o512r, o512i};
    float sc = 1.0f / 1024.0f;

    /* Test 20 variants of LP = 1 - 1/(1 + (lp/f)^o) and HP = 1/(1 + (hp/f)^o) on o=4 and o=1! */
    const char *names[] = {
        "0:  HP=1/(1+powf(hp/f,o)),   LP=1-1/(1+powf(lp/f,o))",
        "1:  HP=1/(1+powf(f/hp,-o)),  LP=1-1/(1+powf(f/lp,-o))",
        "2:  HP=1/(1+powf(hp/f,o)),   LP=1-1/(1+powf(f/lp,-o))",
        "3:  HP=1/(1+powf(khp/k,o)),  LP=1-1/(1+powf(klp/k,o)) [bin units!]",
        "4:  HP=1/(1+powf(k/khp,-o)), LP=1-1/(1+powf(k/klp,-o)) [bin units!]",
        "5:  HP=1/(1+powf(hp/f,o)),   LP=1-1/(1+powf(lp/f,o)) [vvpowsf!]",
        "6:  HP=1/(1+powf(f/hp,-o)),  LP=1-1/(1+powf(f/lp,-o)) [vvpowsf!]",
        "7:  HP=1/(1+powf(hp/f,o)),   LP=1-1/(1+powf(lp/f,o)) [Mhp=1-1/(1+(f/hp)^o) with -o?]",
        "8:  HP=1/(1+powf(hp/f,o)),   LP=1-1/(1+powf(lp/f,o)), W12 = W12*Mhp - W12*Mhp*Hlp",
        "9:  HP=1/(1+powf(hp/f,o)),   LP=1-1/(1+powf(lp/f,o)), W12 = W12 - W12*Hlp, then *Mhp",
        "10: HP=1/(1+powf(hp/f,o)),   LP=1-1/(1+powf(lp/f,o)), M = Mhp - Mhp*Hlp",
        "11: HP=1/(1+powf(hp/f,o)),   LP=1-1/(1+powf(lp/f,o)) [f=k*48000/1024, powf(10, o*log10f)]",
        "12: HP=1/(1+powf(hp/f,o)),   LP=1-1/(1+powf(lp/f,o)) [f32 f/48000, hp/48000, lp/48000]",
        "13: HP=1/(1+powf(hp/f,o)),   LP=1-1/(1+powf(lp/f,o)) [f = k * 24000.0f / 512.0f, 1/(1+expf(o*logf))]",
        "14: HP=1/(1+powf(hp/f,o)),   LP=1-1/(1+powf(lp/f,o)) [vDSP_vdiv(f, lp) -> powf]",
        "15: HP=1/(1+powf(hp/f,o)),   LP=1-1/(1+powf(lp/f,o)) [vDSP_svdiv(1, 1+p)]",
        "16: HP=1/(1+powf(hp/f,o)),   LP=1-1/(1+powf(lp/f,o)) [f32, W11=(1-M)+M*W11 via vDSP_vsma]",
        "17: HP=1/(1+powf(hp/f,o)),   LP=1-1/(1+powf(lp/f,o)) [f = k * (48000.0/1024.0), LP = 1.0f - (float)(1.0f/(1.0f+powf(lp/f,o)))]",
        "18: HP=1/(1+powf(hp/f,o)),   LP=1-1/(1+powf(lp/f,o)) [double pow, float 1+p, float 1/d, float 1-x]",
        "19: HP=1/(1+powf(hp/f,o)),   LP=1-1/(1+powf(lp/f,o)) [M = M_hp - M_hp_at_lp? NO, already ruled out]",
    };

    /* WAIT A SECOND! Check dM of m=1 (powf(f/lp, -o)), m=5 (vvpowsf), m=10 (Mhp - Mhp*Hlp), m=11 (10^log10), m=13 (expf*logf) at k=450..488! */
    int ks[6] = {450, 456, 463, 465, 473, 488};
    printf("=== Check dM at k=450,456,463,465,473,488 (o=4) ===\n");
    printf("  Oracle obs:     k450=-2.94e-8 k456=+6.04e-8 k463=+1.96e-8 k465=+4.20e-8 k473=+5.10e-8 k488=-1.26e-8\n");
    for (int t = 0; t < 7; t++) {
        const char *tn[] = {"powf(lp/f,4)", "powf(f/lp,-4)", "vvpowsf(lp/f,4)", "vvpowsf(f/lp,-4)", "expf(4*logf(lp/f))", "expf(-4*logf(f/lp))", "Mhp - Mhp*Hlp"};
        printf("  %-18s:", tn[t]);
        for (int j = 0; j < 6; j++) {
            int k = ks[j];
            double fd = (double)k * 48000.0 / 1024.0;
            float ff = (float)k * 48000.0f / 1024.0f;
            double Mex = (1.0/(1.0+pow(800.0/fd,4.0))) * (1.0/(1.0+pow(fd/9000.0,4.0)));
            float Mhp = 1.0f / (1.0f + powf(800.0f/ff, 4.0f));
            float p = 0; int one = 1; float e4 = 4.0f, em4 = -4.0f, r1 = 9000.0f/ff, r2 = ff/9000.0f;
            if (t == 0 || t == 6) p = powf(r1, 4.0f);
            else if (t == 1) p = powf(r2, -4.0f);
            else if (t == 2) vvpowsf(&p, &e4, &r1, &one);
            else if (t == 3) vvpowsf(&p, &em4, &r2, &one);
            else if (t == 4) p = expf(4.0f * logf(r1));
            else if (t == 5) p = expf(-4.0f * logf(r2));
            float Hlp = 1.0f / (1.0f + p);
            float M = (t == 6) ? (Mhp - Mhp * Hlp) : (Mhp * (1.0f - Hlp));
            printf(" %+.2e", (double)M - Mex);
        }
        printf("\n");
    }

    for (int oi = 0; oi < 2; oi++) {
        int ord = oi ? 4 : 1;
        const float *refL = oi ? refBL_o4 : refBL_o1;
        const float *refR = oi ? refBR_o4 : refBR_o1;
        printf("\n=== Sweep 19 LP=1-Hlp variants (order = %d) ===\n", ord);
        for (int m = 0; m < 19; m++) {
            float M[512] = {0}, Mhp[512] = {0}, Hlp[512] = {0}, Mlp[512] = {0};
            float fo = (float)ord, mfo = -(float)ord;
            if (m == 5 || m == 6) {
                float rhp[512], rlp[512], php[512], plp[512]; int n512 = 512;
                rhp[0] = 1.0f; rlp[0] = 1.0f;
                for (int k = 1; k < 512; k++) {
                    float ff = (float)k * 48000.0f / 1024.0f;
                    rhp[k] = (m == 5) ? (800.0f / ff) : (ff / 800.0f);
                    rlp[k] = (m == 5) ? (9000.0f / ff) : (ff / 9000.0f);
                }
                vvpowsf(php, (m==5)?&fo:&mfo, rhp, &n512);
                vvpowsf(plp, (m==5)?&fo:&mfo, rlp, &n512);
                for (int k = 1; k < 512; k++) {
                    Mhp[k] = 1.0f / (1.0f + php[k]);
                    Hlp[k] = 1.0f / (1.0f + plp[k]);
                    Mlp[k] = 1.0f - Hlp[k];
                    M[k] = Mhp[k] * Mlp[k];
                }
            } else {
                for (int k = 1; k < 512; k++) {
                    float ff = (float)k * 48000.0f / 1024.0f;
                    double fd = (double)k * 48000.0 / 1024.0;
                    float php, plp;
                    if (m == 1) { php = powf(ff/800.0f, mfo); plp = powf(ff/9000.0f, mfo); }
                    else if (m == 2) { php = powf(800.0f/ff, fo); plp = powf(ff/9000.0f, mfo); }
                    else if (m == 3) { float khp = 800.0f*1024.0f/48000.0f, klp = 9000.0f*1024.0f/48000.0f; php = powf(khp/(float)k, fo); plp = powf(klp/(float)k, fo); }
                    else if (m == 4) { float khp = 800.0f*1024.0f/48000.0f, klp = 9000.0f*1024.0f/48000.0f; php = powf((float)k/khp, mfo); plp = powf((float)k/klp, mfo); }
                    else if (m == 11) { php = powf(10.0f, fo*log10f(800.0f/ff)); plp = powf(10.0f, fo*log10f(9000.0f/ff)); }
                    else if (m == 12) { float w = (float)k/1024.0f, wh = 800.0f/48000.0f, wl = 9000.0f/48000.0f; php = powf(wh/w, fo); plp = powf(wl/w, fo); }
                    else if (m == 13) { php = expf(fo*logf(800.0f/ff)); plp = expf(fo*logf(9000.0f/ff)); }
                    else if (m == 18) { php = (float)pow(800.0/fd, ord); plp = (float)pow(9000.0/fd, ord); }
                    else { php = powf(800.0f/ff, fo); plp = powf(9000.0f/ff, fo); }
                    Mhp[k] = 1.0f / (1.0f + php);
                    Hlp[k] = 1.0f / (1.0f + plp);
                    Mlp[k] = 1.0f - Hlp[k];
                    M[k] = (m == 10) ? (Mhp[k] - Mhp[k]*Hlp[k]) : (Mhp[k] * Mlp[k]);
                }
            }
            /* R */
            r512[0] = 0.0f;
            for (int k = 1; k < 512; k++) {
                if (m == 8) { float t = W12r[k]*Mhp[k]; r512[k] = t - t*Hlp[k]; t = W12i[k]*Mhp[k]; i512[k] = t - t*Hlp[k]; }
                else if (m == 9) { r512[k] = (W12r[k] - W12r[k]*Hlp[k])*Mhp[k]; i512[k] = (W12i[k] - W12i[k]*Hlp[k])*Mhp[k]; }
                else { r512[k] = M[k]*W12r[k]; i512[k] = M[k]*W12i[k]; }
            }
            i512[0] = +hypotf(r512[511], i512[511]);
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
            vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            conv1536_sh256(h1k, out512);
            float mxR; int eqR = cnt_eq(refR, out512, &mxR);

            /* L */
            r512[0] = 1.0f;
            for (int k = 1; k < 512; k++) {
                r512[k] = M[k]*(W11r[k]-1.0f)+1.0f; i512[k] = M[k]*W11i[k];
            }
            i512[0] = (i512[511]<0?-1.0f:1.0f)*hypotf(r512[511], i512[511]);
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
            vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            conv1536_sh256(h1k, out512);
            float mxL; int eqL = cnt_eq(refL, out512, &mxL);
            if (eqR >= 30 || mxR < 2e-8 || m <= 6 || m == 10 || m == 13 || m == 18)
                printf("  %-65s | R=%3d(%.1e) L=%3d(%.1e)\n", names[m], eqR, mxR, eqL, mxL);
        }
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step70.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step70.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep70.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep70.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.crack_M_last_ulp.argtypes = [_fp]*10
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
pos = 29 * 512 + 256
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0

LBo1, RBo1 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 5, 1.0), ("XTC", 7, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)
LBo4, RBo4 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)

lib.crack_M_last_ulp(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                     ptr(array.array("f", LBo1[29*512:30*512])), ptr(array.array("f", RBo1[29*512:30*512])),
                     ptr(array.array("f", LBo4[29*512:30*512])), ptr(array.array("f", RBo4[29*512:30*512])),
                     ptr(array.array("f", RBo4[29*512:30*512])), ptr(array.array("f", RBo4[29*512:30*512])))
