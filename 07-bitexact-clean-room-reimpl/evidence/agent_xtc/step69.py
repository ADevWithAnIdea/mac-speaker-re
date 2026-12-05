"""Step 69: Nail the EXACT 0-ULP M[k] crossover formula on Stage B noopt R & L (order=1 and order=4)!
Check every f32/f64/rad/sqrt/1-x/pow/powf/exp/log/vDSP variant directly against both Stage B noopt AND dM[465], dM[488]!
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

void crack_M_30(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                const float *refBL_o1, const float *refBR_o1,
                const float *refBL_o4, const float *refBR_o4) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024], out512[512];
    DSPSplitComplex O = {o512r, o512i};
    float sc = 1.0f / 1024.0f;

    /* First print what 1 - 1/(1+(lp/f)^4) vs f64 gives at k=450,456,463,465,473,488,503! */
    printf("=== Compare dM at high-|W12| bins vs Oracle observed dM ===\n");
    printf("  Oracle obs (o=4): k450=-2.94e-8 k456=+6.04e-8 k463=+1.96e-8 k465=+4.20e-8 k473=+5.10e-8 k488=-1.26e-8\n");
    int ks[6] = {450, 456, 463, 465, 473, 488};
    const char *cnames[] = {
        "c0: f32 LP=1-1/(1+(lp/f)^4)",
        "c1: f32 LP=1-(float)(1/(1+(lp/f)^4))",
        "c2: f32 LP=1/(1+(f/lp)^4) via sqrt^2",
        "c3: f32 LP=1 - (1/sqrt(1+(lp/f)^4))^2",
        "c4: f32 LP=1 - (1/(1+powf(lp/f, 4))) [2*pi*f]",
        "c5: f32 LP=1 - (f/(f+lp)) [o=1] / powf",
        "c6: f32 LP = 1 - powf(f/lp,4)/(1+powf(f/lp,4))",
        "c7: f32 LP = (1 - 1/(1+(lp/f)^4)) * HP [HP=1/(1+(hp/f)^4)]",
        "c8: f32 LP = 1 - (float)(pow(f/lp,4)/(1+pow(f/lp,4)))",
        "c9: f32 M = (1 - 1/(1+(f/hp)^4)) - (1 - 1/(1+(f/lp)^4)) [Wait: = LP(hp)? No, LP(lp)-LP(hp)]",
    };
    for (int c = 0; c < 9; c++) {
        printf("  %-58s:", cnames[c]);
        for (int j = 0; j < 6; j++) {
            int k = ks[j];
            double fd = (double)k * 48000.0 / 1024.0;
            float ff = (float)k * 48000.0f / 1024.0f;
            double Mex = (1.0/(1.0+pow(800.0/fd,4.0))) * (1.0/(1.0+pow(fd/9000.0,4.0)));
            float Mhp = 1.0f / (1.0f + powf(800.0f / ff, 4.0f));
            float Mlp = 0.0f;
            if (c == 0) Mlp = 1.0f - 1.0f / (1.0f + powf(9000.0f / ff, 4.0f));
            else if (c == 1) Mlp = 1.0f - (float)(1.0 / (1.0 + pow(9000.0 / fd, 4.0)));
            else if (c == 2) { float t = 1.0f / sqrtf(1.0f + powf(ff / 9000.0f, 4.0f)); Mlp = t * t; }
            else if (c == 3) { float t = 1.0f / sqrtf(1.0f + powf(9000.0f / ff, 4.0f)); Mlp = 1.0f - t * t; }
            else if (c == 4) { float w = 2.0f*(float)M_PI*ff, wl = 2.0f*(float)M_PI*9000.0f; Mlp = 1.0f - 1.0f/(1.0f+powf(wl/w, 4.0f)); }
            else if (c == 5) { float r = powf(ff/9000.0f, 4.0f); Mlp = 1.0f - r/(1.0f + r); }
            else if (c == 6) { float r = powf(ff/9000.0f, 4.0f); Mlp = 1.0f - (r / (1.0f + r)); }
            else if (c == 7) { Mlp = 1.0f - 1.0f / (1.0f + powf(9000.0f / ff, 4.0f)); }
            else if (c == 8) { double r = pow(fd/9000.0, 4.0); Mlp = 1.0f - (float)(r / (1.0 + r)); }
            float M = Mhp * Mlp;
            printf(" %+.2e", (double)M - Mex);
        }
        printf("\n");
    }

    /* NOW TEST 20 FULL CANDIDATES ON Stage B noopt R & L (order=1 AND order=4)!
     * Especially:
     *   - M_lp = 1 - r/(1+r)  [r = (f/lp)^o]
     *   - M_hp = 1 - 1/(1+(f/hp)^o), M_lp = 1 - r/(1+r)
     *   - M_hp = 1 - (hp/f)^o/(1+(hp/f)^o)
     *   - M = (1 - a) * (1 - b) where a = 1/(1+(f/hp)^o), b = 1/(1+(lp/f)^o)
     *   - M = 1 - (a + b - a*b)  [complement of stopband!!]
     *   - W11 = W11 + (1 - M)*(1 - W11) = W11*(1 - (1-M)) + (1-M)
     *   - W12 = W12 - (1 - M)*W12
     *   - vDSP_vsub / vDSP_vadd / vDSP_vmul / vDSP_vsma / vDSP_vmsa!
     */
    const char *mnames[] = {
        "m0: HP=1/(1+(hp/f)^o), LP=1-r/(1+r) [r=(f/lp)^o, f32]",
        "m1: HP=1/(1+(hp/f)^o), LP=1-1/(1+(lp/f)^o) [f32]",
        "m2: HP=1-(hp/f)^o/(1+(hp/f)^o), LP=1-(f/lp)^o/(1+(f/lp)^o)",
        "m3: HP=1-1/(1+(f/hp)^o), LP=1-(f/lp)^o/(1+(f/lp)^o)",
        "m4: a=1/(1+(f/hp)^o), b=1/(1+(lp/f)^o), M=1-(a+b-a*b)",
        "m5: a=1/(1+(f/hp)^o), b=r/(1+r), M=1-(a+b-a*b)",
        "m6: HP=1/(1+(hp/f)^o), LP=1-1/(1+(lp/f)^o), f64 pow -> f32 1/(1+p)",
        "m7: HP=1/(1+(hp/f)^o), LP=1-r/(1+r) [f64 pow -> f32]",
        "m8: HP=1/(1+(hp/f)^o) via 1/sqrt^2, LP=1-1/sqrt(1+(lp/f)^o)^2",
        "m9: HP=1/(1+(hp/f)^o), LP=1-1/(1+(lp/f)^o), W12 = W12*(1-b)*HP",
        "m10: a=1/(1+(f/hp)^o), b=1/(1+(lp/f)^o), W = W*(1-a), then W = W*(1-b)",
        "m11: M = (1 - a) * (1 - b), W11 = (1-M)*1 + M*W11, W12 = M*W12 [1-M in f32!]",
        "m12: Linkwitz-Riley complex H_lp(jw) = 1/(1 + j*(f/lp))? (check o=1!)",
        "m13: M_hp = 1/(1+(hp/f)^o), M_lp = 1/(1+(f/lp)^o), W12 = W12 - (1-M)*W12",
        "m14: f64 M_hp, f64 M_lp, M = 1.0f - (float)(1.0 - M_hp*M_lp)",
        "m15: f32 M_hp = (float)(1/(1+(hp/f)^o)), M_lp = 1.0f - (float)(r/(1+r))",
        "m16: f32 HP=1-1/(1+(f/hp)^o), LP=1-1/(1+(lp/f)^o) [double f, double pow, float div]",
        "m17: f32 HP=1/(1+(hp/f)^o), LP=1-1/(1+(lp/f)^o) [double f, double pow, float div]",
        "m18: f32 HP=1-1/(1+(f/hp)^o), LP=1-1/(1+(lp/f)^o) [f32 powf, M_tot=1-(1-HP)-(1-LP)+(1-HP)*(1-LP)]",
        "m19: f32 HP=(f/hp)^o/(1+(f/hp)^o), LP=1-(f/lp)^o/(1+(f/lp)^o) [f32 powf]",
    };

    for (int oi = 0; oi < 2; oi++) {
        int ord = oi ? 4 : 1;
        const float *refL = oi ? refBL_o4 : refBL_o1;
        const float *refR = oi ? refBR_o4 : refBR_o1;
        printf("\n=== 20-CANDIDATE M[k] SWEEP (order = %d) ===\n", ord);
        for (int m = 0; m < 20; m++) {
            if (m == 12) continue;
            float M[512] = {0}, Mhp[512] = {0}, Mlp[512] = {0};
            for (int k = 1; k < 512; k++) {
                float ff = (float)k * 48000.0f / 1024.0f;
                double fd = (double)k * 48000.0 / 1024.0;
                float fo = (float)ord;
                if (m == 0) {
                    Mhp[k] = 1.0f / (1.0f + powf(800.0f/ff, fo));
                    float r = powf(ff/9000.0f, fo); Mlp[k] = 1.0f - r/(1.0f+r);
                    M[k] = Mhp[k] * Mlp[k];
                } else if (m == 1) {
                    Mhp[k] = 1.0f / (1.0f + powf(800.0f/ff, fo));
                    Mlp[k] = 1.0f - 1.0f / (1.0f + powf(9000.0f/ff, fo));
                    M[k] = Mhp[k] * Mlp[k];
                } else if (m == 2) {
                    float rh = powf(800.0f/ff, fo), rl = powf(ff/9000.0f, fo);
                    Mhp[k] = 1.0f - rh/(1.0f+rh); Mlp[k] = 1.0f - rl/(1.0f+rl);
                    M[k] = Mhp[k] * Mlp[k];
                } else if (m == 3) {
                    Mhp[k] = 1.0f - 1.0f/(1.0f+powf(ff/800.0f, fo));
                    float rl = powf(ff/9000.0f, fo); Mlp[k] = 1.0f - rl/(1.0f+rl);
                    M[k] = Mhp[k] * Mlp[k];
                } else if (m == 4) {
                    float a = 1.0f/(1.0f+powf(ff/800.0f, fo)), b = 1.0f/(1.0f+powf(9000.0f/ff, fo));
                    M[k] = 1.0f - (a + b - a*b);
                } else if (m == 5) {
                    float a = 1.0f/(1.0f+powf(ff/800.0f, fo)), r = powf(ff/9000.0f, fo), b = r/(1.0f+r);
                    M[k] = 1.0f - (a + b - a*b);
                } else if (m == 6) {
                    Mhp[k] = 1.0f / (1.0f + (float)pow(800.0/fd, ord));
                    Mlp[k] = 1.0f - 1.0f / (1.0f + (float)pow(9000.0/fd, ord));
                    M[k] = Mhp[k] * Mlp[k];
                } else if (m == 7) {
                    Mhp[k] = 1.0f / (1.0f + (float)pow(800.0/fd, ord));
                    float r = (float)pow(fd/9000.0, ord); Mlp[k] = 1.0f - r/(1.0f+r);
                    M[k] = Mhp[k] * Mlp[k];
                } else if (m == 8) {
                    float th = 1.0f/sqrtf(1.0f+powf(800.0f/ff, fo)), tl = 1.0f/sqrtf(1.0f+powf(9000.0f/ff, fo));
                    Mhp[k] = th*th; Mlp[k] = 1.0f - tl*tl; M[k] = Mhp[k]*Mlp[k];
                } else if (m == 9) {
                    Mhp[k] = 1.0f / (1.0f + powf(800.0f/ff, fo));
                    Mlp[k] = 1.0f - 1.0f / (1.0f + powf(9000.0f/ff, fo));
                    M[k] = Mhp[k] * Mlp[k];
                } else if (m == 10) {
                    Mhp[k] = 1.0f - 1.0f/(1.0f+powf(ff/800.0f, fo));
                    Mlp[k] = 1.0f - 1.0f/(1.0f+powf(9000.0f/ff, fo));
                    M[k] = Mhp[k] * Mlp[k];
                } else if (m == 11) {
                    Mhp[k] = 1.0f - 1.0f/(1.0f+powf(ff/800.0f, fo));
                    Mlp[k] = 1.0f - 1.0f/(1.0f+powf(9000.0f/ff, fo));
                    M[k] = Mhp[k] * Mlp[k];
                } else if (m == 13) {
                    Mhp[k] = 1.0f/(1.0f+powf(800.0f/ff, fo));
                    Mlp[k] = 1.0f/(1.0f+powf(ff/9000.0f, fo));
                    M[k] = Mhp[k] * Mlp[k];
                } else if (m == 14) {
                    double Md = (1.0/(1.0+pow(800.0/fd, ord))) * (1.0/(1.0+pow(fd/9000.0, ord)));
                    M[k] = 1.0f - (float)(1.0 - Md);
                } else if (m == 15) {
                    Mhp[k] = (float)(1.0/(1.0+pow(800.0/fd, ord)));
                    double r = pow(fd/9000.0, ord); Mlp[k] = 1.0f - (float)(r/(1.0+r));
                    M[k] = Mhp[k] * Mlp[k];
                } else if (m == 16) {
                    Mhp[k] = 1.0f - (float)(1.0/(1.0+pow(fd/800.0, ord)));
                    Mlp[k] = 1.0f - (float)(1.0/(1.0+pow(9000.0/fd, ord)));
                    M[k] = Mhp[k] * Mlp[k];
                } else if (m == 17) {
                    Mhp[k] = (float)(1.0/(1.0+pow(800.0/fd, ord)));
                    Mlp[k] = 1.0f - (float)(1.0/(1.0+pow(9000.0/fd, ord)));
                    M[k] = Mhp[k] * Mlp[k];
                } else if (m == 18) {
                    float a = 1.0f/(1.0f+powf(ff/800.0f, fo)), b = 1.0f/(1.0f+powf(9000.0f/ff, fo));
                    M[k] = 1.0f - a - b + a*b;
                } else if (m == 19) {
                    float rh = powf(ff/800.0f, fo), rl = powf(ff/9000.0f, fo);
                    Mhp[k] = rh/(1.0f+rh); Mlp[k] = 1.0f - rl/(1.0f+rl);
                    M[k] = Mhp[k] * Mlp[k];
                }
            }
            /* R */
            r512[0] = 0.0f;
            for (int k = 1; k < 512; k++) {
                if (m == 9 || m == 10) { r512[k] = (W12r[k]*Mlp[k])*Mhp[k]; i512[k] = (W12i[k]*Mlp[k])*Mhp[k]; }
                else if (m == 13) { float om = 1.0f - M[k]; r512[k] = W12r[k] - om*W12r[k]; i512[k] = W12i[k] - om*W12i[k]; }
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
                if (m == 11) { float om = 1.0f - M[k]; r512[k] = om + M[k]*W11r[k]; i512[k] = M[k]*W11i[k]; }
                else if (m == 13) { float om = 1.0f - M[k]; r512[k] = W11r[k] + om*(1.0f - W11r[k]); i512[k] = W11i[k] - om*W11i[k]; }
                else { r512[k] = M[k]*(W11r[k]-1.0f)+1.0f; i512[k] = M[k]*W11i[k]; }
            }
            i512[0] = (i512[511]<0?-1.0f:1.0f)*hypotf(r512[511], i512[511]);
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
            vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            conv1536_sh256(h1k, out512);
            float mxL; int eqL = cnt_eq(refL, out512, &mxL);
            printf("  %-65s | R=%3d(%.1e) L=%3d(%.1e)\n", mnames[m], eqR, mxR, eqL, mxL);
        }
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step69.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step69.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep69.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep69.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.crack_M_30.argtypes = [_fp]*8
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
pos = 29 * 512 + 256
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0

LBo1, RBo1 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 5, 1.0), ("XTC", 7, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)
LBo4, RBo4 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)

lib.crack_M_30(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
               ptr(array.array("f", LBo1[29*512:30*512])), ptr(array.array("f", RBo1[29*512:30*512])),
               ptr(array.array("f", LBo4[29*512:30*512])), ptr(array.array("f", RBo4[29*512:30*512])))
