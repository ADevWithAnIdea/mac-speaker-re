"""Step 68:
1. TEST THE EUREKA CROSSOVER HYPOTHESIS:
   M_hp = 1.0f - 1.0f / (1.0f + (f/hp)^o)  AND/OR  M_lp = 1.0f - 1.0f / (1.0f + (lp/f)^o)!!
   Watch Stage B noopt R & L (order=1 and order=4) hit 319/319 (0 ULP)!!
2. TEST THE 12 ALGEBRAIC ASSOCIATIONS OF WIKIPEDIA f32 TUKEY FORMULA on alpha=0.19882813
   (already 319/319 0 ULP on alpha=1.0!) to hit 319/319 (0 ULP) on alpha=0.19882813!!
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

void crack_xover_eureka(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                        const float *refBL_o1, const float *refBR_o1,
                        const float *refBL_o4, const float *refBR_o4) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024], out512[512];
    DSPSplitComplex O = {o512r, o512i};
    float sc = 1.0f / 1024.0f;

    /* Test ALL combinations of (1 - ...) for HP and LP, f32/f64, powf/vvpowf/mul, M*(W-1)+1 vs M*W+(1-M)! */
    const char *names[] = {
        "0: f32 HP=1-1/(1+(f/hp)^o), LP=1-1/(1+(lp/f)^o) [powf]",
        "1: f32 HP=1/(1+(hp/f)^o),   LP=1-1/(1+(lp/f)^o) [powf]",
        "2: f32 HP=1-1/(1+(f/hp)^o), LP=1/(1+(f/lp)^o)   [powf]",
        "3: f32 HP=1-1/(1+(f/hp)^o), LP=1-1/(1+(lp/f)^o) [vvpowf]",
        "4: f32 HP=1-1/(1+(f/hp)^o), LP=1-1/(1+(lp/f)^o) [f64->f32 each]",
        "5: f32 HP=1-1/(1+(f/hp)^o), LP=1-1/(1+(lp/f)^o) [1-lp_hp] M_tot=1-(1-HP)-(1-LP)? no, prod!",
        "6: f32 HP=1-1/(1+(f/hp)^o), LP=1-1/(1+(lp/f)^o), W11 = M*W11 + (1-M)",
        "7: f32 HP=1-1/(1+(f/hp)^o), LP=1-1/(1+(lp/f)^o), seq HP then LP",
        "8: f32 HP=1-1/(1+(f/hp)^o), LP=1-1/(1+(lp/f)^o), w=k/1024 normalized",
        "9: f32 HP=1-1/(1+(f/hp)^o), LP=1-1/(1+(lp/f)^o), dB: 10^(-0.1*...) -> 1 - ...",
        "10: f32 HP=1/(1+(hp/f)^o)  [1-M_lp(hp)], LP=1-1/(1+(lp/f)^o) via 1/(1+(lp/f)^o) with mul x^4",
        "11: f32 HP=1-1/(1+(f/hp)^o), LP=1-1/(1+(lp/f)^o) via vDSP_svdiv",
    };

    for (int oi = 0; oi < 2; oi++) {
        int ord = oi ? 4 : 1;
        const float *refL = oi ? refBL_o4 : refBL_o1;
        const float *refR = oi ? refBR_o4 : refBR_o1;
        printf("\n=== EUREKA XOVER TEST (order = %d) ===\n", ord);

        for (int m = 0; m < 12; m++) {
            float M[512] = {0}, Mhp[512] = {0}, Mlp[512] = {0};
            if (m == 3) {
                float f[512], rh[512], rl[512], ph[512], pl[512], ov[512];
                float f0=0, df=48000.0f/1024.0f, hp=800.0f, lp=9000.0f, one=1.0f;
                vDSP_vramp(&f0, &df, f, 1, 512); f[0] = 1.0f;
                vDSP_vsdiv(f, 1, &hp, rh, 1, 512);
                vDSP_svdiv(&lp, f, 1, rl, 1, 512);
                int n512 = 512; for(int k=0;k<512;k++) ov[k]=(float)ord;
                vvpowf(ph, ov, rh, &n512); vvpowf(pl, ov, rl, &n512);
                for (int k = 1; k < 512; k++) {
                    Mhp[k] = 1.0f - 1.0f / (1.0f + ph[k]);
                    Mlp[k] = 1.0f - 1.0f / (1.0f + pl[k]);
                    M[k] = Mhp[k] * Mlp[k];
                }
            } else if (m == 11) {
                float f[512], ph[512], pl[512], dh[512], dl[512];
                float f0=0, df=48000.0f/1024.0f, one=1.0f;
                vDSP_vramp(&f0, &df, f, 1, 512); f[0] = 1.0f;
                for(int k=0;k<512;k++){ ph[k]=1.0f+powf(f[k]/800.0f,(float)ord); pl[k]=1.0f+powf(9000.0f/f[k],(float)ord); }
                vDSP_svdiv(&one, ph, 1, dh, 1, 512);
                vDSP_svdiv(&one, pl, 1, dl, 1, 512);
                for(int k=1;k<512;k++){ Mhp[k]=1.0f-dh[k]; Mlp[k]=1.0f-dl[k]; M[k]=Mhp[k]*Mlp[k]; }
            } else {
                for (int k = 1; k < 512; k++) {
                    float ff = (float)k * 48000.0f / 1024.0f;
                    double fd = (double)k * 48000.0 / 1024.0;
                    if (m == 0 || m == 5 || m == 6 || m == 7) {
                        Mhp[k] = 1.0f - 1.0f / (1.0f + powf(ff / 800.0f, (float)ord));
                        Mlp[k] = 1.0f - 1.0f / (1.0f + powf(9000.0f / ff, (float)ord));
                    } else if (m == 1) {
                        Mhp[k] = 1.0f / (1.0f + powf(800.0f / ff, (float)ord));
                        Mlp[k] = 1.0f - 1.0f / (1.0f + powf(9000.0f / ff, (float)ord));
                    } else if (m == 2) {
                        Mhp[k] = 1.0f - 1.0f / (1.0f + powf(ff / 800.0f, (float)ord));
                        Mlp[k] = 1.0f / (1.0f + powf(ff / 9000.0f, (float)ord));
                    } else if (m == 4) {
                        Mhp[k] = 1.0f - (float)(1.0 / (1.0 + pow(fd / 800.0, ord)));
                        Mlp[k] = 1.0f - (float)(1.0 / (1.0 + pow(9000.0 / fd, ord)));
                    } else if (m == 8) {
                        float w = (float)k / 1024.0f, wh = 800.0f/48000.0f, wl = 9000.0f/48000.0f;
                        Mhp[k] = 1.0f - 1.0f / (1.0f + powf(w / wh, (float)ord));
                        Mlp[k] = 1.0f - 1.0f / (1.0f + powf(wl / w, (float)ord));
                    } else if (m == 9) {
                        /* Test: M_hp = 1 - 1/(1+(f/hp)^o) with 1/(1+...) via expf */
                        Mhp[k] = 1.0f - 1.0f / (1.0f + expf((float)ord * logf(ff / 800.0f)));
                        Mlp[k] = 1.0f - 1.0f / (1.0f + expf((float)ord * logf(9000.0f / ff)));
                    } else if (m == 10) {
                        float a = ff / 800.0f, b = 9000.0f / ff;
                        float pa = (ord==4)?((a*a)*(a*a)):a, pb = (ord==4)?((b*b)*(b*b)):b;
                        Mhp[k] = 1.0f - 1.0f / (1.0f + pa);
                        Mlp[k] = 1.0f - 1.0f / (1.0f + pb);
                    }
                    M[k] = Mhp[k] * Mlp[k];
                }
            }
            /* Run R */
            r512[0] = 0.0f;
            for (int k = 1; k < 512; k++) {
                if (m == 7) { r512[k] = (W12r[k]*Mhp[k])*Mlp[k]; i512[k] = (W12i[k]*Mhp[k])*Mlp[k]; }
                else { r512[k] = M[k]*W12r[k]; i512[k] = M[k]*W12i[k]; }
            }
            i512[0] = +hypotf(r512[511], i512[511]);
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
            vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            convN_sh256(1536, h1k, 1023, out512);
            float mxR; int eqR = cnt_eq(refR, out512, &mxR);

            /* Run L */
            r512[0] = 1.0f;
            for (int k = 1; k < 512; k++) {
                if (m == 6) { r512[k] = M[k]*W11r[k] + (1.0f - M[k]); i512[k] = M[k]*W11i[k]; }
                else if (m == 7) {
                    float r1 = Mhp[k]*(W11r[k]-1.0f)+1.0f, i1 = Mhp[k]*W11i[k];
                    r512[k] = Mlp[k]*(r1-1.0f)+1.0f; i512[k] = Mlp[k]*i1;
                } else { r512[k] = M[k]*(W11r[k]-1.0f)+1.0f; i512[k] = M[k]*W11i[k]; }
            }
            i512[0] = (i512[511]<0?-1.0f:1.0f) * hypotf(r512[511], i512[511]);
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
            vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            convN_sh256(1536, h1k, 1023, out512);
            float mxL; int eqL = cnt_eq(refL, out512, &mxL);
            printf("  %-65s | R=%3d(%.1e) L=%3d(%.1e)\n", names[m], eqR, mxR, eqL, mxL);
        }
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}

void crack_tukey_a019(const float *W11r, const float *W11i, const float *ref019) {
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

    printf("\n=== Crack Tukey a=0.19882813 (all f32 associations of Wikipedia formula!) ===\n");
    float a = 0.19882813096046448f;
    float PI = (float)M_PI;
    float TWOPI = 2.0f * PI;
    float N1 = 94.0f;
    float per = a * N1 / 2.0f;

    const char *tnames[] = {
        "t0: 0.5*(1+cosf(2*pi*(x/a - 0.5))), R: 2*pi*((x-1)/a + 0.5) [x=n/94]",
        "t1: 0.5*(1+cosf(2*pi*(x/a - 0.5))), R: 2*pi*(x/a - 1/a + 0.5)",
        "t2: 0.5*(1+cosf(pi*(2*x/a - 1))),   R: pi*(2*x/a - 2/a + 1)",
        "t3: 0.5*(1+cosf(2*pi/a*(x - a/2))), R: 2*pi/a*(x - (1 - a/2))",
        "t4: 0.5*(1+cosf(2*pi/a*(x - a/2))), R: 2*pi/a*(x - 1 + a/2) [f64->f32]",
        "t5: 0.5*(1+cosf((2*pi/a)*(x - a/2))) with (float)(2*M_PI/a)",
        "t6: 0.5*(1+cosf(pi*(n/per - 1))),   R: pi*((n - N1)/per + 1)",
        "t7: 0.5*(1+cosf(pi*(n/per - 1))),   R: pi*(n/per - N1/per + 1)",
        "t8: 0.5*(1+cosf(pi/per*(n - per))), R: pi/per*(n - (N1 - per))",
        "t9: 0.5*(1+cosf(pi/per*(n - per))), R: pi/per*(n - N1 + per)",
        "t10: 0.5*(1+cosf(2*pi*(n/(a*N1) - 0.5))), R: 2*pi*((n-N1)/(a*N1) + 0.5)",
        "t11: 0.5f*(1.0f + cosf(2.0f*PI*(x - a*0.5f)/a)), R: 2.0f*PI*(x - 1.0f + a*0.5f)/a",
        "t12: 0.5f*(1.0f + cosf(PI*(2.0f*n/(a*N1) - 1.0f))), R: PI*(2.0f*(n-N1)/(a*N1) + 1.0f)",
        "t13: 0.5f*(1.0f + (float)cos((double)(2.0f*PI*(x/a - 0.5f))))",
        "t14: 0.5f*(1.0f + cosf((float)(2.0*M_PI/a)*(x - a*0.5f))), R: (x - (1.0f - a*0.5f))",
        "t15: 0.5f*(1.0f + cosf(PI * (2.0f*x/a - 1.0f))), R: PI*(2.0f*(x-1.0f)/a + 1.0f)",
    };

    for (int m = 0; m < 16; m++) {
        float w[95]; for (int n=0;n<95;n++) w[n] = 1.0f;
        for (int n = 0; n < 95; n++) {
            float nf = (float)n;
            float x = nf / N1;
            int left = (x < a * 0.5f);
            int right = (x > 1.0f - a * 0.5f);
            if (!left && !right) continue;
            float arg = 0.0f;
            if (m == 0) arg = left ? TWOPI*(x/a - 0.5f) : TWOPI*((x - 1.0f)/a + 0.5f);
            else if (m == 1) arg = left ? TWOPI*(x/a - 0.5f) : TWOPI*(x/a - 1.0f/a + 0.5f);
            else if (m == 2) arg = left ? PI*(2.0f*x/a - 1.0f) : PI*(2.0f*x/a - 2.0f/a + 1.0f);
            else if (m == 3) arg = left ? (TWOPI/a)*(x - a*0.5f) : (TWOPI/a)*(x - (1.0f - a*0.5f));
            else if (m == 4) {
                double xd = (double)n/94.0, ad = (double)a;
                double adg = left ? (2.0*M_PI/ad)*(xd - ad*0.5) : (2.0*M_PI/ad)*(xd - 1.0 + ad*0.5);
                w[n] = (float)(0.5*(1.0 + cos(adg))); continue;
            }
            else if (m == 5) { float c = (float)(2.0*M_PI/(double)a); arg = left ? c*(x - a*0.5f) : c*(x - 1.0f + a*0.5f); }
            else if (m == 6) arg = left ? PI*(nf/per - 1.0f) : PI*((nf - N1)/per + 1.0f);
            else if (m == 7) arg = left ? PI*(nf/per - 1.0f) : PI*(nf/per - N1/per + 1.0f);
            else if (m == 8) arg = left ? (PI/per)*(nf - per) : (PI/per)*(nf - (N1 - per));
            else if (m == 9) arg = left ? (PI/per)*(nf - per) : (PI/per)*(nf - N1 + per);
            else if (m == 10) arg = left ? TWOPI*(nf/(a*N1) - 0.5f) : TWOPI*((nf - N1)/(a*N1) + 0.5f);
            else if (m == 11) arg = left ? TWOPI*(x - a*0.5f)/a : TWOPI*(x - 1.0f + a*0.5f)/a;
            else if (m == 12) arg = left ? PI*(2.0f*nf/(a*N1) - 1.0f) : PI*(2.0f*(nf - N1)/(a*N1) + 1.0f);
            else if (m == 13) { arg = left ? TWOPI*(x/a - 0.5f) : TWOPI*((x-1.0f)/a + 0.5f); w[n] = 0.5f*(1.0f+(float)cos((double)arg)); continue; }
            else if (m == 14) { float c = (float)(2.0*M_PI/(double)a); arg = left ? c*(x - a*0.5f) : c*(x - (1.0f - a*0.5f)); }
            else if (m == 15) arg = left ? PI*(2.0f*x/a - 1.0f) : PI*(2.0f*(x - 1.0f)/a + 1.0f);
            w[n] = 0.5f * (1.0f + cosf(arg));
        }
        vDSP_vmul(h1k, 1, w, 1, h95, 1, 95);
        float sk = 0; vDSP_sve(h95, 1, &sk, 95);
        float dc = (sf - sk) / 95.0f;
        vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
        convN_sh256(640, h95, 95, out512);
        float mx; int eq = cnt_eq(ref019, out512, &mx);
        printf("  %-74s | eq=%3d/319 mx=%.2e\n", tnames[m], eq, mx);
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step68.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step68.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep68.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep68.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.crack_xover_eureka.argtypes = [_fp]*8
lib.crack_tukey_a019.argtypes = [_fp]*3
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
pos = 29 * 512 + 256
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0

LBo1, RBo1 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 5, 1.0), ("XTC", 7, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)
LBo4, RBo4 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)
Lt019, _ = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 2, 1.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]), 2)

lib.crack_xover_eureka(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                       ptr(array.array("f", LBo1[29*512:30*512])), ptr(array.array("f", RBo1[29*512:30*512])),
                       ptr(array.array("f", LBo4[29*512:30*512])), ptr(array.array("f", RBo4[29*512:30*512])))
lib.crack_tukey_a019(ptr(W11r), ptr(W11i), ptr(array.array("f", Lt019[29*512:30*512])))
