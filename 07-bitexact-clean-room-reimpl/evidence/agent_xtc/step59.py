"""Step 59:
1. Subtract ref_noopt[256+n] - ref_opt20ms[256+n] for n=0..30!
   Is it a constant (DC offset only) or tap-varying?!
2. Fix Stage B noopt L nyq_sgn=-1 AND diagnose the 2.33e-8 residual on Stage B noopt L & R!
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

N = 16384
pos = 29 * 512 + 256
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0

# 1. Stage A gd=0% noopt vs opt=ON len=20ms (BOTH Conv1536!!)
Lno, Rno = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)
L20, R20 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 12, 20.0)]), 2)

print("=== 1. ref_opt20ms[256+n] - ref_noopt[256+n] (BOTH Conv1536, gd=0%, Tukey=0, Stage A!) ===")
diffs_L = [L20[pos+n] - Lno[pos+n] for n in range(256)]
diffs_R = [R20[pos+n] - Rno[pos+n] for n in range(256)]
mean_L = sum(diffs_L) / len(diffs_L)
mean_R = sum(diffs_R) / len(diffs_R)
print(f"  L: mean={mean_L:+.9f}, min-mean={min(diffs_L)-mean_L:+.3e}, max-mean={max(diffs_L)-mean_L:+.3e}")
print(f"  R: mean={mean_R:+.9f}, min-mean={min(diffs_R)-mean_R:+.3e}, max-mean={max(diffs_R)-mean_R:+.3e}")
for n in range(20):
    print(f"  n={n:2d}: L_diff-mean={diffs_L[n]-mean_L:+.3e}  R_diff-mean={diffs_R[n]-mean_R:+.3e}")

# 2. Check Stage B noopt L & R!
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

void crack_xover_noopt(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                       const float *refBL, const float *refBR) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024], out512[512];

    /* Test Xover M[k] variants on Stage B noopt (L and R)!
     * Wait: Remember Butterworth squared magnitude is 1/(1+(f/fc)^(2*order)) or 1/(1+(f/fc)^order)!
     * What about:
     *   0: f64 M_hp * M_lp, nyq = sgn * |E[511]|
     *   1: f32 M_hp * M_lp (powf), nyq = sgn * |E[511]|
     *   2: f32 M_hp * M_lp, nyq = sgn * M[511] * |W[511]| (for L: M[511]*(-|W11[511]|) + (1-M[511])*1.0?!)
     *   3: f64 M_hp * M_lp, nyq = M[511]*(-|W11[511]|) + (1-M[511])*1.0 (L) / M[511]*|W12[511]| (R)
     *   4: f64 M_hp * M_lp with f_nyq = 24000 Hz! nyq = M(24k)*(-|W11[511]|) + (1-M(24k))
     *   5: f32 M_hp * M_lp with f = k * (48000.0f / 1024.0f), f_nyq = 24000.0f
     *   6: f32 (float)M_hp_f64 * (float)M_lp_f64, then f32 M*(W-1)+1
     *   7: f32 M = (1 - 1/(1+(f/hp)^4)) * (1/(1+(f/lp)^4)) [Wait: 1 - LP(hp) = (f/hp)^4 / (1+(f/hp)^4)!!]
     *   8: f64 M = ((f/hp)^4 / (1+(f/hp)^4)) * (1/(1+(f/lp)^4))
     *   9: f32 M = 1/(1+(hp/f)^4) * 1/(1+(f/lp)^4) computed via 1 / ((1+(hp/f)^4)*(1+(f/lp)^4))
     *  10: f64 M computed via 1 / ((1+(hp/f)^4)*(1+(f/lp)^4))
     *  11: f32 M_hp = 1/(1+powf(hp/f, 4)), M_lp = 1/(1+powf(f/lp, 4)), W_eff = M_lp*(M_hp*(W-1)+1) (sequential!)
     *  12: f64 sequential HP then LP!
     *  13: f64 M(k) with df = 48000.0/1024.0, nyq = -|E[511]| for L, +|E[511]| for R
     */
    const char *names[] = {
        "0: f64 M_hp*M_lp, nyq=sgn*|E511|",
        "1: f32 powf M_hp*M_lp, nyq=sgn*|E511|",
        "2: f32 M_hp*M_lp, nyq=M511*Wnyq + (1-M511)",
        "3: f64 M_hp*M_lp, nyq=M511*Wnyq + (1-M511)",
        "4: f64 M(24k) nyq=M(24k)*Wnyq + (1-M(24k))",
        "5: f32 M(24k) nyq=M(24k)*Wnyq + (1-M(24k))",
        "6: f32 (f64 M) -> f32 M*(W-1)+1, nyq=sgn*|E511|",
        "7: f32 (f/hp)^4/(1+(f/hp)^4) * 1/(1+(f/lp)^4)",
        "8: f64 (f/hp)^4/(1+(f/hp)^4) * 1/(1+(f/lp)^4)",
        "9: f32 1/((1+(hp/f)^4)*(1+(f/lp)^4))",
        "10: f64 1/((1+(hp/f)^4)*(1+(f/lp)^4))",
        "11: f32 sequential HP then LP",
        "12: f64 sequential HP then LP",
        "13: f64 M_hp*M_lp, nyq = -|E511| (L) / +|E511| (R)",
        "14: f64 M_hp*M_lp, nyq = E511.r",
        "15: f32 M_hp*M_lp, nyq = (1-M511)*1 + M511*(+|W511|)",
    };

    for (int ch = 0; ch < 2; ch++) {
        printf("\n=== Stage B noopt %s (Conv1536) ===\n", ch ? "R (W12)" : "L (W11)");
        const float *Wr = ch ? W12r : W11r;
        const float *Wi = ch ? W12i : W11i;
        const float *ref = ch ? refBR : refBL;
        float w_nyq = (ch ? +1.0f : -1.0f) * hypotf(Wr[511], Wi[511]);

        for (int m = 0; m < 16; m++) {
            r512[0] = ch ? 0.0f : 1.0f;
            double M511 = 0, M512 = 0;
            for (int k = 1; k < 512; k++) {
                double fd = (double)k * 48000.0 / 1024.0;
                float ff = (float)k * 48000.0f / 1024.0f;
                if (m==0 || m==3 || m==4 || m==8 || m==10 || m==12 || m==13 || m==14) {
                    double hp = (m==8) ? (pow(fd/800.0,4.0)/(1.0+pow(fd/800.0,4.0))) : (1.0/(1.0+pow(800.0/fd,4.0)));
                    double lp = 1.0 / (1.0 + pow(fd/9000.0, 4.0));
                    double M = (m==10) ? (1.0/((1.0+pow(800.0/fd,4.0))*(1.0+pow(fd/9000.0,4.0)))) : (hp * lp);
                    if (k == 511) M511 = M;
                    if (m == 12) {
                        if (ch == 0) {
                            double r1 = hp*((double)Wr[k]-1.0)+1.0, i1 = hp*(double)Wi[k];
                            r512[k] = (float)(lp*(r1-1.0)+1.0); i512[k] = (float)(lp*i1);
                        } else { r512[k]=(float)(lp*(hp*(double)Wr[k])); i512[k]=(float)(lp*(hp*(double)Wi[k])); }
                    } else {
                        if (ch == 0) { r512[k] = (float)(M*((double)Wr[k]-1.0)+1.0); i512[k] = (float)(M*(double)Wi[k]); }
                        else { r512[k] = (float)(M*(double)Wr[k]); i512[k] = (float)(M*(double)Wi[k]); }
                    }
                } else {
                    float hp, lp, M;
                    if (m == 6) {
                        double hpd = 1.0/(1.0+pow(800.0/fd,4.0)), lpd = 1.0/(1.0+pow(fd/9000.0,4.0));
                        M = (float)(hpd * lpd);
                        hp = (float)hpd; lp = (float)lpd;
                    } else {
                        hp = (m==7) ? (powf(ff/800.0f,4.0f)/(1.0f+powf(ff/800.0f,4.0f))) : (1.0f/(1.0f+powf(800.0f/ff,4.0f)));
                        lp = 1.0f / (1.0f + powf(ff/9000.0f, 4.0f));
                        M = (m==9) ? (1.0f/((1.0f+powf(800.0f/ff,4.0f))*(1.0f+powf(ff/9000.0f,4.0f)))) : (hp * lp);
                    }
                    if (k == 511) M511 = M;
                    if (m == 11) {
                        if (ch == 0) {
                            float r1 = hp*(Wr[k]-1.0f)+1.0f, i1 = hp*Wi[k];
                            r512[k] = lp*(r1-1.0f)+1.0f; i512[k] = lp*i1;
                        } else { r512[k]=lp*(hp*Wr[k]); i512[k]=lp*(hp*Wi[k]); }
                    } else {
                        if (ch == 0) { r512[k] = M*(Wr[k]-1.0f)+1.0f; i512[k] = M*Wi[k]; }
                        else { r512[k] = M*Wr[k]; i512[k] = M*Wi[k]; }
                    }
                }
            }
            M512 = (1.0/(1.0+pow(800.0/24000.0,4.0))) * (1.0/(1.0+pow(24000.0/9000.0,4.0)));
            if (m == 2 || m == 3) {
                i512[0] = (ch == 0) ? (float)(M511 * (double)w_nyq + (1.0 - M511)) : (float)(M511 * (double)w_nyq);
            } else if (m == 4 || m == 5) {
                i512[0] = (ch == 0) ? (float)(M512 * (double)w_nyq + (1.0 - M512)) : (float)(M512 * (double)w_nyq);
            } else if (m == 13) {
                i512[0] = (ch ? +1.0f : -1.0f) * hypotf(r512[511], i512[511]);
            } else if (m == 14) {
                i512[0] = r512[511];
            } else if (m == 15) {
                i512[0] = (ch == 0) ? (float)(M511 * (double)hypotf(Wr[511],Wi[511]) + (1.0 - M511)) : (float)(M511 * (double)hypotf(Wr[511],Wi[511]));
            } else {
                i512[0] = (ch ? +1.0f : -1.0f) * hypotf(r512[511], i512[511]);
            }

            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            DSPSplitComplex O={o512r,o512i}; vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
            float sc=1.0f/1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            conv1536_sh256(h1k, out512);
            int eq=0, mu=0; float mx=0;
            for (int i=193; i<512; i++) {
                uint32_t ua, ub; memcpy(&ua,&ref[i],4); memcpy(&ub,&out512[i],4);
                if(ua==ub) eq++;
                else { float d=fabsf(ref[i]-out512[i]); if(d>mx)mx=d; if((ua>>31)==(ub>>31)){int u=abs((int)ua-(int)ub); if(u>mu)mu=u;} }
            }
            printf("  %-50s | eq=%3d/319 mu=%7d mx=%.2e\n", names[m], eq, mu, mx);
        }
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step59.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step59.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep59.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep59.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.crack_xover_noopt.argtypes = [_fp]*6
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

LB, RB = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)

lib.crack_xover_noopt(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                      ptr(array.array("f", LB[29*512:30*512])), ptr(array.array("f", RB[29*512:30*512])))
