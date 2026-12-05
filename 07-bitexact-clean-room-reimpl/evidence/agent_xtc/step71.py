"""Step 71: CRACK L (W11) ON Stage B AND FULL STOCK AID37 TO LITERAL 0 ULP (512/512, memcmp == 0)!!
Now that M[k] = (1/(1+expf(hp_o*logf(hp_f/f)))) * (1 - 1/(1+expf(lp_o*logf(lp_f/f)))) hit 319/319 (0.0e+00) on R,
test how M[k] combines with W11 on L, and test FULL STOCK AID37 (blk 20 sh=0 and sh=256)!!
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

static void convN_imp(int Ndft, const float *h, int ntaps, int xidx, float *out512) {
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
    memset(tmp, 0, Ndft * 4); tmp[xidx] = 1.0f;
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

static int cnt_eq_range(const float *ref, const float *out, int s, int e, float *mx) {
    int eq = 0; *mx = 0;
    for (int i = s; i < e; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &out[i], 4);
        if (ua == ub) eq++;
        float d = fabsf(ref[i] - out[i]); if (d > *mx) *mx = d;
    }
    return eq;
}

void crack_L_and_stock(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                       const float *refBL_o4, const float *refBL_o1,
                       const float *refStock0_L, const float *refStock0_R,
                       const float *refStock256_L, const float *refStock256_R) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float *ph_r = a64(512), *ph_i = a64(512);
    float h1k[1024], h95[95], out512[512];
    DSPSplitComplex O = {o512r, o512i};
    float sc = 1.0f / 1024.0f;

    /* PART 1: Crack L (W11) on Stage B noopt (order=4 AND order=1) */
    printf("=== PART 1: Crack L (W11) combination with exact M[k] on Stage B noopt ===\n");
    const char *lnames[] = {
        "L0: M*(W11-1)+1 [no-fma]",
        "L1: M*W11 + (1-M) [no-fma]",
        "L2: fmaf(M, W11-1, 1)",
        "L3: fmaf(M, W11, 1-M)",
        "L4: seq HP then LP: r1=Mhp*W11+(1-Mhp); r2=Mlp*r1+(1-Mlp)",
        "L5: seq LP then HP: r1=Mlp*W11+(1-Mlp); r2=Mhp*r1+(1-Mhp)",
        "L6: M_dir = (1-Mhp) + (1-Mlp) - (1-Mhp)*(1-Mlp); M*W11 + M_dir",
        "L7: M_dir = 1 - Mhp*Mlp; M*W11 + M_dir [f32, scalar]",
        "L8: M_dir = (1-Mhp) + Mhp*Hlp; M*W11 + M_dir",
        "L9: r = W11*M + (1-M) via vDSP_vmul + vDSP_vadd",
        "L10: r = 1 - (1 - W11)*M",
        "L11: r = (1 - Mhp) + Mhp*(Mlp*W11 + Hlp)",
        "L12: r = Hlp + Mlp*(Mhp*W11 + (1-Mhp))",
    };

    for (int oi = 0; oi < 2; oi++) {
        int ord = oi ? 1 : 4;
        const float *refL = oi ? refBL_o1 : refBL_o4;
        printf("--- order = %d ---\n", ord);
        float M[512]={0}, Mhp[512]={0}, Hlp[512]={0}, Mlp[512]={0};
        for (int k = 1; k < 512; k++) {
            float ff = (float)k * 48000.0f / 1024.0f;
            Mhp[k] = 1.0f / (1.0f + expf((float)ord * logf(800.0f / ff)));
            Hlp[k] = 1.0f / (1.0f + expf((float)ord * logf(9000.0f / ff)));
            Mlp[k] = 1.0f - Hlp[k];
            M[k] = Mhp[k] * Mlp[k];
        }
        for (int lm = 0; lm < 13; lm++) {
            r512[0] = 1.0f;
            for (int k = 1; k < 512; k++) {
                volatile float a, b;
                if (lm == 0) { a = W11r[k] - 1.0f; b = M[k] * a; r512[k] = b + 1.0f; i512[k] = M[k] * W11i[k]; }
                else if (lm == 1) { a = M[k] * W11r[k]; b = 1.0f - M[k]; r512[k] = a + b; i512[k] = M[k] * W11i[k]; }
                else if (lm == 2) { r512[k] = fmaf(M[k], W11r[k] - 1.0f, 1.0f); i512[k] = M[k] * W11i[k]; }
                else if (lm == 3) { r512[k] = fmaf(M[k], W11r[k], 1.0f - M[k]); i512[k] = M[k] * W11i[k]; }
                else if (lm == 4) {
                    float r1 = Mhp[k]*W11r[k] + (1.0f - Mhp[k]);
                    r512[k] = Mlp[k]*r1 + (1.0f - Mlp[k]);
                    i512[k] = Mlp[k]*(Mhp[k]*W11i[k]);
                } else if (lm == 5) {
                    float r1 = Mlp[k]*W11r[k] + (1.0f - Mlp[k]);
                    r512[k] = Mhp[k]*r1 + (1.0f - Mhp[k]);
                    i512[k] = Mhp[k]*(Mlp[k]*W11i[k]);
                } else if (lm == 6) {
                    float dhp = 1.0f - Mhp[k], dlp = Hlp[k];
                    float md = dhp + dlp - dhp*dlp;
                    r512[k] = M[k]*W11r[k] + md; i512[k] = M[k]*W11i[k];
                } else if (lm == 7) {
                    float md = 1.0f - M[k];
                    r512[k] = M[k]*W11r[k] + md; i512[k] = M[k]*W11i[k];
                } else if (lm == 8) {
                    float md = (1.0f - Mhp[k]) + Mhp[k]*Hlp[k];
                    r512[k] = M[k]*W11r[k] + md; i512[k] = M[k]*W11i[k];
                } else if (lm == 9) {
                    r512[k] = M[k]*W11r[k] + (1.0f - M[k]); i512[k] = M[k]*W11i[k];
                } else if (lm == 10) {
                    r512[k] = 1.0f - (1.0f - W11r[k])*M[k]; i512[k] = M[k]*W11i[k];
                } else if (lm == 11) {
                    r512[k] = (1.0f - Mhp[k]) + Mhp[k]*(Mlp[k]*W11r[k] + Hlp[k]); i512[k] = M[k]*W11i[k];
                } else if (lm == 12) {
                    r512[k] = Hlp[k] + Mlp[k]*(Mhp[k]*W11r[k] + (1.0f - Mhp[k])); i512[k] = M[k]*W11i[k];
                }
            }
            i512[0] = (i512[511] < 0.0f ? -1.0f : +1.0f) * hypotf(r512[511], i512[511]);
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
            vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            convN_imp(1536, h1k, 1023, 1024 + 256, out512);
            float mx; int eq = cnt_eq_range(refL, out512, 193, 512, &mx);
            printf("  %-58s | eq=%3d/319 mx=%.2e\n", lnames[lm], eq, mx);
        }
    }

    /* PART 2: FULL STOCK AID37 (Xover + Mix=50% + delay=10 + Tukey=0.19882813 + DC norm + Conv640)!! */
    printf("\n=== PART 2: FULL STOCK AID37 (blk20 sh0 & sh256, 512/512!) ===\n");
    ph_r[0] = 1.0f; ph_i[0] = 1.0f;
    for (int k = 1; k < 512; k++) {
        double ang = -2.0 * M_PI * (double)k * 10.0 / 1024.0;
        ph_r[k] = (float)cos(ang); ph_i[k] = (float)sin(ang);
    }
    /* Exact 0-ULP Tukey window (t5!) */
    float w[95]; for (int n=0;n<95;n++) w[n] = 1.0f;
    float a = 0.19882813096046448f, N1 = 94.0f;
    float c_tuk = (float)(2.0 * M_PI / (double)a);
    for (int n = 0; n < 95; n++) {
        float x = (float)n / N1;
        if (x < a * 0.5f) w[n] = 0.5f * (1.0f + cosf(c_tuk * (x - a * 0.5f)));
        else if (x > 1.0f - a * 0.5f) w[n] = 0.5f * (1.0f + cosf(c_tuk * (x - 1.0f + a * 0.5f)));
    }
    /* Exact 0-ULP M[k] */
    float M[512]={0}, Mhp[512]={0}, Hlp[512]={0}, Mlp[512]={0};
    for (int k = 1; k < 512; k++) {
        float ff = (float)k * 48000.0f / 1024.0f;
        Mhp[k] = 1.0f / (1.0f + expf(4.0f * logf(800.0f / ff)));
        Hlp[k] = 1.0f / (1.0f + expf(4.0f * logf(9000.0f / ff)));
        Mlp[k] = 1.0f - Hlp[k];
        M[k] = Mhp[k] * Mlp[k];
    }

    /* Test R first (we ALREADY know R's M[k], phase, Tukey, DC norm, Conv640 to 0 ULP!!) */
    for (int mix_mode = 0; mix_mode < 2; mix_mode++) {
        /* 0: mix in freq domain before zvmul; 1: mix in freq domain after zvmul */
        float er[512]={0}, ei[512]={0};
        for (int k = 1; k < 512; k++) {
            float m = mix_mode ? M[k] : (0.5f * M[k]);
            er[k] = m * W12r[k]; ei[k] = m * W12i[k];
        }
        DSPSplitComplex A={er,ei}, B={ph_r,ph_i}, C={r512,i512};
        vDSP_zvmul(&A, 1, &B, 1, &C, 1, 512, 1);
        if (mix_mode == 1) { float half=0.5f; vDSP_vsmul(r512,1,&half,r512,1,512); vDSP_vsmul(i512,1,&half,i512,1,512); }
        r512[0] = 0.0f;
        i512[0] = (i512[511] < 0.0f ? -1.0f : +1.0f) * hypotf(r512[511], i512[511]);
        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
        vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
        float sf = 0; vDSP_sve(h1k, 1, &sf, 1024);
        vDSP_vmul(h1k, 1, w, 1, h95, 1, 95);
        float sk = 0; vDSP_sve(h95, 1, &sk, 95);
        float dc = (sf - sk) / 95.0f; vDSP_vsadd(h95, 1, &dc, h95, 1, 95);

        convN_imp(640, h95, 95, 128, out512);
        float mx0; int eq0 = cnt_eq_range(refStock0_R, out512, 0, 512, &mx0);
        convN_imp(640, h95, 95, 384, out512);
        float mx256; int eq256 = cnt_eq_range(refStock256_R, out512, 0, 512, &mx256);
        printf("  STOCK AID37 R (mix_mode=%d) | sh0=%3d/512(%.2e) sh256=%3d/512(%.2e)\n",
               mix_mode, eq0, mx0, eq256, mx256);
    }

    /* Test L on Stock AID37 with different W11 + M + mix combinations! */
    const char *slnames[] = {
        "SL0: er = 0.5*(M*W11 + (1-M)) + 0.5",
        "SL1: er = 0.5*(M*(W11-1)+1) + 0.5",
        "SL2: er = (0.5*M)*W11 + (1 - 0.5*M)",
        "SL3: er = (0.5*M)*(W11-1) + 1",
        "SL4: er = (0.5*(M*W11 + (1-M))) + 0.5 [no-fma]",
        "SL5: time-domain mix? 0.5*h_wet + 0.5*h_dry!",
    };
    for (int lm = 0; lm < 6; lm++) {
        if (lm < 5) {
            float er[512]={0}, ei[512]={0};
            for (int k = 1; k < 512; k++) {
                if (lm == 0) { er[k] = 0.5f*(M[k]*W11r[k] + (1.0f-M[k])) + 0.5f; ei[k] = 0.5f*(M[k]*W11i[k]); }
                else if (lm == 1) { er[k] = 0.5f*(M[k]*(W11r[k]-1.0f) + 1.0f) + 0.5f; ei[k] = 0.5f*(M[k]*W11i[k]); }
                else if (lm == 2) { float m = 0.5f*M[k]; er[k] = m*W11r[k] + (1.0f-m); ei[k] = m*W11i[k]; }
                else if (lm == 3) { float m = 0.5f*M[k]; er[k] = m*(W11r[k]-1.0f) + 1.0f; ei[k] = m*W11i[k]; }
                else if (lm == 4) {
                    volatile float a1 = M[k]*W11r[k], b1 = 1.0f - M[k], c1 = a1 + b1, d1 = 0.5f*c1;
                    er[k] = d1 + 0.5f; ei[k] = 0.5f*(M[k]*W11i[k]);
                }
            }
            DSPSplitComplex A={er,ei}, B={ph_r,ph_i}, C={r512,i512};
            vDSP_zvmul(&A, 1, &B, 1, &C, 1, 512, 1);
            r512[0] = 1.0f;
            i512[0] = (i512[511] < 0.0f ? -1.0f : +1.0f) * hypotf(r512[511], i512[511]);
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
            vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            float sf = 0; vDSP_sve(h1k, 1, &sf, 1024);
            vDSP_vmul(h1k, 1, w, 1, h95, 1, 95);
            float sk = 0; vDSP_sve(h95, 1, &sk, 95);
            float dc = (sf - sk) / 95.0f; vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
        } else {
            /* Time-domain mix: synth h_wet (Mix=100%) and h_dry (Mix=0%), then 0.5*h_wet + 0.5*h_dry */
            float er[512]={0}, ei[512]={0}, h_wet[95], h_dry[95];
            for (int k = 1; k < 512; k++) { er[k] = M[k]*W11r[k] + (1.0f-M[k]); ei[k] = M[k]*W11i[k]; }
            DSPSplitComplex A={er,ei}, B={ph_r,ph_i}, C={r512,i512};
            vDSP_zvmul(&A, 1, &B, 1, &C, 1, 512, 1);
            r512[0] = 1.0f; i512[0] = (i512[511]<0?-1.0f:1.0f)*hypotf(r512[511],i512[511]);
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512); vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            float sf=0, sk=0; vDSP_sve(h1k,1,&sf,1024); vDSP_vmul(h1k,1,w,1,h_wet,1,95); vDSP_sve(h_wet,1,&sk,95);
            float dc=(sf-sk)/95.0f; vDSP_vsadd(h_wet,1,&dc,h_wet,1,95);

            memcpy(r512, ph_r, 512*4); memcpy(i512, ph_i, 512*4); r512[0]=1.0f; i512[0]=1.0f;
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512); vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            vDSP_sve(h1k,1,&sf,1024); vDSP_vmul(h1k,1,w,1,h_dry,1,95); vDSP_sve(h_dry,1,&sk,95);
            dc=(sf-sk)/95.0f; vDSP_vsadd(h_dry,1,&dc,h_dry,1,95);
            for(int n=0;n<95;n++) h95[n] = 0.5f*h_wet[n] + 0.5f*h_dry[n];
        }
        convN_imp(640, h95, 95, 128, out512);
        float mx0; int eq0 = cnt_eq_range(refStock0_L, out512, 0, 512, &mx0);
        convN_imp(640, h95, 95, 384, out512);
        float mx256; int eq256 = cnt_eq_range(refStock256_L, out512, 0, 512, &mx256);
        printf("  STOCK AID37 L %-48s | sh0=%3d/512(%.2e) sh256=%3d/512(%.2e)\n",
               slnames[lm], eq0, mx0, eq256, mx256);
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step71.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step71.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep71.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep71.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.crack_L_and_stock.argtypes = [_fp]*10
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
pos = 29 * 512 + 256
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0
LBo4, _ = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)
LBo1, _ = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 5, 1.0), ("XTC", 7, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)

# Stock AID37 (NO overrides!) at blk 20 sh0 and sh256
imp0 = array.array("f", [0.0]) * (N * 2); imp0[(20*512)*2] = 1.0
LS0, RS0 = oracle.deinterleave(oracle.run_box("XTC", imp0, in_ch=2, block_size=512), 2)
imp256 = array.array("f", [0.0]) * (N * 2); imp256[(20*512+256)*2] = 1.0
LS256, RS256 = oracle.deinterleave(oracle.run_box("XTC", imp256, in_ch=2, block_size=512), 2)

lib.crack_L_and_stock(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                      ptr(array.array("f", LBo4[29*512:30*512])), ptr(array.array("f", LBo1[29*512:30*512])),
                      ptr(array.array("f", LS0[20*512:21*512])), ptr(array.array("f", RS0[20*512:21*512])),
                      ptr(array.array("f", LS256[20*512:21*512])), ptr(array.array("f", RS256[20*512:21*512])))
