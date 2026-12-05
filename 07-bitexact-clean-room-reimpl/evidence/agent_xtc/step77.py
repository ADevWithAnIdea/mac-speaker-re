"""Step 77:
1. Check Option B (per-convolver crossfade BEFORE vDSP_vadd!) vs Option A on CF2 [5120..10239]!
2. Inspect exact 16 diffs on Mix=0% blk20 (496/512) to nail the exact crossfade ramp primitive to 512/512!
3. Measure exact CF1 [0..5119] accuracy with our new 0-ULP synth_0ulp (h_old + h_new)!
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

static void synth_0ulp(
    const float *W11r, const float *W11i, const float *W12r, const float *W12i,
    float lp_f, float lp_o, float hp_f, float hp_o,
    float tuk_alpha, float gd_pct, float mix_pct, float sr,
    float *hS_out, float *hC_out
) {
    const int Nfft = 1024, N2 = 512, Ntaps = 95;
    int delay = (int)ceilf((float)Ntaps * gd_pct / 100.0f - 0.5f);
    float mix = mix_pct / 100.0f;
    float *ph_r = a64(N2), *ph_i = a64(N2);
    ph_r[0] = 1.0f; ph_i[0] = (delay & 1) ? -1.0f : 1.0f;
    for (int k = 1; k < N2; k++) {
        double ang = -2.0 * M_PI * (double)k * (double)delay / (double)Nfft;
        ph_r[k] = (float)cos(ang); ph_i[k] = (float)sin(ang);
    }
    float w[95]; for (int n=0; n<Ntaps; n++) w[n] = 1.0f;
    if (tuk_alpha > 0.0f) {
        float N1 = (float)(Ntaps - 1);
        float c_tuk = (float)(2.0 * M_PI / (double)tuk_alpha);
        for (int n = 0; n < Ntaps; n++) {
            float x = (float)n / N1;
            if (x < tuk_alpha * 0.5f) w[n] = 0.5f * (1.0f + cosf(c_tuk * (x - tuk_alpha * 0.5f)));
            else if (x > 1.0f - tuk_alpha * 0.5f) w[n] = 0.5f * (1.0f + cosf(c_tuk * (x - 1.0f + tuk_alpha * 0.5f)));
        }
    }
    float M[512] = {0};
    for (int k = 1; k < N2; k++) {
        float ff = (float)k * sr / (float)Nfft;
        float Mhp = 1.0f / (1.0f + expf(hp_o * logf(hp_f / ff)));
        float Mlp = 1.0f - 1.0f / (1.0f + expf(lp_o * logf(lp_f / ff)));
        M[k] = mix * (Mhp * Mlp);
    }
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, Nfft, vDSP_DFT_INVERSE);
    float *er = a64(N2), *ei = a64(N2), *r512 = a64(N2), *i512 = a64(N2), *o512r = a64(N2), *o512i = a64(N2);
    float h1k[1024];
    DSPSplitComplex A={er,ei}, B={ph_r,ph_i}, C={r512,i512}, O={o512r,o512i};
    float sc = 1.0f / 1024.0f;
    for (int ch = 0; ch < 2; ch++) {
        const float *Wr = ch ? W12r : W11r;
        const float *Wi = ch ? W12i : W11i;
        float *hout = ch ? hC_out : hS_out;
        er[0] = ch ? 0.0f : 1.0f; ei[0] = 0.0f;
        for (int k = 1; k < N2; k++) {
            if (ch == 0) { er[k] = M[k] * Wr[k] + (1.0f - M[k]); ei[k] = M[k] * Wi[k]; }
            else         { er[k] = M[k] * Wr[k];                 ei[k] = M[k] * Wi[k]; }
        }
        vDSP_zvmul(&A, 1, &B, 1, &C, 1, N2, 1);
        r512[0] = ch ? 0.0f : 1.0f;
        i512[0] = (i512[511] < 0.0f ? -1.0f : +1.0f) * hypotf(r512[511], i512[511]);
        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, N2);
        vDSP_vsmul(h1k, 1, &sc, h1k, 1, Nfft);
        float sf = 0.0f, sk = 0.0f;
        vDSP_sve(h1k, 1, &sf, Nfft);
        vDSP_vmul(h1k, 1, w, 1, hout, 1, Ntaps);
        vDSP_sve(hout, 1, &sk, Ntaps);
        float dc = (sf - sk) / (float)Ntaps;
        vDSP_vsadd(hout, 1, &dc, hout, 1, Ntaps);
    }
    vDSP_DFT_DestroySetup(inv1k);
    free(ph_r); free(ph_i); free(er); free(ei); free(r512); free(i512); free(o512r); free(o512i);
}

static void run_1ch(vDSP_DFT_Setup fwd, vDSP_DFT_Setup inv, const float *Hr, const float *Hi,
                    float *ring, const float *in, float *out, int n) {
    int keep = 640 - n, roff = 512 - n;
    memmove(ring, ring + n, keep*4); memcpy(ring + keep, in, n*4);
    float *xr=a64(320),*xi=a64(320),*Xr=a64(320),*Xi=a64(320),*Yr=a64(320),*Yi=a64(320),*yr=a64(320),*yi=a64(320),*o=a64(640);
    DSPSplitComplex xs={xr,xi},X={Xr,Xi},H={(float*)Hr,(float*)Hi},Y={Yr,Yi},ys={yr,yi};
    vDSP_ctoz((const DSPComplex*)ring, 2, &xs, 1, 320); vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
    vDSP_zvmul(&X, 1, &H, 1, &Y, 1, 320, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi); vDSP_ztoc(&ys, 1, (DSPComplex*)o, 2, 320);
    memcpy(out, o + roff, n*4);
    free(xr);free(xi);free(Xr);free(Xi);free(Yr);free(Yi);free(yr);free(yi);free(o);
}

void test_cf1_cf2_optionB(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                          const float *inL, const float *inR, const float *refL, const float *refR) {
    float hS_new[95], hC_new[95], hS_old[95], hC_old[95];
    synth_0ulp(W11r, W11i, W12r, W12i, 9000.0f, 4.0f, 800.0f, 4.0f, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hS_new, hC_new);
    synth_0ulp(W11r, W11i, W12r, W12i, 10000.0f, 4.0f, 900.0f, 2.0f, 1.0f, 50.0f, 75.0f, 48000.0f, hS_old, hC_old);

    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, 640, vDSP_DFT_INVERSE);
    float *tmp=a64(640),*xr=a64(320),*xi=a64(320); DSPSplitComplex xs={xr,xi};
    float *HSn_r=a64(320),*HSn_i=a64(320),*HCn_r=a64(320),*HCn_i=a64(320);
    float *HSo_r=a64(320),*HSo_i=a64(320),*HCo_r=a64(320),*HCo_i=a64(320);
    float inv4N = 1.0f / 2560.0f;
    const float *hs_arr[4] = {hS_new, hC_new, hS_old, hC_old};
    float *Hr_arr[4] = {HSn_r, HCn_r, HSo_r, HCo_r};
    float *Hi_arr[4] = {HSn_i, HCn_i, HSo_i, HCo_i};
    for (int j=0;j<4;j++) {
        memset(tmp,0,640*4); memcpy(tmp+512, hs_arr[j], 95*4);
        vDSP_ctoz((const DSPComplex*)tmp,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,Hr_arr[j],Hi_arr[j]);
        vDSP_vsmul(Hr_arr[j],1,&inv4N,Hr_arr[j],1,320); vDSP_vsmul(Hi_arr[j],1,&inv4N,Hi_arr[j],1,320);
    }

    /* Compute individual branch outputs LL, RL, LR, RR for old & new across 0..10239! */
    float *yLL_o=calloc(10240,4),*yRL_o=calloc(10240,4),*yLR_o=calloc(10240,4),*yRR_o=calloc(10240,4);
    float *yLL_n=calloc(10240,4),*yRL_n=calloc(10240,4),*yLR_n=calloc(10240,4),*yRR_n=calloc(10240,4);
    float *yLL_n2=calloc(10240,4),*yRL_n2=calloc(10240,4),*yLR_n2=calloc(10240,4),*yRR_n2=calloc(10240,4);
    float *rLLo=a64(640),*rRLo=a64(640),*rLRo=a64(640),*rRRo=a64(640);
    float *rLLn=a64(640),*rRLn=a64(640),*rLRn=a64(640),*rRRn=a64(640);
    float *rLLn2=a64(640),*rRLn2=a64(640),*rLRn2=a64(640),*rRRn2=a64(640);
    for (int pos = 0; pos < 10240; pos += 512) {
        run_1ch(fwd,inv,HSo_r,HSo_i,rLLo,inL+pos,yLL_o+pos,512);
        run_1ch(fwd,inv,HCo_r,HCo_i,rRLo,inR+pos,yRL_o+pos,512);
        run_1ch(fwd,inv,HCo_r,HCo_i,rLRo,inL+pos,yLR_o+pos,512);
        run_1ch(fwd,inv,HSo_r,HSo_i,rRRo,inR+pos,yRR_o+pos,512);

        run_1ch(fwd,inv,HSn_r,HSn_i,rLLn,inL+pos,yLL_n+pos,512);
        run_1ch(fwd,inv,HCn_r,HCn_i,rRLn,inR+pos,yRL_n+pos,512);
        run_1ch(fwd,inv,HCn_r,HCn_i,rLRn,inL+pos,yLR_n+pos,512);
        run_1ch(fwd,inv,HSn_r,HSn_i,rRRn,inR+pos,yRR_n+pos,512);

        if (pos >= 5120) {
            run_1ch(fwd,inv,HSn_r,HSn_i,rLLn2,inL+pos,yLL_n2+pos,512);
            run_1ch(fwd,inv,HCn_r,HCn_i,rRLn2,inR+pos,yRL_n2+pos,512);
            run_1ch(fwd,inv,HCn_r,HCn_i,rLRn2,inL+pos,yLR_n2+pos,512);
            run_1ch(fwd,inv,HSn_r,HSn_i,rRRn2,inR+pos,yRR_n2+pos,512);
        }
    }

    float ru[4801], rd[4801], zero=0.0f, step=1.0f/4800.0f, mstep=-step;
    vDSP_vramp(&zero, &step, ru, 1, 4801);
    for (int i=0;i<4801;i++) rd[i] = 1.0f - ru[i];

    /* Test Option B (per-branch crossfade BEFORE vDSP_vadd) vs Option A on CF2 [5120..10239]! */
    printf("=== CF2 [5120..10239]: Option B (per-branch CF) vs Option A (post-sum CF) ===\n");
    float oL[5120], oR[5120], b1[512], b2[512], t1[512], t2[512];
    for (int mode = 0; mode < 4; mode++) {
        /* 0: Option B + vramp(0,1/4800) + vmma
         * 1: Option B + per-block vrampmul + vrampmul + vadd
         * 2: Option B + per-block vrampmul + vrampmuladd
         * 3: Option A + vramp(0,1/4800) + vmma (baseline) */
        for (int b = 0; b < 10; b++) {
            int off = b * 512, p = 5120 + off;
            int ncf = (off + 512 <= 4800) ? 512 : (4800 - off); if (ncf < 0) ncf = 0;
            if (mode == 3) {
                float yoL[512], ynL[512], yoR[512], ynR[512];
                vDSP_vadd(yLL_n+p,1,yRL_n+p,1,yoL,1,512); vDSP_vadd(yLL_n2+p,1,yRL_n2+p,1,ynL,1,512);
                vDSP_vadd(yLR_n+p,1,yRR_n+p,1,yoR,1,512); vDSP_vadd(yLR_n2+p,1,yRR_n2+p,1,ynR,1,512);
                memcpy(oL+off, ynL, 512*4); memcpy(oR+off, ynR, 512*4);
                if (ncf > 0) {
                    vDSP_vmma(yoL,1,rd+off,1,ynL,1,ru+off,1,oL+off,1,ncf);
                    vDSP_vmma(yoR,1,rd+off,1,ynR,1,ru+off,1,oR+off,1,ncf);
                }
            } else {
                for (int ch = 0; ch < 2; ch++) {
                    const float *ao = (ch ? yRR_n : yLL_n) + p, *an = (ch ? yRR_n2 : yLL_n2) + p;
                    const float *bo = (ch ? yLR_n : yRL_n) + p, *bn = (ch ? yLR_n2 : yRL_n2) + p;
                    memcpy(b1, an, 512*4); memcpy(b2, bn, 512*4);
                    if (ncf > 0) {
                        if (mode == 0) {
                            vDSP_vmma(ao,1,rd+off,1,an,1,ru+off,1,b1,1,ncf);
                            vDSP_vmma(bo,1,rd+off,1,bn,1,ru+off,1,b2,1,ncf);
                        } else if (mode == 1) {
                            float su=(float)off/4800.0f, sd=(float)(4800-off)/4800.0f;
                            float su2=su, sd2=sd;
                            vDSP_vrampmul(ao,1,&sd,&mstep,t1,1,ncf); vDSP_vrampmul(an,1,&su,&step,t2,1,ncf); vDSP_vadd(t1,1,t2,1,b1,1,ncf);
                            vDSP_vrampmul(bo,1,&sd2,&mstep,t1,1,ncf); vDSP_vrampmul(bn,1,&su2,&step,t2,1,ncf); vDSP_vadd(t1,1,t2,1,b2,1,ncf);
                        } else if (mode == 2) {
                            float su=(float)off/4800.0f, sd=(float)(4800-off)/4800.0f;
                            float su2=su, sd2=sd;
                            vDSP_vrampmul(ao,1,&sd,&mstep,b1,1,ncf); vDSP_vrampmuladd(an,1,&su,&step,b1,1,ncf);
                            vDSP_vrampmul(bo,1,&sd2,&mstep,b2,1,ncf); vDSP_vrampmuladd(bn,1,&su2,&step,b2,1,ncf);
                        }
                    }
                    vDSP_vadd(b1, 1, b2, 1, (ch ? oR : oL) + off, 1, 512);
                }
            }
        }
        int eq=0, mu=0, fi=-1; float mx=0;
        for (int i=0;i<5120;i++) for (int c=0;c<2;c++) {
            float a = c ? refR[5120+i] : refL[5120+i], b = c ? oR[i] : oL[i];
            uint32_t ua, ub; memcpy(&ua,&a,4); memcpy(&ub,&b,4);
            if (ua==ub) eq++;
            else { if(fi<0) fi=i; float d=fabsf(a-b); if(d>mx)mx=d; if((ua>>31)==(ub>>31)){int u=abs((int)ua-(int)ub); if(u>mu)mu=u;} }
        }
        printf("  mode=%d | eq=%5d/10240 u=%2d mx=%.2e fi=%d\n", mode, eq, mu, mx, fi);
    }

    /* Check CF1 [0..5119] with our new 0-ULP synth_0ulp (h_old + h_new)! */
    printf("\n=== CF1 [0..5119] with 0-ULP synth_0ulp (h_old + h_new) ===\n");
    {
        int eq=0, mu=0; float mx=0; double ss=0, sn=0;
        for (int i=0;i<5120;i++) {
            float yoL = yLL_o[i] + yRL_o[i], ynL = yLL_n[i] + yRL_n[i];
            float yoR = yLR_o[i] + yRR_o[i], ynR = yLR_n[i] + yRR_n[i];
            float pL = (i < 4800) ? (rd[i]*yoL + ru[i]*ynL) : ynL;
            float pR = (i < 4800) ? (rd[i]*yoR + ru[i]*ynR) : ynR;
            const float rr[2] = {refL[i], refR[i]}, pp[2] = {pL, pR};
            for (int c=0;c<2;c++) {
                double d = (double)rr[c] - (double)pp[c]; ss += (double)rr[c]*rr[c]; sn += d*d;
                uint32_t ua, ub; memcpy(&ua,&rr[c],4); memcpy(&ub,&pp[c],4);
                if (ua==ub) eq++;
                else { float fd=fabsf(rr[c]-pp[c]); if(fd>mx)mx=fd; if((ua>>31)==(ub>>31)){int u=abs((int)ua-(int)ub); if(u>mu)mu=u;} }
            }
        }
        printf("  CF1 [0..5119]: eq=%5d/10240 max_ulp=%6d max_abs=%.2e SNR=%.2f dB\n", eq, mu, mx, 10.0*log10(ss/sn));
        /* Also check frames 4801..5119 (post-CF1, pure h_new!) */
        int eq_p=0; float mx_p=0;
        for (int i=4801;i<5120;i++) for(int c=0;c<2;c++){
            float a = c ? refR[i] : refL[i], b = c ? (yLR_n[i]+yRR_n[i]) : (yLL_n[i]+yRL_n[i]);
            uint32_t ua,ub; memcpy(&ua,&a,4); memcpy(&ub,&b,4);
            if(ua==ub) eq_p++; float d=fabsf(a-b); if(d>mx_p) mx_p=d;
        }
        printf("  CF1 post-ramp [4801..5119] vs y_new: eq=%d/638 mx=%.2e\n", eq_p, mx_p);
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}
"""

(SCRATCH / "step77.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step77.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep77.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep77.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_cf1_cf2_optionB.argtypes = [_fp]*8
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

in_buf = oracle.read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/03_Tone1.f32")[:10240*2]
inL, inR = oracle.deinterleave(in_buf, 2)
ref_buf = oracle.run_box("XTC", in_buf, in_ch=2, block_size=512)
refL, refR = oracle.deinterleave(ref_buf, 2)
lib.test_cf1_cf2_optionB(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i), ptr(inL), ptr(inR), ptr(refL), ptr(refR))
