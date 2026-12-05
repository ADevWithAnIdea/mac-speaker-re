"""Step 79:
1. Verify delay_f = ((float)delay / 48000.0f) * 48000.0f hits 319/319 (0 ULP) on Mix=0% gd=50% (delay=47)
   AND on FULL h_old (AU defaults: lp=10000/4, hp=900/2, tuk=1.0, gd=50%, mix=75%)!!
2. Measure CF1 [0..5119] with 0-ULP h_old & 0-ULP h_new!
3. Print per-block CF2 diff counts and exact sample values at first diffs to nail the last 1-2 ULP on CF1/CF2!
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
    float *hS_out, float *hC_out, int phase_mode
) {
    const int Nfft = 1024, N2 = 512, Ntaps = 95;
    int delay = (int)ceilf((float)Ntaps * gd_pct / 100.0f - 0.5f);
    float delay_sec = (float)delay / sr;
    float delay_f = delay_sec * sr;
    float mix = mix_pct / 100.0f;

    float *ph_r = a64(N2), *ph_i = a64(N2);
    ph_r[0] = 1.0f; ph_i[0] = (delay & 1) ? -1.0f : 1.0f;
    for (int k = 1; k < N2; k++) {
        double ang;
        if (phase_mode == 0) ang = -2.0 * M_PI * (double)k * (double)delay_f / (double)Nfft;
        else if (phase_mode == 1) ang = -2.0 * M_PI * ((double)k * (double)sr / (double)Nfft) * (double)delay_sec;
        else if (phase_mode == 2) ang = -2.0 * M_PI * (double)((float)k * sr / (float)Nfft) * (double)delay_sec;
        else ang = -2.0 * M_PI * (double)k * (double)delay / (double)Nfft;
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

static void conv640_sh256(const float *h, float *out512) {
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, 640, vDSP_DFT_INVERSE);
    float *tmp=a64(640),*out=a64(640),*hr=a64(320),*hi=a64(320),*Hr=a64(320),*Hi=a64(320);
    float *xr=a64(320),*xi=a64(320),*Xr=a64(320),*Xi=a64(320),*Yr=a64(320),*Yi=a64(320),*yr=a64(320),*yi=a64(320);
    DSPSplitComplex hs={hr,hi},Hs={Hr,Hi},xs={xr,xi},Xs={Xr,Xi},Ys={Yr,Yi},ys={yr,yi};
    float inv4N = 1.0f / 2560.0f;
    memcpy(tmp+512,h,95*4); vDSP_ctoz((const DSPComplex*)tmp,2,&hs,1,320); vDSP_DFT_Execute(fwd,hr,hi,Hr,Hi);
    vDSP_vsmul(Hr,1,&inv4N,Hr,1,320); vDSP_vsmul(Hi,1,&inv4N,Hi,1,320);
    memset(tmp,0,640*4); tmp[384]=1.0f; vDSP_ctoz((const DSPComplex*)tmp,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,Xr,Xi);
    vDSP_zvmul(&Xs,1,&Hs,1,&Ys,1,320,1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)out,2,320);
    memcpy(out512,out,512*4);
    free(tmp);free(out);free(hr);free(hi);free(Hr);free(Hi);free(xr);free(xi);free(Xr);free(Xi);free(Yr);free(Yi);free(yr);free(yi);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}

void verify_hold_and_cf1(
    const float *W11r, const float *W11i, const float *W12r, const float *W12i,
    const float *ref_d47_mix0, const float *ref_hold_L, const float *ref_hold_R,
    const float *inL, const float *inR, const float *ref_ss_L, const float *ref_ss_R
) {
    float hS[95], hC[95], out512[512];
    printf("=== 1. Verify Mix=0%% gd=50%% (delay=47) ===\n");
    for (int pm = 0; pm < 4; pm++) {
        synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.0f, 50.0f, 0.0f, 48000.0f, hS, hC, pm);
        conv640_sh256(hS, out512);
        int eq=0; float mx=0;
        for (int i=193; i<512; i++) {
            uint32_t ua,ub; memcpy(&ua,&ref_d47_mix0[i],4); memcpy(&ub,&out512[i],4);
            if(ua==ub) eq++; float d=fabsf(ref_d47_mix0[i]-out512[i]); if(d>mx)mx=d;
        }
        printf("  Mix=0%% d=47 pm=%d | eq=%3d/319 mx=%.2e\n", pm, eq, mx);
    }

    printf("\n=== 2. Verify FULL h_old (lp=10000/4, hp=900/2, tuk=1.0, gd=50%%, mix=75%%) ===\n");
    for (int pm = 0; pm < 4; pm++) {
        synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hS, hC, pm);
        conv640_sh256(hS, out512);
        int eqL=0, eqR=0; float mxL=0, mxR=0;
        for (int i=193; i<512; i++) {
            uint32_t ua,ub; memcpy(&ua,&ref_hold_L[i],4); memcpy(&ub,&out512[i],4);
            if(ua==ub) eqL++; float d=fabsf(ref_hold_L[i]-out512[i]); if(d>mxL)mxL=d;
        }
        conv640_sh256(hC, out512);
        for (int i=193; i<512; i++) {
            uint32_t ua,ub; memcpy(&ua,&ref_hold_R[i],4); memcpy(&ub,&out512[i],4);
            if(ua==ub) eqR++; float d=fabsf(ref_hold_R[i]-out512[i]); if(d>mxR)mxR=d;
        }
        printf("  h_old pm=%d | L=%3d/319(%.2e) R=%3d/319(%.2e)\n", pm, eqL, mxL, eqR, mxR);
    }

    /* 3. Now measure CF1 [0..5119] with the 0-ULP h_old (pm=0) and 0-ULP h_new (pm=0)! */
    printf("\n=== 3. CF1 [0..5119] with 0-ULP h_old & 0-ULP h_new! ===\n");
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo, 0);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn, 0);

    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, 640, vDSP_DFT_INVERSE);
    float *tmp=a64(640),*xr=a64(320),*xi=a64(320),*XLr=a64(320),*XLi=a64(320),*XRr=a64(320),*XRi=a64(320);
    float *Yr=a64(320),*Yi=a64(320),*yr=a64(320),*yi=a64(320),*o1=a64(640),*o2=a64(640);
    float *HSo_r=a64(320),*HSo_i=a64(320),*HCo_r=a64(320),*HCo_i=a64(320);
    float *HSn_r=a64(320),*HSn_i=a64(320),*HCn_r=a64(320),*HCn_i=a64(320);
    DSPSplitComplex xs={xr,xi},XL={XLr,XLi},XR={XRr,XRi},Y={Yr,Yi},ys={yr,yi};
    float inv4N = 1.0f / 2560.0f;
    const float *hs_a[4] = {hSo, hCo, hSn, hCn};
    float *Hr_a[4] = {HSo_r, HCo_r, HSn_r, HCn_r}, *Hi_a[4] = {HSo_i, HCo_i, HSn_i, HCn_i};
    for (int j=0;j<4;j++){
        memset(tmp,0,640*4); memcpy(tmp+512,hs_a[j],95*4);
        vDSP_ctoz((const DSPComplex*)tmp,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,Hr_a[j],Hi_a[j]);
        vDSP_vsmul(Hr_a[j],1,&inv4N,Hr_a[j],1,320); vDSP_vsmul(Hi_a[j],1,&inv4N,Hi_a[j],1,320);
    }
    float *rL=a64(640),*rR=a64(640);
    float yoL[5120],yoR[5120],ynL[5120],ynR[5120];
    DSPSplitComplex HSo={HSo_r,HSo_i},HCo={HCo_r,HCo_i},HSn={HSn_r,HSn_i},HCn={HCn_r,HCn_i};
    for (int pos = 0; pos < 5120; pos += 512) {
        memmove(rL,rL+512,128*4); memcpy(rL+128,inL+pos,512*4);
        memmove(rR,rR+512,128*4); memcpy(rR+128,inR+pos,512*4);
        vDSP_ctoz((const DSPComplex*)rL,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,XLr,XLi);
        vDSP_ctoz((const DSPComplex*)rR,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,XRr,XRi);
        /* old */
        vDSP_zvmul(&XL,1,&HSo,1,&Y,1,320,1); Yr[0]=XLr[0]*HSo_r[0]; Yi[0]=XLi[0]*HSo_i[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o1,2,320);
        vDSP_zvmul(&XR,1,&HCo,1,&Y,1,320,1); Yr[0]=XRr[0]*HCo_r[0]; Yi[0]=XRi[0]*HCo_i[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o2,2,320);
        vDSP_vadd(o1,1,o2,1,yoL+pos,1,512);
        vDSP_zvmul(&XR,1,&HSo,1,&Y,1,320,1); Yr[0]=XRr[0]*HSo_r[0]; Yi[0]=XRi[0]*HSo_i[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o1,2,320);
        vDSP_zvmul(&XL,1,&HCo,1,&Y,1,320,1); Yr[0]=XLr[0]*HCo_r[0]; Yi[0]=XLi[0]*HCo_i[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o2,2,320);
        vDSP_vadd(o1,1,o2,1,yoR+pos,1,512);
        /* new */
        vDSP_zvmul(&XL,1,&HSn,1,&Y,1,320,1); Yr[0]=XLr[0]*HSn_r[0]; Yi[0]=XLi[0]*HSn_i[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o1,2,320);
        vDSP_zvmul(&XR,1,&HCn,1,&Y,1,320,1); Yr[0]=XRr[0]*HCn_r[0]; Yi[0]=XRi[0]*HCn_i[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o2,2,320);
        vDSP_vadd(o1,1,o2,1,ynL+pos,1,512);
        vDSP_zvmul(&XR,1,&HSn,1,&Y,1,320,1); Yr[0]=XRr[0]*HSn_r[0]; Yi[0]=XRi[0]*HSn_i[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o1,2,320);
        vDSP_zvmul(&XL,1,&HCn,1,&Y,1,320,1); Yr[0]=XLr[0]*HCn_r[0]; Yi[0]=XLi[0]*HCn_i[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o2,2,320);
        vDSP_vadd(o1,1,o2,1,ynR+pos,1,512);
    }

    float ru[4801], rd[4801], zero=0.0f, step=1.0f/4800.0f;
    vDSP_vramp(&zero, &step, ru, 1, 4801);
    for (int i=0;i<4801;i++) rd[i] = 1.0f - ru[i];
    float pL[5120], pR[5120];
    memcpy(pL, ynL, 5120*4); memcpy(pR, ynR, 5120*4);
    vDSP_vmma(yoL,1,rd,1,ynL,1,ru,1,pL,1,4800);
    vDSP_vmma(yoR,1,rd,1,ynR,1,ru,1,pR,1,4800);

    int eq=0, mu=0, u1=0; float mx=0; double ss=0, sn=0;
    for (int i=0;i<5120;i++) for (int c=0;c<2;c++) {
        float a = c ? ref_ss_R[i] : ref_ss_L[i], b = c ? pR[i] : pL[i];
        double d = (double)a - (double)b; ss += (double)a*a; sn += d*d;
        uint32_t ua,ub; memcpy(&ua,&a,4); memcpy(&ub,&b,4);
        if (ua==ub) eq++;
        else {
            float fd=fabsf(a-b); if(fd>mx)mx=fd;
            if((ua>>31)==(ub>>31)){int u=abs((int)ua-(int)ub); if(u>mu)mu=u; if(u<=1)u1++;}
        }
    }
    printf("  CF1 [0..5119] (vmma): eq=%5d/10240 (<=1 ULP: %5d) max_ulp=%3d max_abs=%.2e SNR=%.2f dB\n",
           eq, eq+u1, mu, mx, 10.0*log10(ss/sn));

    /* Per-block breakdown of CF1 (and check what exact ramp g_obs[i] = (ref - yo)/(yn - yo) is at diffs!) */
    printf("\n=== 4. Per-block CF1 breakdown & first 10 diffs ===\n");
    for (int b = 0; b < 10; b++) {
        int beq=0, bmu=0; float bmx=0;
        for (int i=b*512; i<(b+1)*512; i++) for(int c=0;c<2;c++){
            float a=c?ref_ss_R[i]:ref_ss_L[i], bv=c?pR[i]:pL[i];
            uint32_t ua,ub; memcpy(&ua,&a,4); memcpy(&ub,&bv,4);
            if(ua==ub) beq++; else { float fd=fabsf(a-bv); if(fd>bmx)bmx=fd; if((ua>>31)==(ub>>31)){int u=abs((int)ua-(int)ub); if(u>bmu)bmu=u;} }
        }
        printf("  blk %d [%4d..%4d]: eq=%4d/1024 max_u=%3d max_abs=%.2e\n", b, b*512, (b+1)*512-1, beq, bmu, bmx);
    }
    int pr = 0;
    for (int i = 0; i < 4800 && pr < 12; i++) {
        if (fabsf(ynL[i] - yoL[i]) > 0.05f && ref_ss_L[i] != pL[i]) {
            double g_obs = ((double)ref_ss_L[i] - (double)yoL[i]) / ((double)ynL[i] - (double)yoL[i]);
            printf("  i=%4d: g_obs=%.9f g_vramp=%.9f g_ex=%.9f (obs-ex=%+.2e) ref=%+.8f p=%+.8f diff=%+.2e\n",
                   i, g_obs, ru[i], (double)i/4800.0, g_obs-(double)i/4800.0, ref_ss_L[i], pL[i], ref_ss_L[i]-pL[i]);
            pr++;
        }
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}
"""

(SCRATCH / "step79.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step79.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep79.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep79.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.verify_hold_and_cf1.argtypes = [_fp]*11
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
pos = 29 * 512 + 256
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0
# Mix=0% gd=50%
for _ in range(5):
    L47, R47 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
        overrides=[("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, 0.0), ("XTC", 14, 50.0)]), 2)
    if max(abs(v) for v in R47[29*512:30*512]) == 0.0: break

# FULL h_old: lp=10000/4, hp=900/2, tuk=1.0, gd=50%, mix=75%
Lho, Rho = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 4, 10000.0), ("XTC", 5, 4.0), ("XTC", 6, 900.0), ("XTC", 7, 2.0),
               ("XTC", 13, 1.0), ("XTC", 14, 50.0), ("XTC", 18, 75.0), ("XTC", 20, 75.0)]), 2)

in_buf = oracle.read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/03_Tone1.f32")[:5120*2]
inL, inR = oracle.deinterleave(in_buf, 2)
ref_buf = oracle.run_box("XTC", in_buf, in_ch=2, block_size=512)
refL, refR = oracle.deinterleave(ref_buf, 2)

lib.verify_hold_and_cf1(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                        ptr(array.array("f", L47[29*512:30*512])),
                        ptr(array.array("f", Lho[29*512:30*512])), ptr(array.array("f", Rho[29*512:30*512])),
                        ptr(inL), ptr(inR), ptr(refL), ptr(refR))
