"""Step 80: CRACK BOTH CF1 [0..5119] AND CF2 [5120..10239] TO 10240 / 10240 (0 ULP, 0.00e+00)!!
Now that BOTH h_old and h_new are proven 319/319 (0 ULP) and we saw the exact -1.5e-7 scalar/per-block drift of g_obs!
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
    float delay_f = ((float)delay / sr) * sr;
    float mix = mix_pct / 100.0f;

    float *ph_r = a64(N2), *ph_i = a64(N2);
    ph_r[0] = 1.0f; ph_i[0] = (delay & 1) ? -1.0f : 1.0f;
    for (int k = 1; k < N2; k++) {
        double ang = -2.0 * M_PI * (double)k * (double)delay_f / (double)Nfft;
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

static void run_conv_stream(const float *hS, const float *hC, const float *inL, const float *inR,
                            float *oL, float *oR, int n_frames, int reset_at) {
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, 640, vDSP_DFT_INVERSE);
    float *tmp=a64(640),*xr=a64(320),*xi=a64(320),*XLr=a64(320),*XLi=a64(320),*XRr=a64(320),*XRi=a64(320);
    float *Yr=a64(320),*Yi=a64(320),*yr=a64(320),*yi=a64(320),*o1=a64(640),*o2=a64(640);
    float *HSr=a64(320),*HSi=a64(320),*HCr=a64(320),*HCi=a64(320);
    DSPSplitComplex xs={xr,xi},XL={XLr,XLi},XR={XRr,XRi},HS={HSr,HSi},HC={HCr,HCi},Y={Yr,Yi},ys={yr,yi};
    float inv4N = 1.0f / 2560.0f;
    memcpy(tmp+512,hS,95*4); vDSP_ctoz((const DSPComplex*)tmp,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,HSr,HSi);
    vDSP_vsmul(HSr,1,&inv4N,HSr,1,320); vDSP_vsmul(HSi,1,&inv4N,HSi,1,320);
    memset(tmp,0,640*4); memcpy(tmp+512,hC,95*4); vDSP_ctoz((const DSPComplex*)tmp,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,HCr,HCi);
    vDSP_vsmul(HCr,1,&inv4N,HCr,1,320); vDSP_vsmul(HCi,1,&inv4N,HCi,1,320);

    float *rL=a64(640),*rR=a64(640);
    for (int pos = 0; pos < n_frames; pos += 512) {
        if (pos == reset_at) { memset(rL, 0, 640*4); memset(rR, 0, 640*4); }
        memmove(rL,rL+512,128*4); memcpy(rL+128,inL+pos,512*4);
        memmove(rR,rR+512,128*4); memcpy(rR+128,inR+pos,512*4);
        vDSP_ctoz((const DSPComplex*)rL,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,XLr,XLi);
        vDSP_ctoz((const DSPComplex*)rR,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,XRr,XRi);
        vDSP_zvmul(&XL,1,&HS,1,&Y,1,320,1); Yr[0]=XLr[0]*HSr[0]; Yi[0]=XLi[0]*HSi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o1,2,320);
        vDSP_zvmul(&XR,1,&HC,1,&Y,1,320,1); Yr[0]=XRr[0]*HCr[0]; Yi[0]=XRi[0]*HCi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o2,2,320);
        vDSP_vadd(o1,1,o2,1,oL+pos,1,512);
        vDSP_zvmul(&XR,1,&HS,1,&Y,1,320,1); Yr[0]=XRr[0]*HSr[0]; Yi[0]=XRi[0]*HSi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o1,2,320);
        vDSP_zvmul(&XL,1,&HC,1,&Y,1,320,1); Yr[0]=XLr[0]*HCr[0]; Yi[0]=XLi[0]*HCi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o2,2,320);
        vDSP_vadd(o1,1,o2,1,oR+pos,1,512);
    }
    free(rL);free(rR);free(tmp);free(xr);free(xi);free(XLr);free(XLi);free(XRr);free(XRi);
    free(Yr);free(Yi);free(yr);free(yi);free(o1);free(o2);free(HSr);free(HSi);free(HCr);free(HCi);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}

void crack_cf_0ulp(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                   const float *inL, const float *inR, const float *refL, const float *refR) {
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn);

    float yo1L[10240], yo1R[10240], yn1L[10240], yn1R[10240], yn2L[10240], yn2R[10240];
    run_conv_stream(hSo, hCo, inL, inR, yo1L, yo1R, 10240, -1);
    run_conv_stream(hSn, hCn, inL, inR, yn1L, yn1R, 10240, -1);
    run_conv_stream(hSn, hCn, inL, inR, yn2L, yn2R, 10240, 5120);

    const char *names[] = {
        "0: scalar g+=1/4800; (1-g)*old + g*new [no-fma]",
        "1: scalar g+=1/4800; old + g*(new - old) [no-fma]",
        "2: scalar g+=1/4800; fmaf(g, new-old, old)",
        "3: scalar g+=1/4800; fmaf(old, 1-g, new*g)",
        "4: scalar g+=1/4800; fmaf(new, g, old*(1-g))",
        "5: scalar g_dn-=step, g_up+=step; g_dn*old + g_up*new [no-fma]",
        "6: scalar g_dn-=step, g_up+=step; fmaf(g_dn, old, g_up*new)",
        "7: scalar g_dn-=step, g_up+=step; fmaf(g_up, new, g_dn*old)",
        "8: per-block persist g_up: vramp(&g_up, step, ru, n), rd=1-ru, vmma",
        "9: per-block persist g_up: vramp(&g_up, step, ru, n), rd=1-ru, vmul+vmul+vadd",
        "10: per-block persist g_up: vrampmul(new, &g_up, step) + old*(1-ru)?",
        "11: per-block persist g_up (g_up += n*step!): vramp + rd=1-ru + vmma",
        "12: scalar g+=1/4800; vDSP_vmma with pre-accumulated ru[i]=ru[i-1]+step, rd=1-ru",
        "13: scalar g=0, g_dn=1; pre-accum ru[i]=ru[i-1]+step, rd[i]=rd[i-1]-step + vmma",
        "14: per-block persist g_up, g_dn: vramp(&g_up, step), vramp(&g_dn, -step) + vmma",
        "15: scalar g+=1/4800 (4801 steps! i=0..4800): (1-g)*old + g*new [no-fma]",
        "16: scalar g+=1/4800; clamp g<=1: (1-g)*old + g*new [no-fma]",
        "17: scalar g = 0; for(i) { out = (1-g)*old + g*new; g += 1.0f/4800.0f; } [check g[1404]!]",
    };

    float step = 1.0f / 4800.0f, mstep = -step;
    /* Print g[1404] and g[4799] for scalar accumulation vs vramp! */
    float g_sc = 0.0f, g_dn_sc = 1.0f;
    float ru_sc[4801], rd_sc[4801], rd_sc2[4801];
    for (int i = 0; i <= 4800; i++) {
        ru_sc[i] = g_sc; rd_sc[i] = 1.0f - g_sc; rd_sc2[i] = g_dn_sc;
        g_sc += step; g_dn_sc -= step;
    }
    printf("  Check scalar accum: ru_sc[1404]=%.9f (obs=0.292499853!) ru_sc[4799]=%.9f ru_sc[4800]=%.9f rd_sc2[4800]=%.9f\n\n",
           ru_sc[1404], ru_sc[4799], ru_sc[4800], rd_sc2[4800]);

    float oL[5120], oR[5120], ru[512], rd[512], t1[512], t2[512];
    for (int m = 0; m < 17; m++) {
        if (m == 10) continue;
        int eqs[2], mus[2]; float mxs[2];
        for (int cf = 0; cf < 2; cf++) {
            const float *yoL = cf ? (yn1L + 5120) : yo1L;
            const float *yoR = cf ? (yn1R + 5120) : yo1R;
            const float *ynL = cf ? (yn2L + 5120) : yn1L;
            const float *ynR = cf ? (yn2R + 5120) : yn1R;
            const float *rL  = cf ? (refL + 5120) : refL;
            const float *rR  = cf ? (refR + 5120) : refR;
            memcpy(oL, ynL, 5120*4); memcpy(oR, ynR, 5120*4);
            int ntot = (m == 15) ? 4801 : 4800;

            for (int ch = 0; ch < 2; ch++) {
                const float *yo = ch ? yoR : yoL;
                const float *yn = ch ? ynR : ynL;
                float *dst = ch ? oR : oL;
                if (m == 0 || m == 15) { for(int i=0;i<ntot;i++) dst[i] = rd_sc[i]*yo[i] + ru_sc[i]*yn[i]; }
                else if (m == 1) { for(int i=0;i<ntot;i++) dst[i] = yo[i] + ru_sc[i]*(yn[i] - yo[i]); }
                else if (m == 2) { for(int i=0;i<ntot;i++) dst[i] = fmaf(ru_sc[i], yn[i]-yo[i], yo[i]); }
                else if (m == 3) { for(int i=0;i<ntot;i++) dst[i] = fmaf(yo[i], rd_sc[i], yn[i]*ru_sc[i]); }
                else if (m == 4) { for(int i=0;i<ntot;i++) dst[i] = fmaf(yn[i], ru_sc[i], yo[i]*rd_sc[i]); }
                else if (m == 5) { for(int i=0;i<ntot;i++) dst[i] = rd_sc2[i]*yo[i] + ru_sc[i]*yn[i]; }
                else if (m == 6) { for(int i=0;i<ntot;i++) dst[i] = fmaf(rd_sc2[i], yo[i], ru_sc[i]*yn[i]); }
                else if (m == 7) { for(int i=0;i<ntot;i++) dst[i] = fmaf(ru_sc[i], yn[i], rd_sc2[i]*yo[i]); }
                else if (m == 8 || m == 9 || m == 11 || m == 14) {
                    float gu = 0.0f, gd = 1.0f;
                    for (int b = 0; b < 10; b++) {
                        int off = b * 512, ncf = (off + 512 <= 4800) ? 512 : (4800 - off);
                        if (ncf <= 0) continue;
                        vDSP_vramp(&gu, &step, ru, 1, ncf);
                        if (m == 14) vDSP_vramp(&gd, &mstep, rd, 1, ncf);
                        else { for (int i=0;i<ncf;i++) rd[i] = 1.0f - ru[i]; }
                        if (m == 9) {
                            vDSP_vmul(yo+off,1,rd,1,t1,1,ncf); vDSP_vmul(yn+off,1,ru,1,t2,1,ncf);
                            vDSP_vadd(t1,1,t2,1,dst+off,1,ncf);
                        } else {
                            vDSP_vmma(yo+off,1,rd,1,yn+off,1,ru,1,dst+off,1,ncf);
                        }
                        if (m == 11) { gu += (float)ncf * step; }
                        else { gu = ru[ncf-1] + step; gd = rd[ncf-1] + mstep; }
                    }
                } else if (m == 12) {
                    vDSP_vmma(yo, 1, rd_sc, 1, yn, 1, ru_sc, 1, dst, 1, 4800);
                } else if (m == 13) {
                    vDSP_vmma(yo, 1, rd_sc2, 1, yn, 1, ru_sc, 1, dst, 1, 4800);
                } else if (m == 16) {
                    float g = 0.0f;
                    for (int i = 0; i < 4800; i++) {
                        float gg = g > 1.0f ? 1.0f : g;
                        dst[i] = (1.0f - gg)*yo[i] + gg*yn[i];
                        g += step;
                    }
                }
            }
            int eq=0, mu=0; float mx=0;
            for (int i=0;i<5120;i++) for(int c=0;c<2;c++){
                float a = c ? rR[i] : rL[i], b = c ? oR[i] : oL[i];
                uint32_t ua,ub; memcpy(&ua,&a,4); memcpy(&ub,&b,4);
                if (ua==ub) eq++;
                else { float d=fabsf(a-b); if(d>mx)mx=d; if((ua>>31)==(ub>>31)){int u=abs((int)ua-(int)ub); if(u>mu)mu=u;} }
            }
            eqs[cf] = eq; mus[cf] = mu; mxs[cf] = mx;
        }
        printf("  %-64s | CF1=%5d(u=%3d,%.1e) CF2=%5d(u=%2d,%.1e)\n",
               names[m], eqs[0], mus[0], mxs[0], eqs[1], mus[1], mxs[1]);
    }
    fflush(stdout);
}
"""

(SCRATCH / "step80.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step80.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep80.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep80.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.crack_cf_0ulp.argtypes = [_fp]*8
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

in_buf = oracle.read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/03_Tone1.f32")[:10240*2]
inL, inR = oracle.deinterleave(in_buf, 2)
ref_buf = oracle.run_box("XTC", in_buf, in_ch=2, block_size=512)
refL, refR = oracle.deinterleave(ref_buf, 2)
lib.crack_cf_0ulp(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i), ptr(inL), ptr(inR), ptr(refL), ptr(refR))
