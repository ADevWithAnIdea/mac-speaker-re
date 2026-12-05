"""Step 74:
1. Crack CF2 (frames 5120..10239 of system_sounds, where both old & new filters are 0-ULP h_new!) to 0 / 10240 diffs (0 ULP)!
2. Diagnose the 3.81e-6 sinc on delay=47 (gd=50%, 2ms) & delay=50 (10ms) and check h_old on CF1 (frames 0..5119)!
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

typedef struct {
    vDSP_DFT_Setup fwd, inv;
    float *HSr, *HSi, *HCr, *HCi;
    float *ringL, *ringR;
    float *xr, *xi, *XLr, *XLi, *XRr, *XRi, *Yr, *Yi, *yr, *yi, *out1, *out2;
} Conv640;

static void conv_init(Conv640 *c, const float *hS, const float *hC) {
    c->fwd = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    c->inv = vDSP_DFT_zrop_CreateSetup(c->fwd, 640, vDSP_DFT_INVERSE);
    c->HSr=a64(320); c->HSi=a64(320); c->HCr=a64(320); c->HCi=a64(320);
    c->ringL=a64(640); c->ringR=a64(640);
    c->xr=a64(320); c->xi=a64(320); c->XLr=a64(320); c->XLi=a64(320);
    c->XRr=a64(320); c->XRi=a64(320); c->Yr=a64(320); c->Yi=a64(320);
    c->yr=a64(320); c->yi=a64(320); c->out1=a64(640); c->out2=a64(640);

    float *tmp = a64(640);
    DSPSplitComplex hs={c->xr, c->xi};
    float inv4N = 1.0f / 2560.0f;
    memcpy(tmp + 512, hS, 95*4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
    vDSP_DFT_Execute(c->fwd, c->xr, c->xi, c->HSr, c->HSi);
    vDSP_vsmul(c->HSr, 1, &inv4N, c->HSr, 1, 320); vDSP_vsmul(c->HSi, 1, &inv4N, c->HSi, 1, 320);
    memset(tmp, 0, 640*4); memcpy(tmp + 512, hC, 95*4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
    vDSP_DFT_Execute(c->fwd, c->xr, c->xi, c->HCr, c->HCi);
    vDSP_vsmul(c->HCr, 1, &inv4N, c->HCr, 1, 320); vDSP_vsmul(c->HCi, 1, &inv4N, c->HCi, 1, 320);
    free(tmp);
}

static void conv_reset(Conv640 *c) {
    memset(c->ringL, 0, 640*4); memset(c->ringR, 0, 640*4);
}

static void conv_blk(Conv640 *c, const float *inL, const float *inR, float *oL, float *oR, int n) {
    int keep = 640 - n, roff = 512 - n;
    memmove(c->ringL, c->ringL + n, keep*4); memcpy(c->ringL + keep, inL, n*4);
    memmove(c->ringR, c->ringR + n, keep*4); memcpy(c->ringR + keep, inR, n*4);
    DSPSplitComplex xs={c->xr,c->xi}, XL={c->XLr,c->XLi}, XR={c->XRr,c->XRi};
    DSPSplitComplex HS={c->HSr,c->HSi}, HC={c->HCr,c->HCi}, Y={c->Yr,c->Yi}, ys={c->yr,c->yi};
    vDSP_ctoz((const DSPComplex *)c->ringL, 2, &xs, 1, 320); vDSP_DFT_Execute(c->fwd, c->xr, c->xi, c->XLr, c->XLi);
    vDSP_ctoz((const DSPComplex *)c->ringR, 2, &xs, 1, 320); vDSP_DFT_Execute(c->fwd, c->xr, c->xi, c->XRr, c->XRi);

    vDSP_zvmul(&XL, 1, &HS, 1, &Y, 1, 320, 1); c->Yr[0]=c->XLr[0]*c->HSr[0]; c->Yi[0]=c->XLi[0]*c->HSi[0];
    vDSP_DFT_Execute(c->inv, c->Yr, c->Yi, c->yr, c->yi); vDSP_ztoc(&ys, 1, (DSPComplex*)c->out1, 2, 320);
    vDSP_zvmul(&XR, 1, &HC, 1, &Y, 1, 320, 1); c->Yr[0]=c->XRr[0]*c->HCr[0]; c->Yi[0]=c->XRi[0]*c->HCi[0];
    vDSP_DFT_Execute(c->inv, c->Yr, c->Yi, c->yr, c->yi); vDSP_ztoc(&ys, 1, (DSPComplex*)c->out2, 2, 320);
    vDSP_vadd(c->out1 + roff, 1, c->out2 + roff, 1, oL, 1, n);

    vDSP_zvmul(&XR, 1, &HS, 1, &Y, 1, 320, 1); c->Yr[0]=c->XRr[0]*c->HSr[0]; c->Yi[0]=c->XRi[0]*c->HSi[0];
    vDSP_DFT_Execute(c->inv, c->Yr, c->Yi, c->yr, c->yi); vDSP_ztoc(&ys, 1, (DSPComplex*)c->out1, 2, 320);
    vDSP_zvmul(&XL, 1, &HC, 1, &Y, 1, 320, 1); c->Yr[0]=c->XLr[0]*c->HCr[0]; c->Yi[0]=c->XLi[0]*c->HCi[0];
    vDSP_DFT_Execute(c->inv, c->Yr, c->Yi, c->yr, c->yi); vDSP_ztoc(&ys, 1, (DSPComplex*)c->out2, 2, 320);
    vDSP_vadd(c->out1 + roff, 1, c->out2 + roff, 1, oR, 1, n);
}

void synth_0ulp(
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

void crack_cf2(const float *inL, const float *inR, const float *refL, const float *refR,
               const float *hS, const float *hC) {
    /* First compute exact y_old[5120..10239] (running continuously from 0)
     * and y_new[5120..10239] (zeroed at frame 5120!) */
    Conv640 c_old, c_new;
    conv_init(&c_old, hS, hC);
    conv_init(&c_new, hS, hC);

    float y_oldL[10240], y_oldR[10240], y_newL[10240], y_newR[10240];
    for (int pos = 0; pos < 10240; pos += 512) {
        conv_blk(&c_old, inL + pos, inR + pos, y_oldL + pos, y_oldR + pos, 512);
        if (pos == 5120) conv_reset(&c_new);
        if (pos >= 5120) conv_blk(&c_new, inL + pos, inR + pos, y_newL + pos, y_newR + pos, 512);
    }

    /* Inspect exact frames 9915..9925 (around 5120 + 4800 = 9920!) */
    printf("=== CF2 boundary check (around frame 9920 = 5120+4800) ===\n");
    for (int i = 9916; i <= 9924; i++) {
        printf("  f=%4d (cf_i=%4d): refL=%+.8f oldL=%+.8f newL=%+.8f ref-new=%+.2e\n",
               i, i-5120, refL[i], y_oldL[i], y_newL[i], refL[i]-y_newL[i]);
    }
    /* Check frames 9921..10239 directly against y_new! */
    int eq_post = 0; float mx_post = 0;
    for (int i = 9921; i < 10240; i++) {
        for (int c = 0; c < 2; c++) {
            float a = c ? refR[i] : refL[i], b = c ? y_newR[i] : y_newL[i];
            uint32_t ua, ub; memcpy(&ua,&a,4); memcpy(&ub,&b,4);
            if (ua == ub) eq_post++;
            float d = fabsf(a - b); if (d > mx_post) mx_post = d;
        }
    }
    printf("  CF2 post-ramp [9921..10239] vs y_new: eq=%d/638 mx=%.2e\n", eq_post, mx_post);

    /* Now sweep CF2 ramp primitives across ALL 4801 samples [5120..9920] (9602 floats)! */
    printf("\n=== CF2 [5120..10239] (10240 floats) Crossfade Primitive Sweep ===\n");
    const char *names[] = {
        "0: vramp(0, 1/4800, 4801), rd=1-ru, vDSP_vmma(old,rd,new,ru) [ncf=4800]",
        "1: vramp(0, 1/4800, 4801), rd=1-ru, vDSP_vmma(old,rd,new,ru) [ncf=4801]",
        "2: per-block vrampmul(old, 1-off/4800, -1/4800) + vrampmuladd(new, off/4800, +1/4800) [4800]",
        "3: per-block vrampmul(old) + vrampmul(new) + vDSP_vadd [4800]",
        "4: per-block vrampmul(old) + vrampmul(new) + vDSP_vadd [4801]",
        "5: per-block vrampmul(old) + vrampmuladd(new) [4801]",
        "6: per-block vrampmul(new) + vrampmuladd(old) [4800]",
        "7: per-block vrampmul(new) + vrampmuladd(old) [4801]",
        "8: per-block start_up=(float)off*step, start_dn=1.0f-start_up, vrampmul+vrampmul+vadd [4801]",
        "9: per-block start_up=(float)off/4800.0f, start_dn=(float)(4800-off)/4800.0f, vrampmul+vrampmul+vadd [4801]",
        "10: per-block start_up=(float)off/4800.0f, start_dn=(float)(4800-off)/4800.0f, vrampmul+vrampmuladd [4801]",
        "11: per-block start_up=(float)off/4800.0f, start_dn=(float)(4800-off)/4800.0f, vramp(512)+vmma [4801]",
        "12: per-block start_up=(float)(off+1)/4800.0f, start_dn=(float)(4800-off-1)/4800.0f [pre-step!]",
        "13: scalar g = (float)i/4800.0f; (1-g)*old + g*new [no-fma]",
        "14: scalar g = (float)i/4800.0f; old + g*(new - old)",
        "15: scalar g_up=(float)i/4800.0f, g_dn=(float)(4800-i)/4800.0f; g_dn*old + g_up*new",
        "16: persist vrampmul(old) + vrampmuladd(new) [reset? no, persist with double step?]",
        "17: per-block double g_up=off/4800.0, g_dn=1.0-g_up -> float start, vrampmul(old)+vrampmul(new)+vadd [4801]",
        "18: vDSP_vintb(old, new, g) [no, g is scalar!]",
        "19: per-block g_up=off/4800.0f, g_dn=1-g_up; vramp(g_dn,-step,rd), vramp(g_up,+step,ru), vmul+vmul+vadd [4801]",
    };

    float ru_all[4802], rd_all[4802];
    float st0 = 0.0f, step = 1.0f / 4800.0f, mstep = -step;
    vDSP_vramp(&st0, &step, ru_all, 1, 4801);
    for (int i = 0; i < 4801; i++) rd_all[i] = 1.0f - ru_all[i];

    float oL[5120], oR[5120], t1[512], t2[512], ru[512], rd[512];
    for (int m = 0; m < 20; m++) {
        if (m == 16 || m == 18) continue;
        int tot_cf = (m==0 || m==2 || m==3 || m==6) ? 4800 : 4801;
        memcpy(oL, y_newL + 5120, 5120*4);
        memcpy(oR, y_newR + 5120, 5120*4);
        for (int b = 0; b < 10; b++) {
            int off = b * 512;
            int ncf = (off + 512 <= tot_cf) ? 512 : (tot_cf - off);
            if (ncf <= 0) continue;
            for (int ch = 0; ch < 2; ch++) {
                const float *yo = (ch ? y_oldR : y_oldL) + 5120 + off;
                const float *yn = (ch ? y_newR : y_newL) + 5120 + off;
                float *dst = (ch ? oR : oL) + off;
                if (m == 0 || m == 1) {
                    vDSP_vmma(yo, 1, rd_all + off, 1, yn, 1, ru_all + off, 1, dst, 1, ncf);
                } else if (m == 2 || m == 5) {
                    float su = (float)off / 4800.0f, sd = 1.0f - su;
                    vDSP_vrampmul(yo, 1, &sd, &mstep, dst, 1, ncf);
                    vDSP_vrampmuladd(yn, 1, &su, &step, dst, 1, ncf);
                } else if (m == 3 || m == 4) {
                    float su = (float)off / 4800.0f, sd = 1.0f - su;
                    vDSP_vrampmul(yo, 1, &sd, &mstep, t1, 1, ncf);
                    vDSP_vrampmul(yn, 1, &su, &step, t2, 1, ncf);
                    vDSP_vadd(t1, 1, t2, 1, dst, 1, ncf);
                } else if (m == 6 || m == 7) {
                    float su = (float)off / 4800.0f, sd = 1.0f - su;
                    vDSP_vrampmul(yn, 1, &su, &step, dst, 1, ncf);
                    vDSP_vrampmuladd(yo, 1, &sd, &mstep, dst, 1, ncf);
                } else if (m == 8) {
                    float su = (float)off * step, sd = 1.0f - su;
                    vDSP_vrampmul(yo, 1, &sd, &mstep, t1, 1, ncf);
                    vDSP_vrampmul(yn, 1, &su, &step, t2, 1, ncf);
                    vDSP_vadd(t1, 1, t2, 1, dst, 1, ncf);
                } else if (m == 9) {
                    float su = (float)off / 4800.0f, sd = (float)(4800 - off) / 4800.0f;
                    vDSP_vrampmul(yo, 1, &sd, &mstep, t1, 1, ncf);
                    vDSP_vrampmul(yn, 1, &su, &step, t2, 1, ncf);
                    vDSP_vadd(t1, 1, t2, 1, dst, 1, ncf);
                } else if (m == 10) {
                    float su = (float)off / 4800.0f, sd = (float)(4800 - off) / 4800.0f;
                    vDSP_vrampmul(yo, 1, &sd, &mstep, dst, 1, ncf);
                    vDSP_vrampmuladd(yn, 1, &su, &step, dst, 1, ncf);
                } else if (m == 11) {
                    float su = (float)off / 4800.0f, sd = (float)(4800 - off) / 4800.0f;
                    vDSP_vramp(&su, &step, ru, 1, ncf);
                    vDSP_vramp(&sd, &mstep, rd, 1, ncf);
                    vDSP_vmma(yo, 1, rd, 1, yn, 1, ru, 1, dst, 1, ncf);
                } else if (m == 12) {
                    float su = (float)(off+1) / 4800.0f, sd = (float)(4800 - off - 1) / 4800.0f;
                    vDSP_vrampmul(yo, 1, &sd, &mstep, t1, 1, ncf);
                    vDSP_vrampmul(yn, 1, &su, &step, t2, 1, ncf);
                    vDSP_vadd(t1, 1, t2, 1, dst, 1, ncf);
                } else if (m == 13) {
                    for (int i = 0; i < ncf; i++) { float g = (float)(off+i)/4800.0f; dst[i] = (1.0f-g)*yo[i] + g*yn[i]; }
                } else if (m == 14) {
                    for (int i = 0; i < ncf; i++) { float g = (float)(off+i)/4800.0f; dst[i] = yo[i] + g*(yn[i] - yo[i]); }
                } else if (m == 15) {
                    for (int i = 0; i < ncf; i++) { float gu = (float)(off+i)/4800.0f, gd = (float)(4800-off-i)/4800.0f; dst[i] = gd*yo[i] + gu*yn[i]; }
                } else if (m == 17) {
                    float su = (float)((double)off / 4800.0), sd = (float)(1.0 - (double)off / 4800.0);
                    vDSP_vrampmul(yo, 1, &sd, &mstep, t1, 1, ncf);
                    vDSP_vrampmul(yn, 1, &su, &step, t2, 1, ncf);
                    vDSP_vadd(t1, 1, t2, 1, dst, 1, ncf);
                } else if (m == 19) {
                    float su = (float)off / 4800.0f, sd = 1.0f - su;
                    vDSP_vramp(&su, &step, ru, 1, ncf); vDSP_vramp(&sd, &mstep, rd, 1, ncf);
                    vDSP_vmul(yo, 1, rd, 1, t1, 1, ncf); vDSP_vmul(yn, 1, ru, 1, t2, 1, ncf);
                    vDSP_vadd(t1, 1, t2, 1, dst, 1, ncf);
                }
            }
        }
        int eq = 0, mu = 0, fi = -1; float mx = 0;
        for (int i = 0; i < 5120; i++) {
            for (int c = 0; c < 2; c++) {
                float a = c ? refR[5120+i] : refL[5120+i], b = c ? oR[i] : oL[i];
                uint32_t ua, ub; memcpy(&ua,&a,4); memcpy(&ub,&b,4);
                if (ua == ub) eq++;
                else {
                    if (fi < 0) fi = i;
                    float d = fabsf(a - b); if (d > mx) mx = d;
                    if ((ua>>31)==(ub>>31)) { int u = abs((int)ua-(int)ub); if (u > mu) mu = u; }
                }
            }
        }
        printf("  %-86s | eq=%5d/10240 u=%2d mx=%.2e fi=%d\n", names[m], eq, mu, mx, fi);
    }
    fflush(stdout);
}
"""

(SCRATCH / "step74.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step74.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep74.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep74.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.synth_0ulp.argtypes = [_fp]*4 + [ctypes.c_float]*8 + [_fp, _fp]
lib.crack_cf2.argtypes = [_fp]*6
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

hS = array.array("f", [0.0])*95; hC = array.array("f", [0.0])*95
lib.synth_0ulp(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
               9000.0, 4.0, 800.0, 4.0, 0.19882813096046448, 10.479999542236328, 50.0, 48000.0,
               ptr(hS), ptr(hC))

in_buf = oracle.read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/03_Tone1.f32")[:10240*2]
inL, inR = oracle.deinterleave(in_buf, 2)
ref_buf = oracle.run_box("XTC", in_buf, in_ch=2, block_size=512)
refL, refR = oracle.deinterleave(ref_buf, 2)

lib.crack_cf2(ptr(inL), ptr(inR), ptr(refL), ptr(refR), ptr(hS), ptr(hC))
