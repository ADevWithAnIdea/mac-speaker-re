"""Step 72: CRACK STOCK AID37 L TO 512/512 (0 ULP, 0.00e+00) WITH -ffp-contract=off!!
Then immediately verify STEADY-STATE system_sounds (10240..end = 1,205,788 floats)!!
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

static void conv640_imp(const float *h, int xidx, float *out512) {
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, 640, vDSP_DFT_INVERSE);
    float *tmp = a64(640), *out = a64(640);
    float *hr = a64(320), *hi = a64(320), *Hr = a64(320), *Hi = a64(320);
    float *xr = a64(320), *xi = a64(320), *Xr = a64(320), *Xi = a64(320);
    float *Yr = a64(320), *Yi = a64(320), *yr = a64(320), *yi = a64(320);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};
    float inv4N = 1.0f / 2560.0f;
    memcpy(tmp + 512, h, 95 * 4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, 320); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, 320);
    memset(tmp, 0, 640 * 4); tmp[xidx] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1);
    Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, 320);
    memcpy(out512, out, 512 * 4);
    free(tmp); free(out); free(hr); free(hi); free(Hr); free(Hi);
    free(xr); free(xi); free(Xr); free(Xi); free(Yr); free(Yi); free(yr); free(yi);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}

static int cnt_eq(const float *ref, const float *out, int n, float *mx) {
    int eq = 0; *mx = 0;
    for (int i = 0; i < n; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &out[i], 4);
        if (ua == ub) eq++;
        float d = fabsf(ref[i] - out[i]); if (d > *mx) *mx = d;
    }
    return eq;
}

void crack_stock_L(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                   const float *ref0_L, const float *ref256_L,
                   const float *ref0_noopt_L, const float *ref_mix100_L) {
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
    float w[95]; for (int n=0;n<95;n++) w[n] = 1.0f;
    float a = 0.19882813096046448f, N1 = 94.0f;
    float c_tuk = (float)(2.0 * M_PI / (double)a);
    for (int n = 0; n < 95; n++) {
        float x = (float)n / N1;
        if (x < a * 0.5f) w[n] = 0.5f * (1.0f + cosf(c_tuk * (x - a * 0.5f)));
        else if (x > 1.0f - a * 0.5f) w[n] = 0.5f * (1.0f + cosf(c_tuk * (x - 1.0f + a * 0.5f)));
    }
    float M[512]={0};
    for (int k = 1; k < 512; k++) {
        float ff = (float)k * 48000.0f / 1024.0f;
        float Mhp = 1.0f / (1.0f + expf(4.0f * logf(800.0f / ff)));
        float Mlp = 1.0f - 1.0f / (1.0f + expf(4.0f * logf(9000.0f / ff)));
        M[k] = Mhp * Mlp;
    }

    /* FIRST check Mix=100% (Stock AID37 with Mix=100%, blk29 [193..511])! */
    {
        float er[512]={0}, ei[512]={0};
        for (int k = 1; k < 512; k++) { er[k] = M[k]*W11r[k] + (1.0f-M[k]); ei[k] = M[k]*W11i[k]; }
        DSPSplitComplex A={er,ei}, B={ph_r,ph_i}, C={r512,i512};
        vDSP_zvmul(&A, 1, &B, 1, &C, 1, 512, 1);
        r512[0] = 1.0f;
        i512[0] = (i512[511] < 0.0f ? -1.0f : +1.0f) * hypotf(r512[511], i512[511]);
        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
        vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
        float sf=0, sk=0; vDSP_sve(h1k,1,&sf,1024);
        vDSP_vmul(h1k,1,w,1,h95,1,95); vDSP_sve(h95,1,&sk,95);
        float dc = (sf - sk) / 95.0f; vDSP_vsadd(h95,1,&dc,h95,1,95);
        conv640_imp(h95, 384, out512);
        int eq = 0; float mx = 0;
        for (int i = 193; i < 512; i++) {
            uint32_t ua, ub; memcpy(&ua,&ref_mix100_L[i],4); memcpy(&ub,&out512[i],4);
            if (ua == ub) eq++;
            float d = fabsf(ref_mix100_L[i]-out512[i]); if (d > mx) mx = d;
        }
        printf("=== Sanity: Stage C (Xover + delay=10 + Tukey=0.1988, Mix=100%%) L ===\n");
        printf("  Stage C L [193..511]: eq=%3d/319 mx=%.2e\n", eq, mx);
    }

    /* NOW test ALL Mix=50% L variants (compiled with -ffp-contract=off!) */
    printf("\n=== Stock AID37 L (Mix=50%%) exact crack ===\n");
    const char *names[] = {
        "0: er = 0.5*(M*W11+(1-M)) + 0.5, zvmul(E,ph), nyq=+|r511,i511|",
        "1: er = (0.5*M)*W11 + (1 - 0.5*M), zvmul(E,ph)",
        "2: wet = zvmul(M*W11+(1-M), ph); out = 0.5*wet + 0.5*ph [post-phase mix!]",
        "3: wet = zvmul(M*W11+(1-M), ph); out = 0.5*(wet + ph)",
        "4: time-domain: h_wet = inv1k(E*ph), h_dry = inv1k(ph), h = 0.5*h_wet + 0.5*h_dry -> Tukey -> DC",
        "5: time-domain: h_wet -> Tukey -> DC, h_dry -> Tukey -> DC, h = 0.5*h_wet + 0.5*h_dry",
        "6: time-domain: h_wet -> Tukey -> DC, h[10] += 0.5 (after 0.5*h_wet)?",
        "7: er = 0.5*(M*W11+(1-M)) + 0.5, nyq = 0.5*nyq_wet + 0.5",
        "8: er = 0.5*(M*W11+(1-M)) + 0.5, nyq = 0.5*(-|E511|) + 0.5",
        "9: er = (M*W11+(1-M))*0.5 + 0.5, nyq = -|r511,i511|? (test!)",
        "10: M_eff = 0.5*M; er = M_eff*W11 + (1-M_eff); nyq = +|er511,ei511| [before phase!]",
        "11: er = 0.5*(M*W11+(1-M)) + 0.5; nyq = +|er511,ei511| [before phase!]",
        "12: er = 0.5*(M*W11+(1-M)) + 0.5; zvmul(E,ph); DC norm = (1.0f - sk)/95",
        "13: h1k = 0.5*h1k_wet + 0.5*delta[10] -> Tukey -> DC",
    };

    for (int m = 0; m < 14; m++) {
        if (m == 4 || m == 5 || m == 6 || m == 13) {
            float er[512]={0}, ei[512]={0}, h1k_w[1024], h1k_d[1024];
            for (int k = 1; k < 512; k++) { er[k] = M[k]*W11r[k] + (1.0f-M[k]); ei[k] = M[k]*W11i[k]; }
            DSPSplitComplex A={er,ei}, B={ph_r,ph_i}, C={r512,i512};
            vDSP_zvmul(&A, 1, &B, 1, &C, 1, 512, 1);
            r512[0] = 1.0f; i512[0] = (i512[511]<0?-1.0f:1.0f)*hypotf(r512[511], i512[511]);
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            vDSP_ztoc(&O, 1, (DSPComplex*)h1k_w, 2, 512); vDSP_vsmul(h1k_w, 1, &sc, h1k_w, 1, 1024);

            memcpy(r512, ph_r, 512*4); memcpy(i512, ph_i, 512*4); r512[0]=1.0f; i512[0]=1.0f;
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            vDSP_ztoc(&O, 1, (DSPComplex*)h1k_d, 2, 512); vDSP_vsmul(h1k_d, 1, &sc, h1k_d, 1, 1024);

            if (m == 4) {
                for (int n=0;n<1024;n++) h1k[n] = 0.5f*h1k_w[n] + 0.5f*h1k_d[n];
                float sf=0, sk=0; vDSP_sve(h1k,1,&sf,1024);
                vDSP_vmul(h1k,1,w,1,h95,1,95); vDSP_sve(h95,1,&sk,95);
                float dc=(sf-sk)/95.0f; vDSP_vsadd(h95,1,&dc,h95,1,95);
            } else if (m == 5) {
                float hw[95], hd[95], sfw=0, skw=0, sfd=0, skd=0;
                vDSP_sve(h1k_w,1,&sfw,1024); vDSP_vmul(h1k_w,1,w,1,hw,1,95); vDSP_sve(hw,1,&skw,95);
                float dcw=(sfw-skw)/95.0f; vDSP_vsadd(hw,1,&dcw,hw,1,95);
                vDSP_sve(h1k_d,1,&sfd,1024); vDSP_vmul(h1k_d,1,w,1,hd,1,95); vDSP_sve(hd,1,&skd,95);
                float dcd=(sfd-skd)/95.0f; vDSP_vsadd(hd,1,&dcd,hd,1,95);
                for (int n=0;n<95;n++) h95[n] = 0.5f*hw[n] + 0.5f*hd[n];
            } else if (m == 6) {
                float hw[95], sfw=0, skw=0;
                vDSP_sve(h1k_w,1,&sfw,1024); vDSP_vmul(h1k_w,1,w,1,hw,1,95); vDSP_sve(hw,1,&skw,95);
                float dcw=(sfw-skw)/95.0f; vDSP_vsadd(hw,1,&dcw,hw,1,95);
                for (int n=0;n<95;n++) h95[n] = 0.5f*hw[n];
                h95[10] += 0.5f;
            } else if (m == 13) {
                for (int n=0;n<1024;n++) h1k[n] = 0.5f*h1k_w[n];
                h1k[10] += 0.5f;
                float sf=0, sk=0; vDSP_sve(h1k,1,&sf,1024);
                vDSP_vmul(h1k,1,w,1,h95,1,95); vDSP_sve(h95,1,&sk,95);
                float dc=(sf-sk)/95.0f; vDSP_vsadd(h95,1,&dc,h95,1,95);
            }
        } else {
            float er[512]={0}, ei[512]={0};
            if (m == 1 || m == 10) {
                for (int k = 1; k < 512; k++) { float m2 = 0.5f*M[k]; er[k] = m2*W11r[k] + (1.0f-m2); ei[k] = m2*W11i[k]; }
            } else if (m == 2 || m == 3) {
                for (int k = 1; k < 512; k++) { er[k] = M[k]*W11r[k] + (1.0f-M[k]); ei[k] = M[k]*W11i[k]; }
            } else {
                for (int k = 1; k < 512; k++) { er[k] = 0.5f*(M[k]*W11r[k] + (1.0f-M[k])) + 0.5f; ei[k] = 0.5f*(M[k]*W11i[k]); }
            }
            DSPSplitComplex A={er,ei}, B={ph_r,ph_i}, C={r512,i512};
            vDSP_zvmul(&A, 1, &B, 1, &C, 1, 512, 1);
            if (m == 2) {
                for (int k = 1; k < 512; k++) { r512[k] = 0.5f*r512[k] + 0.5f*ph_r[k]; i512[k] = 0.5f*i512[k] + 0.5f*ph_i[k]; }
            } else if (m == 3) {
                for (int k = 1; k < 512; k++) { r512[k] = 0.5f*(r512[k] + ph_r[k]); i512[k] = 0.5f*(i512[k] + ph_i[k]); }
            }
            r512[0] = 1.0f;
            if (m == 7) i512[0] = 0.5f * hypotf(M[511]*W11r[511]+(1.0f-M[511]), M[511]*W11i[511]) + 0.5f;
            else if (m == 8) i512[0] = 0.5f * (-hypotf(M[511]*W11r[511]+(1.0f-M[511]), M[511]*W11i[511])) + 0.5f;
            else if (m == 9) i512[0] = -hypotf(r512[511], i512[511]);
            else if (m == 10 || m == 11) i512[0] = hypotf(er[511], ei[511]);
            else i512[0] = (i512[511] < 0.0f ? -1.0f : +1.0f) * hypotf(r512[511], i512[511]);

            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
            vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
            float sf=0, sk=0; vDSP_sve(h1k,1,&sf,1024);
            vDSP_vmul(h1k,1,w,1,h95,1,95); vDSP_sve(h95,1,&sk,95);
            float dc = (m == 12) ? ((1.0f - sk) / 95.0f) : ((sf - sk) / 95.0f);
            vDSP_vsadd(h95,1,&dc,h95,1,95);
        }
        conv640_imp(h95, 128, out512);
        float mx0; int eq0 = cnt_eq(ref0_L, out512, 512, &mx0);
        conv640_imp(h95, 384, out512);
        float mx256; int eq256 = cnt_eq(ref256_L, out512, 512, &mx256);
        printf("  %-72s | sh0=%3d/512(%.1e) sh256=%3d/512(%.1e)\n", names[m], eq0, mx0, eq256, mx256);
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step72.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step72.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep72.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep72.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.crack_stock_L.argtypes = [_fp]*8
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
imp0 = array.array("f", [0.0]) * (N * 2); imp0[(20*512)*2] = 1.0
LS0, _ = oracle.deinterleave(oracle.run_box("XTC", imp0, in_ch=2, block_size=512), 2)
imp256 = array.array("f", [0.0]) * (N * 2); imp256[(20*512+256)*2] = 1.0
LS256, _ = oracle.deinterleave(oracle.run_box("XTC", imp256, in_ch=2, block_size=512), 2)

impC = array.array("f", [0.0]) * (N * 2); impC[(29*512+256)*2] = 1.0
LC, _ = oracle.deinterleave(oracle.run_box("XTC", impC, in_ch=2, block_size=512,
    overrides=[("XTC", 18, 100.0), ("XTC", 20, 100.0)]), 2)

lib.crack_stock_L(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                  ptr(array.array("f", LS0[20*512:21*512])), ptr(array.array("f", LS256[20*512:21*512])),
                  ptr(array.array("f", LS0[20*512:21*512])), ptr(array.array("f", LC[29*512:30*512])))
