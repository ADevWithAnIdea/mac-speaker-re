"""Step 57: TEST THE FIR OPTIMIZER ROUND-TRIP HYPOTHESIS!!
Stage 1 (proven 319/319 0-ULP on BypassFIRopt=1!):
  W -> r0=1/0, nyq=-/+|W511| -> inv1k -> * (1/1024) -> h1k[0..1023]
Stage 2 (INSIDE FIR OPTIMIZER):
  Does it take h1k[0..1023] (or h1k[0..1022]), run fwd1k -> * phase(delay) -> inv1k -> trunc 95 -> Tukey -> DC norm?!
Test on BOTH Stage A (gd=0%) AND Stage A (gd=10.48%) for BOTH L and R!!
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

static void conv640_sh256(const float *h95, float *out512) {
    vDSP_DFT_Setup fwd640 = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv640 = vDSP_DFT_zrop_CreateSetup(fwd640, 640, vDSP_DFT_INVERSE);
    float *tmp = a64(640), *out = a64(640);
    float *hr = a64(320), *hi = a64(320), *Hr = a64(320), *Hi = a64(320);
    float *xr = a64(320), *xi = a64(320), *Xr = a64(320), *Xi = a64(320);
    float *Yr = a64(320), *Yi = a64(320), *yr = a64(320), *yi = a64(320);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};
    float inv4N = 1.0f / 2560.0f;
    memcpy(tmp + 512, h95, 95*4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
    vDSP_DFT_Execute(fwd640, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, 320); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, 320);
    memset(tmp, 0, 640*4); tmp[384] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
    vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1);
    Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, 320);
    memcpy(out512, out, 512*4);
    free(tmp); free(out); free(hr); free(hi); free(Hr); free(Hi);
    free(xr); free(xi); free(Xr); free(Xi); free(Yr); free(Yi); free(yr); free(yi);
    vDSP_DFT_DestroySetup(inv640); vDSP_DFT_DestroySetup(fwd640);
}

static void cmp(const char *tag, const float *ref, const float *out) {
    int eq_t = 0, eq_all = 0, mu = 0; float mx = 0;
    for (int i = 193; i < 512; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &out[i], 4);
        if (ua == ub) { eq_all++; if (i >= 256 && i < 351) eq_t++; }
        else {
            float d = fabsf(ref[i] - out[i]); if (d > mx) mx = d;
            if (i >= 256 && i < 351 && (ua>>31)==(ub>>31)) { int u = abs((int)ua-(int)ub); if(u>mu) mu=u; }
        }
    }
    printf("  %-52s | taps=%2d/95(u=%4d) all=%3d/319 mx=%.2e\n", tag, eq_t, mu, eq_all, mx);
}

void test_roundtrip(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                    const float *refL0, const float *refR0, const float *refL10, const float *refR10) {
    vDSP_DFT_Setup fwd1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(fwd1k, 1024, vDSP_DFT_INVERSE);
    vDSP_DFT_Setup inv1k_n = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);

    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float *Hr = a64(512), *Hi = a64(512), *Yr = a64(512), *Yi = a64(512);
    float *ph_r = a64(512), *ph_i = a64(512);
    float h1k[1024], h1k_rt[1024], h95[95], out512[512];

    for (int d_idx = 0; d_idx < 2; d_idx++) {
        int delay = d_idx ? 10 : 0;
        printf("\n================ DELAY = %d ================\n", delay);
        ph_r[0] = 1.0f; ph_i[0] = (delay & 1) ? -1.0f : 1.0f;
        for (int k = 1; k < 512; k++) {
            double ang = -2.0 * M_PI * (double)k * (double)delay / 1024.0;
            ph_r[k] = (float)cos(ang); ph_i[k] = (float)sin(ang);
        }

        for (int ch = 0; ch < 2; ch++) {
            const float *Wr = ch ? W12r : W11r;
            const float *Wi = ch ? W12i : W11i;
            const float *ref = d_idx ? (ch ? refR10 : refL10) : (ch ? refR0 : refL0);
            float tgt = ch ? 0.0f : 1.0f;
            float nyq = (ch ? +1.0f : -1.0f) * hypotf(Wr[511], Wi[511]);
            printf("--- %s (delay=%d) ---\n", ch ? "R (W12)" : "L (W11)", delay);

            /* Step 1: exact Stage 1 -> h1k[0..1023] (PROVEN 319/319 0 ULP!) */
            memcpy(r512, Wr, 512*4); memcpy(i512, Wi, 512*4);
            r512[0] = tgt; i512[0] = nyq;
            vDSP_DFT_Execute(inv1k_n, r512, i512, o512r, o512i);
            DSPSplitComplex O = {o512r, o512i}; vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
            float sc1k = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc1k, h1k, 1, 1024);

            /* Test round-trip variants!
             * m=0: fwd1k(h1k[0..1023]) -> *0.5 -> zvmul(H, ph) -> inv1k -> *1/1024 -> h95 -> DC norm
             * m=1: fwd1k(h1k[0..1023]) -> zvmul(H, ph) -> inv1k -> *1/2048 -> h95 -> DC norm
             * m=2: fwd1k(h1k[0..1022], h1k[1023]=0) -> zvmul(H, ph) -> inv1k -> *1/2048 -> h95 -> DC norm
             * m=3: fwd1k(h1k[0..1023]) -> zvmul(ph, H) -> inv1k -> *1/2048 -> h95 -> DC norm
             * m=4: fwd1k(h1k[0..1023]) -> NO zvmul if delay==0 -> inv1k -> *1/2048
             * m=5: fwd1k(h1k[0..1023]) -> zvmul(H, ph) + Yr[0]=Hr[0],Yi[0]=Hi[0]*ph_i[0] -> inv1k -> *1/2048
             * m=6: what if Stage 1 had NO sc1k (kept *1024) and Stage 2 divided? (same power of 2!)
             * m=7: what if Stage 2 does DC norm via: DC = 1.0/0.0 BEFORE inv1k? No, sum(h95) must be 1!
             * m=8: what if Stage 1 + Stage 2 uses 2048-pt zero-padded fwd2k/inv2k?
             * m=9: what if Stage 2 does: h1k -> roll(delay) -> trunc 95? (already tested, failed Mix=0%!)
             * m=10: what if Stage 2 does: fwd1k(h1k) -> polar -> add linear phase -> rect -> inv1k?
             */
            const char *mnames[] = {
                "m0: h1k->fwd1k->*0.5->zvmul(H,ph)->inv1k->/1024",
                "m1: h1k->fwd1k->zvmul(H,ph)->inv1k->/2048",
                "m2: h1k[0..1022]->fwd1k->zvmul(H,ph)->inv1k->/2048",
                "m3: h1k->fwd1k->zvmul(ph,H)->inv1k->/2048",
                "m4: h1k->fwd1k->zvmul(H,ph) [NO Y0 fix!]->inv1k",
                "m5: h1k->fwd1k->zvmul(H,ph) [Y0=Hr0*1,Hi0*sgn]",
                "m6: h1k->fwd1k(1024)->f64(H*ph)->inv1k->/2048",
                "m7: h1k[0..1022]->fwd1k->zvmul(ph,H)->inv1k->/2048",
                "m8: h1k->fwd1k->polar->+phase->rect->inv1k->/2048",
            };

            for (int m = 0; m < 9; m++) {
                float tmp1k[1024]; memcpy(tmp1k, h1k, 1024*4);
                if (m == 2 || m == 7) tmp1k[1023] = 0.0f;

                DSPSplitComplex A = {r512, i512}, H = {Hr, Hi}, P = {ph_r, ph_i}, Y = {Yr, Yi};
                vDSP_ctoz((const DSPComplex *)tmp1k, 2, &A, 1, 512);
                vDSP_DFT_Execute(fwd1k, r512, i512, Hr, Hi);

                if (m == 0) {
                    float half = 0.5f;
                    vDSP_vsmul(Hr, 1, &half, Hr, 1, 512); vDSP_vsmul(Hi, 1, &half, Hi, 1, 512);
                    vDSP_zvmul(&H, 1, &P, 1, &Y, 1, 512, 1);
                    Yr[0] = Hr[0] * ph_r[0]; Yi[0] = Hi[0] * ph_i[0];
                } else if (m == 1 || m == 2 || m == 5) {
                    vDSP_zvmul(&H, 1, &P, 1, &Y, 1, 512, 1);
                    Yr[0] = Hr[0] * ph_r[0]; Yi[0] = Hi[0] * ph_i[0];
                } else if (m == 3 || m == 7) {
                    vDSP_zvmul(&P, 1, &H, 1, &Y, 1, 512, 1);
                    Yr[0] = Hr[0] * ph_r[0]; Yi[0] = Hi[0] * ph_i[0];
                } else if (m == 4) {
                    vDSP_zvmul(&H, 1, &P, 1, &Y, 1, 512, 1);
                } else if (m == 6) {
                    Yr[0] = Hr[0] * ph_r[0]; Yi[0] = Hi[0] * ph_i[0];
                    for (int k = 1; k < 512; k++) {
                        double ang = -2.0 * M_PI * k * delay / 1024.0;
                        double c = cos(ang), s = sin(ang);
                        Yr[k] = (float)(Hr[k]*c - Hi[k]*s);
                        Yi[k] = (float)(Hr[k]*s + Hi[k]*c);
                    }
                } else if (m == 8) {
                    Yr[0] = Hr[0] * ph_r[0]; Yi[0] = Hi[0] * ph_i[0];
                    for (int k = 1; k < 512; k++) {
                        double mag = hypot(Hr[k], Hi[k]);
                        double ang = atan2(Hi[k], Hr[k]) - 2.0 * M_PI * k * delay / 1024.0;
                        Yr[k] = (float)(mag * cos(ang)); Yi[k] = (float)(mag * sin(ang));
                    }
                }

                vDSP_DFT_Execute(inv1k, Yr, Yi, o512r, o512i);
                vDSP_ztoc(&O, 1, (DSPComplex *)h1k_rt, 2, 512);
                float sc = (m == 0) ? (1.0f / 1024.0f) : (1.0f / 2048.0f);
                vDSP_vsmul(h1k_rt, 1, &sc, h1k_rt, 1, 1024);

                memcpy(h95, h1k_rt, 95*4);
                float s = 0; vDSP_sve(h95, 1, &s, 95);
                float dc = (tgt - s) / 95.0f; vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
                conv640_sh256(h95, out512);
                cmp(mnames[m], ref, out512);
            }
        }
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k_n); vDSP_DFT_DestroySetup(inv1k); vDSP_DFT_DestroySetup(fwd1k);
}
"""

(SCRATCH / "step57.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step57.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep57.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep57.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_roundtrip.argtypes = [_fp]*8
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
pos = 29 * 512 + 256
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0

L0, R0 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]), 2)
L10, R10 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]), 2)

lib.test_roundtrip(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                   ptr(array.array("f", L0[29*512:30*512])), ptr(array.array("f", R0[29*512:30*512])),
                   ptr(array.array("f", L10[29*512:30*512])), ptr(array.array("f", R10[29*512:30*512])))
