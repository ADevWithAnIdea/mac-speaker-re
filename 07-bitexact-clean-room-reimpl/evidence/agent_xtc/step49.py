"""Step 49: Crack Stage A (BypassXover=1, Tukey=0, Mix=100%) to 0 ULP!
Inspect exact residual of v5 (L) and v6 (R) in time & freq domain, and test all micro-variants.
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

static void cmp_all(const char *tag, const float *ref, const float *out) {
    int eq_t = 0, eq_all = 0, mu_t = 0; float mx_t = 0, mx_all = 0;
    for (int i = 193; i < 512; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &out[i], 4);
        int is_tap = (i >= 256 && i < 351);
        if (ua == ub) { eq_all++; if (is_tap) eq_t++; }
        else {
            float d = fabsf(ref[i] - out[i]);
            if (d > mx_all) mx_all = d;
            if (is_tap) {
                if (d > mx_t) mx_t = d;
                if ((ua>>31)==(ub>>31)) { int u = abs((int)ua - (int)ub); if (u > mu_t) mu_t = u; }
                else mu_t = 999999;
            }
        }
    }
    printf("  %-50s | taps=%2d/95(u=%2d,mx=%.2e) all=%3d/319(mx=%.2e)\n", tag, eq_t, mu_t, mx_t, eq_all, mx_all);
}

void crack_stageA(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                  const float *refL, const float *refR) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float *ph_r = a64(512), *ph_i = a64(512);
    ph_r[0] = 1.0f; ph_i[0] = 1.0f;
    for (int k = 1; k < 512; k++) {
        double ang = -2.0 * M_PI * (double)k * 10.0 / 1024.0;
        ph_r[k] = (float)cos(ang); ph_i[k] = (float)sin(ang);
    }

    /* Variants of Stage A!
     * Test:
     *  0: zvmul(W, ph), r0=W0, nyq=-/+hypotf, sve + (tgt-s)/95 + vsadd
     *  1: zvmul(ph, W), r0=W0, nyq=-/+hypotf, sve + (tgt-s)/95 + vsadd
     *  2: scalar fmaf(Wr,pr,-Wi*pi), r0=W0, nyq=-/+hypotf, sve + vsadd
     *  3: scalar no-fma Wr*pr - Wi*pi, r0=W0, nyq=-/+hypotf, sve + vsadd
     *  4: zvmul(W, ph), r0=1/0, nyq=-/+hypotf, sve + vsadd
     *  5: zvmul(W, ph), r0=W0, nyq=-/+sqrtf(Wr*Wr+Wi*Wi), sve + vsadd
     *  6: zvmul(W, ph), r0=W0, nyq=-/+sqrt(double), sve + vsadd
     *  7: zvmul(W, ph), r0=W0, nyq=-/+hypotf, f32 loop sum + vsadd
     *  8: zvmul(W, ph), r0=W0, nyq=-/+hypotf, f64 loop sum + vsadd
     *  9: zvmul(W, ph), r0=W0, nyq=-/+hypotf, sve + (tgt-s)*(1/95.0f) + vsadd
     * 10: zvmul(W, ph), r0=W0, nyq=-/+hypotf, vDSP_meanv(h95) + (tgt/95 - mean) + vsadd
     * 11: zvmul(W, ph), r0=W0, nyq=-/+hypotf, DC norm via vDSP_vsmul(1/s)?? (no, R target=0!)
     * 12: zvmul(W, ph), r0=W0, nyq=-/+hypotf, inv1k -> sc=1/1024 -> h[0..94] -> check DC norm BEFORE/AFTER?
     * 13: what if inv1k is called with W UNSHIFTED -> circular roll(10) in time domain?!
     * 14: what if W is multiplied by ph in polar form: mag=hypotf(Wr,Wi), ang=atan2f(Wi,Wr) - 2pi*k*10/1024 -> rect?!
     * 15: polar form in f64: mag=hypot(Wr,Wi), ang=atan2(Wi,Wr) - 2pi*k*10/1024 -> (float)cos, (float)sin!
     */
    const char *names[] = {
        "0: zvmul(W,ph), r0=W0, hypotf, sve+(t-s)/95",
        "1: zvmul(ph,W), r0=W0, hypotf, sve+(t-s)/95",
        "2: scalar fmaf(W,ph), sve",
        "3: scalar no-fma(W,ph), sve",
        "4: zvmul(W,ph), r0=1/0, hypotf, sve",
        "5: zvmul(W,ph), sqrtf(r*r+i*i), sve",
        "6: zvmul(W,ph), (float)sqrt(f64), sve",
        "7: zvmul(W,ph), f32 loop sum, vsadd",
        "8: zvmul(W,ph), f64 loop sum, vsadd",
        "9: zvmul(W,ph), sve + (t-s)*(1/95.0f)",
        "10: zvmul(W,ph), vDSP_meanv + (t/95 - mean)",
        "11: zvmul(W,ph), r0=0, sve, scalar += dc",
        "12: inv1k(W unshifted) -> roll(10) -> sve",
        "13: polar f32 (atan2f+hypotf+cosf/sinf)",
        "14: polar f64 (atan2+hypot+cos/sin -> f32)",
        "15: vDSP_zvabs + atan2f + f64 cos/sin -> f32",
    };

    float h1k[1024], h95[95], out512[512];
    for (int ch = 0; ch < 2; ch++) {
        printf("\n=== Stage A %s ===\n", ch ? "R (W12)" : "L (W11)");
        const float *Wr = ch ? W12r : W11r;
        const float *Wi = ch ? W12i : W11i;
        const float *ref = ch ? refR : refL;
        float nyq_sgn = ch ? +1.0f : -1.0f;

        for (int m = 0; m < 16; m++) {
            if (m == 12) {
                memcpy(r512, Wr, 512*4); memcpy(i512, Wi, 512*4);
                i512[0] = nyq_sgn * hypotf(Wr[511], Wi[511]);
            } else if (m == 13) {
                r512[0] = Wr[0]; i512[0] = nyq_sgn * hypotf(Wr[511], Wi[511]);
                for (int k=1;k<512;k++){
                    float mag = hypotf(Wr[k], Wi[k]);
                    float ang = atan2f(Wi[k], Wr[k]) - 2.0f*(float)M_PI*(float)k*10.0f/1024.0f;
                    r512[k] = mag * cosf(ang); i512[k] = mag * sinf(ang);
                }
            } else if (m == 14) {
                r512[0] = Wr[0]; i512[0] = (float)(nyq_sgn * hypot((double)Wr[511], (double)Wi[511]));
                for (int k=1;k<512;k++){
                    double mag = hypot((double)Wr[k], (double)Wi[k]);
                    double ang = atan2((double)Wi[k], (double)Wr[k]) - 2.0*M_PI*(double)k*10.0/1024.0;
                    r512[k] = (float)(mag * cos(ang)); i512[k] = (float)(mag * sin(ang));
                }
            } else if (m == 15) {
                r512[0] = Wr[0]; i512[0] = nyq_sgn * sqrtf(Wr[511]*Wr[511]+Wi[511]*Wi[511]);
                for (int k=1;k<512;k++){
                    float mag = sqrtf(Wr[k]*Wr[k] + Wi[k]*Wi[k]);
                    double ang = (double)atan2f(Wi[k], Wr[k]) - 2.0*M_PI*(double)k*10.0/1024.0;
                    r512[k] = mag * (float)cos(ang); i512[k] = mag * (float)sin(ang);
                }
            } else if (m == 2) {
                r512[0] = Wr[0];
                for (int k=1;k<512;k++){
                    r512[k] = fmaf(Wr[k], ph_r[k], -(Wi[k]*ph_i[k]));
                    i512[k] = fmaf(Wr[k], ph_i[k], Wi[k]*ph_r[k]);
                }
                i512[0] = nyq_sgn * hypotf(Wr[511], Wi[511]);
            } else if (m == 3) {
                r512[0] = Wr[0];
                for (int k=1;k<512;k++){
                    volatile float a=Wr[k]*ph_r[k], b=Wi[k]*ph_i[k], c=Wr[k]*ph_i[k], d=Wi[k]*ph_r[k];
                    r512[k] = a - b; i512[k] = c + d;
                }
                i512[0] = nyq_sgn * hypotf(Wr[511], Wi[511]);
            } else {
                DSPSplitComplex A={(float*)Wr,(float*)Wi}, B={ph_r,ph_i}, C={r512,i512};
                if (m == 1) vDSP_zvmul(&B, 1, &A, 1, &C, 1, 512, 1);
                else vDSP_zvmul(&A, 1, &B, 1, &C, 1, 512, 1);
                r512[0] = (m == 4) ? (ch ? 0.0f : 1.0f) : Wr[0];
                if (m == 5) i512[0] = nyq_sgn * sqrtf(Wr[511]*Wr[511] + Wi[511]*Wi[511]);
                else if (m == 6) i512[0] = (float)(nyq_sgn * sqrt((double)Wr[511]*Wr[511] + (double)Wi[511]*Wi[511]));
                else i512[0] = nyq_sgn * hypotf(Wr[511], Wi[511]);
            }

            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            DSPSplitComplex O = {o512r, o512i}; vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
            float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);

            if (m == 12) {
                for (int n=0;n<95;n++) h95[n] = h1k[(n - 10 + 1024) % 1024];
            } else {
                memcpy(h95, h1k, 95*4);
            }

            float tgt = ch ? 0.0f : 1.0f;
            if (m == 7) {
                float s = 0; for(int n=0;n<95;n++) s += h95[n];
                float dc = (tgt - s) / 95.0f; vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
            } else if (m == 8) {
                double s = 0; for(int n=0;n<95;n++) s += h95[n];
                float dc = (float)(((double)tgt - s) / 95.0); vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
            } else if (m == 9) {
                float s = 0; vDSP_sve(h95, 1, &s, 95);
                float dc = (tgt - s) * (1.0f / 95.0f); vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
            } else if (m == 10) {
                float mn = 0; vDSP_meanv(h95, 1, &mn, 95);
                float dc = tgt / 95.0f - mn; vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
            } else if (m == 11) {
                float s = 0; vDSP_sve(h95, 1, &s, 95);
                float dc = (tgt - s) / 95.0f; for(int n=0;n<95;n++) h95[n] += dc;
            } else {
                float s = 0; vDSP_sve(h95, 1, &s, 95);
                float dc = (tgt - s) / 95.0f; vDSP_vsadd(h95, 1, &dc, h95, 1, 95);
            }

            conv640_sh256(h95, out512);
            cmp_all(names[m], ref, out512);
        }
    }

    /* Diagnose residual of m=0 on L: check mean, alternating (Nyquist) component, and spectrum! */
    printf("\n=== Residual anatomy of m=0 on L (refL[256..350] - ours[256..350]) ===\n");
    {
        DSPSplitComplex A={(float*)W11r,(float*)W11i}, B={ph_r,ph_i}, C={r512,i512};
        vDSP_zvmul(&A, 1, &B, 1, &C, 1, 512, 1);
        r512[0] = W11r[0]; i512[0] = -hypotf(W11r[511], W11i[511]);
        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        DSPSplitComplex O={o512r,o512i}; vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
        float sc=1.0f/1024.0f; vDSP_vsmul(h1k,1,&sc,h1k,1,1024);
        memcpy(h95, h1k, 95*4);
        float s=0; vDSP_sve(h95,1,&s,95); float dc=(1.0f-s)/95.0f; vDSP_vsadd(h95,1,&dc,h95,1,95);
        conv640_sh256(h95, out512);
        double d_sum = 0, d_alt = 0, d_sq = 0;
        for (int n=0; n<95; n++) {
            double d = (double)refL[256+n] - (double)out512[256+n];
            d_sum += d;
            d_alt += (n & 1 ? -d : d);
            d_sq += d*d;
        }
        printf("  sum(d)=%+.3e (mean=%+.3e), alt_sum(d)=%+.3e (alt_mean=%+.3e), rms(d)=%.3e\n",
               d_sum, d_sum/95.0, d_alt, d_alt/95.0, sqrt(d_sq/95.0));
        printf("  Check last 10 taps (85..94):\n");
        for (int n=85; n<95; n++) {
            printf("    tap %2d: oracle=%+.9f ours=%+.9f diff=%+.3e\n", n, refL[256+n], out512[256+n], refL[256+n]-out512[256+n]);
        }
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step49.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step49.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep49.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep49.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.crack_stageA.argtypes = [_fp]*6
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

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
ovA = [("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0)]
LA, RA = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ovA), 2)
refL = array.array("f", LA[29*512:30*512])
refR = array.array("f", RA[29*512:30*512])

lib.crack_stageA(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i), ptr(refL), ptr(refR))
