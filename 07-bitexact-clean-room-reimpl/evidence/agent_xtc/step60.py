"""Step 60:
1. Inspect exact tap diffs & frequency structure of Stage B noopt R (2.33e-8 vs Stage A noopt R 0.00e+00!).
   Test LP-only (hp=20) and HP-only (lp=22000) and order=1,2,4 to pinpoint M[k] to 0 ULP!
2. Compare mean(ref_opt20ms - h1k[0..255]) to 9 digits against (tgt - sum(h1k[0..958]))/959,
   AND test every possible DC-norm / FIR-opt step on Stage A gd=0% opt=ON!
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

static void conv1536_sh256(const float *h, int ntaps, float *out512) {
    int Ndft = 1536, N2 = 768;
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

void diagnose(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
              const float *refBR, const float *refBR_o1, const float *ref20L, const float *ref20R) {
    vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024], out512[512];
    DSPSplitComplex O = {o512r, o512i};
    float sc = 1.0f / 1024.0f;

    /* 1. Diagnose Stage B noopt R (order 4 AND order 1!) */
    printf("=== 1. Stage B noopt R: order=4 vs order=1 ===\n");
    for (int ord_case = 0; ord_case < 2; ord_case++) {
        double ord = ord_case ? 1.0 : 4.0;
        const float *ref = ord_case ? refBR_o1 : refBR;
        r512[0] = 0.0f;
        for (int k = 1; k < 512; k++) {
            double f = (double)k * 48000.0 / 1024.0;
            double M = (1.0 / (1.0 + pow(800.0 / f, ord))) * (1.0 / (1.0 + pow(f / 9000.0, ord)));
            r512[k] = (float)(M * (double)W12r[k]);
            i512[k] = (float)(M * (double)W12i[k]);
        }
        i512[0] = +hypotf(r512[511], i512[511]);
        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
        vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
        conv1536_sh256(h1k, 1023, out512);

        int eq = 0; float mx = 0;
        for (int i = 193; i < 512; i++) {
            uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &out512[i], 4);
            if (ua == ub) eq++;
            float d = fabsf(ref[i] - out512[i]); if (d > mx) mx = d;
        }
        printf("  order=%.0f: eq=%d/319 mx=%.3e\n", ord, eq, mx);
        for (int n = 0; n < 10; n++) {
            printf("    tap %2d: oracle=%+.9f ours=%+.9f diff=%+.3e\n", n, ref[256+n], out512[256+n], ref[256+n]-out512[256+n]);
        }
        /* Check alternating vs DC component of ref - out512 on taps [256..511]! */
        double s_dc = 0, s_alt = 0, rms = 0;
        for (int n = 0; n < 256; n++) {
            double d = (double)ref[256+n] - (double)out512[256+n];
            s_dc += d; s_alt += (n&1 ? -d : d); rms += d*d;
        }
        printf("    diff[0..255]: mean=%+.3e alt_mean=%+.3e rms=%.3e\n", s_dc/256.0, s_alt/256.0, sqrt(rms/256.0));
    }

    /* 2. WAIT A SECOND! Check if M[k] uses f32 M_hp, M_lp computed with float32 `1.0f / (1.0f + powf(...))`
     * OR `vDSP` vectorized `vvpowf` OR `exp2f` OR `sqrt` OR `M[k]` at `f = k * 48000 / 1024` vs `k * 48000 / 1023`?
     * Test vvpowf / expf / logf / powf(x, 4.0f) AND check if `refBR - out512` has energy in specific frequency bands! */
    printf("\n=== 2. Frequency bands of Stage B noopt R (order=4) residual (256 taps) ===\n");
    {
        r512[0] = 0.0f;
        for (int k = 1; k < 512; k++) {
            double f = (double)k * 48000.0 / 1024.0;
            double M = (1.0 / (1.0 + pow(800.0 / f, 4.0))) * (1.0 / (1.0 + pow(f / 9000.0, 4.0)));
            r512[k] = (float)(M * (double)W12r[k]);
            i512[k] = (float)(M * (double)W12i[k]);
        }
        i512[0] = +hypotf(r512[511], i512[511]);
        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
        vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
        conv1536_sh256(h1k, 1023, out512);
        for (int b = 0; b < 8; b++) {
            double p = 0;
            for (int k = b*64; k < (b+1)*64; k++) {
                double re=0, im=0;
                for (int n=0; n<256; n++) {
                    double a = -2.0*M_PI*k*n/1024.0;
                    double d = (double)refBR[256+n] - (double)out512[256+n];
                    re += d*cos(a); im += d*sin(a);
                }
                p += re*re + im*im;
            }
            printf("  bins [%3d..%3d] (%5.0f..%5.0f Hz): rms=%.3e\n", b*64, (b+1)*64-1, b*64*46.875, ((b+1)*64-1)*46.875, sqrt(p/64.0));
        }
    }

    /* 3. Diagnose Stage A gd=0% opt=ON len=20ms (Ntaps=959, Conv1536)!! */
    printf("\n=== 3. Diagnose Stage A gd=0%% opt=ON len=20ms (Ntaps=959, Conv1536) ===\n");
    for (int ch = 0; ch < 2; ch++) {
        const float *Wr = ch ? W12r : W11r;
        const float *Wi = ch ? W12i : W11i;
        const float *ref = ch ? ref20R : ref20L;
        float tgt = ch ? 0.0f : 1.0f;

        memcpy(r512, Wr, 512*4); memcpy(i512, Wi, 512*4);
        r512[0] = tgt; i512[0] = (ch ? +1.0f : -1.0f) * hypotf(Wr[511], Wi[511]);
        vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
        vDSP_ztoc(&O, 1, (DSPComplex*)h1k, 2, 512);
        vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);

        float s_sve = 0; vDSP_sve(h1k, 1, &s_sve, 959);
        double s_f64 = 0; for (int n=0; n<959; n++) s_f64 += h1k[n];
        float dc_sve = (tgt - s_sve) / 959.0f;
        double dc_f64 = ((double)tgt - s_f64) / 959.0;

        /* Compare mean(ref[256..511] - h1k[0..255]) against dc_sve and dc_f64! */
        double obs_dc = 0;
        for (int n = 0; n < 256; n++) obs_dc += (double)ref[256+n] - (double)h1k[n];
        obs_dc /= 256.0;
        printf("  %s: dc_sve=%+.9f dc_f64=%+.9f obs_dc=%+.9f (obs-sve=%+.3e)\n",
               ch?"R":"L", dc_sve, dc_f64, obs_dc, obs_dc - dc_sve);

        /* Wait: what if DC norm uses 960 (int(ms*48)) instead of 959, OR truncates then normalizes by something else? */
        float s960 = 0; vDSP_sve(h1k, 1, &s960, 960);
        printf("  %s: (tgt-s959)/960 = %+.9f, (tgt-s960)/960 = %+.9f\n",
               ch?"R":"L", (tgt-s_sve)/960.0f, (tgt-s960)/960.0f);

        /* Check ref[256..511] vs Conv1536(h1k[0..958] + dc) for dc = dc_sve, dc_f64, obs_dc, AND dc_sve ± 1..4 ULP! */
        float h959[959];
        for (int u = -3; u <= 3; u++) {
            float dc_try = dc_sve;
            uint32_t ui; memcpy(&ui, &dc_try, 4); ui += u; memcpy(&dc_try, &ui, 4);
            memcpy(h959, h1k, 959*4);
            vDSP_vsadd(h959, 1, &dc_try, h959, 1, 959);
            conv1536_sh256(h959, 959, out512);
            int eq = 0; float mx = 0;
            for (int i = 193; i < 512; i++) {
                uint32_t ua, ub; memcpy(&ua,&ref[i],4); memcpy(&ub,&out512[i],4);
                if (ua == ub) eq++;
                float d = fabsf(ref[i]-out512[i]); if (d > mx) mx = d;
            }
            if (eq > 50 || u == 0)
                printf("    %s dc_sve%+d ULP (%+.9f): eq=%3d/319 mx=%.2e\n", ch?"R":"L", u, dc_try, eq, mx);
        }
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k);
}
"""

(SCRATCH / "step60.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step60.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep60.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep60.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.diagnose.argtypes = [_fp]*8
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 16384
pos = 29 * 512 + 256
imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0

_, RB = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)
_, RBo1 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 5, 1.0), ("XTC", 7, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 3, 1.0)]), 2)
L20, R20 = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512,
    overrides=[("XTC", 2, 1.0), ("XTC", 13, 0.0), ("XTC", 14, 0.0), ("XTC", 18, 100.0), ("XTC", 20, 100.0), ("XTC", 12, 20.0)]), 2)

lib.diagnose(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
             ptr(array.array("f", RB[29*512:30*512])), ptr(array.array("f", RBo1[29*512:30*512])),
             ptr(array.array("f", L20[29*512:30*512])), ptr(array.array("f", R20[29*512:30*512])))
