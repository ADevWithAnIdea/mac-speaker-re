"""Step 86: Probe exact CF1 ramp g_obs[i] bit-for-bit on a 1 kHz sine wave (y_old != y_new everywhere)!"""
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

# 2 kHz sine on L, 0 on R so y_old and y_new are both strong and distinct from sample 0!
N = 5120
in_buf = array.array("f", [0.0]) * (N * 2)
for i in range(N):
    in_buf[i * 2] = math.sin(2.0 * math.pi * 2000.0 * i / 48000.0)
    in_buf[i * 2 + 1] = math.cos(2.0 * math.pi * 3100.0 * i / 48000.0)

ref512 = oracle.run_box("XTC", in_buf, in_ch=2, block_size=512)
ref256 = oracle.run_box("XTC", in_buf, in_ch=2, block_size=256)
print("Sine CF1 bs=512 vs bs=256 [0..4800]:", oracle.compare_f32(ref512[:4801*2], ref256[:4801*2]))

c_code = (SCRATCH / "step80.c").read_text().split("void crack_cf_0ulp")[0] + r"""
void probe_ramp_bits(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                     const float *inL, const float *inR, const float *ref512L, const float *ref512R,
                     const float *ref256L, const float *ref256R) {
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn);

    float yoL[5120], yoR[5120], ynL[5120], ynR[5120];
    run_conv_stream(hSo, hCo, inL, inR, yoL, yoR, 5120, -1);
    run_conv_stream(hSn, hCn, inL, inR, ynL, ynR, 5120, -1);

    float *ru = a64(5120);
    float zero = 0.0f, step = 1.0f / 4800.0f;
    vDSP_vramp(&zero, &step, ru, 1, 4801);

    /* For each i, find the exact float32 g_best in [ru[i]-10ulps, ru[i]+10ulps] that reproduces BOTH ref512L[i] AND ref512R[i] via (1-g)*yo + g*yn! */
    int exact_vramp = 0, exact_single_g = 0;
    int first_diff_idxs[40], nd = 0;
    int ulp_deltas[5120];
    for (int i = 0; i <= 4800; i++) {
        float g0 = ru[i], d0 = 1.0f - g0;
        float pL = d0 * yoL[i] + g0 * ynL[i];
        float pR = d0 * yoR[i] + g0 * ynR[i];
        if (pL == ref512L[i] && pR == ref512R[i]) {
            exact_vramp++;
            ulp_deltas[i] = 0;
        } else {
            /* Search +/- 16 ULPs around ru[i] */
            int found = 999;
            uint32_t u0; memcpy(&u0, &g0, 4);
            for (int du = -16; du <= 16; du++) {
                uint32_t ug = u0 + du;
                float g; memcpy(&g, &ug, 4);
                float d = 1.0f - g;
                if (d * yoL[i] + g * ynL[i] == ref512L[i] && d * yoR[i] + g * ynR[i] == ref512R[i]) {
                    found = du;
                    break;
                }
            }
            ulp_deltas[i] = found;
            if (found != 999) exact_single_g++;
            if (nd < 35) first_diff_idxs[nd++] = i;
        }
    }
    printf("vramp exact=%d/4801, single-g-nearby=%d/4801 (total=%d/4801)\n",
           exact_vramp, exact_single_g, exact_vramp + exact_single_g);
    printf("First diffs (i, ulp_delta vs ru_vramp[i], ru_vramp[i], g_found):\n");
    for (int k = 0; k < nd; k++) {
        int i = first_diff_idxs[k];
        float g0 = ru[i];
        uint32_t u0; memcpy(&u0, &g0, 4);
        int du = ulp_deltas[i];
        float gf = g0;
        if (du != 999) { uint32_t ug = u0 + du; memcpy(&gf, &ug, 4); }
        double g_obs = (fabs((double)ynL[i] - (double)yoL[i]) > fabs((double)ynR[i] - (double)yoR[i]))
            ? ((double)ref512L[i] - (double)yoL[i]) / ((double)ynL[i] - (double)yoL[i])
            : ((double)ref512R[i] - (double)yoR[i]) / ((double)ynR[i] - (double)yoR[i]);
        printf("  i=%4d (mod512=%3d, mod256=%3d, mod64=%2d) | du=%+4d | ru=%.9f | g_obs=%.9f | g_obs-ru=%+.2e\n",
               i, i%512, i%256, i%64, du, g0, g_obs, g_obs - g0);
    }

    /* Also check around block boundaries 511, 512, 1023, 1024, 1535, 1536, 2047, 2048, 4095, 4096, 4795..4800! */
    printf("\nAround boundaries & end:\n");
    int pts[] = {510,511,512,513, 1023,1024, 1535,1536, 2047,2048, 2559,2560, 3071,3072, 3583,3584, 4095,4096, 4607,4608, 4798,4799,4800};
    for (int k = 0; k < (int)(sizeof(pts)/sizeof(pts[0])); k++) {
        int i = pts[k];
        double g_obs = (fabs((double)ynL[i] - (double)yoL[i]) > fabs((double)ynR[i] - (double)yoR[i]))
            ? ((double)ref512L[i] - (double)yoL[i]) / ((double)ynL[i] - (double)yoL[i])
            : ((double)ref512R[i] - (double)yoR[i]) / ((double)ynR[i] - (double)yoR[i]);
        printf("  i=%4d | du=%+4d | ru=%.9f | g_obs=%.9f | g_obs-ru=%+.2e | g_obs-i/4800=%+.2e\n",
               i, ulp_deltas[i], ru[i], g_obs, g_obs - ru[i], g_obs - (double)i/4800.0);
    }
    fflush(stdout);
}
"""

(SCRATCH / "step86.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step86.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep86.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep86.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.probe_ramp_bits.argtypes = [_fp]*10
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)
inL, inR = oracle.deinterleave(in_buf, 2)
r5L, r5R = oracle.deinterleave(ref512, 2)
r2L, r2R = oracle.deinterleave(ref256, 2)
lib.probe_ramp_bits(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i), ptr(inL), ptr(inR), ptr(r5L), ptr(r5R), ptr(r2L), ptr(r2R))
