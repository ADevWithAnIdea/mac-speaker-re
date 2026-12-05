"""Step 89: TEST vDSP_vsub(a, b, diff) + vDSP_vrampmuladd / vDSP_vrampmuladd2 (a + g*(b - a))!!"""
import array
import ctypes
import json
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

in_buf = oracle.read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/03_Tone1.f32")[:10240*2]
ref512 = oracle.run_box("XTC", in_buf, in_ch=2, block_size=512)
ref256 = oracle.run_box("XTC", in_buf, in_ch=2, block_size=256)

c_code = (SCRATCH / "step87.c").read_text().split("void test_dual_ramps")[0] + r"""
void test_vsub_vrampmuladd(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                           const float *inL, const float *inR,
                           const float *ref5L, const float *ref5R,
                           const float *ref2L, const float *ref2R) {
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn);

    float yo5L[10240], yo5R[10240], yn5L[10240], yn5R[10240], yn5_2L[10240], yn5_2R[10240];
    run_conv_bs(hSo, hCo, inL, inR, yo5L, yo5R, 10240, 512, -1);
    run_conv_bs(hSn, hCn, inL, inR, yn5L, yn5R, 10240, 512, -1);
    run_conv_bs(hSn, hCn, inL, inR, yn5_2L, yn5_2R, 10240, 512, 5120);

    float yo2L[10240], yo2R[10240], yn2L[10240], yn2R[10240], yn2_2L[10240], yn2_2R[10240];
    run_conv_bs(hSo, hCo, inL, inR, yo2L, yo2R, 10240, 256, -1);
    run_conv_bs(hSn, hCn, inL, inR, yn2L, yn2R, 10240, 256, -1);
    run_conv_bs(hSn, hCn, inL, inR, yn2_2L, yn2_2R, 10240, 256, 4864);

    float *oL = a64(10240), *oR = a64(10240), *dL = a64(512), *dR = a64(512), *tL = a64(512), *tR = a64(512);
    const float step = 1.0f / 4800.0f, mstep = -step;

    for (int test = 0; test < 3; test++) {
        int bs = (test == 2) ? 256 : 512;
        int lim = (test == 2) ? 4864 : 5120;
        const float *aL = (test == 0) ? yo5L : ((test == 1) ? yn5L+5120 : yo2L);
        const float *aR = (test == 0) ? yo5R : ((test == 1) ? yn5R+5120 : yo2R);
        const float *bL = (test == 0) ? yn5L : ((test == 1) ? yn5_2L+5120 : yn2L);
        const float *bR = (test == 0) ? yn5R : ((test == 1) ? yn5_2R+5120 : yn2R);
        const float *rL = (test == 0) ? ref5L : ((test == 1) ? ref5L+5120 : ref2L);
        const float *rR = (test == 0) ? ref5R : ((test == 1) ? ref5R+5120 : ref2R);
        printf("\n=== test=%d (bs=%d %s) ===\n", test, bs, test==0?"CF1 bs512":(test==1?"CF2 bs512":"CF1 bs256"));

        /* M0: vsub(a,b) + vrampmuladd(diff, &g, +step, a) per-ch */
        {
            float gL = 0.0f, gR = 0.0f;
            for (int pos = 0; pos < lim; pos += bs) {
                int rem = 4801 - pos, ncf = rem > 0 ? (bs < rem ? bs : rem) : 0;
                if (ncf > 0) {
                    vDSP_vsub(aL+pos, 1, bL+pos, 1, dL, 1, ncf);
                    memcpy(oL+pos, aL+pos, ncf*4);
                    vDSP_vrampmuladd(dL, 1, &gL, &step, oL+pos, 1, ncf);
                    vDSP_vsub(aR+pos, 1, bR+pos, 1, dR, 1, ncf);
                    memcpy(oR+pos, aR+pos, ncf*4);
                    vDSP_vrampmuladd(dR, 1, &gR, &step, oR+pos, 1, ncf);
                }
                if (ncf < bs) { memcpy(oL+pos+ncf, bL+pos+ncf, (bs-ncf)*4); memcpy(oR+pos+ncf, bR+pos+ncf, (bs-ncf)*4); }
            }
            cmp_r("M0: vsub + vrampmuladd (a + g*(b-a))", rL, rR, oL, oR, lim);
        }

        /* M1: vsub(a,b) + vrampmuladd2 (stereo) */
        {
            float g = 0.0f;
            for (int pos = 0; pos < lim; pos += bs) {
                int rem = 4801 - pos, ncf = rem > 0 ? (bs < rem ? bs : rem) : 0;
                if (ncf > 0) {
                    vDSP_vsub(aL+pos, 1, bL+pos, 1, dL, 1, ncf);
                    vDSP_vsub(aR+pos, 1, bR+pos, 1, dR, 1, ncf);
                    memcpy(oL+pos, aL+pos, ncf*4);
                    memcpy(oR+pos, aR+pos, ncf*4);
                    vDSP_vrampmuladd2(dL, dR, 1, &g, &step, oL+pos, oR+pos, 1, ncf);
                }
                if (ncf < bs) { memcpy(oL+pos+ncf, bL+pos+ncf, (bs-ncf)*4); memcpy(oR+pos+ncf, bR+pos+ncf, (bs-ncf)*4); }
            }
            cmp_r("M1: vsub + vrampmuladd2 (a + g*(b-a))", rL, rR, oL, oR, lim);
        }

        /* M2: vsub(a,b) + vrampmul + vadd (non-FMA!) */
        {
            float gL = 0.0f, gR = 0.0f;
            for (int pos = 0; pos < lim; pos += bs) {
                int rem = 4801 - pos, ncf = rem > 0 ? (bs < rem ? bs : rem) : 0;
                if (ncf > 0) {
                    vDSP_vsub(aL+pos, 1, bL+pos, 1, dL, 1, ncf);
                    vDSP_vrampmul(dL, 1, &gL, &step, tL, 1, ncf);
                    vDSP_vadd(aL+pos, 1, tL, 1, oL+pos, 1, ncf);
                    vDSP_vsub(aR+pos, 1, bR+pos, 1, dR, 1, ncf);
                    vDSP_vrampmul(dR, 1, &gR, &step, tR, 1, ncf);
                    vDSP_vadd(aR+pos, 1, tR, 1, oR+pos, 1, ncf);
                }
                if (ncf < bs) { memcpy(oL+pos+ncf, bL+pos+ncf, (bs-ncf)*4); memcpy(oR+pos+ncf, bR+pos+ncf, (bs-ncf)*4); }
            }
            cmp_r("M2: vsub + vrampmul + vadd", rL, rR, oL, oR, lim);
        }

        /* M3: vsub(a,b) + vrampmul2 + vadd (stereo non-FMA!) */
        {
            float g = 0.0f;
            for (int pos = 0; pos < lim; pos += bs) {
                int rem = 4801 - pos, ncf = rem > 0 ? (bs < rem ? bs : rem) : 0;
                if (ncf > 0) {
                    vDSP_vsub(aL+pos, 1, bL+pos, 1, dL, 1, ncf);
                    vDSP_vsub(aR+pos, 1, bR+pos, 1, dR, 1, ncf);
                    vDSP_vrampmul2(dL, dR, 1, &g, &step, tL, tR, 1, ncf);
                    vDSP_vadd(aL+pos, 1, tL, 1, oL+pos, 1, ncf);
                    vDSP_vadd(aR+pos, 1, tR, 1, oR+pos, 1, ncf);
                }
                if (ncf < bs) { memcpy(oL+pos+ncf, bL+pos+ncf, (bs-ncf)*4); memcpy(oR+pos+ncf, bR+pos+ncf, (bs-ncf)*4); }
            }
            cmp_r("M3: vsub + vrampmul2 + vadd", rL, rR, oL, oR, lim);
        }

        /* M4: vsub(b, a) = a - b, then b + (1-g)*(a-b) via vrampmuladd(d, &gd, -step, b) */
        {
            float g = 1.0f;
            for (int pos = 0; pos < lim; pos += bs) {
                int rem = 4801 - pos, ncf = rem > 0 ? (bs < rem ? bs : rem) : 0;
                if (ncf > 0) {
                    vDSP_vsub(bL+pos, 1, aL+pos, 1, dL, 1, ncf);
                    vDSP_vsub(bR+pos, 1, aR+pos, 1, dR, 1, ncf);
                    memcpy(oL+pos, bL+pos, ncf*4);
                    memcpy(oR+pos, bR+pos, ncf*4);
                    vDSP_vrampmuladd2(dL, dR, 1, &g, &mstep, oL+pos, oR+pos, 1, ncf);
                }
                if (ncf < bs) { memcpy(oL+pos+ncf, bL+pos+ncf, (bs-ncf)*4); memcpy(oR+pos+ncf, bR+pos+ncf, (bs-ncf)*4); }
            }
            cmp_r("M4: vsub(b,a) + vrampmuladd2(1,-s) + b", rL, rR, oL, oR, lim);
        }

        /* M5: vramp(n+1) + vsub + vma (a + ru*(b-a)) */
        {
            float su = 0.0f; float *rub = a64(516);
            for (int pos = 0; pos < lim; pos += bs) {
                int rem = 4801 - pos, ncf = rem > 0 ? (bs < rem ? bs : rem) : 0;
                if (ncf > 0) {
                    vDSP_vramp(&su, &step, rub, 1, ncf + 1); su = rub[ncf];
                    vDSP_vsub(aL+pos, 1, bL+pos, 1, dL, 1, ncf);
                    vDSP_vma(dL, 1, rub, 1, aL+pos, 1, oL+pos, 1, ncf);
                    vDSP_vsub(aR+pos, 1, bR+pos, 1, dR, 1, ncf);
                    vDSP_vma(dR, 1, rub, 1, aR+pos, 1, oR+pos, 1, ncf);
                }
                if (ncf < bs) { memcpy(oL+pos+ncf, bL+pos+ncf, (bs-ncf)*4); memcpy(oR+pos+ncf, bR+pos+ncf, (bs-ncf)*4); }
            }
            cmp_r("M5: vramp(n+1) + vsub + vma (a+ru*(b-a))", rL, rR, oL, oR, lim);
            free(rub);
        }
    }
    fflush(stdout);
}
"""

(SCRATCH / "step89.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step89.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep89.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep89.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_vsub_vrampmuladd.argtypes = [_fp]*10
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)
inL, inR = oracle.deinterleave(in_buf, 2)
r5L, r5R = oracle.deinterleave(ref512, 2)
r2L, r2R = oracle.deinterleave(ref256, 2)
lib.test_vsub_vrampmuladd(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                          ptr(inL), ptr(inR), ptr(r5L), ptr(r5R), ptr(r2L), ptr(r2R))
