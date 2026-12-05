"""Step 84: Test vDSP_vrampmul / vDSP_vrampmuladd / vDSP_vrampmul2 / vDSP_vrampmuladd2 on CF1 & CF2!"""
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
print("Oracle bs=512 vs bs=256 on CF1 [0..4800]:", oracle.compare_f32(ref512[:4801*2], ref256[:4801*2]))

c_code = (SCRATCH / "step80.c").read_text().split("void crack_cf_0ulp")[0] + r"""
static void cmp_region(const char *tag, const float *rL, const float *rR, const float *oL, const float *oR, int n) {
    int eq = 0; float mx = 0.0f; uint32_t mu = 0;
    for (int i = 0; i < n; i++) for (int c = 0; c < 2; c++) {
        float a = c ? rR[i] : rL[i], b = c ? oR[i] : oL[i];
        uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
        if (ua == ub) eq++;
        else {
            uint32_t u = (ua > ub) ? (ua - ub) : (ub - ua);
            if (u > mu) mu = u;
        }
        float d = fabsf(a - b); if (d > mx) mx = d;
    }
    printf("  %-46s eq=%5d/%5d max_ulp=%4u max_abs=%.2e\n", tag, eq, 2*n, mu, mx);
}

void test_vrampmul(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                   const float *inL, const float *inR, const float *refL, const float *refR) {
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn);

    float yo1L[10240], yo1R[10240], yn1L[10240], yn1R[10240], yn2L[10240], yn2R[10240];
    run_conv_stream(hSo, hCo, inL, inR, yo1L, yo1R, 10240, -1);
    run_conv_stream(hSn, hCn, inL, inR, yn1L, yn1R, 10240, -1);
    run_conv_stream(hSn, hCn, inL, inR, yn2L, yn2R, 10240, 5120);

    float oL[5120], oR[5120], t1L[5120], t1R[5120];
    const float step = 1.0f / 4800.0f;
    const float mstep = -step;

    for (int mode = 0; mode < 8; mode++) {
        /* Test on CF1 (0..5119) and CF2 (5120..10239) in 512-sample blocks */
        for (int which = 0; which < 2; which++) {
            const float *aL = which ? (yn1L + 5120) : yo1L;
            const float *aR = which ? (yn1R + 5120) : yo1R;
            const float *bL = which ? (yn2L + 5120) : yn1L;
            const float *bR = which ? (yn2R + 5120) : yn1R;
            const float *rL = which ? (refL + 5120) : refL;
            const float *rR = which ? (refR + 5120) : refR;

            float gu = 0.0f, gd = 1.0f;
            float guL = 0.0f, guR = 0.0f, gdL = 1.0f, gdR = 1.0f;
            int cf_len = (mode >= 4) ? 4800 : 4801;
            int m = mode % 4;
            int pos = 0;
            while (pos < 5120) {
                int n = 512;
                int rem = cf_len - pos;
                int ncf = (rem > 0) ? (n < rem ? n : rem) : 0;
                if (ncf > 0) {
                    if (m == 0) {
                        /* vrampmul(old, gd, -step) + vrampmuladd(new, gu, +step) per channel */
                        vDSP_vrampmul(aL + pos, 1, &gdL, &mstep, oL + pos, 1, ncf);
                        vDSP_vrampmuladd(bL + pos, 1, &guL, &step, oL + pos, 1, ncf);
                        vDSP_vrampmul(aR + pos, 1, &gdR, &mstep, oR + pos, 1, ncf);
                        vDSP_vrampmuladd(bR + pos, 1, &guR, &step, oR + pos, 1, ncf);
                    } else if (m == 1) {
                        /* vrampmul(new, gu, +step) + vrampmuladd(old, gd, -step) per channel */
                        vDSP_vrampmul(bL + pos, 1, &guL, &step, oL + pos, 1, ncf);
                        vDSP_vrampmuladd(aL + pos, 1, &gdL, &mstep, oL + pos, 1, ncf);
                        vDSP_vrampmul(bR + pos, 1, &guR, &step, oR + pos, 1, ncf);
                        vDSP_vrampmuladd(aR + pos, 1, &gdR, &mstep, oR + pos, 1, ncf);
                    } else if (m == 2) {
                        /* vrampmul2(old, gd, -step) + vrampmuladd2(new, gu, +step) */
                        vDSP_vrampmul2(aL + pos, aR + pos, 1, &gd, &mstep, oL + pos, oR + pos, 1, ncf);
                        vDSP_vrampmuladd2(bL + pos, bR + pos, 1, &gu, &step, oL + pos, oR + pos, 1, ncf);
                    } else if (m == 3) {
                        /* vrampmul2(new, gu, +step) + vrampmuladd2(old, gd, -step) */
                        vDSP_vrampmul2(bL + pos, bR + pos, 1, &gu, &step, oL + pos, oR + pos, 1, ncf);
                        vDSP_vrampmuladd2(aL + pos, aR + pos, 1, &gd, &mstep, oL + pos, oR + pos, 1, ncf);
                    }
                }
                if (ncf < n) {
                    memcpy(oL + pos + ncf, bL + pos + ncf, (n - ncf) * 4);
                    memcpy(oR + pos + ncf, bR + pos + ncf, (n - ncf) * 4);
                }
                pos += n;
            }
            char tag[64];
            snprintf(tag, sizeof(tag), "%s len=%d m=%d", which ? "CF2" : "CF1", cf_len, m);
            cmp_region(tag, rL, rR, oL, oR, 5120);
        }
    }

    /* Also test: single-block vrampmul (not chunked) and vrampmul + vrampmul + vadd AND scalar loop! */
    for (int which = 0; which < 2; which++) {
        const float *aL = which ? (yn1L + 5120) : yo1L;
        const float *aR = which ? (yn1R + 5120) : yo1R;
        const float *bL = which ? (yn2L + 5120) : yn1L;
        const float *bR = which ? (yn2R + 5120) : yn1R;
        const float *rL = which ? (refL + 5120) : refL;
        const float *rR = which ? (refR + 5120) : refR;

        /* vrampmul(old) + vrampmul(new) + vDSP_vadd */
        float guL = 0.0f, guR = 0.0f, gdL = 1.0f, gdR = 1.0f;
        for (int pos = 0; pos < 5120; pos += 512) {
            int rem = 4801 - pos;
            int ncf = (rem > 0) ? (512 < rem ? 512 : rem) : 0;
            if (ncf > 0) {
                vDSP_vrampmul(aL + pos, 1, &gdL, &mstep, oL + pos, 1, ncf);
                vDSP_vrampmul(bL + pos, 1, &guL, &step, t1L + pos, 1, ncf);
                vDSP_vadd(oL + pos, 1, t1L + pos, 1, oL + pos, 1, ncf);
                vDSP_vrampmul(aR + pos, 1, &gdR, &mstep, oR + pos, 1, ncf);
                vDSP_vrampmul(bR + pos, 1, &guR, &step, t1R + pos, 1, ncf);
                vDSP_vadd(oR + pos, 1, t1R + pos, 1, oR + pos, 1, ncf);
            }
            if (ncf < 512) {
                memcpy(oL + pos + ncf, bL + pos + ncf, (512 - ncf) * 4);
                memcpy(oR + pos + ncf, bR + pos + ncf, (512 - ncf) * 4);
            }
        }
        cmp_region(which ? "CF2 vrampmul+vrampmul+vadd" : "CF1 vrampmul+vrampmul+vadd", rL, rR, oL, oR, 5120);

        /* Scalar: g = 0; for i=0..4800: o = (1-g)*a + g*b; g += step; (non-FMA) */
        float g = 0.0f;
        for (int i = 0; i < 5120; i++) {
            if (i <= 4800) {
                float d = 1.0f - g;
                oL[i] = d * aL[i] + g * bL[i];
                oR[i] = d * aR[i] + g * bR[i];
                g += step;
            } else {
                oL[i] = bL[i]; oR[i] = bR[i];
            }
        }
        cmp_region(which ? "CF2 scalar g+=step (1-g)*a+g*b" : "CF1 scalar g+=step (1-g)*a+g*b", rL, rR, oL, oR, 5120);

        /* Scalar: g = 0; for i=0..4800: o = a + g*(b - a); g += step; */
        g = 0.0f;
        for (int i = 0; i < 5120; i++) {
            if (i <= 4800) {
                oL[i] = aL[i] + g * (bL[i] - aL[i]);
                oR[i] = aR[i] + g * (bR[i] - aR[i]);
                g += step;
            } else {
                oL[i] = bL[i]; oR[i] = bR[i];
            }
        }
        cmp_region(which ? "CF2 scalar g+=step a+g*(b-a)" : "CF1 scalar g+=step a+g*(b-a)", rL, rR, oL, oR, 5120);
    }
    fflush(stdout);
}
"""

(SCRATCH / "step84.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step84.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep84.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep84.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_vrampmul.argtypes = [_fp]*8
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)
inL, inR = oracle.deinterleave(in_buf, 2)
refL, refR = oracle.deinterleave(ref512, 2)
lib.test_vrampmul(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i), ptr(inL), ptr(inR), ptr(refL), ptr(refR))
