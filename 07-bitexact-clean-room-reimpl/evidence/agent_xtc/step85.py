"""Step 85: Inspect exact CF2 (5120..9920) & CF1 (0..4800) blend formula & ramp values!"""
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

# Use DC=1.0 on L and 0.0 on R? No, at CF2 with DC=1.0, y_old == y_new after 95 samples!
# Use CF1 with DC=1.0 (or impulse/sine/real audio) so y_old != y_new across ALL 4801 samples!
# Even better: use a deterministic 1 kHz sine wave (where y_old != y_new everywhere) AND real audio!
in_buf = oracle.read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/03_Tone1.f32")[:10240*2]
ref512 = oracle.run_box("XTC", in_buf, in_ch=2, block_size=512)

c_code = (SCRATCH / "step80.c").read_text().split("void crack_cf_0ulp")[0] + r"""
static void cmp_r(const char *tag, const float *rL, const float *rR, const float *oL, const float *oR, int n) {
    int eq = 0, first_i = -1; float mx = 0.0f; uint32_t mu = 0;
    for (int i = 0; i < n; i++) for (int c = 0; c < 2; c++) {
        float a = c ? rR[i] : rL[i], b = c ? oR[i] : oL[i];
        uint32_t ua, ub; memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
        if (ua == ub) eq++;
        else {
            if (first_i < 0) first_i = i;
            uint32_t u = (ua > ub) ? (ua - ub) : (ub - ua);
            if (u > mu) mu = u;
        }
        float d = fabsf(a - b); if (d > mx) mx = d;
    }
    printf("  %-44s eq=%5d/%5d first=%4d max_ulp=%4u max_abs=%.2e\n", tag, eq, 2*n, first_i, mu, mx);
}

void inspect_cf(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                const float *inL, const float *inR, const float *refL, const float *refR) {
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn);

    float yo1L[10240], yo1R[10240], yn1L[10240], yn1R[10240], yn2L[10240], yn2R[10240];
    run_conv_stream(hSo, hCo, inL, inR, yo1L, yo1R, 10240, -1);
    run_conv_stream(hSn, hCn, inL, inR, yn1L, yn1R, 10240, -1);
    run_conv_stream(hSn, hCn, inL, inR, yn2L, yn2R, 10240, 5120);

    float *ru = a64(5120), *rd = a64(5120), *oL = a64(5120), *oR = a64(5120), *tL = a64(5120), *tR = a64(5120);
    float zero = 0.0f, step = 1.0f / 4800.0f;
    vDSP_vramp(&zero, &step, ru, 1, 4801);
    for (int i = 0; i < 4801; i++) rd[i] = 1.0f - ru[i];

    /* Print first 15 samples of CF1 where |yn - yo| > 0.01 and compare g_obs vs ru[i]! */
    printf("=== CF1 sample-by-sample g_obs vs ru_vramp ===\n");
    int shown = 0;
    for (int i = 0; i <= 4800; i++) {
        double diff = (double)yn1L[i] - (double)yo1L[i];
        if (fabs(diff) > 0.05 && (i < 50 || i == 255 || i == 256 || i == 511 || i == 512 || i == 1024 || i == 2400 || i == 4096 || i >= 4795)) {
            double g_obs = ((double)refL[i] - (double)yo1L[i]) / diff;
            float f_obs = (float)g_obs;
            uint32_t u_obs, u_ru; memcpy(&u_obs, &f_obs, 4); memcpy(&u_ru, &ru[i], 4);
            printf("  i=%4d | g_obs=%.9f ru_vramp=%.9f (diff=%+.3e) | i/4800=%.9f (diff=%+.3e)\n",
                   i, g_obs, ru[i], g_obs - ru[i], (double)i/4800.0, g_obs - (double)i/4800.0);
            if (++shown > 25) break;
        }
    }

    /* Test blend formulas on BOTH CF1 and CF2 using ru = vramp(0, 1/4800, 4801) AND rd = 1 - ru: */
    printf("\n=== Blend formulas with ru=vramp(0, 1/4800, 4801) ===\n");
    for (int w = 0; w < 2; w++) {
        const float *aL = w ? (yn1L+5120) : yo1L, *aR = w ? (yn1R+5120) : yo1R;
        const float *bL = w ? (yn2L+5120) : yn1L, *bR = w ? (yn2R+5120) : yn1R;
        const float *rL = w ? (refL+5120) : refL, *rR = w ? (refR+5120) : refR;
        const char *wn = w ? "CF2" : "CF1";

        /* 1. vDSP_vmma(a, rd, b, ru) */
        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        vDSP_vmma(aL,1,rd,1, bL,1,ru,1, oL,1,4801);
        vDSP_vmma(aR,1,rd,1, bR,1,ru,1, oR,1,4801);
        cmp_r(w ? "CF2 vDSP_vmma(a,rd,b,ru)" : "CF1 vDSP_vmma(a,rd,b,ru)", rL, rR, oL, oR, 5120);

        /* 2. vDSP_vmma(b, ru, a, rd) (swapped order!) */
        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        vDSP_vmma(bL,1,ru,1, aL,1,rd,1, oL,1,4801);
        vDSP_vmma(bR,1,ru,1, aR,1,rd,1, oR,1,4801);
        cmp_r(w ? "CF2 vDSP_vmma(b,ru,a,rd)" : "CF1 vDSP_vmma(b,ru,a,rd)", rL, rR, oL, oR, 5120);

        /* 3. vDSP_vsub(a, b) -> t = b - a; vDSP_vma(t, ru, a) -> a + ru*(b-a) */
        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        vDSP_vsub(aL,1, bL,1, tL,1, 4801); vDSP_vma(tL,1, ru,1, aL,1, oL,1, 4801);
        vDSP_vsub(aR,1, bR,1, tR,1, 4801); vDSP_vma(tR,1, ru,1, aR,1, oR,1, 4801);
        cmp_r(w ? "CF2 vDSP_vsub+vma a+ru*(b-a)" : "CF1 vDSP_vsub+vma a+ru*(b-a)", rL, rR, oL, oR, 5120);

        /* 4. vDSP_vmul(a, rd) + vDSP_vma(b, ru, t) */
        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        vDSP_vmul(aL,1, rd,1, tL,1, 4801); vDSP_vma(bL,1, ru,1, tL,1, oL,1, 4801);
        vDSP_vmul(aR,1, rd,1, tR,1, 4801); vDSP_vma(bR,1, ru,1, tR,1, oR,1, 4801);
        cmp_r(w ? "CF2 vmul(a,rd)+vma(b,ru)" : "CF1 vmul(a,rd)+vma(b,ru)", rL, rR, oL, oR, 5120);

        /* 5. vDSP_vmul(b, ru) + vDSP_vma(a, rd, t) */
        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        vDSP_vmul(bL,1, ru,1, tL,1, 4801); vDSP_vma(aL,1, rd,1, tL,1, oL,1, 4801);
        vDSP_vmul(bR,1, ru,1, tR,1, 4801); vDSP_vma(aR,1, rd,1, tR,1, oR,1, 4801);
        cmp_r(w ? "CF2 vmul(b,ru)+vma(a,rd)" : "CF1 vmul(b,ru)+vma(a,rd)", rL, rR, oL, oR, 5120);

        /* 6. fmaf(a, rd, b*ru) and fmaf(b, ru, a*rd) and fmaf(ru, b-a, a) */
        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        for (int i = 0; i < 4801; i++) {
            oL[i] = fmaf(aL[i], rd[i], bL[i] * ru[i]);
            oR[i] = fmaf(aR[i], rd[i], bR[i] * ru[i]);
        }
        cmp_r(w ? "CF2 fmaf(a,rd,b*ru)" : "CF1 fmaf(a,rd,b*ru)", rL, rR, oL, oR, 5120);

        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        for (int i = 0; i < 4801; i++) {
            oL[i] = fmaf(bL[i], ru[i], aL[i] * rd[i]);
            oR[i] = fmaf(bR[i], ru[i], aR[i] * rd[i]);
        }
        cmp_r(w ? "CF2 fmaf(b,ru,a*rd)" : "CF1 fmaf(b,ru,a*rd)", rL, rR, oL, oR, 5120);

        /* 7. Per-block vDSP_vramp: g starts at 0, updated each 512-block! */
        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        float *rub = a64(512), *rdb = a64(512);
        for (int pos = 0; pos < 5120; pos += 512) {
            int rem = 4801 - pos;
            int ncf = rem > 0 ? (512 < rem ? 512 : rem) : 0;
            if (ncf > 0) {
                float st = (float)pos * step;
                vDSP_vramp(&st, &step, rub, 1, ncf);
                for (int i = 0; i < ncf; i++) rdb[i] = 1.0f - rub[i];
                vDSP_vmma(aL+pos,1,rdb,1, bL+pos,1,rub,1, oL+pos,1,ncf);
                vDSP_vmma(aR+pos,1,rdb,1, bR+pos,1,rub,1, oR+pos,1,ncf);
            }
        }
        cmp_r(w ? "CF2 per-blk vramp(pos*step)+vmma" : "CF1 per-blk vramp(pos*step)+vmma", rL, rR, oL, oR, 5120);

        /* 8. Per-block vDSP_vramp with st = (float)pos / 4800.0f! */
        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        for (int pos = 0; pos < 5120; pos += 512) {
            int rem = 4801 - pos;
            int ncf = rem > 0 ? (512 < rem ? 512 : rem) : 0;
            if (ncf > 0) {
                float st = (float)pos / 4800.0f;
                vDSP_vramp(&st, &step, rub, 1, ncf);
                for (int i = 0; i < ncf; i++) rdb[i] = 1.0f - rub[i];
                vDSP_vmma(aL+pos,1,rdb,1, bL+pos,1,rub,1, oL+pos,1,ncf);
                vDSP_vmma(aR+pos,1,rdb,1, bR+pos,1,rub,1, oR+pos,1,ncf);
            }
        }
        cmp_r(w ? "CF2 per-blk vramp(pos/4800)+vmma" : "CF1 per-blk vramp(pos/4800)+vmma", rL, rR, oL, oR, 5120);

        /* 9. Per-block vDSP_vramp with chained st = rub[ncf-1] + step! */
        memcpy(oL, bL, 5120*4); memcpy(oR, bR, 5120*4);
        float st = 0.0f;
        for (int pos = 0; pos < 5120; pos += 512) {
            int rem = 4801 - pos;
            int ncf = rem > 0 ? (512 < rem ? 512 : rem) : 0;
            if (ncf > 0) {
                vDSP_vramp(&st, &step, rub, 1, ncf);
                st = rub[ncf - 1] + step;
                for (int i = 0; i < ncf; i++) rdb[i] = 1.0f - rub[i];
                vDSP_vmma(aL+pos,1,rdb,1, bL+pos,1,rub,1, oL+pos,1,ncf);
                vDSP_vmma(aR+pos,1,rdb,1, bR+pos,1,rub,1, oR+pos,1,ncf);
            }
        }
        cmp_r(w ? "CF2 per-blk chained vramp+vmma" : "CF1 per-blk chained vramp+vmma", rL, rR, oL, oR, 5120);
        free(rub); free(rdb);
    }
    fflush(stdout);
}
"""

(SCRATCH / "step85.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step85.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep85.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep85.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.inspect_cf.argtypes = [_fp]*8
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)
inL, inR = oracle.deinterleave(in_buf, 2)
refL, refR = oracle.deinterleave(ref512, 2)
lib.inspect_cf(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i), ptr(inL), ptr(inR), ptr(refL), ptr(refR))
