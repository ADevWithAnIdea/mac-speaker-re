"""Step 88: Inspect EXACT first diffs of ru-vramp(n+1) on bs=512 & bs=256, and check vDSP_vintb / vDSP_vrampmul / etc."""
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
void inspect_nplus1(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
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

    float yo2L[5120], yo2R[5120], yn2L[5120], yn2R[5120];
    run_conv_bs(hSo, hCo, inL, inR, yo2L, yo2R, 5120, 256, -1);
    run_conv_bs(hSn, hCn, inL, inR, yn2L, yn2R, 5120, 256, -1);

    float *rub = a64(516), *rdb = a64(516), *oL = a64(5120), *oR = a64(5120), *tL = a64(512), *tR = a64(512);
    const float step = 1.0f / 4800.0f;

    /* Check CF2 [5120..10239] with ru-vramp(n+1) AND check what happens at EVERY block boundary! */
    for (int test = 0; test < 4; test++) {
        /* test 0: CF1 bs=512, test 1: CF2 bs=512, test 2: CF1 bs=256 [0..4863] */
        int bs = (test == 2) ? 256 : 512;
        int lim = (test == 2) ? 4864 : 5120;
        const float *aL = (test == 0) ? yo5L : ((test == 1) ? yn5L+5120 : yo2L);
        const float *aR = (test == 0) ? yo5R : ((test == 1) ? yn5R+5120 : yo2R);
        const float *bL = (test == 0) ? yn5L : ((test == 1) ? yn5_2L+5120 : yn2L);
        const float *bR = (test == 0) ? yn5R : ((test == 1) ? yn5_2R+5120 : yn2R);
        const float *rL = (test == 0) ? ref5L : ((test == 1) ? ref5L+5120 : ref2L);
        const float *rR = (test == 0) ? ref5R : ((test == 1) ? ref5R+5120 : ref2R);
        if (test == 3) break;

        float su = 0.0f;
        for (int pos = 0; pos < lim; pos += bs) {
            int rem = 4801 - pos;
            int ncf = rem > 0 ? (bs < rem ? bs : rem) : 0;
            if (ncf > 0) {
                vDSP_vramp(&su, &step, rub, 1, ncf + 1);
                su = rub[ncf];
                for (int i = 0; i < ncf; i++) rdb[i] = 1.0f - rub[i];
                vDSP_vmma(aL+pos,1, rdb,1, bL+pos,1, rub,1, oL+pos,1, ncf);
                vDSP_vmma(aR+pos,1, rdb,1, bR+pos,1, rub,1, oR+pos,1, ncf);
            }
            if (ncf < bs) {
                memcpy(oL + pos + ncf, bL + pos + ncf, (bs - ncf) * 4);
                memcpy(oR + pos + ncf, bR + pos + ncf, (bs - ncf) * 4);
            }
        }
        char tag[64];
        snprintf(tag, sizeof(tag), "test=%d (bs=%d lim=%d) vramp(n+1)+vmma", test, bs, lim);
        cmp_r(tag, rL, rR, oL, oR, lim);

        /* Print per-block match counts! */
        printf("  per-block eq/(2*bs):");
        for (int pos = 0; pos < lim; pos += bs) {
            int eq = 0;
            for (int i = pos; i < pos + bs; i++) {
                uint32_t u1,u2,u3,u4;
                memcpy(&u1,&rL[i],4); memcpy(&u2,&oL[i],4);
                memcpy(&u3,&rR[i],4); memcpy(&u4,&oR[i],4);
                if (u1==u2) eq++; if (u3==u4) eq++;
            }
            printf(" b%d=%d", pos/bs, eq);
        }
        printf("\n");
    }

    /* Inspect exact first 10 diffs in CF1 bs=512 (block 0)! */
    printf("\n=== Inspecting block 0 of CF1 bs=512 (why first diff at i=33?) ===\n");
    {
        float su = 0.0f;
        vDSP_vramp(&su, &step, rub, 1, 513);
        for (int i = 0; i < 512; i++) rdb[i] = 1.0f - rub[i];
        vDSP_vmma(yo5L,1, rdb,1, yn5L,1, rub,1, oL,1, 512);
        vDSP_vmma(yo5R,1, rdb,1, yn5R,1, rub,1, oR,1, 512);
        int shown = 0;
        for (int i = 0; i < 512 && shown < 15; i++) {
            uint32_t u1, u2; memcpy(&u1, &ref5L[i], 4); memcpy(&u2, &oL[i], 4);
            if (u1 != u2) {
                float nonfma = rdb[i] * yo5L[i] + rub[i] * yn5L[i];
                float fma1 = fmaf(rdb[i], yo5L[i], rub[i] * yn5L[i]);
                float fma2 = fmaf(rub[i], yn5L[i], rdb[i] * yo5L[i]);
                float sub_fma = fmaf(rub[i], yn5L[i] - yo5L[i], yo5L[i]);
                printf("  i=%3d: ref=%.9e o_vmma=%.9e (d=%+.2e) | a=%.4e b=%.4e | eq: nonfma=%d fma1=%d fma2=%d sub=%d\n",
                       i, ref5L[i], oL[i], ref5L[i]-oL[i], yo5L[i], yn5L[i],
                       nonfma==ref5L[i], fma1==ref5L[i], fma2==ref5L[i], sub_fma==ref5L[i]);
                shown++;
            }
        }
    }

    /* WAIT A SECOND!! What if the ramp is computed as `vDSP_vramp(0, step, 512)` with `su` updated by `vDSP_vrampmul` OR `g[i] = su + i*step` OR `vDSP_vgen`?!
     * Print rub[511], rub[512], rub[255], rub[256] and compare per-block eq on block 0..9! */
    printf("\n=== Test: what is the EXACT su at start of each block 0..9 for bs=512?! ===\n");
    {
        float su_cur = 0.0f;
        for (int b = 0; b < 10; b++) {
            int pos = b * 512;
            int ncf = (4801 - pos) < 512 ? (4801 - pos) : 512;
            /* Brute-force search +/- 32 ULPs around (b * 512) * step for the su that maximizes exact matches in block b! */
            float su_est = (float)(pos) * step;
            uint32_t u_est; memcpy(&u_est, &su_est, 4);
            int best_eq = -1, best_du = 0; float best_su = su_est;
            for (int du = -64; du <= 64; du++) {
                uint32_t u = u_est + du;
                float su_try; memcpy(&su_try, &u, 4);
                vDSP_vramp(&su_try, &step, rub, 1, ncf);
                for (int i = 0; i < ncf; i++) rdb[i] = 1.0f - rub[i];
                vDSP_vmma(yo5L+pos,1, rdb,1, yn5L+pos,1, rub,1, oL,1, ncf);
                vDSP_vmma(yo5R+pos,1, rdb,1, yn5R+pos,1, rub,1, oR,1, ncf);
                int eq = 0;
                for (int i = 0; i < ncf; i++) {
                    if (oL[i] == ref5L[pos+i]) eq++;
                    if (oR[i] == ref5R[pos+i]) eq++;
                }
                if (eq > best_eq) { best_eq = eq; best_du = du; best_su = su_try; }
            }
            vDSP_vramp(&su_cur, &step, rub, 1, ncf + 1);
            uint32_t u_best, u_cur; memcpy(&u_best, &best_su, 4); memcpy(&u_cur, &su_cur, 4);
            printf("  blk %d (pos=%4d, ncf=%3d): best_eq=%4d/%4d best_su=%.9f (0x%08x) | vramp_chain_su=%.9f (0x%08x, diff=%+d ulp)\n",
                   b, pos, ncf, best_eq, 2*ncf, best_su, u_best, su_cur, u_cur, (int32_t)(u_best - u_cur));
            su_cur = rub[ncf];
        }
    }
    fflush(stdout);
}
"""

(SCRATCH / "step88.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step88.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep88.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep88.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.inspect_nplus1.argtypes = [_fp]*10
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)
inL, inR = oracle.deinterleave(in_buf, 2)
r5L, r5R = oracle.deinterleave(ref512, 2)
r2L, r2R = oracle.deinterleave(ref256, 2)
lib.inspect_nplus1(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                   ptr(inL), ptr(inR), ptr(r5L), ptr(r5R), ptr(r2L), ptr(r2R))
