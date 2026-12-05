"""Step 98: Test alignment, stride, and exact blk0 / blk9 behavior of vDSP_vrampmul2 + vDSP_vrampmuladd2!"""
import array, ctypes, json, plistlib, struct, subprocess, sys, zlib
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")

in_buf = oracle.read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/03_Tone1.f32")[:10240*2]
ref5 = oracle.run_box("XTC", in_buf, in_ch=2, block_size=512)
r5L, r5R = oracle.deinterleave(ref5, 2)
with open("/Users/user/gravity/audio_investigation/universal_analysis/plans/AID37_general.json") as f: plan = json.load(f)
with open(plan["strip_path"], "rb") as f: strip = plistlib.load(f)
W = [e["aupreset"] for e in strip["strips"][0]["effects"] if e["displayname"] == "XTC"][0]["DspLibXTC_customFilterDictionary"]["Setup_0"]["W"]
def lw(k): raw = zlib.decompress(W[k], -15); return array.array("f", struct.unpack(f"<{len(raw)//4}f", raw))
W11r, W11i, W12r, W12i = lw("W11real"), lw("W11imag"), lw("W12real"), lw("W12imag")

c = (SCRATCH / "step87.c").read_text().split("void test_dual_ramps")[0] + r"""
void test_blk0_exact(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                     const float *inL, const float *inR, const float *ref5L, const float *ref5R) {
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn);
    float *yoL=a64(10240), *yoR=a64(10240), *ynL=a64(10240), *ynR=a64(10240), *yn2L=a64(10240), *yn2R=a64(10240);
    run_conv_bs(hSo, hCo, inL, inR, yoL, yoR, 10240, 512, -1);
    run_conv_bs(hSn, hCn, inL, inR, ynL, ynR, 10240, 512, -1);
    run_conv_bs(hSn, hCn, inL, inR, yn2L, yn2R, 10240, 512, 5120);

    const float step = 1.0f / 4800.0f, mstep = -step;
    float *oL = a64(5120), *oR = a64(5120);

    /* 1. Test pointer alignment (0..15 floats) on CF2 blk0! */
    printf("=== 1. Pointer alignment on CF2 blk0 ===\n");
    float *baL=a64(600), *baR=a64(600), *bbL=a64(600), *bbR=a64(600), *boL=a64(600), *boR=a64(600);
    for (int off = 0; off < 16; off++) {
        memcpy(baL+off, ynL+5120, 512*4); memcpy(baR+off, ynR+5120, 512*4);
        memcpy(bbL+off, yn2L+5120, 512*4); memcpy(bbR+off, yn2R+5120, 512*4);
        float su = 0.0f, sd = 1.0f;
        vDSP_vrampmul2(bbL+off, bbR+off, 1, &su, &step, boL+off, boR+off, 1, 512);
        vDSP_vrampmuladd2(baL+off, baR+off, 1, &sd, &mstep, boL+off, boR+off, 1, 512);
        int d = 0; for (int i=0;i<512;i++) { if(boL[off+i]!=ref5L[5120+i])d++; if(boR[off+i]!=ref5R[5120+i])d++; }
        if (off < 5 || d != 33) printf("  off=%2d floats: diffs=%3d/1024 (end su=0x%08x)\n", off, d, *(uint32_t*)&su);
    }

    /* 2. Test stride=2 (interleaved stereo!) on CF1 & CF2 blk0..9! */
    printf("=== 2. Interleaved stride=2 vrampmul2 + vrampmuladd2 ===\n");
    float *ia = a64(1024), *ib = a64(1024), *io = a64(1024);
    for (int w = 0; w < 2; w++) {
        const float *aL = w ? ynL+5120 : yoL, *aR = w ? ynR+5120 : yoR;
        const float *bL = w ? yn2L+5120 : ynL, *bR = w ? yn2R+5120 : ynR;
        const float *rL = w ? ref5L+5120 : ref5L, *rR = w ? ref5R+5120 : ref5R;
        float su = 0.0f; int tot = 0;
        for (int pos = 0; pos < 5120; pos += 512) {
            int rem = 4801 - pos, ncf = rem > 0 ? (512 < rem ? 512 : rem) : 0;
            for (int i = 0; i < 512; i++) {
                ia[2*i] = aL[pos+i]; ia[2*i+1] = aR[pos+i];
                ib[2*i] = bL[pos+i]; ib[2*i+1] = bR[pos+i];
            }
            if (ncf > 0) {
                float sd = 1.0f - su;
                vDSP_vrampmul2(ib, ib+1, 2, &su, &step, io, io+1, 2, ncf);
                vDSP_vrampmuladd2(ia, ia+1, 2, &sd, &mstep, io, io+1, 2, ncf);
            }
            for (int i = ncf; i < 512; i++) { io[2*i] = ib[2*i]; io[2*i+1] = ib[2*i+1]; }
            int d = 0;
            for (int i = 0; i < 512; i++) {
                if (io[2*i] != rL[pos+i]) d++;
                if (io[2*i+1] != rR[pos+i]) d++;
            }
            tot += d;
        }
        printf("  %s stride=2 total diffs = %d / 10240\n", w?"CF2":"CF1", tot);
    }

    /* 3. WAIT A SECOND! Compare what vDSP_vrampmul2(ones) vs vDSP_vrampmuladd2(ones) produces on blk 0!
     * Check if vDSP_vrampmuladd2 has DIFFERENT ramp values than vDSP_vrampmul2 on blk 0 AND blk 9!
     * AND test: vDSP_vrampmul2(b, &su, +step) -> tmp1, vDSP_vrampmul2(a, &sd, -step) -> tmp2, vDSP_vadd? (We tested that: 9598/9770, worse than 10059/10203!)
     * WAIT A SECOND!! WHY did vrampmul2(b) + vrampmuladd2(a) get 10059/10203 while vrampmul2(b) + vrampmul2(a) + vadd got 9598/9770?!
     * BECAUSE vrampmuladd2 USES FMA (`o = fmaf(g_d, a, g_u * b)`)!
     * NOW WAIT A SECOND!! WHAT ABOUT:
     *   - Calling vrampmul2 on (aL, bL)?? NO, different ramps (+step vs -step).
     *   - Calling vDSP_vrampmul2(b, &su, +step) with su starting at +step (or -step)? No, i=0 matches 0 ULP!
     *   - Calling vDSP_vrampmuladd2 with a slightly different ramp: WAIT — what if we inspect the EXACT ramp values of vrampmul2 vs ref in blk 0 at i=89, 142, 168, 180?! */
    printf("\n=== 3. Check exact ramp values in blk0 at i=142, 168, 180, 211 (where CF2 a==b!) ===\n");
    {
        float ones[512], zeros[512], ru[512], rd[512];
        for (int i = 0; i < 512; i++) { ones[i] = 1.0f; zeros[i] = 0.0f; }
        float su = 0.0f, sd = 1.0f;
        vDSP_vrampmul2(ones, ones, 1, &su, &step, ru, rd, 1, 512);
        vDSP_vrampmuladd2(ones, ones, 1, &sd, &mstep, zeros, rd, 1, 512);
        /* Wait: zeros now has rd from vrampmuladd2! Let's print ru[i] and rd[i] and ru[i]+rd[i] at diff indices! */
        int idxs[] = {89, 142, 168, 180, 211, 328, 403, 430, 460, 466, 470, 490, 491, 496};
        for (int k = 0; k < 14; k++) {
            int i = idxs[k];
            float a = ynL[5120+i];
            float p_fma = fmaf(zeros[i], a, ru[i] * a);
            float p_1m = fmaf(1.0f - ru[i], a, ru[i] * a);
            printf("  i=%3d: ru=0x%08x rd_vrma=0x%08x 1-ru=0x%08x (rd_vrma-(1-ru)=%+d ulp) | ref==p_fma:%d ref==p_1m:%d\n",
                   i, *(uint32_t*)&ru[i], *(uint32_t*)&zeros[i], *(uint32_t*)&(float){1.0f-ru[i]},
                   (int)(*(uint32_t*)&zeros[i] - *(uint32_t*)&(float){1.0f-ru[i]}),
                   p_fma == ref5L[5120+i], p_1m == ref5L[5120+i]);
        }
    }
    fflush(stdout);
}
"""
(SCRATCH / "step98.c").write_text(c)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step98.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep98.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep98.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_blk0_exact.argtypes = [_fp]*8
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)
inL, inR = oracle.deinterleave(in_buf, 2)
lib.test_blk0_exact(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i), ptr(inL), ptr(inR), ptr(r5L), ptr(r5R))
