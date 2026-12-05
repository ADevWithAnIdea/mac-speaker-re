"""Step 97: Crack the last 2 blocks (blk 0 and blk 9) of CF1 & CF2 to 0 ULP!"""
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
void crack_b0_b9(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                 const float *inL, const float *inR, const float *ref5L, const float *ref5R) {
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn);
    float *yoL=a64(10240), *yoR=a64(10240), *ynL=a64(10240), *ynR=a64(10240), *yn2L=a64(10240), *yn2R=a64(10240);
    run_conv_bs(hSo, hCo, inL, inR, yoL, yoR, 10240, 512, -1);
    run_conv_bs(hSn, hCn, inL, inR, ynL, ynR, 10240, 512, -1);
    run_conv_bs(hSn, hCn, inL, inR, yn2L, yn2R, 10240, 512, 5120);

    float *oL = a64(5120), *oR = a64(5120);
    const float step = 1.0f / 4800.0f, mstep = -step;

    printf("=== Test 1: blk 0 (CF1 & CF2) searching sd around 1.0f ===\n");
    for (int d_sd = -4; d_sd <= 4; d_sd++) {
        uint32_t u1 = 0x3f800000 + d_sd; float sd0; memcpy(&sd0, &u1, 4);
        float su1 = 0.0f, sd1 = sd0;
        vDSP_vrampmul2(ynL, ynR, 1, &su1, &step, oL, oR, 1, 512);
        vDSP_vrampmuladd2(yoL, yoR, 1, &sd1, &mstep, oL, oR, 1, 512);
        int d1 = 0; for (int i=0;i<512;i++) { if(oL[i]!=ref5L[i])d1++; if(oR[i]!=ref5R[i])d1++; }
        float su2 = 0.0f, sd2 = sd0;
        vDSP_vrampmul2(yn2L+5120, yn2R+5120, 1, &su2, &step, oL, oR, 1, 512);
        vDSP_vrampmuladd2(ynL+5120, ynR+5120, 1, &sd2, &mstep, oL, oR, 1, 512);
        int d2 = 0; for (int i=0;i<512;i++) { if(oL[i]!=ref5L[5120+i])d2++; if(oR[i]!=ref5R[5120+i])d2++; }
        printf("  sd=0x%08x (1%+d ulp): CF1 blk0 diffs=%3d/1024 | CF2 blk0 diffs=%3d/1024\n", u1, d_sd, d1, d2);
    }

    printf("\n=== Test 2: blk 0 with sub-chunk sizes ===\n");
    int cs[] = {256, 128, 64, 32, 16};
    for (int ci = 0; ci < 5; ci++) {
        int ch = cs[ci];
        float su = 0.0f;
        for (int p = 0; p < 512; p += ch) {
            float sdd = 1.0f - su;
            vDSP_vrampmul2(ynL+p, ynR+p, 1, &su, &step, oL+p, oR+p, 1, ch);
            vDSP_vrampmuladd2(yoL+p, yoR+p, 1, &sdd, &mstep, oL+p, oR+p, 1, ch);
        }
        int d1 = 0; for (int i=0;i<512;i++) { if(oL[i]!=ref5L[i])d1++; if(oR[i]!=ref5R[i])d1++; }
        printf("  chunk=%3d (sdd=1-su): CF1 blk0 diffs=%3d/1024 (end su=0x%08x)\n", ch, d1, *(uint32_t*)&su);
    }

    printf("\n=== Test 3: blk 9 (pos=4608) testing ncf=191..196 and 512 ===\n");
    float su9 = 0.0f;
    for (int b = 0; b < 9; b++) {
        vDSP_vrampmul2(ynL+b*512, ynR+b*512, 1, &su9, &step, oL, oR, 1, 512);
    }
    float sd9 = 1.0f - su9;
    printf("  su9 = 0x%08x (%.9f), 1-su9 = 0x%08x (%.9f)\n", *(uint32_t*)&su9, su9, *(uint32_t*)&sd9, sd9);
    for (int ncf = 191; ncf <= 196; ncf++) {
        float su = su9, sd = 1.0f - su9;
        vDSP_vrampmul2(ynL+4608, ynR+4608, 1, &su, &step, oL, oR, 1, ncf);
        vDSP_vrampmuladd2(yoL+4608, yoR+4608, 1, &sd, &mstep, oL, oR, 1, ncf);
        memcpy(oL+ncf, ynL+4608+ncf, (512-ncf)*4); memcpy(oR+ncf, ynR+4608+ncf, (512-ncf)*4);
        int d1 = 0; for (int i=0;i<512;i++) { if(oL[i]!=ref5L[4608+i])d1++; if(oR[i]!=ref5R[4608+i])d1++; }
        su = su9; sd = 1.0f - su9;
        vDSP_vrampmul2(yn2L+5120+4608, yn2R+5120+4608, 1, &su, &step, oL, oR, 1, ncf);
        vDSP_vrampmuladd2(ynL+5120+4608, ynR+5120+4608, 1, &sd, &mstep, oL, oR, 1, ncf);
        memcpy(oL+ncf, yn2L+5120+4608+ncf, (512-ncf)*4); memcpy(oR+ncf, yn2R+5120+4608+ncf, (512-ncf)*4);
        int d2 = 0; for (int i=0;i<512;i++) { if(oL[i]!=ref5L[5120+4608+i])d2++; if(oR[i]!=ref5R[5120+4608+i])d2++; }
        printf("  ncf=%3d: CF1 blk9 diffs=%3d/1024 | CF2 blk9 diffs=%3d/1024\n", ncf, d1, d2);
    }
    {
        float su = su9, sd = 1.0f - su9;
        vDSP_vrampmul2(ynL+4608, ynR+4608, 1, &su, &step, oL, oR, 1, 193);
        vDSP_vrampmuladd2(yoL+4608, yoR+4608, 1, &sd, &mstep, oL, oR, 1, 193);
        memcpy(oL+193, ynL+4608+193, (512-193)*4); memcpy(oR+193, ynR+4608+193, (512-193)*4);
        printf("  CF1 blk9 diffs (ncf=193):\n");
        for (int i=0;i<512;i++) {
            if (oL[i]!=ref5L[4608+i]) printf("    L i=%3d: o=0x%08x ref=0x%08x (d=%+d)\n", i, *(uint32_t*)&oL[i], *(uint32_t*)&ref5L[4608+i], (int)(*(uint32_t*)&oL[i]-*(uint32_t*)&ref5L[4608+i]));
            if (oR[i]!=ref5R[4608+i]) printf("    R i=%3d: o=0x%08x ref=0x%08x (d=%+d)\n", i, *(uint32_t*)&oR[i], *(uint32_t*)&ref5R[4608+i], (int)(*(uint32_t*)&oR[i]-*(uint32_t*)&ref5R[4608+i]));
        }
    }
    /* Test 4: What if in blk 0 AND blk 9, sd is passed as a DIFFERENT starting value (or vrampmuladd2 runs with n=512)? */
    {
        float su = su9, sd = 1.0f - su9;
        vDSP_vrampmul2(ynL+4608, ynR+4608, 1, &su, &step, oL, oR, 1, 512);
        vDSP_vrampmuladd2(yoL+4608, yoR+4608, 1, &sd, &mstep, oL, oR, 1, 512);
        memcpy(oL+193, ynL+4608+193, (512-193)*4); memcpy(oR+193, ynR+4608+193, (512-193)*4);
        int d1 = 0; for (int i=0;i<512;i++) { if(oL[i]!=ref5L[4608+i])d1++; if(oR[i]!=ref5R[4608+i])d1++; }
        printf("  blk9 n=512 then copy [193..511]: CF1 diffs=%3d/1024\n", d1);
    }
    /* Test 5: WAIT A SECOND! Look at CF1 blk 0: what if step is slightly different OR sd = 1 - su AFTER i=0, OR check what vrampmul2 does when su starts at 0.0f vs -0.0f?!
     * AND check: in blk 0, does vDSP_vrampmuladd2 have a special fast-path when *Start == 1.0f?! No, Test 1 checks sd = 1.0 +/- 4 ulps! */
    fflush(stdout);
}
"""
(SCRATCH / "step97.c").write_text(c)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step97.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep97.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep97.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.crack_b0_b9.argtypes = [_fp]*8
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)
inL, inR = oracle.deinterleave(in_buf, 2)
lib.crack_b0_b9(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i), ptr(inL), ptr(inR), ptr(r5L), ptr(r5R))
