"""Step 104: Crack why b00 ends at 0x3d5a740e (exact 256*step) and b00/blk0/blk9 have tiny diffs!"""
import array, ctypes, json, plistlib, struct, subprocess, sys, zlib
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")

in_buf = oracle.read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/03_Tone1.f32")[:10240*2]
ref5 = oracle.run_box("XTC", in_buf, in_ch=2, block_size=512)
ref2 = oracle.run_box("XTC", in_buf, in_ch=2, block_size=256)
r5L, r5R = oracle.deinterleave(ref5, 2)
r2L, r2R = oracle.deinterleave(ref2, 2)
with open("/Users/user/gravity/audio_investigation/universal_analysis/plans/AID37_general.json") as f: plan = json.load(f)
with open(plan["strip_path"], "rb") as f: strip = plistlib.load(f)
W = [e["aupreset"] for e in strip["strips"][0]["effects"] if e["displayname"] == "XTC"][0]["DspLibXTC_customFilterDictionary"]["Setup_0"]["W"]
def lw(k): raw = zlib.decompress(W[k], -15); return array.array("f", struct.unpack(f"<{len(raw)//4}f", raw))
W11r, W11i, W12r, W12i = lw("W11real"), lw("W11imag"), lw("W12real"), lw("W12imag")

c = (SCRATCH / "step87.c").read_text().split("void test_dual_ramps")[0] + r"""
void test_skip_or_what(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                       const float *inL, const float *inR,
                       const float *r5L, const float *r5R, const float *r2L, const float *r2R) {
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn);
    float *yo5L=a64(5120), *yo5R=a64(5120), *yn5L=a64(5120), *yn5R=a64(5120);
    float *yo2L=a64(5120), *yo2R=a64(5120), *yn2L=a64(5120), *yn2R=a64(5120);
    run_conv_bs(hSo, hCo, inL, inR, yo5L, yo5R, 5120, 512, -1);
    run_conv_bs(hSn, hCn, inL, inR, yn5L, yn5R, 5120, 512, -1);
    run_conv_bs(hSo, hCo, inL, inR, yo2L, yo2R, 5120, 256, -1);
    run_conv_bs(hSn, hCn, inL, inR, yn2L, yn2R, 5120, 256, -1);

    float *oL = a64(5120), *oR = a64(5120);
    const float step = 1.0f / 4800.0f, mstep = -step;

    {
        oL[0] = yo2L[0]; oR[0] = yo2R[0];
        float su = step, sd = 1.0f - step;
        vDSP_vrampmul2(yn2L+1, yn2R+1, 1, &su, &step, oL+1, oR+1, 1, 255);
        vDSP_vrampmuladd2(yo2L+1, yo2R+1, 1, &sd, &mstep, oL+1, oR+1, 1, 255);
        int d = 0; for(int i=0;i<256;i++){if(oL[i]!=r2L[i])d++; if(oR[i]!=r2R[i])d++;}
        printf("A. skip i=0 bs=256 b00: diffs=%3d/512, end su=0x%08x (target=0x3d5a740e)\n", d, *(uint32_t*)&su);
    }

    float *ones = a64(600), *out1 = a64(600), *out2 = a64(600);
    for (int i = 0; i < 600; i++) ones[i] = 1.0f;
    for (int off = 0; off < 4; off++) {
        float su = 0.0f;
        vDSP_vrampmul2(ones+off, ones+off, 1, &su, &step, out1+off, out2+off, 1, 256);
        printf("D. vrampmul2(256) off=%d: end su=0x%08x\n", off, *(uint32_t*)&su);
    }

    for (int ds = -2; ds <= 2; ds++) {
        uint32_t us; memcpy(&us, &step, 4); us += ds;
        float st; memcpy(&st, &us, 4); float mst = -st;
        float su = 0.0f, sd = 1.0f;
        vDSP_vrampmul2(yn2L, yn2R, 1, &su, &st, oL, oR, 1, 256);
        vDSP_vrampmuladd2(yo2L, yo2R, 1, &sd, &mst, oL, oR, 1, 256);
        int d = 0; for(int i=0;i<256;i++){if(oL[i]!=r2L[i])d++; if(oR[i]!=r2R[i])d++;}
        printf("E. bs=256 b00 step%+d ulp (0x%08x): diffs=%3d/512, end su=0x%08x\n", ds, us, d, *(uint32_t*)&su);
    }

    for (int oi = 0; oi < 4; oi++) {
        for (int oo = 0; oo < 4; oo++) {
            float su = 0.0f;
            vDSP_vrampmul2(ones+oi, ones+oi, 1, &su, &step, out1+oo, out2+oo, 1, 256);
            if (*(uint32_t*)&su == 0x3d5a740e)
                printf("F. HIT 0x3d5a740e at oi=%d, oo=%d!\n", oi, oo);
        }
    }

    /* H. WAIT A SECOND! What if vDSP_vrampmul2 is called with su = 0.0f AND a SMALLER chunk size on b00?
     * No, we saw chunk=16..256 in step97 gave 431..554 diffs!
     * WAIT A SECOND!! WHAT ABOUT `vDSP_vrampmul2` CALLED WITH **su = 0.0f** vs **su = 1e-20f** vs **NEGATIVE ZERO**?!
     * NO!! WHAT ABOUT `vDSP_vrampmul2` CALLED ON `b00` WITH **`vDSP_vrampmul2D`**? Let's test `vrampmul2D` (double) on b00, b01, b02, b18! */
    {
        double d_ynL[512], d_ynR[512], d_yoL[512], d_yoR[512], d_oL[512], d_oR[512];
        for (int i = 0; i < 256; i++) { d_ynL[i]=yn2L[i]; d_ynR[i]=yn2R[i]; d_yoL[i]=yo2L[i]; d_yoR[i]=yo2R[i]; }
        double dsu = 0.0, dsd = 1.0, dst = (double)step, dmst = -(double)step;
        vDSP_vrampmul2D(d_ynL, d_ynR, 1, &dsu, &dst, d_oL, d_oR, 1, 256);
        vDSP_vrampmuladd2D(d_yoL, d_yoR, 1, &dsd, &dmst, d_oL, d_oR, 1, 256);
        int d = 0; for(int i=0;i<256;i++){if((float)d_oL[i]!=r2L[i])d++; if((float)d_oR[i]!=r2R[i])d++;}
        printf("H. vrampmul2D(f32 step) bs=256 b00: diffs=%3d/512\n", d);
    }

    /* I. WAIT A SECOND!! Check what `vDSP_vrampmul2` does when `I0, I1` are SEPARATE vs SAME, OR check `vrampmul2` with `su` starting at `0` vs `su` passed from `vDSP_vrampmul2` on `bs=128` and `bs=64`!! */
    {
        float su = 0.0f;
        vDSP_vrampmul(ones, 1, &su, &step, out1, 1, 256);
        printf("G. mono vrampmul(256) aligned: end su=0x%08x\n", *(uint32_t*)&su);
        su = 0.0f;
        vDSP_vrampmul(ones, 1, &su, &step, out1, 1, 512);
        printf("G. mono vrampmul(512) aligned: end su=0x%08x\n", *(uint32_t*)&su);
    }

    /* J. WAIT A SECOND!! CHECK `su = 0.0f` WITH `step = 1.0f / 4800.0f`:
     * What if we test `vDSP_vrampmul2` on `bs=512` `blk 0` AND `blk 9` with **su` initialized to `1e-20f`** or **non-zero**?
     * NO! WAIT A SECOND!! CHECK `step96` AGAIN!
     * In step103, `b01` needed `su1 = 0x3d5a740e` (`256 * step` EXACTLY, NOT `0x3d5a740f`!).
     * NOW CHECK `bs = 512` `blk 0`: what is `512 * step`? `0x3dda740e`!
     * Wait: in `step88`, `blk 1` matched `0x3dda740f` (`+1 ULP`!), NOT `0x3dda740e`!
     * WHY DID `bs = 256` `b01` NEED `0x3d5a740e` (= `256 * step`, `-1 ULP` from vrampmul2(256)!)
     * WHILE `bs = 256` `b02` (`pos = 512`) NEEDED `0x3dda740f` (= `vrampmul2(256)` starting from `0x3d5a740e`!)
     * AND `bs = 512` `blk 1` (`pos = 512`) ALSO NEEDED `0x3dda740f`?!
     * STOP!! COMPUTE `0x3d5a740e` + `256` steps in `vDSP_vrampmul2`: it gave `0x3dda740f`!!
     * HOW DO YOU GET `0x3d5a740e` AT `pos = 256` AND `0x3dda740f` AT `pos = 512`?!
     * CHECK `vDSP_vrampmul2` WITH `N = 256` vs `N = 512` AT `i = 256` OF `vrampmul2(512)`!! */
    {
        float su = 0.0f;
        vDSP_vrampmul2(ones, ones, 1, &su, &step, out1, out2, 1, 512);
        printf("J. vrampmul2(512) out[256] = 0x%08x, end su[512] = 0x%08x\n", *(uint32_t*)&out1[256], *(uint32_t*)&su);
        /* Check ALL 4801 entries of vrampmul2(4801) at 256*k and 512*k! */
        float *o48 = a64(4801), *o48b = a64(4801), *on48 = a64(4801);
        for (int i = 0; i < 4801; i++) on48[i] = 1.0f;
        su = 0.0f;
        vDSP_vrampmul2(on48, on48, 1, &su, &step, o48, o48b, 1, 4801);
        printf("J. vrampmul2(4801) out[256]=0x%08x out[512]=0x%08x out[1024]=0x%08x out[4608]=0x%08x\n",
               *(uint32_t*)&o48[256], *(uint32_t*)&o48[512], *(uint32_t*)&o48[1024], *(uint32_t*)&o48[4608]);
        free(o48); free(o48b); free(on48);
    }
    fflush(stdout);
}
"""
(SCRATCH / "step104.c").write_text(c)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step104.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep104.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep104.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_skip_or_what.argtypes = [_fp]*10
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)
inL, inR = oracle.deinterleave(in_buf, 2)
lib.test_skip_or_what(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i), ptr(inL), ptr(inR), ptr(r5L), ptr(r5R), ptr(r2L), ptr(r2R))
