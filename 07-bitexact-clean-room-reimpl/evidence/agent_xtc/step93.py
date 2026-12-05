"""Step 93: Crack the i%4==1,2 pattern in CF2 blk1 (where a == b)!"""
import array, ctypes, json, plistlib, struct, subprocess, sys, zlib
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")

in_buf = oracle.read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/03_Tone1.f32")[:10240*2]
ref = oracle.run_box("XTC", in_buf, in_ch=2, block_size=512)
refL, refR = oracle.deinterleave(ref, 2)
with open("/Users/user/gravity/audio_investigation/universal_analysis/plans/AID37_general.json") as f: plan = json.load(f)
with open(plan["strip_path"], "rb") as f: strip = plistlib.load(f)
W = [e["aupreset"] for e in strip["strips"][0]["effects"] if e["displayname"] == "XTC"][0]["DspLibXTC_customFilterDictionary"]["Setup_0"]["W"]
def lw(k): raw = zlib.decompress(W[k], -15); return array.array("f", struct.unpack(f"<{len(raw)//4}f", raw))
W11r, W11i, W12r, W12i = lw("W11real"), lw("W11imag"), lw("W12real"), lw("W12imag")

c = (SCRATCH / "step87.c").read_text().split("void test_dual_ramps")[0] + r"""
void crack_mod4(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                const float *inL, const float *inR, const float *refL, const float *refR) {
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn);
    float yoL[10240], yoR[10240], ynL[10240], ynR[10240], yn2L[10240], yn2R[10240];
    run_conv_bs(hSo, hCo, inL, inR, yoL, yoR, 10240, 512, -1);
    run_conv_bs(hSn, hCn, inL, inR, ynL, ynR, 10240, 512, -1);
    run_conv_bs(hSn, hCn, inL, inR, yn2L, yn2R, 10240, 512, 5120);

    float *ru_b = a64(520), *rd_b = a64(520), *oL = a64(5120), *oR = a64(5120), *ones = a64(520);
    for (int i = 0; i < 520; i++) ones[i] = 1.0f;
    const float step = 1.0f / 4800.0f;

    /* Test:
     * A: vramp(513) with pointer offset 0,1,2,3
     * B: vrampmul(ones, &su, &step, ru, 512) with rd = 1 - ru + vmma
     * C: vrampmul2(ones, ones, &su, &step, ru, tmp, 512) with rd = 1 - ru + vmma
     * D: vramp(512) with vDSP_vmsa / vDSP_vsbsm / vDSP_vsub?
     * E: 4-lane NEON/scalar: v[j] = su + j*step (j=0..3), then v[j] += 4*step (non-FMA and FMA)!
     * F: 8-lane: v[j] = su + j*step (j=0..7), then v[j] += 8*step!
     * G: vDSP_vramp(&su, &step, ru, 1, n) where su = (float)pos * step? No, we know su matches vramp(513) 10/10!
     */
    for (int off = 0; off < 4; off++) {
        float *ru = ru_b + off, *rd = rd_b + off;
        float su = 0.0f;
        for (int pos = 0; pos < 5120; pos += 512) {
            int rem = 4801 - pos, ncf = rem > 0 ? (512 < rem ? 512 : rem) : 0;
            if (ncf > 0) {
                vDSP_vramp(&su, &step, ru, 1, ncf + 1); su = ru[ncf];
                for (int i = 0; i < ncf; i++) rd[i] = 1.0f - ru[i];
                vDSP_vmma(ynL+5120+pos,1,rd,1, yn2L+5120+pos,1,ru,1, oL+pos,1,ncf);
                vDSP_vmma(ynR+5120+pos,1,rd,1, yn2R+5120+pos,1,ru,1, oR+pos,1,ncf);
            }
            if (ncf < 512) { memcpy(oL+pos+ncf, yn2L+5120+pos+ncf, (512-ncf)*4); memcpy(oR+pos+ncf, yn2R+5120+pos+ncf, (512-ncf)*4); }
        }
        char tag[64]; snprintf(tag, sizeof(tag), "CF2 vramp(n+1) ptr_off=%d + vmma", off);
        cmp_r(tag, refL+5120, refR+5120, oL, oR, 5120);
    }

    /* B & C: vrampmul(ones) / vrampmul2(ones) to generate ru, rd = 1 - ru, vmma */
    for (int m = 0; m < 2; m++) {
        float *ru = ru_b, *rd = rd_b, *tmp = a64(520);
        for (int w = 0; w < 2; w++) {
            const float *aL = w ? ynL+5120 : yoL, *aR = w ? ynR+5120 : yoR;
            const float *bL = w ? yn2L+5120 : ynL, *bR = w ? yn2R+5120 : ynR;
            const float *rL = w ? refL+5120 : refL, *rR = w ? refR+5120 : refR;
            float su = 0.0f;
            for (int pos = 0; pos < 5120; pos += 512) {
                int rem = 4801 - pos, ncf = rem > 0 ? (512 < rem ? 512 : rem) : 0;
                if (ncf > 0) {
                    if (m == 0) vDSP_vrampmul(ones, 1, &su, &step, ru, 1, ncf);
                    else        vDSP_vrampmul2(ones, ones, 1, &su, &step, ru, tmp, 1, ncf);
                    for (int i = 0; i < ncf; i++) rd[i] = 1.0f - ru[i];
                    vDSP_vmma(aL+pos,1,rd,1, bL+pos,1,ru,1, oL+pos,1,ncf);
                    vDSP_vmma(aR+pos,1,rd,1, bR+pos,1,ru,1, oR+pos,1,ncf);
                }
                if (ncf < 512) { memcpy(oL+pos+ncf, bL+pos+ncf, (512-ncf)*4); memcpy(oR+pos+ncf, bR+pos+ncf, (512-ncf)*4); }
            }
            char tag[64]; snprintf(tag, sizeof(tag), "%s %s(ones) + vmma", w?"CF2":"CF1", m?"vrampmul2":"vrampmul");
            cmp_r(tag, rL, rR, oL, oR, 5120);
        }
        free(tmp);
    }

    /* E: 4-lane vector accumulation: ru[j] = su + j*step, step4 = 4*step, ru[i] = ru[i-4] + step4! */
    for (int lanes = 2; lanes <= 16; lanes *= 2) {
        float *ru = ru_b, *rd = rd_b;
        for (int init_mode = 0; init_mode < 2; init_mode++) {
            for (int w = 0; w < 2; w++) {
                const float *aL = w ? ynL+5120 : yoL, *aR = w ? ynR+5120 : yoR;
                const float *bL = w ? yn2L+5120 : ynL, *bR = w ? yn2R+5120 : ynR;
                const float *rL = w ? refL+5120 : refL, *rR = w ? refR+5120 : refR;
                float su = 0.0f;
                float lstep = (float)lanes * step;
                for (int pos = 0; pos < 5120; pos += 512) {
                    int rem = 4801 - pos, ncf = rem > 0 ? (512 < rem ? 512 : rem) : 0;
                    if (ncf > 0) {
                        for (int j = 0; j < lanes && j < ncf; j++) {
                            if (init_mode == 0) ru[j] = su + (float)j * step;
                            else                ru[j] = fmaf((float)j, step, su);
                        }
                        for (int i = lanes; i < ncf; i++) ru[i] = ru[i - lanes] + lstep;
                        su = ru[ncf - lanes] + lstep;
                        for (int i = 0; i < ncf; i++) rd[i] = 1.0f - ru[i];
                        vDSP_vmma(aL+pos,1,rd,1, bL+pos,1,ru,1, oL+pos,1,ncf);
                        vDSP_vmma(aR+pos,1,rd,1, bR+pos,1,ru,1, oR+pos,1,ncf);
                    }
                    if (ncf < 512) { memcpy(oL+pos+ncf, bL+pos+ncf, (512-ncf)*4); memcpy(oR+pos+ncf, bR+pos+ncf, (512-ncf)*4); }
                }
                char tag[64]; snprintf(tag, sizeof(tag), "%s %2d-lane(im=%d) + vmma", w?"CF2":"CF1", lanes, init_mode);
                cmp_r(tag, rL, rR, oL, oR, 5120);
            }
        }
    }

    /* F: WAIT A SECOND! What about ru = vramp(0, step, 512) with vDSP_vsmul + vDSP_vma (or vDSP_vmsa) OR vDSP_vintb?!
     * Wait: vDSP_vmma uses NEON fmadd on 4 lanes! What if we do plain C scalar non-FMA: o = rd*a + ru*b?
     * Let's test 4-lane/8-lane with non-FMA scalar AND with fmaf(a,rd,b*ru) AND with fmaf(b,ru,a*rd)! */
    {
        float *ru = ru_b, *rd = rd_b;
        float su = 0.0f;
        for (int pos = 0; pos < 5120; pos += 512) {
            int rem = 4801 - pos, ncf = rem > 0 ? (512 < rem ? 512 : rem) : 0;
            if (ncf > 0) {
                vDSP_vramp(&su, &step, ru, 1, ncf + 1); su = ru[ncf];
                for (int i = 0; i < ncf; i++) {
                    rd[i] = 1.0f - ru[i];
                    oL[pos+i] = ynL[5120+pos+i] * rd[i] + yn2L[5120+pos+i] * ru[i];
                    oR[pos+i] = ynR[5120+pos+i] * rd[i] + yn2R[5120+pos+i] * ru[i];
                }
            }
            if (ncf < 512) { memcpy(oL+pos+ncf, yn2L+5120+pos+ncf, (512-ncf)*4); memcpy(oR+pos+ncf, yn2R+5120+pos+ncf, (512-ncf)*4); }
        }
        cmp_r("CF2 vramp(n+1) + non-FMA rd*a + ru*b", refL+5120, refR+5120, oL, oR, 5120);
    }
    fflush(stdout);
}
"""
(SCRATCH / "step93.c").write_text(c)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step93.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep93.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep93.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.crack_mod4.argtypes = [_fp]*8
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)
inL, inR = oracle.deinterleave(in_buf, 2)
lib.crack_mod4(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i), ptr(inL), ptr(inR), ptr(refL), ptr(refR))
