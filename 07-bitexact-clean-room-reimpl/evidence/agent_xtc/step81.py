"""Step 81: Nail the EXACT 0-ULP CF1 & CF2 ramp (inspect blk 0, blk 9 max_abs=2.98e-7, test vDSP_vrvrs(ru),
vDSP_vramp(0, 1/4800) with n=4800/4801, vDSP_vgen, cosine/linear, vDSP_vrampmul, and aligned buffers!).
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

c_code = (SCRATCH / "step80.c").read_text().split("void crack_cf_0ulp")[0] + r"""
void crack_cf_final(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                    const float *inL, const float *inR, const float *refL, const float *refR) {
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn);

    float yo1L[10240], yo1R[10240], yn1L[10240], yn1R[10240], yn2L[10240], yn2R[10240];
    run_conv_stream(hSo, hCo, inL, inR, yo1L, yo1R, 10240, -1);
    run_conv_stream(hSn, hCn, inL, inR, yn1L, yn1R, 10240, -1);
    run_conv_stream(hSn, hCn, inL, inR, yn2L, yn2R, 10240, 5120);

    /* Inspect exact frames 4795..4805 (blk 9 where max_abs=2.98e-7!) */
    printf("=== Inspect CF1 blk 9 boundary (frames 4795..4805) ===\n");
    for (int i = 4795; i <= 4805; i++) {
        double g_obs = (fabsf(yn1L[i]-yo1L[i]) > 1e-4) ? (((double)refL[i]-yo1L[i])/(yn1L[i]-yo1L[i])) : -1.0;
        printf("  i=%4d: refL=%+.8f yoL=%+.8f ynL=%+.8f ref-yn=%+.2e g_obs=%.9f\n",
               i, refL[i], yo1L[i], yn1L[i], refL[i]-yn1L[i], g_obs);
    }

    /* Inspect exact frames 0..15 of CF1 (blk 0 where max_abs=1.14e-13!) */
    printf("\n=== Inspect CF1 blk 0 (frames 0..10) ===\n");
    for (int i = 0; i <= 10; i++) {
        printf("  i=%2d: inL=%+.3e refL=%+.9e yoL=%+.9e ynL=%+.9e ref-yo=%+.2e\n",
               i, inL[i], refL[i], yo1L[i], yn1L[i], refL[i]-yo1L[i]);
    }

    /* Inspect exact g_obs at i=100, 500, 1000, 1500, 2000, 2400, 3000, 3500, 4000, 4500, 4799! */
    float ru_vr[4801], zero=0.0f, step=1.0f/4800.0f;
    vDSP_vramp(&zero, &step, ru_vr, 1, 4801);
    printf("\n=== Exact g_obs vs vramp(0, 1/4800, 4801) across 0..4799 ===\n");
    int probes[] = {1200, 1500, 2000, 2400, 3000, 3600, 4000, 4500, 4790, 4798, 4799};
    for (int p = 0; p < 11; p++) {
        int i = probes[p];
        /* Find nearest sample within ±5 with |yn - yo| > 0.02 */
        int best = i;
        for (int k = i; k < i+10 && k < 4800; k++) if (fabsf(yn1L[k]-yo1L[k]) > fabsf(yn1L[best]-yo1L[best])) best = k;
        i = best;
        double g_obs = ((double)refL[i] - yo1L[i]) / (yn1L[i] - yo1L[i]);
        double g_ex = (double)i / 4800.0;
        printf("  i=%4d: g_obs=%.9f g_vramp=%.9f g_ex=%.9f | obs-vramp=%+.2e obs-ex=%+.2e |vramp-ex=%+.2e\n",
               i, g_obs, ru_vr[i], g_ex, g_obs-ru_vr[i], g_obs-g_ex, (double)ru_vr[i]-g_ex);
    }

    /* Test vDSP_vrvrs(ru) and 1-ru and vDSP_vmma(yn, ru, yo, rd) and vDSP_vramp(n=4800) with step=1/4799 and 1/4800! */
    printf("\n=== Test vDSP_vrvrs(ru), step=1/4799, 1/4800, vrampmul, etc. on CF1 & CF2 ===\n");
    const char *names[] = {
        "0: vramp(0, 1/4800, 4801), rd=1-ru, vmma(yo,rd,yn,ru)",
        "1: vramp(0, 1/4800, 4801), rd[i]=ru[4800-i] (vrvrs!), vmma(yo,rd,yn,ru)",
        "2: vramp(0, 1/4800, 4800), rd[i]=ru[4799-i] (vrvrs!), vmma(yo,rd,yn,ru)",
        "3: vramp(0, 1/4800, 4801), rd=1-ru, vmma(yn,ru,yo,rd) [swapped!]",
        "4: vramp(0, 1/4800, 4801), rd[i]=ru[4800-i], vmul+vmul+vadd",
        "5: vramp(0, 1/4800, 4801), rd=1-ru, ncf=4801 (incl 4800!)",
        "6: vramp(0, 1/4799, 4800), rd=1-ru, vmma",
        "7: vramp(0, 1/4800, 4801) -> ru[i+1] (1-based! g[0]=1/4800)",
        "8: 0.5*(1 - cos(pi*i/4800)) raised cosine? (check!)",
        "9: vramp(0, 1/4800, 4801), rd=1-ru, vDSP_vsadd(vneg(ru), 1) + vmma [64B aligned!]",
        "10: vDSP_vrampmul(yo, &sd, -1/4800) + vDSP_vrampmuladd(yn, &su, +1/4800) [SINGLE 4800 call!!]",
        "11: vDSP_vrampmul(yo, &sd, -1/4800) + vDSP_vrampmul(yn, &su, +1/4800) + vadd [SINGLE 4800 call!!]",
        "12: per-block vramp(0, 1/4800, 512) with start_up = (float)off/4800.0f, rd=1-ru, vmma",
        "13: per-block vramp(0, 1/4800, 512) with start_up = (float)off*step, rd=1-ru, vmma",
    };

    float *ru = a64(4801), *rd = a64(4801), *oL = a64(5120), *oR = a64(5120), *t1 = a64(5120), *t2 = a64(5120);
    for (int m = 0; m < 14; m++) {
        int eqs[2], mus[2]; float mxs[2];
        for (int cf = 0; cf < 2; cf++) {
            const float *yoL = cf ? (yn1L + 5120) : yo1L;
            const float *yoR = cf ? (yn1R + 5120) : yo1R;
            const float *ynL = cf ? (yn2L + 5120) : yn1L;
            const float *ynR = cf ? (yn2R + 5120) : yn1R;
            const float *rL  = cf ? (refL + 5120) : refL;
            const float *rR  = cf ? (refR + 5120) : refR;
            memcpy(oL, ynL, 5120*4); memcpy(oR, ynR, 5120*4);

            int ncf = (m == 5) ? 4801 : 4800;
            if (m == 6) {
                float s4799 = 1.0f / 4799.0f; vDSP_vramp(&zero, &s4799, ru, 1, 4800);
                for (int i=0;i<4800;i++) rd[i] = 1.0f - ru[i];
            } else if (m == 8) {
                for (int i=0;i<4800;i++) { ru[i] = 0.5f*(1.0f - cosf((float)M_PI*(float)i/4800.0f)); rd[i]=1.0f-ru[i]; }
            } else {
                vDSP_vramp(&zero, &step, ru, 1, 4801);
                if (m == 1 || m == 4) { for(int i=0;i<4801;i++) rd[i] = ru[4800-i]; }
                else if (m == 2) { for(int i=0;i<4800;i++) rd[i] = ru[4799-i]; }
                else if (m == 7) { memmove(ru, ru+1, 4800*4); for(int i=0;i<4800;i++) rd[i] = 1.0f - ru[i]; }
                else { for(int i=0;i<4801;i++) rd[i] = 1.0f - ru[i]; }
            }

            for (int ch = 0; ch < 2; ch++) {
                const float *yo = ch ? yoR : yoL;
                const float *yn = ch ? ynR : ynL;
                float *dst = ch ? oR : oL;
                if (m == 3) vDSP_vmma(yn, 1, ru, 1, yo, 1, rd, 1, dst, 1, ncf);
                else if (m == 4) { vDSP_vmul(yo,1,rd,1,t1,1,ncf); vDSP_vmul(yn,1,ru,1,t2,1,ncf); vDSP_vadd(t1,1,t2,1,dst,1,ncf); }
                else if (m == 10) {
                    float sd = 1.0f, su = 0.0f, ms = -step;
                    vDSP_vrampmul(yo, 1, &sd, &ms, dst, 1, ncf);
                    vDSP_vrampmuladd(yn, 1, &su, &step, dst, 1, ncf);
                } else if (m == 11) {
                    float sd = 1.0f, su = 0.0f, ms = -step;
                    vDSP_vrampmul(yo, 1, &sd, &ms, t1, 1, ncf);
                    vDSP_vrampmul(yn, 1, &su, &step, t2, 1, ncf);
                    vDSP_vadd(t1, 1, t2, 1, dst, 1, ncf);
                } else if (m == 12 || m == 13) {
                    for (int b = 0; b < 10; b++) {
                        int off = b*512, nb = (off+512<=4800)?512:(4800-off); if (nb<=0) continue;
                        float su = (m==12) ? ((float)off/4800.0f) : ((float)off*step);
                        vDSP_vramp(&su, &step, ru, 1, nb);
                        for(int i=0;i<nb;i++) rd[i] = 1.0f - ru[i];
                        vDSP_vmma(yo+off,1,rd,1,yn+off,1,ru,1,dst+off,1,nb);
                    }
                } else {
                    vDSP_vmma(yo, 1, rd, 1, yn, 1, ru, 1, dst, 1, ncf);
                }
            }
            int eq=0, mu=0; float mx=0;
            for (int i=0;i<5120;i++) for(int c=0;c<2;c++){
                float a = c ? rR[i] : rL[i], b = c ? oR[i] : oL[i];
                uint32_t ua,ub; memcpy(&ua,&a,4); memcpy(&ub,&b,4);
                if (ua==ub) eq++;
                else { float d=fabsf(a-b); if(d>mx)mx=d; if((ua>>31)==(ub>>31)){int u=abs((int)ua-(int)ub); if(u>mu)mu=u;} }
            }
            eqs[cf]=eq; mus[cf]=mu; mxs[cf]=mx;
        }
        printf("  %-72s | CF1=%5d(u=%4d,%.1e) CF2=%5d(u=%2d,%.1e)\n",
               names[m], eqs[0], mus[0], mxs[0], eqs[1], mus[1], mxs[1]);
    }
    fflush(stdout);
}
"""

(SCRATCH / "step81.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step81.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep81.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep81.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.crack_cf_final.argtypes = [_fp]*8
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

in_buf = oracle.read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/03_Tone1.f32")[:10240*2]
inL, inR = oracle.deinterleave(in_buf, 2)
ref_buf = oracle.run_box("XTC", in_buf, in_ch=2, block_size=512)
refL, refR = oracle.deinterleave(ref_buf, 2)
lib.crack_cf_final(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i), ptr(inL), ptr(inR), ptr(refL), ptr(refR))
