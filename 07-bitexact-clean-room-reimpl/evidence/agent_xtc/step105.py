"""Step 105: TEST THE FULL 1,226,268-FLOAT system_sounds [0..end] WITH step = (1.0f/sr) / (cf_ms/1000.0f) (0x395a740d) + vDSP_vrampmul2/vrampmuladd2!!"""
import array, ctypes, json, plistlib, struct, subprocess, sys, zlib
from pathlib import Path
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")

with open("/Users/user/gravity/audio_investigation/universal_analysis/plans/AID37_general.json") as f: plan = json.load(f)
with open(plan["strip_path"], "rb") as f: strip = plistlib.load(f)
W = [e["aupreset"] for e in strip["strips"][0]["effects"] if e["displayname"] == "XTC"][0]["DspLibXTC_customFilterDictionary"]["Setup_0"]["W"]
def lw(k): raw = zlib.decompress(W[k], -15); return array.array("f", struct.unpack(f"<{len(raw)//4}f", raw))
W11r, W11i, W12r, W12i = lw("W11real"), lw("W11imag"), lw("W12real"), lw("W12imag")

c = (SCRATCH / "step87.c").read_text().split("void test_dual_ramps")[0] + r"""
void run_full_0ulp(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                   const float *inL, const float *inR, float *outL, float *outR,
                   int n_frames, int bs) {
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn);

    /* Create 3 Conv640-style streams inline: c_old, c_new, c_new2 */
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, 640, vDSP_DFT_INVERSE);
    float *tmp=a64(640),*xr=a64(320),*xi=a64(320),*XLr=a64(320),*XLi=a64(320),*XRr=a64(320),*XRi=a64(320);
    float *Yr=a64(320),*Yi=a64(320),*yr=a64(320),*yi=a64(320),*o1=a64(640),*o2=a64(640);
    float *HSo_r=a64(320),*HSo_i=a64(320),*HCo_r=a64(320),*HCo_i=a64(320);
    float *HSn_r=a64(320),*HSn_i=a64(320),*HCn_r=a64(320),*HCn_i=a64(320);
    DSPSplitComplex xs={xr,xi},XL={XLr,XLi},XR={XRr,XRi},Y={Yr,Yi},ys={yr,yi};
    DSPSplitComplex HSo={HSo_r,HSo_i},HCo={HCo_r,HCo_i},HSn={HSn_r,HSn_i},HCn={HCn_r,HCn_i};
    float inv4N = 1.0f / 2560.0f;

    #define PREP_H(h, Hr, Hi) do { \
        memset(tmp,0,640*4); memcpy(tmp+512,(h),95*4); \
        vDSP_ctoz((const DSPComplex*)tmp,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,(Hr),(Hi)); \
        vDSP_vsmul((Hr),1,&inv4N,(Hr),1,320); vDSP_vsmul((Hi),1,&inv4N,(Hi),1,320); \
    } while(0)
    PREP_H(hSo, HSo_r, HSo_i); PREP_H(hCo, HCo_r, HCo_i);
    PREP_H(hSn, HSn_r, HSn_i); PREP_H(hCn, HCn_r, HCn_i);

    float *r1L=a64(640), *r1R=a64(640), *r2L=a64(640), *r2R=a64(640);
    float *yAL=a64(512), *yAR=a64(512), *yBL=a64(512), *yBR=a64(512), *oL=a64(512), *oR=a64(512);

    #define CONV_RING(rL, rR, HS, HC, dstL, dstR, n) do { \
        int roff = 512 - (n); \
        vDSP_ctoz((const DSPComplex*)(rL),2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,XLr,XLi); \
        vDSP_ctoz((const DSPComplex*)(rR),2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,XRr,XRi); \
        vDSP_zvmul(&XL,1,&(HS),1,&Y,1,320,1); Yr[0]=XLr[0]*(HS).realp[0]; Yi[0]=XLi[0]*(HS).imagp[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o1,2,320); \
        vDSP_zvmul(&XR,1,&(HC),1,&Y,1,320,1); Yr[0]=XRr[0]*(HC).realp[0]; Yi[0]=XRi[0]*(HC).imagp[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o2,2,320); \
        vDSP_vadd(o1+roff,1,o2+roff,1,(dstL),1,(n)); \
        vDSP_zvmul(&XR,1,&(HS),1,&Y,1,320,1); Yr[0]=XRr[0]*(HS).realp[0]; Yi[0]=XRi[0]*(HS).imagp[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o1,2,320); \
        vDSP_zvmul(&XL,1,&(HC),1,&Y,1,320,1); Yr[0]=XLr[0]*(HC).realp[0]; Yi[0]=XLi[0]*(HC).imagp[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o2,2,320); \
        vDSP_vadd(o1+roff,1,o2+roff,1,(dstR),1,(n)); \
    } while(0)

    const float cf_sec = 100.0f / 1000.0f;
    const float step = (1.0f / 48000.0f) / cf_sec;  /* 0x395a740d! */
    const float mstep = -step;

    int phase = 1;
    int cf_pos = 0;
    float su = 0.0f;

    for (int pos = 0; pos < n_frames; pos += bs) {
        int n = (n_frames - pos < bs) ? (n_frames - pos) : bs;
        int keep = 640 - n;
        if (phase == 1) {
            memmove(r1L, r1L + n, keep * 4); memcpy(r1L + keep, inL + pos, n * 4);
            memmove(r1R, r1R + n, keep * 4); memcpy(r1R + keep, inR + pos, n * 4);
            CONV_RING(r1L, r1R, HSo, HCo, yAL, yAR, n);
            CONV_RING(r1L, r1R, HSn, HCn, yBL, yBR, n);
            int rem = 4801 - cf_pos;
            int ncf = (rem > 0) ? (n < rem ? n : rem) : 0;
            if (ncf > 0) {
                float sd = 1.0f - su;
                vDSP_vrampmul2(yBL, yBR, 1, &su, &step, oL, oR, 1, ncf);
                vDSP_vrampmuladd2(yAL, yAR, 1, &sd, &mstep, oL, oR, 1, ncf);
                cf_pos += ncf;
            }
            if (ncf < n) {
                memcpy(oL + ncf, yBL + ncf, (n - ncf) * 4);
                memcpy(oR + ncf, yBR + ncf, (n - ncf) * 4);
            }
            memcpy(outL + pos, oL, n * 4);
            memcpy(outR + pos, oR, n * 4);
            if (cf_pos >= 4801) {
                phase = 2; cf_pos = 0; su = 0.0f;
                memset(r2L, 0, 640 * 4); memset(r2R, 0, 640 * 4);
            }
        } else if (phase == 2) {
            memmove(r1L, r1L + n, keep * 4); memcpy(r1L + keep, inL + pos, n * 4);
            memmove(r1R, r1R + n, keep * 4); memcpy(r1R + keep, inR + pos, n * 4);
            memmove(r2L, r2L + n, keep * 4); memcpy(r2L + keep, inL + pos, n * 4);
            memmove(r2R, r2R + n, keep * 4); memcpy(r2R + keep, inR + pos, n * 4);
            CONV_RING(r1L, r1R, HSn, HCn, yAL, yAR, n);
            CONV_RING(r2L, r2R, HSn, HCn, yBL, yBR, n);
            int rem = 4801 - cf_pos;
            int ncf = (rem > 0) ? (n < rem ? n : rem) : 0;
            if (ncf > 0) {
                float sd = 1.0f - su;
                vDSP_vrampmul2(yBL, yBR, 1, &su, &step, oL, oR, 1, ncf);
                vDSP_vrampmuladd2(yAL, yAR, 1, &sd, &mstep, oL, oR, 1, ncf);
                cf_pos += ncf;
            }
            if (ncf < n) {
                memcpy(oL + ncf, yBL + ncf, (n - ncf) * 4);
                memcpy(oR + ncf, yBR + ncf, (n - ncf) * 4);
            }
            memcpy(outL + pos, oL, n * 4);
            memcpy(outR + pos, oR, n * 4);
            if (cf_pos >= 4801) {
                phase = 3;
            }
        } else {
            memmove(r2L, r2L + n, keep * 4); memcpy(r2L + keep, inL + pos, n * 4);
            memmove(r2R, r2R + n, keep * 4); memcpy(r2R + keep, inR + pos, n * 4);
            CONV_RING(r2L, r2R, HSn, HCn, outL + pos, outR + pos, n);
        }
    }
    free(tmp);free(xr);free(xi);free(XLr);free(XLi);free(XRr);free(XRi);
    free(Yr);free(Yi);free(yr);free(yi);free(o1);free(o2);
    free(HSo_r);free(HSo_i);free(HCo_r);free(HCo_i);free(HSn_r);free(HSn_i);free(HCn_r);free(HCn_i);
    free(r1L);free(r1R);free(r2L);free(r2R);free(yAL);free(yAR);free(yBL);free(yBR);free(oL);free(oR);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}
"""

(SCRATCH / "step105.c").write_text(c)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step105.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep105.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep105.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.run_full_0ulp.argtypes = [_fp]*8 + [ctypes.c_int, ctypes.c_int]
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

in_full = oracle.read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/03_Tone1.f32")
inL, inR = oracle.deinterleave(in_full, 2)
n_frames = len(inL)

for bs in [512, 256, 128, 64]:
    ref = oracle.run_box("XTC", in_full, in_ch=2, block_size=bs)
    outL = array.array("f", [0.0]) * n_frames
    outR = array.array("f", [0.0]) * n_frames
    lib.run_full_0ulp(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                      ptr(inL), ptr(inR), ptr(outL), ptr(outR), n_frames, bs)
    pred = oracle.interleave([outL, outR])
    c_all = oracle.compare_f32(ref, pred)
    c_cf1 = oracle.compare_f32(ref[:5120*2], pred[:5120*2])
    c_cf2 = oracle.compare_f32(ref[5120*2:10240*2], pred[5120*2:10240*2])
    c_ss  = oracle.compare_f32(ref[10240*2:], pred[10240*2:])
    print(f"=== bs={bs:3d} ({len(ref)} floats) ===")
    print(f"  FULL [0..end]:      diffs={c_all['diffs']:7d}/{c_all['n']} max_ulp={c_all['max_ulp']} max_abs={c_all['max_abs']:.2e} SNR={c_all['snr_db']:.2f} dB")
    print(f"  CF1  [0..5119]:     diffs={c_cf1['diffs']:7d}/{c_cf1['n']} max_ulp={c_cf1['max_ulp']} max_abs={c_cf1['max_abs']:.2e}")
    print(f"  CF2  [5120..10239]: diffs={c_cf2['diffs']:7d}/{c_cf2['n']} max_ulp={c_cf2['max_ulp']} max_abs={c_cf2['max_abs']:.2e}")
    print(f"  SS   [10240..end]:  diffs={c_ss['diffs']:7d}/{c_ss['n']} max_ulp={c_ss['max_ulp']} max_abs={c_ss['max_abs']:.2e}")
    if c_all['diffs'] > 0:
        print(f"  first_diff: {c_all['first_diff']}")
