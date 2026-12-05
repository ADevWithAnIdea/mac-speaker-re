"""Step 87: Test dual-ramp (independent ru & rd) per-block vDSP_vramp / vrampmul on BOTH bs=512 and bs=256!"""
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

# Also DC=1.0 on L
dc_buf = array.array("f", [0.0]) * (5120 * 2)
for i in range(5120): dc_buf[i*2] = 1.0
dc512 = oracle.run_box("XTC", dc_buf, in_ch=2, block_size=512)
dc256 = oracle.run_box("XTC", dc_buf, in_ch=2, block_size=256)

c_code = (SCRATCH / "step80.c").read_text().split("void crack_cf_0ulp")[0] + r"""
static void run_conv_bs(const float *hS, const float *hC, const float *inL, const float *inR,
                        float *oL, float *oR, int nframes, int bs, int reset_at) {
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, 640, vDSP_DFT_INVERSE);
    float *tmp=a64(640),*xr=a64(320),*xi=a64(320),*XLr=a64(320),*XLi=a64(320),*XRr=a64(320),*XRi=a64(320);
    float *Yr=a64(320),*Yi=a64(320),*yr=a64(320),*yi=a64(320),*o1=a64(640),*o2=a64(640);
    float *HSr=a64(320),*HSi=a64(320),*HCr=a64(320),*HCi=a64(320);
    DSPSplitComplex xs={xr,xi},XL={XLr,XLi},XR={XRr,XRi},HS={HSr,HSi},HC={HCr,HCi},Y={Yr,Yi},ys={yr,yi};
    float inv4N = 1.0f / 2560.0f;
    memcpy(tmp+512,hS,95*4); vDSP_ctoz((const DSPComplex*)tmp,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,HSr,HSi);
    vDSP_vsmul(HSr,1,&inv4N,HSr,1,320); vDSP_vsmul(HSi,1,&inv4N,HSi,1,320);
    memset(tmp,0,640*4); memcpy(tmp+512,hC,95*4); vDSP_ctoz((const DSPComplex*)tmp,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,HCr,HCi);
    vDSP_vsmul(HCr,1,&inv4N,HCr,1,320); vDSP_vsmul(HCi,1,&inv4N,HCi,1,320);
    float *rL=a64(640),*rR=a64(640);
    for (int pos = 0; pos < nframes; pos += bs) {
        if (pos == reset_at) { memset(rL, 0, 640*4); memset(rR, 0, 640*4); }
        int n = (nframes - pos < bs) ? (nframes - pos) : bs;
        int keep = 640 - n, roff = 512 - n;
        memmove(rL, rL + n, keep * 4); memcpy(rL + keep, inL + pos, n * 4);
        memmove(rR, rR + n, keep * 4); memcpy(rR + keep, inR + pos, n * 4);
        vDSP_ctoz((const DSPComplex*)rL,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,XLr,XLi);
        vDSP_ctoz((const DSPComplex*)rR,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,XRr,XRi);
        vDSP_zvmul(&XL,1,&HS,1,&Y,1,320,1); Yr[0]=XLr[0]*HSr[0]; Yi[0]=XLi[0]*HSi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o1,2,320);
        vDSP_zvmul(&XR,1,&HC,1,&Y,1,320,1); Yr[0]=XRr[0]*HCr[0]; Yi[0]=XRi[0]*HCi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o2,2,320);
        vDSP_vadd(o1+roff,1,o2+roff,1,oL+pos,1,n);
        vDSP_zvmul(&XR,1,&HS,1,&Y,1,320,1); Yr[0]=XRr[0]*HSr[0]; Yi[0]=XRi[0]*HSi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o1,2,320);
        vDSP_zvmul(&XL,1,&HC,1,&Y,1,320,1); Yr[0]=XLr[0]*HCr[0]; Yi[0]=XLi[0]*HCi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o2,2,320);
        vDSP_vadd(o1+roff,1,o2+roff,1,oR+pos,1,n);
    }
    free(rL);free(rR);free(tmp);free(xr);free(xi);free(XLr);free(XLi);free(XRr);free(XRi);
    free(Yr);free(Yi);free(yr);free(yi);free(o1);free(o2);free(HSr);free(HSi);free(HCr);free(HCi);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}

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
    printf("  %-52s eq=%5d/%5d first=%4d max_ulp=%4u max_abs=%.2e\n", tag, eq, 2*n, first_i, mu, mx);
}

void test_dual_ramps(const float *W11r, const float *W11i, const float *W12r, const float *W12i,
                     const float *inL, const float *inR,
                     const float *ref512L, const float *ref512R,
                     const float *ref256L, const float *ref256R,
                     const float *dcL, const float *dcR,
                     const float *dc5L, const float *dc5R,
                     const float *dc2L, const float *dc2R) {
    float hSo[95], hCo[95], hSn[95], hCn[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 10000,4, 900,2, 1.0f, 50.0f, 75.0f, 48000.0f, hSo, hCo);
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hSn, hCn);

    float yo5L[5120], yo5R[5120], yn5L[5120], yn5R[5120];
    float yo2L[5120], yo2R[5120], yn2L[5120], yn2R[5120];
    run_conv_bs(hSo, hCo, inL, inR, yo5L, yo5R, 5120, 512, -1);
    run_conv_bs(hSn, hCn, inL, inR, yn5L, yn5R, 5120, 512, -1);
    run_conv_bs(hSo, hCo, inL, inR, yo2L, yo2R, 5120, 256, -1);
    run_conv_bs(hSn, hCn, inL, inR, yn2L, yn2R, 5120, 256, -1);

    float dyo5L[5120], dyo5R[5120], dyn5L[5120], dyn5R[5120];
    float dyo2L[5120], dyo2R[5120], dyn2L[5120], dyn2R[5120];
    run_conv_bs(hSo, hCo, dcL, dcR, dyo5L, dyo5R, 5120, 512, -1);
    run_conv_bs(hSn, hCn, dcL, dcR, dyn5L, dyn5R, 5120, 512, -1);
    run_conv_bs(hSo, hCo, dcL, dcR, dyo2L, dyo2R, 5120, 256, -1);
    run_conv_bs(hSn, hCn, dcL, dcR, dyn2L, dyn2R, 5120, 256, -1);

    /* Wait: on DC, compare dyo5L[4799] and dyn5L[4799] vs dyo2L[4799] and dyn2L[4799]! */
    printf("DC conv outputs at 4799, 4800, 4801:\n");
    for (int i = 4799; i <= 4801; i++) {
        printf("  i=%d: bs512 yo=%.9f yn=%.9f ref=%.9f | bs256 yo=%.9f yn=%.9f ref=%.9f\n",
               i, dyo5L[i], dyn5L[i], dc5L[i], dyo2L[i], dyn2L[i], dc2L[i]);
    }

    float *rub = a64(512+4), *rdb = a64(512+4), *oL = a64(5120), *oR = a64(5120), *tL = a64(512), *tR = a64(512);
    const float step = 1.0f / 4800.0f, mstep = -step;

    /* Test modes:
     * 0: chained ru=vramp(su,+step,ncf), su=ru[ncf-1]+step; chained rd=vramp(sd,-step,ncf), sd=rd[ncf-1]-step; vmma
     * 1: chained ru=vramp(su,+step,ncf+1), su=ru[ncf]; chained rd=vramp(sd,-step,ncf+1), sd=rd[ncf]; vmma
     * 2: chained ru=vramp(su,+step,ncf), su+=ncf*step; chained rd=vramp(sd,-step,ncf), sd-=ncf*step; vmma
     * 3: chained ru=vramp(su,+step,ncf), su=ru[ncf-1]+step; rd = 1 - ru; vmma
     * 4: chained ru=vramp(su,+step,ncf+1), su=ru[ncf]; rd = 1 - ru; vmma
     * 5: chained rd=vramp(sd,-step,ncf), sd=rd[ncf-1]-step; ru = 1 - rd; vmma
     * 6: vDSP_vgen per-block (0..1)? No, step = 1/4800.
     * 7: vDSP_vrampmul(old, &sd, -step) + vDSP_vrampmuladd(new, &su, +step)
     * 8: single-shot ru = vramp(0, +step, 4801) AND rd = vramp(1, -step, 4801); vmma
     */
    const char *mnames[] = {
        "dual-vramp su=ru[n-1]+s, sd=rd[n-1]-s + vmma",
        "dual-vramp(n+1) su=ru[n], sd=rd[n] + vmma",
        "dual-vramp su+=n*s, sd-=n*s + vmma",
        "ru-vramp su=ru[n-1]+s, rd=1-ru + vmma",
        "ru-vramp(n+1) su=ru[n], rd=1-ru + vmma",
        "rd-vramp sd=rd[n-1]-s, ru=1-rd + vmma",
        "dual-vramp su=ru[n-1]+s + vmul+vmul+vadd",
        "single-shot ru=vramp(0,+s) & rd=vramp(1,-s) + vmma",
    };

    for (int bs_i = 0; bs_i < 2; bs_i++) {
        int bs = bs_i ? 256 : 512;
        const float *aL = bs_i ? yo2L : yo5L, *aR = bs_i ? yo2R : yo5R;
        const float *bL = bs_i ? yn2L : yn5L, *bR = bs_i ? yn2R : yn5R;
        const float *rL = bs_i ? ref256L : ref512L, *rR = bs_i ? ref256R : ref512R;
        printf("\n=== system_sounds CF1 [0..5119] bs=%d ===\n", bs);
        for (int m = 0; m < 8; m++) {
            float su = 0.0f, sd = 1.0f;
            float *ru_all = NULL, *rd_all = NULL;
            if (m == 7) {
                ru_all = a64(4801); rd_all = a64(4801);
                float z = 0.0f, o = 1.0f;
                vDSP_vramp(&z, &step, ru_all, 1, 4801);
                vDSP_vramp(&o, &mstep, rd_all, 1, 4801);
            }
            for (int pos = 0; pos < 5120; pos += bs) {
                int rem = 4801 - pos;
                int ncf = rem > 0 ? (bs < rem ? bs : rem) : 0;
                if (ncf > 0) {
                    const float *pu = rub, *pd = rdb;
                    if (m == 0 || m == 6) {
                        vDSP_vramp(&su, &step, rub, 1, ncf); su = rub[ncf-1] + step;
                        vDSP_vramp(&sd, &mstep, rdb, 1, ncf); sd = rdb[ncf-1] + mstep;
                    } else if (m == 1) {
                        vDSP_vramp(&su, &step, rub, 1, ncf+1); su = rub[ncf];
                        vDSP_vramp(&sd, &mstep, rdb, 1, ncf+1); sd = rdb[ncf];
                    } else if (m == 2) {
                        vDSP_vramp(&su, &step, rub, 1, ncf); su += (float)ncf * step;
                        vDSP_vramp(&sd, &mstep, rdb, 1, ncf); sd += (float)ncf * mstep;
                    } else if (m == 3) {
                        vDSP_vramp(&su, &step, rub, 1, ncf); su = rub[ncf-1] + step;
                        for (int i = 0; i < ncf; i++) rdb[i] = 1.0f - rub[i];
                    } else if (m == 4) {
                        vDSP_vramp(&su, &step, rub, 1, ncf+1); su = rub[ncf];
                        for (int i = 0; i < ncf; i++) rdb[i] = 1.0f - rub[i];
                    } else if (m == 5) {
                        vDSP_vramp(&sd, &mstep, rdb, 1, ncf); sd = rdb[ncf-1] + mstep;
                        for (int i = 0; i < ncf; i++) rub[i] = 1.0f - rdb[i];
                    } else if (m == 7) {
                        pu = ru_all + pos; pd = rd_all + pos;
                    }
                    if (m == 6) {
                        vDSP_vmul(aL+pos,1, pd,1, oL+pos,1, ncf);
                        vDSP_vmul(bL+pos,1, pu,1, tL,1, ncf);
                        vDSP_vadd(oL+pos,1, tL,1, oL+pos,1, ncf);
                        vDSP_vmul(aR+pos,1, pd,1, oR+pos,1, ncf);
                        vDSP_vmul(bR+pos,1, pu,1, tR,1, ncf);
                        vDSP_vadd(oR+pos,1, tR,1, oR+pos,1, ncf);
                    } else {
                        vDSP_vmma(aL+pos,1, pd,1, bL+pos,1, pu,1, oL+pos,1, ncf);
                        vDSP_vmma(aR+pos,1, pd,1, bR+pos,1, pu,1, oR+pos,1, ncf);
                    }
                }
                if (ncf < bs) {
                    memcpy(oL + pos + ncf, bL + pos + ncf, (bs - ncf) * 4);
                    memcpy(oR + pos + ncf, bR + pos + ncf, (bs - ncf) * 4);
                }
            }
            cmp_r(mnames[m], rL, rR, oL, oR, 5120);
            free(ru_all); free(rd_all);
        }
    }
    fflush(stdout);
}
"""

(SCRATCH / "step87.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step87.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep87.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep87.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_dual_ramps.argtypes = [_fp]*16
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)
inL, inR = oracle.deinterleave(in_buf, 2)
r5L, r5R = oracle.deinterleave(ref512, 2)
r2L, r2R = oracle.deinterleave(ref256, 2)
dL, dR = oracle.deinterleave(dc_buf, 2)
d5L, d5R = oracle.deinterleave(dc512, 2)
d2L, d2R = oracle.deinterleave(dc256, 2)
lib.test_dual_ramps(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                    ptr(inL), ptr(inR), ptr(r5L), ptr(r5R), ptr(r2L), ptr(r2R),
                    ptr(dL), ptr(dR), ptr(d5L), ptr(d5R), ptr(d2L), ptr(d2R))
