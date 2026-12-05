"""Step 83:
1. Verify bs=256 STEADY STATE system_sounds (10240..end = 1,205,788 floats) for 0 ULP (memcmp == 0)!!
2. Test remaining vDSP blend & ramp variants (vDSP_vsub+vma, vDSP_vsbm, vDSP_vramp(512) with reset/chunking,
   and K=64/128/float-index/cosine-ramp?) on CF1 & CF2!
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

c_code = (SCRATCH / "step80.c").read_text().split("static void run_conv_stream")[0] + r"""
void test_bs256_ss(
    const float *W11r, const float *W11i, const float *W12r, const float *W12i,
    const float *inL, const float *inR, const float *refL, const float *refR,
    int n_frames, int bs
) {
    float hS[95], hC[95];
    synth_0ulp(W11r,W11i,W12r,W12i, 9000,4, 800,4, 0.19882813096046448f, 10.479999542236328f, 50.0f, 48000.0f, hS, hC);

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
    float *oL=(float*)malloc(n_frames*4), *oR=(float*)malloc(n_frames*4);
    int pos = 0;
    while (pos < n_frames) {
        int n = (n_frames - pos >= bs) ? bs : (n_frames - pos);
        int keep = 640 - n, roff = 512 - n;
        memmove(rL,rL+n,keep*4); memcpy(rL+keep,inL+pos,n*4);
        memmove(rR,rR+n,keep*4); memcpy(rR+keep,inR+pos,n*4);
        vDSP_ctoz((const DSPComplex*)rL,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,XLr,XLi);
        vDSP_ctoz((const DSPComplex*)rR,2,&xs,1,320); vDSP_DFT_Execute(fwd,xr,xi,XRr,XRi);
        vDSP_zvmul(&XL,1,&HS,1,&Y,1,320,1); Yr[0]=XLr[0]*HSr[0]; Yi[0]=XLi[0]*HSi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o1,2,320);
        vDSP_zvmul(&XR,1,&HC,1,&Y,1,320,1); Yr[0]=XRr[0]*HCr[0]; Yi[0]=XRi[0]*HCi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o2,2,320);
        vDSP_vadd(o1+roff,1,o2+roff,1,oL+pos,1,n);
        vDSP_zvmul(&XR,1,&HS,1,&Y,1,320,1); Yr[0]=XRr[0]*HSr[0]; Yi[0]=XRi[0]*HSi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o1,2,320);
        vDSP_zvmul(&XL,1,&HC,1,&Y,1,320,1); Yr[0]=XLr[0]*HCr[0]; Yi[0]=XLi[0]*HCi[0]; vDSP_DFT_Execute(inv,Yr,Yi,yr,yi); vDSP_ztoc(&ys,1,(DSPComplex*)o2,2,320);
        vDSP_vadd(o1+roff,1,o2+roff,1,oR+pos,1,n);
        pos += n;
    }

    int diffs=0, mu=0, tot=(n_frames-10240)*2; float mx=0; double ss=0,sn=0;
    for (int i=10240; i<n_frames; i++) {
        const float r[2]={refL[i],refR[i]}, p[2]={oL[i],oR[i]};
        for (int c=0;c<2;c++) {
            double d=(double)r[c]-(double)p[c]; ss+=(double)r[c]*r[c]; sn+=d*d;
            uint32_t ua,ub; memcpy(&ua,&r[c],4); memcpy(&ub,&p[c],4);
            if(ua!=ub){ diffs++; float fd=fabsf(r[c]-p[c]); if(fd>mx)mx=fd; if((ua>>31)==(ub>>31)){int u=abs((int)ua-(int)ub); if(u>mu)mu=u;} }
        }
    }
    double snr = (sn>0) ? 10.0*log10(ss/sn) : 999.0;
    printf("  bs=%3d STEADY-STATE [10240..end] (%d floats): diffs=%d/%d max_ulp=%d max_abs=%.2e SNR=%.2f dB\n",
           bs, tot, diffs, tot, mu, mx, snr);
    free(oL); free(oR); free(rL); free(rR);
    free(tmp);free(xr);free(xi);free(XLr);free(XLi);free(XRr);free(XRi);
    free(Yr);free(Yi);free(yr);free(yi);free(o1);free(o2);free(HSr);free(HSi);free(HCr);free(HCi);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
    fflush(stdout);
}
"""

(SCRATCH / "step83.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-ffp-contract=off", "-fPIC", "-shared", str(SCRATCH / "step83.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep83.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep83.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_bs256_ss.argtypes = [_fp]*8 + [ctypes.c_int, ctypes.c_int]
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

in_buf = oracle.read_f32("/Users/user/gravity/audio_investigation/stage_analysis/captures/system_sounds_v100_Poff/03_Tone1.f32")
inL, inR = oracle.deinterleave(in_buf, 2)
n_frames = len(inL)

for bs in [512, 256, 128, 64]:
    ref_buf = oracle.run_box("XTC", in_buf, in_ch=2, block_size=bs)
    refL, refR = oracle.deinterleave(ref_buf, 2)
    lib.test_bs256_ss(ptr(W11r), ptr(W11i), ptr(W12r), ptr(W12i),
                      ptr(inL), ptr(inR), ptr(refL), ptr(refR), n_frames, bs)
