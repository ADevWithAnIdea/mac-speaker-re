"""Step 28: (1) Crack exact 0-ULP crossfade blend primitive (vDSP_vgen, vDSP_vmma, etc.);
(2) Test vDSP_zvmmaa/zvma/zvcmul on N=640 convolver and inspect t=5 diff in crossfade."""
import array
import ctypes
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")

c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void cmp(const char *name, const float *ref, const float *pred, int n) {
    int diffs = 0, max_ulp = 0, first_i = -1;
    float mx = 0;
    for (int i = 0; i < n; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &pred[i], 4);
        if (ua != ub) {
            diffs++;
            if (first_i < 0) first_i = i;
            if ((ua >> 31) == (ub >> 31)) {
                int u = abs((int)ua - (int)ub);
                if (u > max_ulp) max_ulp = u;
            }
            float d = fabsf(ref[i] - pred[i]); if (d > mx) mx = d;
        }
    }
    printf("  %-44s diffs=%4d/%d max_ulp=%4d max_abs=%.3e first=%d\n", name, diffs, n, max_ulp, mx, first_i);
}

void test_cf2(const float *ycf, const float *yold, const float *ynew) {
    float ru[4801], rd[4801], pred[4801], t1[4801], t2[4801];
    float z = 0.0f, one = 1.0f, step = 1.0f / 4800.0f;

    /* Check vDSP_vgen(0, 1, 4801) with 1-g! */
    vDSP_vgen(&z, &one, ru, 1, 4801);
    for (int i = 0; i < 4801; i++) rd[i] = 1.0f - ru[i];
    printf("  vgen[4608]=%.9f vgen[4800]=%.9f\n", ru[4608], ru[4800]);
    vDSP_vmul(yold, 1, rd, 1, t1, 1, 4800);
    vDSP_vmul(ynew, 1, ru, 1, t2, 1, 4800);
    vDSP_vadd(t1, 1, t2, 1, pred, 1, 4800);
    cmp("vgen(4801) (1-g)*old + g*new", ycf, pred, 4800);

    /* vDSP_vmma(old, rd, new, ru, pred) */
    vDSP_vmma(yold, 1, rd, 1, ynew, 1, ru, 1, pred, 1, 4800);
    cmp("vgen(4801) vDSP_vmma", ycf, pred, 4800);

    /* vDSP_vramp(0, 1/4800, 4801) + vDSP_vmma */
    vDSP_vramp(&z, &step, ru, 1, 4801);
    for (int i = 0; i < 4801; i++) rd[i] = 1.0f - ru[i];
    printf("  vramp[4608]=%.9f vramp[4800]=%.9f\n", ru[4608], ru[4800]);
    vDSP_vmma(yold, 1, rd, 1, ynew, 1, ru, 1, pred, 1, 4800);
    cmp("vramp(4801) vDSP_vmma", ycf, pred, 4800);

    /* Check vDSP_vramp(0, 1/4800, 4800) with vDSP_vsub(ynew, yold) + vDSP_vma! */
    vDSP_vsub(yold, 1, ynew, 1, t1, 1, 4800); /* t1 = new - old */
    vDSP_vma(t1, 1, ru, 1, yold, 1, pred, 1, 4800);
    cmp("vramp(4801) old + g*(new - old) vma", ycf, pred, 4800);

    /* Check vDSP_vgen(0, 1, 4800) — length 4800 instead of 4801 (step = 1/4799)! */
    vDSP_vgen(&z, &one, ru, 1, 4800);
    for (int i = 0; i < 4800; i++) rd[i] = 1.0f - ru[i];
    vDSP_vmma(yold, 1, rd, 1, ynew, 1, ru, 1, pred, 1, 4800);
    cmp("vgen(4800, step=1/4799) vmma", ycf, pred, 4800);

    /* Inspect exact values around t=0..15 and t=4795..4800 for vramp(4801) */
    vDSP_vramp(&z, &step, ru, 1, 4801);
    for (int i = 0; i < 4801; i++) rd[i] = 1.0f - ru[i];
    vDSP_vmma(yold, 1, rd, 1, ynew, 1, ru, 1, pred, 1, 4801);
    printf("\n  Sample-by-sample t=0..12 and 4795..4800 (vramp vmma):\n");
    int idx[] = {0,1,2,3,4,5,6,7,8,9,10,11,12,4795,4796,4797,4798,4799,4800};
    for (int j = 0; j < 19; j++) {
        int t = idx[j];
        uint32_t ua, ub; memcpy(&ua, &ycf[t], 4); memcpy(&ub, &pred[t], 4);
        printf("    t=%4d: ycf=%+.8f pred=%+.8f diff=%+.2e ulp=%d (old=%+.6f new=%+.6f)\n",
               t, ycf[t], pred[t], ycf[t]-pred[t], (int)ua-(int)ub, yold[t], ynew[t]);
    }

    /* Check how many diffs are <= 1 ULP, <= 2 ULP, <= 4 ULP! */
    int u0=0, u1=0, u2=0, u4=0, ubig=0;
    for (int i = 0; i < 4800; i++) {
        uint32_t ua, ub; memcpy(&ua, &ycf[i], 4); memcpy(&ub, &pred[i], 4);
        int u = ((ua>>31)==(ub>>31)) ? abs((int)ua-(int)ub) : 999999;
        if (u == 0) u0++; else if (u == 1) u1++; else if (u <= 2) u2++; else if (u <= 4) u4++; else ubig++;
    }
    printf("  ULP hist (0..4799): 0ulp=%d, 1ulp=%d, 2ulp=%d, 3-4ulp=%d, >4ulp=%d\n", u0, u1, u2, u4, ubig);

    /* WAIT: check if g is constant per 1-sample? No, check ycf[t] - yold[t] at t=0..9!
     * At t=0..9, y_old and y_new are from Oracle's own runs, WHICH HAVE DIFFERENT 5e-9 DFT ROUNDOFF
     * (because y_old and y_new were run at pos=10240 with 10240 zeros prepended!).
     * Check if those 121 diffs in Block 0 are JUST 1-ULP from y_old's 1.85e-7 h_old mismatch!
     */
    fflush(stdout);
}

void test_zvmmaa_640(const float *ref512, int sh) {
    const size_t N = 640, N2 = 320;
    int target = sh + 10;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);
    void *p;
    float *tmp, *out, *xr, *xi, *Xr, *Xi, *hr, *hi, *Hr, *Hi, *Yr, *Yi, *yr, *yi, *zr, *zi;
    #define A64(v, sz) posix_memalign(&p, 64, ((sz)*4+63)&~63); memset(p,0,((sz)*4+63)&~63); v=(float*)p
    A64(tmp, N); A64(out, N);
    A64(xr, N2); A64(xi, N2); A64(Xr, N2); A64(Xi, N2);
    A64(hr, N2); A64(hi, N2); A64(Hr, N2); A64(Hi, N2);
    A64(Yr, N2); A64(Yi, N2); A64(yr, N2); A64(yi, N2);
    A64(zr, N2); A64(zi, N2);

    tmp[128 + sh] = 1.0f;
    DSPSplitComplex xs={xr,xi}, Xs={Xr,Xi}, hs={hr,hi}, Hs={Hr,Hi}, Ys={Yr,Yi}, ys={yr,yi}, Zs={zr,zi};
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);

    memset(tmp, 0, N*4); tmp[522] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    float inv4N = 1.0f / (float)(4*N);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);

    /* Test vDSP_zvmmaa(X, H, Z, Z, Y) */
    vDSP_zvmmaa(&Xs, 1, &Hs, 1, &Zs, 1, &Zs, 1, &Zs, 1, &Ys, 1, N2);
    Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    double ss=0, sp=0, dot=0; int eq=0;
    for (int i=0;i<512;i++){
        uint32_t ua,ub; memcpy(&ua,&ref512[i],4); memcpy(&ub,&out[i],4); if(ua==ub) eq++;
        if(i!=target){ ss+=ref512[i]*ref512[i]; sp+=out[i]*out[i]; dot+=ref512[i]*out[i]; }
    }
    printf("  zvmmaa sh=%d: eq=%d/512 corr=%+.6f\n", sh, eq, dot/sqrt(ss*sp));

    /* Test vDSP_zvcmul(H, X, Y) */
    vDSP_zvcmul(&Hs, 1, &Xs, 1, &Ys, 1, N2);
    /* Wait: zvcmul does conj(A)*B? Check! */
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}
"""
(SCRATCH / "step28.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step28.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep28.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep28.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_cf2.argtypes = [_fp, _fp, _fp]
lib.test_zvmmaa_640.argtypes = [_fp, ctypes.c_int]

ycf = oracle.read_f32(SCRATCH / "cf_ycf.f32")
yold = oracle.read_f32(SCRATCH / "cf_yold.f32")
ynew = oracle.read_f32(SCRATCH / "cf_ynew.f32")
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)
print("=== Step 28: Crossfade blend exactness ===")
lib.test_cf2(ptr(ycf), ptr(yold), ptr(ynew))

N = 12288
ov = [("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, 0.0)]
for sh in [0, 256]:
    imp = array.array("f", [0.0]) * (N * 2); imp[(10240 + sh) * 2] = 1.0
    o = oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov)
    L, _ = oracle.deinterleave(o, 2)
    ref = array.array("f", L[10240:10240+512])
    lib.test_zvmmaa_640(ptr(ref), sh)
