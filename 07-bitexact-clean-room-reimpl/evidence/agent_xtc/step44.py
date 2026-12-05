"""Step 44:
1. Check sh0 at blk=20 (10240), blk=21 (10752), blk=22 (11264), blk=30 (15360), blk=40 (20480)!
   Why did blk=20 have a linear ramp from 0 to +1.5 ULP across i=0..511?!
2. Probe Mix=0% at multiple group delays (gd=0%, 10%, 10.48%, 20%, 30%, 50%) at 2ms to see the exact 3.81e-6 pattern!
"""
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

static float *a64(size_t n) {
    void *p = NULL; posix_memalign(&p, 4096, (n + 128)*4); memset(p, 0, (n + 128)*4);
    return (float *)p;
}

void check_blocks(const float *ref_b20, const float *ref_b21, const float *ref_b22, const float *ref_b30,
                  const float *b21_tail, const float *b31_tail) {
    vDSP_DFT_Setup fwd640 = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv640 = vDSP_DFT_zrop_CreateSetup(fwd640, 640, vDSP_DFT_INVERSE);
    vDSP_DFT_Setup inv1k  = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);

    float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
    float h1k[1024] = {0}, h95[95] = {0};
    r512[0] = 1.0f; i512[0] = 1.0f;
    for (int k = 1; k < 512; k++) {
        double ang = -2.0 * M_PI * (double)k * 10.0 / 1024.0;
        r512[k] = (float)cos(ang); i512[k] = (float)sin(ang);
    }
    vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
    DSPSplitComplex O = {o512r, o512i}; vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
    float sc1k = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc1k, h1k, 1, 1024);
    memcpy(h95, h1k, 95*4);

    float *tmp = a64(640), *out = a64(640), *out_b1 = a64(640);
    float *hr = a64(320), *hi = a64(320), *Hr = a64(320), *Hi = a64(320);
    float *xr = a64(320), *xi = a64(320), *Xr = a64(320), *Xi = a64(320);
    float *Yr = a64(320), *Yi = a64(320), *yr = a64(320), *yi = a64(320);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};
    float inv4N = 1.0f / 2560.0f;

    memcpy(tmp + 512, h95, 95*4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
    vDSP_DFT_Execute(fwd640, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, 320); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, 320);

    /* sh0 -> x[128]=1 */
    memset(tmp, 0, 640*4); tmp[128] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
    vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1);
    Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, 320);

    /* blk1 -> x[0]=1 */
    memset(tmp, 0, 640*4); tmp[0] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
    vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1);
    Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out_b1, 2, 320);

    const float *refs[4] = {ref_b20, ref_b21, ref_b22, ref_b30};
    const char *lbls[4] = {"blk20 (10240)", "blk21 (10752)", "blk22 (11264)", "blk30 (15360)"};
    for (int r = 0; r < 4; r++) {
        int eq=0, gt=0, lt=0, mu=0; float mx=0;
        for (int i=0;i<512;i++){
            uint32_t ua, ub; memcpy(&ua,&refs[r][i],4); memcpy(&ub,&out[i],4);
            if(ua==ub) eq++;
            else {
                float d=fabsf(refs[r][i]-out[i]); if(d>mx) mx=d;
                int u=abs((int)ua-(int)ub); if(u>mu) mu=u;
                if((ua&0x7fffffff)>(ub&0x7fffffff)) gt++; else lt++;
            }
        }
        printf("  sh0 @ %-14s vs ours: eq=%3d/512 gt=%3d lt=%3d max_u=%d max_abs=%.2e\n", lbls[r], eq, gt, lt, mu, mx);
    }
    /* Compare blk20 vs blk30 directly! */
    int eq20_30 = 0; for(int i=0;i<512;i++){ uint32_t a,b; memcpy(&a,&ref_b20[i],4); memcpy(&b,&ref_b30[i],4); if(a==b) eq20_30++; }
    int eq21_30 = 0; for(int i=0;i<512;i++){ uint32_t a,b; memcpy(&a,&ref_b21[i],4); memcpy(&b,&ref_b30[i],4); if(a==b) eq21_30++; }
    int eq22_30 = 0; for(int i=0;i<512;i++){ uint32_t a,b; memcpy(&a,&ref_b22[i],4); memcpy(&b,&ref_b30[i],4); if(a==b) eq22_30++; }
    printf("  Oracle self-check: blk20==blk30: %d/512, blk21==blk30: %d/512, blk22==blk30: %d/512\n", eq20_30, eq21_30, eq22_30);

    /* Compare tail at blk21 vs blk31 vs ours */
    for (int t = 0; t < 2; t++) {
        const float *ref = t ? b31_tail : b21_tail;
        int eq=0, gt=0, lt=0, mu=0; float mx=0;
        for (int i=0;i<512;i++){
            uint32_t ua, ub; memcpy(&ua,&ref[i],4); memcpy(&ub,&out_b1[i],4);
            if(ua==ub) eq++;
            else {
                float d=fabsf(ref[i]-out_b1[i]); if(d>mx) mx=d;
                int u=abs((int)ua-(int)ub); if(u>mu) mu=u;
                if((ua&0x7fffffff)>(ub&0x7fffffff)) gt++; else lt++;
            }
        }
        printf("  tail @ blk%d vs ours: eq=%3d/512 gt=%3d lt=%3d max_u=%d max_abs=%.2e\n", t?31:21, eq, gt, lt, mu, mx);
    }

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv1k); vDSP_DFT_DestroySetup(inv640); vDSP_DFT_DestroySetup(fwd640);
}
"""

(SCRATCH / "step44.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step44.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep44.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep44.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.check_blocks.argtypes = [_fp]*6
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 20480
def get_clean(pos, extra=None):
    ov = [("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, 0.0)] + (extra or [])
    for _ in range(5):
        imp = array.array("f", [0.0]) * (N * 2); imp[pos * 2] = 1.0
        L, R = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov), 2)
        if max(abs(v) for v in R[pos:pos+512]) == 0.0:
            return L
    raise RuntimeError("Failed")

ref_b20 = array.array("f", get_clean(20*512)[20*512:21*512])
ref_b21 = array.array("f", get_clean(21*512)[21*512:22*512])
ref_b22 = array.array("f", get_clean(22*512)[22*512:23*512])
ref_b30 = array.array("f", get_clean(30*512)[30*512:31*512])
b21_tail = array.array("f", get_clean(20*512 + 384)[21*512:22*512])
b31_tail = array.array("f", get_clean(30*512 + 384)[31*512:32*512])

lib.check_blocks(ptr(ref_b20), ptr(ref_b21), ptr(ref_b22), ptr(ref_b30), ptr(b21_tail), ptr(b31_tail))

print("\n=== Probe Mix=0% at various Group Delays (2ms, blk30) ===")
for gd in [0.0, 5.0, 10.479999542236328, 20.0, 30.0, 40.0, 50.0]:
    L = get_clean(30*512, extra=[("XTC", 14, gd)])
    seg = L[30*512:30*512+95]
    pk = max(range(95), key=lambda i: abs(seg[i]))
    m1 = seg[pk-1] if pk > 0 else 0.0
    p1 = seg[pk+1] if pk < 94 else 0.0
    print(f"  gd={gd:6.2f}% -> pk={pk:2d} val={seg[pk]:.9f} h[pk-1]={m1:+.3e} h[pk+1]={p1:+.3e}")
