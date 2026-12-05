"""Step 34: Nobel-level litmus test using sh=384 Block 1 (ring = [1, 0, ..., 0] -> exact X[k]=2.0, ZERO e_X and ZERO e_mul!)"""
import array
import ctypes
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")

N = 12288
def get_clean(sh, tuk=0.19882813096046448):
    ov = [("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, tuk)]
    for _ in range(5):
        imp = array.array("f", [0.0]) * (N * 2); imp[(10240 + sh) * 2] = 1.0
        o = oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov)
        L, R = oracle.deinterleave(o, 2)
        if max(abs(v) for v in R[10240:11264]) == 0.0:
            return L
    raise RuntimeError("failed clean")

L0   = get_clean(0, 0.19882813096046448)
L256 = get_clean(256, 0.19882813096046448)
L384 = get_clean(384, 0.19882813096046448)

blk0_sh0   = array.array("f", L0[10240:10752])
blk0_sh256 = array.array("f", L256[10240:10752])
blk0_sh384 = array.array("f", L384[10240:10752])
blk1_sh384 = array.array("f", L384[10752:11264])

print("=== Inspect sh=384 Block 1 (10752..11263): ring=[1, 0, ..., 0] ===")
print(f"  max|blk1_sh384| = {max(abs(v) for v in blk1_sh384):.3e}, rms = {math.sqrt(sum(v*v for v in blk1_sh384)/512):.3e}")
print("  blk1_sh384[0..15]:", [f"{v:+.3e}" for v in blk1_sh384[:16]])
print("  blk1_sh384[380..400]:", [f"{v:+.3e}" for v in blk1_sh384[380:400]])
# Note: in sh=384 Block 1, ring=[1, 0, ..., 0] (impulse at ring[0]!).
# With hoff=512, h[0..94] is at 512..606 -> conv puts h[0..94] at out[512..606]!
# Wait: roff=0 reads out[0..511] (which is lags 128..639 of h -> ALL ZERO mathematically!)!
# Let's check WHERE the peak (if any) is in blk0_sh384 and blk1_sh384!
pk0 = max(range(512), key=lambda i: abs(blk0_sh384[i]))
pk1 = max(range(512), key=lambda i: abs(blk1_sh384[i]))
print(f"  blk0_sh384 peak at {pk0}: {blk0_sh384[pk0]:+.9f}")
print(f"  blk1_sh384 peak at {pk1}: {blk1_sh384[pk1]:+.9e}")

# Wait: what about sh = 505 (505 + 10 = 515 -> peak lands at blk1[3]!!)?!
L505 = get_clean(505, 0.19882813096046448)
blk1_sh505 = array.array("f", L505[10752:11264])
pk505 = max(range(512), key=lambda i: abs(blk1_sh505[i]))
print(f"  sh=505 Block 1 peak at {pk505}: {blk1_sh505[pk505]:+.9f} (impulse at ring[505-384 = 121]!)")

# Now stitch all 640 samples of h_circ (using blk0_sh0 for 0..511 and blk1_sh384 for 128..639!)
# Wait: in blk1_sh384, ring[0]=1, h at 512..606 -> circular conv puts out[0..511] = h_circ[128..639]!!
# Check overlap [128..511] between blk0_sh0[128..511] and blk1_sh384[0..383]!!
ov_corr_dot = sum(blk0_sh0[128+i]*blk1_sh384[i] for i in range(384))
ov_n0 = math.sqrt(sum(blk0_sh0[128+i]**2 for i in range(384)))
ov_n1 = math.sqrt(sum(blk1_sh384[i]**2 for i in range(384)))
print(f"\nOverlap check blk0_sh0[128..511] vs blk1_sh384[0..383]: corr={ov_corr_dot/(ov_n0*ov_n1):+.5f}, rms0={ov_n0/math.sqrt(384):.2e}, rms1={ov_n1/math.sqrt(384):.2e}")

# Now test in C:
# (A) Compare blk1_sh384 DIRECTLY against INV_640(2.0 * FWD_640(delta[522])/(4*640))! (ZERO e_X, ZERO e_mul!)
# (B) Solve H_exact from all 640 stitched samples [blk0_sh0[0..127] | blk1_sh384[0..511]] and test on blk0_sh256 and blk1_sh505!
c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *a64(size_t n) {
    void *p = NULL;
    posix_memalign(&p, 4096, (n + 64) * sizeof(float));
    memset(p, 0, (n + 64) * sizeof(float));
    return (float *)p;
}

static void score(const char *tag, const float *ref, const float *pred, int skip) {
    int eq = 0; double ss=0, sp=0, dot=0, sd=0; float mx=0;
    for (int i = 0; i < 512; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref[i], 4); memcpy(&ub, &pred[i], 4);
        if (ua == ub) eq++;
        if (i == skip) continue;
        float d = fabsf(ref[i] - pred[i]); if (d > mx) mx = d;
        ss += (double)ref[i]*ref[i]; sp += (double)pred[i]*pred[i];
        dot += (double)ref[i]*pred[i]; sd += (double)d*d;
    }
    printf("  %-50s eq=%3d/512 corr=%+.6f rms_r=%.2e rms_p=%.2e rms_d=%.2e\n",
           tag, eq, dot/sqrt(ss*sp), sqrt(ss/511), sqrt(sp/511), sqrt(sd/511));
}

void test_sh384_litmus(const float *blk0_sh0, const float *blk0_sh256, const float *blk1_sh384, const float *blk1_sh505) {
    const size_t N = 640, N2 = 320;
    vDSP_DFT_Setup fwd = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(fwd, N, vDSP_DFT_INVERSE);
    float inv4N = 1.0f / (float)(4*N);

    float *tmp = a64(N), *out = a64(N);
    float *xr = a64(N2), *xi = a64(N2), *Xr = a64(N2), *Xi = a64(N2);
    float *hr = a64(N2), *hi = a64(N2), *Hr = a64(N2), *Hi = a64(N2);
    float *Yr = a64(N2), *Yi = a64(N2), *yr = a64(N2), *yi = a64(N2);
    DSPSplitComplex xs={xr,xi}, Xs={Xr,Xi}, hs={hr,hi}, Hs={Hr,Hi}, Ys={Yr,Yi}, ys={yr,yi};

    /* (A) Test blk1_sh384 directly (ring[0] = 1.0 -> X[k] = 2.0 exact!) */
    printf("\n=== (A) sh=384 Block 1 (ring[0]=1 -> X[k]=2.0 exact, ZERO e_X!) ===\n");
    /* Try ALL alignment combos (0 vs 16B) and sc=0 (H/4N) vs sc=3 (out/4N) vs sc=2 (Y/4N) on blk1_sh384! */
    for (int sc = 0; sc < 4; sc++) {
        memset(tmp, 0, N*4); tmp[522] = (sc == 1) ? inv4N : 1.0f;
        vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
        vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
        if (sc == 0) { vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2); }

        memset(tmp, 0, N*4); tmp[0] = 1.0f;
        vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
        vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);

        vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
        if (sc == 2) { vDSP_vsmul(Yr, 1, &inv4N, Yr, 1, N2); vDSP_vsmul(Yi, 1, &inv4N, Yi, 1, N2); }
        vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
        vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
        if (sc == 3) vDSP_vsmul(out, 1, &inv4N, out, 1, 512);
        char tag[64]; snprintf(tag, sizeof(tag), "blk1_sh384 delta[522] sc=%d (64B)", sc);
        score(tag, blk1_sh384, out, -1);
    }

    /* Check if blk1_sh384 matches hoff=0 (tmp[10]=1, roff=128)!! */
    memset(tmp, 0, N*4); tmp[10] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);
    memset(tmp, 0, N*4); tmp[0] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    score("blk1_sh384 hoff=0 roff=128 sc=0 (64B)", blk1_sh384, out + 128, -1);

    /* (B) Reconstruct full 640-sample h_circ = [blk0_sh0[0..127] | blk1_sh384[0..511]] (shifted by +512 mod 640)!
     * Wait: when ring[0]=1 and hoff=512, out[0..511] = h_full[128..639], wait:
     *   h_full[512 + k] = h[k] for k=0..94, so out[n] = h_full[(n + 0) % 640] -> out[0..511] IS h_full[0..511]!!
     *   HOLD ON! CHECK THAT!
     *   ring[0] = 1 -> circular conv with h_full puts h_full[m] at out[m]!!
     *   So for ring[0]=1:
     *     out[0..511] = h_full[0..511] (which is ZEROS in h_full, since h[0..94] is at 512..606!)
     *     out[512..639] = h_full[512..639] (which is h[0..94] + zeros(33), NOT output in roff=0!)
     *   AND for sh=0 (ring[128]=1):
     *     out[0..511] = h_full[(m - 128) % 640] -> out[0..127] = h_full[512..639] (h[0..94]!), out[128..511] = h_full[0..383]!
     *   So h_full[0..639] = [blk1_sh384[0..511] | blk0_sh0[0..127]] !!
     */
    printf("\n=== (B) Reconstruct H_exact from full 640-sample [blk1_sh384 | blk0_sh0[0..127]] ===\n");
    memcpy(tmp, blk1_sh384, 512 * 4);
    memcpy(tmp + 512, blk0_sh0, 128 * 4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);

    /* Test this H_exact on sh=256 (ring[384]=1) and sh=505 Block 1 (ring[121]=1)!! */
    memset(tmp, 0, N*4); tmp[128 + 256] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    score("H_exact -> sh=256 (ring[384]=1)", blk0_sh256, out, 266);

    memset(tmp, 0, N*4); tmp[121] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd, xr, xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    score("H_exact -> sh=505 blk1 (ring[121]=1)", blk1_sh505, out, 3);

    /* Also test exact delta[522] -> sh=505 blk1 (ring[121]=1)! */
    memset(tmp, 0, N*4); tmp[522] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
    vDSP_DFT_Execute(fwd, hr, hi, Hr, Hi);
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);
    score("delta[522] -> sh=505 blk1 (ring[121]=1)", blk1_sh505, out, 3);

    fflush(stdout);
    vDSP_DFT_DestroySetup(inv); vDSP_DFT_DestroySetup(fwd);
}
"""
(SCRATCH / "step34.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step34.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep34.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep34.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_sh384_litmus.argtypes = [_fp]*4
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)
lib.test_sh384_litmus(ptr(blk0_sh0), ptr(blk0_sh256), ptr(blk1_sh384), ptr(blk1_sh505))
