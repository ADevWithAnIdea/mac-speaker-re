"""Step 42:
1. Inspect sh0[95..511] where lt=7, gt=255! Why are ALL 255 diffs one-sided?!
2. Test ALL alignments (0, 4, 8, 12, 16, 32, 48) and in-place vs out-of-place for fwd640/inv640/zvmul!
3. Test FIR Filter Length = 10 ms (N_dft = 1024, pure power-of-2!) with Mix=0%, Tukey=0!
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

static int cnt_eq(const float *a, const float *b, int n, int *max_ulp, float *mx) {
    int eq = 0; *max_ulp = 0; *mx = 0;
    for (int i = 0; i < n; i++) {
        uint32_t ua, ub; memcpy(&ua, &a[i], 4); memcpy(&ub, &b[i], 4);
        if (ua == ub) eq++;
        else {
            float d = fabsf(a[i] - b[i]); if (d > *mx) *mx = d;
            if ((ua >> 31) == (ub >> 31)) {
                int u = abs((int)ua - (int)ub);
                if (u > *max_ulp) *max_ulp = u;
            } else *max_ulp = 999999;
        }
    }
    return eq;
}

void probe_all(const float *ref0, const float *ref256, const float *blk1,
               const float *ref0_10ms, const float *blk1_10ms) {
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

    float *tmp = a64(640), *out = a64(640);
    float *hr = a64(320), *hi = a64(320), *Hr = a64(320), *Hi = a64(320);
    float *xr = a64(320), *xi = a64(320), *Xr = a64(320), *Xi = a64(320);
    float *Yr = a64(320), *Yi = a64(320), *yr = a64(320), *yi = a64(320);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};

    memcpy(tmp + 512, h95, 95*4);
    vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
    vDSP_DFT_Execute(fwd640, hr, hi, Hr, Hi);
    float inv4N = 1.0f / 2560.0f;
    vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, 320); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, 320);

    /* Inspect sh0[95..511] diffs! */
    memset(tmp, 0, 640*4); tmp[128] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
    vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
    vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1);
    Yr[0] = Xr[0]*Hr[0]; Yi[0] = Xi[0]*Hi[0];
    vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
    vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, 320);

    printf("=== Inspect sh0[95..511] diffs (first 20) ===\n");
    int c_pos_or_big = 0, c_neg_or_big = 0, c_pos_our_big = 0, c_neg_our_big = 0;
    int p = 0;
    for (int i = 95; i < 512; i++) {
        uint32_t ua, ub; memcpy(&ua, &ref0[i], 4); memcpy(&ub, &out[i], 4);
        if (ua != ub) {
            int du = (int)ua - (int)ub;
            if (ref0[i] > 0) { if (ref0[i] > out[i]) c_pos_or_big++; else c_pos_our_big++; }
            else             { if (ref0[i] < out[i]) c_neg_or_big++; else c_neg_our_big++; }
            if (p < 20) {
                printf("  i=%3d: oracle=%+.9e ours=%+.9e diff=%+.3e dU=%+d ratio=%.9f\n",
                       i, ref0[i], out[i], ref0[i]-out[i], du, ref0[i]/out[i]);
                p++;
            }
        }
    }
    printf("  sh0[95..511] summary: pos(|or|>|our|)=%d pos(|or|<|our|)=%d | neg(|or|>|our|)=%d neg(|or|<|our|)=%d\n",
           c_pos_or_big, c_pos_our_big, c_neg_or_big, c_neg_our_big);

    /* WAIT: check the ratio ref0[i]/out[i] AND check what if we test ALL alignments of yr,yi,Yr,Yi,Xr,Xi,Hr,Hi! */
    printf("\n=== Alignment sweep (floats offset 0, 1, 2, 4, 8, 12) ===\n");
    int offs[] = {0, 1, 2, 4, 8, 12};
    for (int a_out = 0; a_out < 6; a_out++) {
        for (int a_in = 0; a_in < 6; a_in++) {
            float *Yr2 = Yr + offs[a_in], *Yi2 = Yi + offs[a_in];
            float *yr2 = yr + offs[a_out], *yi2 = yi + offs[a_out];
            DSPSplitComplex Ys2={Yr2,Yi2}, ys2={yr2,yi2};
            /* blk1 */
            memset(tmp, 0, 640*4); tmp[0] = 1.0f;
            vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
            vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
            vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys2, 1, 320, 1);
            Yr2[0] = Xr[0]*Hr[0]; Yi2[0] = Xi[0]*Hi[0];
            vDSP_DFT_Execute(inv640, Yr2, Yi2, yr2, yi2);
            vDSP_ztoc(&ys2, 1, (DSPComplex *)out, 2, 320);
            int ub1; float mb1;
            int eb1 = cnt_eq(blk1, out, 512, &ub1, &mb1);

            /* sh0 */
            memset(tmp, 0, 640*4); tmp[128] = 1.0f;
            vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
            vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
            vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys2, 1, 320, 1);
            Yr2[0] = Xr[0]*Hr[0]; Yi2[0] = Xi[0]*Hi[0];
            vDSP_DFT_Execute(inv640, Yr2, Yi2, yr2, yi2);
            vDSP_ztoc(&ys2, 1, (DSPComplex *)out, 2, 320);
            int u0; float m0;
            int e0 = cnt_eq(ref0, out, 512, &u0, &m0);
            if (eb1 > 437 || e0 > 250 || (a_out==0 && a_in==0)) {
                printf("  in_off=%2d out_off=%2d | blk1=%3d(u=%d,%.2e) sh0=%3d(u=%d,%.2e)\n",
                       offs[a_in]*4, offs[a_out]*4, eb1, ub1, mb1, e0, u0, m0);
            }
        }
    }

    /* WAIT: Test DIFFERENT inv640/fwd640 in-place combinations AND FFT-of-X alignment! */
    printf("\n=== Alignment of fwd640(H) and fwd640(X) ===\n");
    for (int ah = 0; ah < 6; ah++) {
        for (int ax = 0; ax < 6; ax++) {
            float *Hr2 = Hr + offs[ah], *Hi2 = Hi + offs[ah];
            float *Xr2 = Xr + offs[ax], *Xi2 = Xi + offs[ax];
            DSPSplitComplex Hs2={Hr2,Hi2}, Xs2={Xr2,Xi2};
            memset(tmp, 0, 640*4); memcpy(tmp + 512, h95, 95*4);
            vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
            vDSP_DFT_Execute(fwd640, hr, hi, Hr2, Hi2);
            vDSP_vsmul(Hr2, 1, &inv4N, Hr2, 1, 320); vDSP_vsmul(Hi2, 1, &inv4N, Hi2, 1, 320);

            memset(tmp, 0, 640*4); tmp[0] = 1.0f;
            vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
            vDSP_DFT_Execute(fwd640, xr, xi, Xr2, Xi2);
            vDSP_zvmul(&Xs2, 1, &Hs2, 1, &Ys, 1, 320, 1);
            Yr[0] = Xr2[0]*Hr2[0]; Yi[0] = Xi2[0]*Hi2[0];
            vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
            vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, 320);
            int ub1; float mb1;
            int eb1 = cnt_eq(blk1, out, 512, &ub1, &mb1);

            memset(tmp, 0, 640*4); tmp[128] = 1.0f;
            vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
            vDSP_DFT_Execute(fwd640, xr, xi, Xr2, Xi2);
            vDSP_zvmul(&Xs2, 1, &Hs2, 1, &Ys, 1, 320, 1);
            Yr[0] = Xr2[0]*Hr2[0]; Yi[0] = Xi2[0]*Hi2[0];
            vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
            vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, 320);
            int u0; float m0;
            int e0 = cnt_eq(ref0, out, 512, &u0, &m0);
            if (eb1 > 437 || e0 > 250) {
                printf("  H_off=%2d X_off=%2d | blk1=%3d(u=%d,%.2e) sh0=%3d(u=%d,%.2e)\n",
                       offs[ah]*4, offs[ax]*4, eb1, ub1, mb1, e0, u0, m0);
            }
        }
    }

    /* PART 2: Test 10ms (Ntaps=479, N_dft=1024, pure power of 2!!) */
    printf("\n=== PART 2: 10ms FIR (Ntaps=479, N_dft=1024, pure power-of-2!) ===\n");
    int delay10 = (int)ceilf(479.0f * 10.479999542236328f / 100.0f - 0.5f);
    printf("  10ms delay=%d, oracle peak at: ", delay10);
    int pk = 0; for (int i=0; i<512; i++) if (fabsf(ref0_10ms[i]) > fabsf(ref0_10ms[pk])) pk = i;
    printf("i=%d (val=%.9f)\n", pk, ref0_10ms[pk]);

    /* Synthesize h479 with inv1k (delay=pk) */
    r512[0] = 1.0f; i512[0] = (pk & 1) ? -1.0f : 1.0f;
    for (int k = 1; k < 512; k++) {
        double ang = -2.0 * M_PI * (double)k * (double)pk / 1024.0;
        r512[k] = (float)cos(ang); i512[k] = (float)sin(ang);
    }
    vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
    vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
    vDSP_vsmul(h1k, 1, &sc1k, h1k, 1, 1024);

    /* Convolve with vDSP_DFT_zrop(1024) AND vDSP_fft_zrip(1024) AND vDSP_fft_zrop(1024)! */
    vDSP_DFT_Setup fwd1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv1k_f = vDSP_DFT_zrop_CreateSetup(fwd1k, 1024, vDSP_DFT_INVERSE);
    FFTSetup fft1k = vDSP_create_fftsetup(10, kFFTRadix2);

    float *t1k = a64(1024), *o1k = a64(1024);
    float *hr1 = a64(512), *hi1 = a64(512), *Hr1 = a64(512), *Hi1 = a64(512);
    float *xr1 = a64(512), *xi1 = a64(512), *Xr1 = a64(512), *Xi1 = a64(512);
    float *Yr1 = a64(512), *Yi1 = a64(512), *yr1 = a64(512), *yi1 = a64(512);
    DSPSplitComplex hs1={hr1,hi1}, Hs1={Hr1,Hi1}, xs1={xr1,xi1}, Xs1={Xr1,Xi1}, Ys1={Yr1,Yi1}, ys1={yr1,yi1};

    for (int nt = 479; nt <= 480; nt++) {
        float h480[480]; memcpy(h480, h1k, nt*4);
        /* Test DFT_zrop(1024) */
        memset(t1k, 0, 1024*4); memcpy(t1k + 512, h480, nt*4);
        vDSP_ctoz((const DSPComplex *)t1k, 2, &hs1, 1, 512);
        vDSP_DFT_Execute(fwd1k, hr1, hi1, Hr1, Hi1);
        float sc4k = 1.0f / 4096.0f;
        vDSP_vsmul(Hr1, 1, &sc4k, Hr1, 1, 512); vDSP_vsmul(Hi1, 1, &sc4k, Hi1, 1, 512);

        /* sh0 -> x[512] = 1.0! (hoff=512, xoff=1024-512=512!) */
        memset(t1k, 0, 1024*4); t1k[512] = 1.0f;
        vDSP_ctoz((const DSPComplex *)t1k, 2, &xs1, 1, 512);
        vDSP_DFT_Execute(fwd1k, xr1, xi1, Xr1, Xi1);
        vDSP_zvmul(&Xs1, 1, &Hs1, 1, &Ys1, 1, 512, 1);
        Yr1[0] = Xr1[0]*Hr1[0]; Yi1[0] = Xi1[0]*Hi1[0];
        vDSP_DFT_Execute(inv1k_f, Yr1, Yi1, yr1, yi1);
        vDSP_ztoc(&ys1, 1, (DSPComplex *)o1k, 2, 512);
        int u0; float m0;
        int e0 = cnt_eq(ref0_10ms, o1k, 512, &u0, &m0);

        /* blk1 -> imp at sh=384 in blk0 => t1k[384]=1.0 in blk1! Wait: sh=384 -> idx=512+384=896 in blk0, so 384 in blk1!
           Wait: for blk1 to have x[0]=1.0, imp must be at sh=0 in blk0 -> idx=512 in blk0 -> idx=0 in blk1! */
        memset(t1k, 0, 1024*4); t1k[0] = 1.0f;
        vDSP_ctoz((const DSPComplex *)t1k, 2, &xs1, 1, 512);
        vDSP_DFT_Execute(fwd1k, xr1, xi1, Xr1, Xi1);
        vDSP_zvmul(&Xs1, 1, &Hs1, 1, &Ys1, 1, 512, 1);
        Yr1[0] = Xr1[0]*Hr1[0]; Yi1[0] = Xi1[0]*Hi1[0];
        vDSP_DFT_Execute(inv1k_f, Yr1, Yi1, yr1, yi1);
        vDSP_ztoc(&ys1, 1, (DSPComplex *)o1k, 2, 512);
        int ub1; float mb1;
        int eb1 = cnt_eq(blk1_10ms, o1k, 512, &ub1, &mb1);

        printf("  10ms DFT_zrop(1024) nt=%d | sh0=%3d/512(u=%d,%.2e) blk1=%3d/512(u=%d,%.2e)\n",
               nt, e0, u0, m0, eb1, ub1, mb1);

        /* Also test vDSP_fft_zrip(1024)! */
        memset(t1k, 0, 1024*4); memcpy(t1k + 512, h480, nt*4);
        vDSP_ctoz((const DSPComplex *)t1k, 2, &Hs1, 1, 512);
        vDSP_fft_zrip(fft1k, &Hs1, 1, 10, kFFTDirection_Forward);
        vDSP_vsmul(Hr1, 1, &sc4k, Hr1, 1, 512); vDSP_vsmul(Hi1, 1, &sc4k, Hi1, 1, 512);

        memset(t1k, 0, 1024*4); t1k[512] = 1.0f;
        vDSP_ctoz((const DSPComplex *)t1k, 2, &Xs1, 1, 512);
        vDSP_fft_zrip(fft1k, &Xs1, 1, 10, kFFTDirection_Forward);
        vDSP_zvmul(&Xs1, 1, &Hs1, 1, &Ys1, 1, 512, 1);
        Yr1[0] = Xr1[0]*Hr1[0]; Yi1[0] = Xi1[0]*Hi1[0];
        vDSP_fft_zrip(fft1k, &Ys1, 1, 10, kFFTDirection_Inverse);
        vDSP_ztoc(&Ys1, 1, (DSPComplex *)o1k, 2, 512);
        e0 = cnt_eq(ref0_10ms, o1k, 512, &u0, &m0);

        memset(t1k, 0, 1024*4); t1k[0] = 1.0f;
        vDSP_ctoz((const DSPComplex *)t1k, 2, &Xs1, 1, 512);
        vDSP_fft_zrip(fft1k, &Xs1, 1, 10, kFFTDirection_Forward);
        vDSP_zvmul(&Xs1, 1, &Hs1, 1, &Ys1, 1, 512, 1);
        Yr1[0] = Xr1[0]*Hr1[0]; Yi1[0] = Xi1[0]*Hi1[0];
        vDSP_fft_zrip(fft1k, &Ys1, 1, 10, kFFTDirection_Inverse);
        vDSP_ztoc(&Ys1, 1, (DSPComplex *)o1k, 2, 512);
        eb1 = cnt_eq(blk1_10ms, o1k, 512, &ub1, &mb1);
        printf("  10ms fft_zrip(1024) nt=%d | sh0=%3d/512(u=%d,%.2e) blk1=%3d/512(u=%d,%.2e)\n",
               nt, e0, u0, m0, eb1, ub1, mb1);
    }

    fflush(stdout);
    vDSP_destroy_fftsetup(fft1k);
    vDSP_DFT_DestroySetup(inv1k_f); vDSP_DFT_DestroySetup(fwd1k);
    vDSP_DFT_DestroySetup(inv1k); vDSP_DFT_DestroySetup(inv640); vDSP_DFT_DestroySetup(fwd640);
}
"""

(SCRATCH / "step42.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step42.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep42.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep42.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.probe_all.argtypes = [_fp]*5
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 12288
def get_clean(sh, extra=None):
    ov = [("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, 0.0)] + (extra or [])
    for _ in range(5):
        imp = array.array("f", [0.0]) * (N * 2); imp[(10240 + sh) * 2] = 1.0
        L, R = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov), 2)
        if max(abs(v) for v in R[10240:11264]) == 0.0:
            return L
    raise RuntimeError("Failed")

ref0   = array.array("f", get_clean(0)[10240:10752])
ref256 = array.array("f", get_clean(256)[10240:10752])
blk1   = array.array("f", get_clean(384)[10752:11264])

L10 = get_clean(0, extra=[("XTC", 12, 10.0)])
ref0_10ms = array.array("f", L10[10240:10752])
blk1_10ms = array.array("f", L10[10752:11264])

lib.probe_all(ptr(ref0), ptr(ref256), ptr(blk1), ptr(ref0_10ms), ptr(blk1_10ms))
