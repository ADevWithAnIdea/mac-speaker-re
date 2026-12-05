"""Step 37: Test f64->f32 linear phase shift e^{-j2pik*10/1024} in 1024-pt IRFFT (zrip, zrop, zip, zop)
followed by Tukey + DC corr + N=640 vDSP_DFT_zrop against Mix=0% Tukey=0 and Tukey=0.1988!"""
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
    void *p = NULL; posix_memalign(&p, 4096, (n + 64)*4); memset(p, 0, (n + 64)*4);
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
    printf("  %-52s eq=%3d/512 corr=%+.6f rms_d=%.2e mx=%.2e\n", tag, eq, dot/sqrt(ss*sp), sqrt(sd/511), mx);
}

void test_hdirect_f64phase(const float *ref0_t0, const float *ref256_t0, const float *blk1_t0,
                           const float *ref0_tk, const float *ref256_tk, const float *blk1_tk) {
    vDSP_DFT_Setup fwd640 = vDSP_DFT_zrop_CreateSetup(NULL, 640, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv640 = vDSP_DFT_zrop_CreateSetup(fwd640, 640, vDSP_DFT_INVERSE);
    vDSP_DFT_Setup inv1k  = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    vDSP_DFT_Setup inv1kc = vDSP_DFT_zop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
    FFTSetup fset1k = vDSP_create_fftsetup(10, FFT_RADIX2);

    /* Test 6 ways to synthesize h_direct[0..94] for delay=10:
     *   0: (float)cos/sin(-2pi*k*10/1024) + fft_zrip(1024)
     *   1: (float)cos/sin(-2pi*k*10/1024) + DFT_zrop(1024)
     *   2: (float)cos/sin(-2pi*k*10/1024) + fft_zip(1024)
     *   3: (float)cos/sin(-2pi*k*10/1024) + DFT_zop(1024)
     *   4: cosf/sinf(-2pi*k*10/1024) with f64 angle cast to f32 + DFT_zrop(1024)
     *   5: f64 cos/sin + DFT_zropD(1024) -> cast to f32
     *   6: vDSP_DFT_zrop(1024) of ones, rolled by 10
     */
    const char *names[] = {
        "f64->f32 phase + fft_zrip(1024)",
        "f64->f32 phase + DFT_zrop(1024)",
        "f64->f32 phase + fft_zip(1024)",
        "f64->f32 phase + DFT_zop(1024)",
        "cosf/sinf(f32 ang) + DFT_zrop(1024)",
        "f64 DFT_zropD(1024) -> f32",
        "ones + DFT_zrop(1024) + roll10",
    };

    float alpha = 0.19882813096046448f;
    float win[95];
    double per = (double)alpha * 94.0 / 2.0;
    for (int n = 0; n < 95; n++) {
        if ((double)n < per) win[n] = (float)(0.5 * (1.0 - cos(M_PI * (double)n / per)));
        else if ((double)n > 94.0 - per) win[n] = (float)(0.5 * (1.0 - cos(M_PI * (94.0 - (double)n) / per)));
        else win[n] = 1.0f;
    }

    float *tmp = a64(640), *out = a64(640);
    float *hr = a64(320), *hi = a64(320), *Hr = a64(320), *Hi = a64(320);
    float *xr = a64(320), *xi = a64(320), *Xr = a64(320), *Xi = a64(320);
    float *Yr = a64(320), *Yi = a64(320), *yr = a64(320), *yi = a64(320);
    DSPSplitComplex hs={hr,hi}, Hs={Hr,Hi}, xs={xr,xi}, Xs={Xr,Xi}, Ys={Yr,Yi}, ys={yr,yi};
    float inv4N = 1.0f / (float)(4*640);

    for (int m = 0; m < 7; m++) {
        float h1k[1024] = {0};
        float *r512 = a64(512), *i512 = a64(512), *o512r = a64(512), *o512i = a64(512);
        r512[0] = 1.0f; i512[0] = 1.0f;
        for (int k = 1; k < 512; k++) {
            double ang = -2.0 * M_PI * (double)k * 10.0 / 1024.0;
            if (m == 4) { r512[k] = cosf((float)ang); i512[k] = sinf((float)ang); }
            else if (m == 6) { r512[k] = 1.0f; i512[k] = 0.0f; }
            else { r512[k] = (float)cos(ang); i512[k] = (float)sin(ang); }
        }
        if (m == 0) {
            DSPSplitComplex A = {r512, i512};
            vDSP_fft_zrip(fset1k, &A, 1, 10, FFT_INVERSE);
            vDSP_ztoc(&A, 1, (DSPComplex *)h1k, 2, 512);
            float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
        } else if (m == 1 || m == 4 || m == 6) {
            vDSP_DFT_Execute(inv1k, r512, i512, o512r, o512i);
            DSPSplitComplex O = {o512r, o512i};
            vDSP_ztoc(&O, 1, (DSPComplex *)h1k, 2, 512);
            float sc = 1.0f / 1024.0f; vDSP_vsmul(h1k, 1, &sc, h1k, 1, 1024);
        } else if (m == 2 || m == 3) {
            float *cr = a64(1024), *ci = a64(1024), *or_ = a64(1024), *oi_ = a64(1024);
            cr[0] = 1.0f; cr[512] = 1.0f;
            for (int k = 1; k < 512; k++) { cr[k]=r512[k]; ci[k]=i512[k]; cr[1024-k]=r512[k]; ci[1024-k]=-i512[k]; }
            if (m == 2) {
                DSPSplitComplex C = {cr, ci};
                vDSP_fft_zip(fset1k, &C, 1, 10, FFT_INVERSE);
                float sc = 1.0f / 1024.0f; vDSP_vsmul(cr, 1, &sc, h1k, 1, 1024);
            } else {
                vDSP_DFT_Execute(inv1kc, cr, ci, or_, oi_);
                float sc = 1.0f / 1024.0f; vDSP_vsmul(or_, 1, &sc, h1k, 1, 1024);
            }
            free(cr); free(ci); free(or_); free(oi_);
        } else {
            vDSP_DFT_SetupD inv1kd = vDSP_DFT_zrop_CreateSetupD(NULL, 1024, vDSP_DFT_INVERSE);
            double dr[512]={0}, di[512]={0}, dor[512], doi[512], do1k[1024];
            dr[0]=1.0; di[0]=1.0;
            for (int k=1;k<512;k++){ double ang=-2.0*M_PI*k*10.0/1024.0; dr[k]=cos(ang); di[k]=sin(ang); }
            vDSP_DFT_ExecuteD(inv1kd, dr, di, dor, doi);
            DSPDoubleSplitComplex O={dor,doi};
            vDSP_ztocD(&O, 1, (DSPDoubleComplex *)do1k, 2, 512);
            for (int i=0;i<1024;i++) h1k[i] = (float)(do1k[i] / 1024.0);
            vDSP_DFT_DestroySetupD(inv1kd);
        }
        free(r512); free(i512); free(o512r); free(o512i);

        float h95[95];
        for (int i = 0; i < 95; i++) h95[i] = (m == 6) ? h1k[(i - 10 + 1024) % 1024] : h1k[i];
        /* DC corr */
        float sum = 0.0f; for (int i=0;i<95;i++) sum += h95[i];
        float dc = (1.0f - sum) / 95.0f;
        for (int i=0;i<95;i++) h95[i] += dc;

        printf("\n[%d] %s | h95[0..4]=[%+.2e,%+.2e,%+.2e,%+.2e,%+.2e]\n",
               m, names[m], h95[0], h95[1], h95[2], h95[3], h95[4]);

        /* Run through N=640 for sh=256 and blk1_sh384 against Tukey=0.0! */
        memset(tmp, 0, 640*4); memcpy(tmp + 512, h95, 95*4);
        vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, 320);
        vDSP_DFT_Execute(fwd640, hr, hi, Hr, Hi);
        vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, 320); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, 320);

        /* blk1_sh384 (ring[0]=1) */
        memset(tmp, 0, 640*4); tmp[0] = 1.0f;
        vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
        vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
        vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
        vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
        vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, 320);
        score("  vs blk1_sh384 (Tuk=0.0)", blk1_t0, out, -1);

        /* sh=256 (ring[384]=1) */
        memset(tmp, 0, 640*4); tmp[384] = 1.0f;
        vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, 320);
        vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);
        vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, 320, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
        vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
        vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, 320);
        score("  vs sh=256 (Tuk=0.0)", ref256_t0, out, 266);
    }

    fflush(stdout);
    vDSP_destroy_fftsetup(fset1k);
    vDSP_DFT_DestroySetup(inv1kc); vDSP_DFT_DestroySetup(inv1k);
    vDSP_DFT_DestroySetup(inv640); vDSP_DFT_DestroySetup(fwd640);
}
"""
(SCRATCH / "step37.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step37.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep37.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep37.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.test_hdirect_f64phase.argtypes = [_fp]*6
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 12288
def get_clean(sh, tuk):
    ov = [("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, tuk)]
    imp = array.array("f", [0.0]) * (N * 2); imp[(10240 + sh) * 2] = 1.0
    L, R = oracle.deinterleave(oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov), 2)
    assert max(abs(v) for v in R[10240:11264]) == 0.0
    return L

ref0_t0 = array.array("f", get_clean(0, 0.0)[10240:10752])
ref256_t0 = array.array("f", get_clean(256, 0.0)[10240:10752])
blk1_t0 = array.array("f", get_clean(384, 0.0)[10752:11264])
ref0_tk = array.array("f", get_clean(0, 0.19882813096046448)[10240:10752])
ref256_tk = array.array("f", get_clean(256, 0.19882813096046448)[10240:10752])
blk1_tk = array.array("f", get_clean(384, 0.19882813096046448)[10752:11264])

lib.test_hdirect_f64phase(ptr(ref0_t0), ptr(ref256_t0), ptr(blk1_t0), ptr(ref0_tk), ptr(ref256_tk), ptr(blk1_tk))
