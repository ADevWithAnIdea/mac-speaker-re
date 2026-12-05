"""Step 26: (1) Test feeding irfft1024_f32(1.0) into N=640 convolver vs Mix=0% Tukey=0.0!
(2) Crack exact f32 crossfade g(t) (vDSP_vramp vs g += step) AND verify 0..4800 and 5120..5215!"""
import array
import ctypes
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_xtc")

c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *a64(size_t n) {
    void *p = NULL;
    posix_memalign(&p, 64, ((n * sizeof(float) + 63) & ~63ULL));
    memset(p, 0, ((n * sizeof(float) + 63) & ~63ULL));
    return (float *)p;
}

void test_hdirect_synth(const float *ref512, int sh) {
    /* Synthesize h_direct[0..94] via 1024-pt IFFT of 1.0 (zrip, zrop, zip), roll 10, DC corr,
     * then feed into 64-byte aligned N=640 vDSP_DFT_zrop (xoff=128+sh, hoff=512, roff=0)! */
    const size_t N = 640, N2 = 320;
    int target = sh + 10;
    vDSP_DFT_Setup fwd640 = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_FORWARD);
    vDSP_DFT_Setup inv640 = vDSP_DFT_zrop_CreateSetup(fwd640, N, vDSP_DFT_INVERSE);

    float *tmp = a64(N), *out = a64(N);
    float *xr = a64(N2), *xi = a64(N2), *Xr = a64(N2), *Xi = a64(N2);
    float *hr = a64(N2), *hi = a64(N2), *Hr = a64(N2), *Hi = a64(N2);
    float *Yr = a64(N2), *Yi = a64(N2), *yr = a64(N2), *yi = a64(N2);
    DSPSplitComplex xs={xr,xi}, Xs={Xr,Xi}, hs={hr,hi}, Hs={Hr,Hi}, Ys={Yr,Yi}, ys={yr,yi};

    tmp[128 + sh] = 1.0f;
    vDSP_ctoz((const DSPComplex *)tmp, 2, &xs, 1, N2);
    vDSP_DFT_Execute(fwd640, xr, xi, Xr, Xi);

    double ss = 0;
    for (int i = 0; i < 512; i++) if (i != target) ss += (double)ref512[i]*ref512[i];

    for (int api = 0; api < 4; api++) {
        /* 0=fft_zrip(1024), 1=DFT_zrop(1024), 2=fft_zip(1024), 3=exact delta[10] */
        float h1024[1024] = {0};
        if (api == 0) {
            float *r = a64(512), *im = a64(512);
            for (int k = 0; k < 512; k++) r[k] = 1.0f;
            im[0] = 1.0f;
            FFTSetup s = vDSP_create_fftsetup(10, FFT_RADIX2);
            DSPSplitComplex A = {r, im};
            vDSP_fft_zrip(s, &A, 1, 10, FFT_INVERSE);
            vDSP_ztoc(&A, 1, (DSPComplex *)h1024, 2, 512);
            float sc = 1.0f / 1024.0f; vDSP_vsmul(h1024, 1, &sc, h1024, 1, 1024);
            vDSP_destroy_fftsetup(s); free(r); free(im);
        } else if (api == 1) {
            float *r = a64(512), *im = a64(512), *or_ = a64(512), *oi_ = a64(512);
            for (int k = 0; k < 512; k++) r[k] = 1.0f;
            im[0] = 1.0f;
            vDSP_DFT_Setup inv1k = vDSP_DFT_zrop_CreateSetup(NULL, 1024, vDSP_DFT_INVERSE);
            vDSP_DFT_Execute(inv1k, r, im, or_, oi_);
            DSPSplitComplex O = {or_, oi_};
            vDSP_ztoc(&O, 1, (DSPComplex *)h1024, 2, 512);
            float sc = 1.0f / 1024.0f; vDSP_vsmul(h1024, 1, &sc, h1024, 1, 1024);
            vDSP_DFT_DestroySetup(inv1k); free(r); free(im); free(or_); free(oi_);
        } else if (api == 2) {
            /* Frequency-domain linear phase shift e^{-j2pik*10/1024} before fft_zrip! */
            float *r = a64(512), *im = a64(512);
            r[0] = 1.0f; im[0] = 1.0f;
            for (int k = 1; k < 512; k++) {
                float ang = -2.0f * (float)M_PI * (float)k * 10.0f / 1024.0f;
                r[k] = cosf(ang); im[k] = sinf(ang);
            }
            FFTSetup s = vDSP_create_fftsetup(10, FFT_RADIX2);
            DSPSplitComplex A = {r, im};
            vDSP_fft_zrip(s, &A, 1, 10, FFT_INVERSE);
            vDSP_ztoc(&A, 1, (DSPComplex *)h1024, 2, 512);
            float sc = 1.0f / 1024.0f; vDSP_vsmul(h1024, 1, &sc, h1024, 1, 1024);
            vDSP_destroy_fftsetup(s); free(r); free(im);
        } else {
            h1024[0] = 1.0f;
        }

        float h95[95];
        for (int i = 0; i < 95; i++) h95[i] = (api == 2) ? h1024[i] : h1024[(i - 10 + 1024) % 1024];
        printf("  api=%d h95[0..4]=[%+.3e, %+.3e, %+.3e, %+.3e, %+.3e] h95[10]=%.9f\n",
               api, h95[0], h95[1], h95[2], h95[3], h95[4], h95[10]);

        memset(tmp, 0, N*sizeof(float));
        memcpy(tmp + 512, h95, 95 * sizeof(float));
        vDSP_ctoz((const DSPComplex *)tmp, 2, &hs, 1, N2);
        vDSP_DFT_Execute(fwd640, hr, hi, Hr, Hi);
        float inv4N = 1.0f / (float)(4 * N);
        vDSP_vsmul(Hr, 1, &inv4N, Hr, 1, N2); vDSP_vsmul(Hi, 1, &inv4N, Hi, 1, N2);
        vDSP_zvmul(&Xs, 1, &Hs, 1, &Ys, 1, N2, 1); Yr[0]=Xr[0]*Hr[0]; Yi[0]=Xi[0]*Hi[0];
        vDSP_DFT_Execute(inv640, Yr, Yi, yr, yi);
        vDSP_ztoc(&ys, 1, (DSPComplex *)out, 2, N2);

        int eq = 0; double sp=0, dot=0; float mx=0;
        for (int i = 0; i < 512; i++) {
            uint32_t ua, ub; memcpy(&ua, &ref512[i], 4); memcpy(&ub, &out[i], 4);
            if (ua == ub) eq++;
            float d = fabsf(ref512[i] - out[i]); if (d > mx) mx = d;
            if (i != target) { sp += (double)out[i]*out[i]; dot += (double)ref512[i]*out[i]; }
        }
        printf("    -> sh=%d eq=%3d/512 mx=%.3e corr=%+.6f\n", sh, eq, mx, dot/sqrt(ss*sp));
    }
    fflush(stdout);
    vDSP_DFT_DestroySetup(inv640); vDSP_DFT_DestroySetup(fwd640);
    free(tmp); free(out); free(xr); free(xi); free(Xr); free(Xi);
    free(hr); free(hi); free(Hr); free(Hi); free(Yr); free(Yi); free(yr); free(yi);
}

void test_vramp_drift(void) {
    /* Check g(t) drift across 10 blocks of 512 with f32 step = 1.0f/4800.0f! */
    float step = 1.0f / 4800.0f;
    /* Method 1: scalar g += step */
    float g1 = 0.0f;
    for (int t = 0; t <= 4800; t++) {
        if (t == 512 || t == 1024 || t == 2401 || t == 4608 || t == 4799 || t == 4800) {
            printf("  scalar g+=step t=%4d: g=%.9f err=%+.3e\n", t, g1, (double)g1 - (double)t/4800.0);
        }
        g1 += step;
    }
    /* Method 2: vDSP_vramp per block of 512, updating start = start + 512*step (or ramp[511] + step) */
    float g2 = 0.0f;
    float buf[512];
    for (int blk = 0; blk < 10; blk++) {
        float st = g2;
        vDSP_vramp(&st, &step, buf, 1, 512);
        for (int k = 0; k < 512; k++) {
            int t = blk * 512 + k;
            if (t == 512 || t == 1024 || t == 2401 || t == 4608 || t == 4799 || t == 4800) {
                printf("  vramp(last+st) t=%4d: g=%.9f err=%+.3e\n", t, buf[k], (double)buf[k] - (double)t/4800.0);
            }
        }
        g2 = buf[511] + step;
    }
    /* Method 3: g_rem = 1.0f - g vs g_down -= step! */
    float g3 = 0.0f;
    for (int blk = 0; blk < 10; blk++) {
        float st = g3;
        vDSP_vramp(&st, &step, buf, 1, 512);
        for (int k = 0; k < 512; k++) {
            int t = blk * 512 + k;
            if (t == 4608 || t == 4799 || t == 4800) {
                printf("  vramp(st+=512) t=%4d: g=%.9f err=%+.3e\n", t, buf[k], (double)buf[k] - (double)t/4800.0);
            }
        }
        g3 += 512.0f * step;
    }
    fflush(stdout);
}
"""
(SCRATCH / "step26.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step26.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep26.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep26.dylib"))
lib.test_hdirect_synth.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]

N = 12288
ov = [("XTC", 18, 0.0), ("XTC", 20, 0.0), ("XTC", 13, 0.0)]
for sh in [0, 256]:
    imp = array.array("f", [0.0]) * (N * 2); imp[(10240 + sh) * 2] = 1.0
    o = oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=ov)
    L, _ = oracle.deinterleave(o, 2)
    ref = array.array("f", L[10240:10240+512])
    print(f"=== h_direct synth test sh={sh} ===")
    lib.test_hdirect_synth((ctypes.c_float * 512).from_buffer(ref), sh)

print("\n=== Crossfade ramp f32 drift check ===")
lib.test_vramp_drift()
