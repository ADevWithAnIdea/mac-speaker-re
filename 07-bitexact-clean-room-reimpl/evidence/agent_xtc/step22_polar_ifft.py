"""Step 22: Test f32 polar->rect + vDSP 1024-pt IFFT (zrip, zrop, zip, zop) on Stage A and Stage D!"""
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

c_code = r"""
#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static float *a64(size_t n) {
    void *p = NULL;
    posix_memalign(&p, 64, ((n * sizeof(float) + 63) & ~63ULL));
    memset(p, 0, ((n * sizeof(float) + 63) & ~63ULL));
    return (float *)p;
}

void synth_stageA(const float *Wr, const float *Wi, float nyq, float *out95, int mode) {
    /*
     * mode bit 0: polar->rect roundtrip (f32 sqrtf/atan2f/cosf/sinf)
     * mode bits 1..2: 0=fft_zrip, 1=DFT_zrop, 2=fft_zip (complex 1024), 3=DFT_zropD (f64)
     * mode bit 3: DC correction in f32 vs f64
     * mode bit 4: scale 1/1024 vs 1/2048? (zrip inv of unscaled spectrum is N*x -> /1024; if scaled by 2 before inv -> /2048)
     */
    const int N = 1024, N2 = 512;
    int do_polar = (mode & 1) != 0;
    int api = (mode >> 1) & 3;
    int pre2 = (mode & 16) != 0;

    float *re = a64(N2), *im = a64(N2);
    for (int k = 0; k < N2; k++) {
        if (do_polar && k > 0) {
            float m = sqrtf(Wr[k]*Wr[k] + Wi[k]*Wi[k]);
            float ph = atan2f(Wi[k], Wr[k]);
            re[k] = m * cosf(ph);
            im[k] = m * sinf(ph);
        } else {
            re[k] = Wr[k];
            im[k] = Wi[k];
        }
    }
    im[0] = nyq;
    if (pre2) {
        for (int k = 0; k < N2; k++) { re[k] *= 2.0f; im[k] *= 2.0f; }
    }

    float *out = a64(N);
    if (api == 0) {
        FFTSetup s = vDSP_create_fftsetup(10, FFT_RADIX2);
        DSPSplitComplex A = {re, im};
        vDSP_fft_zrip(s, &A, 1, 10, FFT_INVERSE);
        vDSP_ztoc(&A, 1, (DSPComplex *)out, 2, N2);
        float sc = pre2 ? (1.0f / 2048.0f) : (1.0f / 1024.0f);
        vDSP_vsmul(out, 1, &sc, out, 1, N);
        vDSP_destroy_fftsetup(s);
    } else if (api == 1) {
        vDSP_DFT_Setup inv = vDSP_DFT_zrop_CreateSetup(NULL, N, vDSP_DFT_INVERSE);
        float *yr = a64(N2), *yi = a64(N2);
        vDSP_DFT_Execute(inv, re, im, yr, yi);
        DSPSplitComplex Y = {yr, yi};
        vDSP_ztoc(&Y, 1, (DSPComplex *)out, 2, N2);
        float sc = pre2 ? (1.0f / 2048.0f) : (1.0f / 1024.0f);
        vDSP_vsmul(out, 1, &sc, out, 1, N);
        free(yr); free(yi);
        vDSP_DFT_DestroySetup(inv);
    } else if (api == 2) {
        /* Complex 1024-pt FFT (vDSP_fft_zip) with Hermitian mirror! */
        float *cr = a64(N), *ci = a64(N);
        cr[0] = re[0]; ci[0] = 0.0f;
        cr[N2] = nyq; ci[N2] = 0.0f;
        for (int k = 1; k < N2; k++) {
            cr[k] = re[k]; ci[k] = im[k];
            cr[N - k] = re[k]; ci[N - k] = -im[k];
        }
        FFTSetup s = vDSP_create_fftsetup(10, FFT_RADIX2);
        DSPSplitComplex C = {cr, ci};
        vDSP_fft_zip(s, &C, 1, 10, FFT_INVERSE);
        float sc = pre2 ? (1.0f / 2048.0f) : (1.0f / 1024.0f);
        vDSP_vsmul(cr, 1, &sc, out, 1, N);
        free(cr); free(ci);
        vDSP_destroy_fftsetup(s);
    } else {
        /* f64 */
        double *dr = calloc(N2, sizeof(double)), *di = calloc(N2, sizeof(double));
        double *yr = calloc(N2, sizeof(double)), *yi = calloc(N2, sizeof(double));
        double *dout = calloc(N, sizeof(double));
        for (int k = 0; k < N2; k++) { dr[k] = re[k]; di[k] = im[k]; }
        vDSP_DFT_SetupD inv = vDSP_DFT_zrop_CreateSetupD(NULL, N, vDSP_DFT_INVERSE);
        vDSP_DFT_ExecuteD(inv, dr, di, yr, yi);
        DSPDoubleSplitComplex Y = {yr, yi};
        vDSP_ztocD(&Y, 1, (DSPDoubleComplex *)dout, 2, N2);
        double sc = pre2 ? (1.0 / 2048.0) : (1.0 / 1024.0);
        for (int k = 0; k < N; k++) out[k] = (float)(dout[k] * sc);
        free(dr); free(di); free(yr); free(yi); free(dout);
        vDSP_DFT_DestroySetupD(inv);
    }

    /* Roll by 10 and take 0..94 */
    for (int i = 0; i < 95; i++) {
        out95[i] = out[(i - 10 + N) % N];
    }
    free(re); free(im); free(out);
}
"""
(SCRATCH / "step22.c").write_text(c_code)
subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(SCRATCH / "step22.c"), "-framework", "Accelerate", "-o", str(SCRATCH / "libstep22.dylib")], check=True)
lib = ctypes.CDLL(str(SCRATCH / "libstep22.dylib"))
_fp = ctypes.POINTER(ctypes.c_float)
lib.synth_stageA.argtypes = [_fp, _fp, ctypes.c_float, _fp, ctypes.c_int]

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
def ptr(a): return (ctypes.c_float * len(a)).from_buffer(a)

N = 12288
imp = array.array("f", [0.0]) * (N * 2); imp[10240 * 2] = 1.0
o = oracle.run_box("XTC", imp, in_ch=2, block_size=512, overrides=[("XTC",2,1.0), ("XTC",13,0.0), ("XTC",18,100.0), ("XTC",20,100.0)])
L, R = oracle.deinterleave(o, 2)
hAL, hAR = list(L[10240:10240+95]), list(R[10240:10240+95])

nyq11 = -math.hypot(W11r[511], W11i[511])
nyq12 = +math.hypot(W12r[511], W12i[511])

# Baseline f64
bL = array.array("f", [0.0])*95; bR = array.array("f", [0.0])*95
lib.synth_stageA(ptr(W11r), ptr(W11i), nyq11, ptr(bL), 6)  # api=3 (f64)
lib.synth_stageA(ptr(W12r), ptr(W12i), nyq12, ptr(bR), 6)
bL = [v + (1.0 - sum(bL))/95.0 for v in bL]
bR = [v + (0.0 - sum(bR))/95.0 for v in bR]
err_ref_L = [hAL[i] - bL[i] for i in range(95)]
err_ref_R = [hAR[i] - bR[i] for i in range(95)]

def corr(a, b):
    dot = sum(x*y for x,y in zip(a,b))
    na = math.sqrt(sum(x*x for x in a)); nb = math.sqrt(sum(y*y for y in b))
    return dot/(na*nb) if na>0 and nb>0 else 0.0

print("=== Stage A: Testing polar->rect and vDSP 1024-pt IFFT APIs ===")
api_names = ["fft_zrip", "DFT_zrop", "fft_zip", "DFT_zropD"]
for polar in [0, 1]:
    for api in range(4):
        mode = polar | (api << 1)
        pL = array.array("f", [0.0])*95; pR = array.array("f", [0.0])*95
        lib.synth_stageA(ptr(W11r), ptr(W11i), nyq11, ptr(pL), mode)
        lib.synth_stageA(ptr(W12r), ptr(W12i), nyq12, ptr(pR), mode)
        pL = [v + (1.0 - sum(pL))/95.0 for v in pL]
        pR = [v + (0.0 - sum(pR))/95.0 for v in pR]
        dL = [hAL[i] - pL[i] for i in range(95)]
        dR = [hAR[i] - pR[i] for i in range(95)]
        # Correlate (pL - bL) with (hAL - bL) to see if this API matches Apple's IFFT roundoff!
        cL = corr([pL[i]-bL[i] for i in range(95)], err_ref_L)
        cR = corr([pR[i]-bR[i] for i in range(95)], err_ref_R)
        print(f"  polar={polar} api={api_names[api]:9s}: max|L|={max(abs(x) for x in dL):.3e} max|R|={max(abs(x) for x in dR):.3e} | corr_err L={cL:+.4f} R={cR:+.4f}")
