import array
import ctypes
import math
import struct
import subprocess
import sys
from itertools import permutations
from pathlib import Path
import numpy as np
from scipy.signal import ellip

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore30 import run_t3
from explore33 import butt_lp_exact


def build_vdsp_helper():
    c_src = SCRATCH / "vdsp_bq1.c"
    dylib = SCRATCH / "libvdsp_bq1.dylib"
    c_src.write_text(r"""
#include <Accelerate/Accelerate.h>
#include <stdlib.h>
#include <string.h>

void run_vdsp_biquad(const double *coeffs, size_t M, const float *x, float *y, size_t n, size_t bs) {
    vDSP_biquad_Setup setup = vDSP_biquad_CreateSetup(coeffs, (vDSP_Length)M);
    float *delay = (float *)calloc(2 * M + 2, sizeof(float));
    size_t pos = 0;
    while (pos < n) {
        size_t chunk = (n - pos > bs) ? bs : (n - pos);
        vDSP_biquad(setup, delay, x + pos, 1, y + pos, 1, (vDSP_Length)chunk);
        pos += chunk;
    }
    free(delay);
    vDSP_biquad_DestroySetup(setup);
}

void run_vdsp_biquadD(const double *coeffs, size_t M, const float *x, float *y, size_t n, size_t bs) {
    vDSP_biquad_SetupD setup = vDSP_biquad_CreateSetupD(coeffs, (vDSP_Length)M);
    double *delay = (double *)calloc(2 * M + 2, sizeof(double));
    double *xd = (double *)malloc(n * sizeof(double));
    double *yd = (double *)malloc(n * sizeof(double));
    for (size_t i = 0; i < n; i++) xd[i] = (double)x[i];
    size_t pos = 0;
    while (pos < n) {
        size_t chunk = (n - pos > bs) ? bs : (n - pos);
        vDSP_biquadD(setup, delay, xd + pos, 1, yd + pos, 1, (vDSP_Length)chunk);
        pos += chunk;
    }
    for (size_t i = 0; i < n; i++) y[i] = (float)yd[i];
    free(delay); free(xd); free(yd);
    vDSP_biquad_DestroySetupD(setup);
}
""")
    subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_src), "-framework", "Accelerate", "-o", str(dylib)], check=True)
    lib = ctypes.CDLL(str(dylib))
    _f32p = ctypes.POINTER(ctypes.c_float)
    _f64p = ctypes.POINTER(ctypes.c_double)
    lib.run_vdsp_biquad.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
    lib.run_vdsp_biquadD.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
    return lib


def call_bq(fn, sos, x, bs):
    M = len(sos)
    c = (ctypes.c_double * (M * 5))()
    for i, (b0, b1, b2, a1, a2) in enumerate(sos):
        c[5*i:5*i+5] = [b0, b1, b2, a1, a2]
    xi = (ctypes.c_float * len(x))(*x)
    yo = (ctypes.c_float * len(x))()
    fn(c, M, xi, yo, len(x), bs)
    return array.array("f", yo)


def main():
    lib = build_vdsp_helper()
    lib_bq = ctypes.CDLL(str(SCRATCH / "libbiquad_test.dylib"))
    _f32p = ctypes.POINTER(ctypes.c_float)
    lib_bq.run_t3_cascade.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]

    rng = np.random.default_rng(777)
    N = 1024
    s_wn = array.array("f", [0.0] * (N * 2))
    xm = array.array("f", [0.0] * N)
    for i in range(N):
        v = float(rng.uniform(-0.5, 0.5))
        s_wn[2 * i] = v; s_wn[2 * i + 1] = v; xm[i] = v

    # 1. Check vDSP_biquad block-size signature!
    lp4 = butt_lp_exact(230.0, 2) * 2
    print("=== 1. vDSP_biquad block-size signature (on LR4_LP(230)) ===")
    r1 = call_bq(lib.run_vdsp_biquad, lp4, xm, 1)
    r512 = call_bq(lib.run_vdsp_biquad, lp4, xm, 512)
    for bs in (1, 2, 3, 4, 6, 8, 16, 48):
        rb = call_bq(lib.run_vdsp_biquad, lp4, xm, bs)
        print(f"  bs={bs:2d}: vs bs=1 exact={str(oracle.compare_f32(r1, rb)['exact']):5s} | vs bs=512 exact={str(oracle.compare_f32(r512, rb)['exact']):5s}")

    # 2. Compare vDSP_biquad vs t3 for H_AI AND LR4_LP on Monitor=2 (bs=1, bs=4, bs=512)!
    m2_1 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=1, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]
    m2_512 = oracle.deinterleave(oracle.run_box("VirtBass", s_wn, block_size=512, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
    ]), 2)[0]

    sos_sc = ellip(7, 1.0, 100.0, 1.0 / 12.0, output="sos")
    ell_f64 = [(float(r[0]), float(r[1]), float(r[2]), float(r[4]), float(r[5])) for r in sos_sc]
    ell_f32 = [(f32(r[0]), f32(r[1]), f32(r[2]), f32(r[4]), f32(r[5])) for r in sos_sc]

    print("\n=== 2. Compare (LR4_LP engine, H_AI engine) on Monitor=2 white noise (bs=1 & bs=512) ===")
    for lp_eng in ("t3", "vdsp_bq"):
        yl1 = run_t3(lib_bq, lp4, xm, 1) if lp_eng == "t3" else call_bq(lib.run_vdsp_biquad, lp4, xm, 1)
        yl5 = run_t3(lib_bq, lp4, xm, 512) if lp_eng == "t3" else call_bq(lib.run_vdsp_biquad, lp4, xm, 512)
        up1 = array.array("f", [0.0] * N); up5 = array.array("f", [0.0] * N)
        for k in range(0, N, 6):
            up1[k] = f32(6.0 * yl1[k]); up5[k] = f32(6.0 * yl5[k])

        for ai_eng in ("t3", "vdsp_bq_f64", "vdsp_bq_f32", "vdsp_bqD"):
            b1 = (-1e9, None); b5 = (-1e9, None)
            for perm in permutations(range(4)):
                if ai_eng == "t3":
                    p1 = run_t3(lib_bq, [ell_f32[i] for i in perm], up1, 1)
                    p5 = run_t3(lib_bq, [ell_f32[i] for i in perm], up5, 512)
                elif ai_eng == "vdsp_bq_f64":
                    p1 = call_bq(lib.run_vdsp_biquad, [ell_f64[i] for i in perm], up1, 1)
                    p5 = call_bq(lib.run_vdsp_biquad, [ell_f64[i] for i in perm], up5, 512)
                elif ai_eng == "vdsp_bq_f32":
                    p1 = call_bq(lib.run_vdsp_biquad, [ell_f32[i] for i in perm], up1, 1)
                    p5 = call_bq(lib.run_vdsp_biquad, [ell_f32[i] for i in perm], up5, 512)
                elif ai_eng == "vdsp_bqD":
                    p1 = call_bq(lib.run_vdsp_biquadD, [ell_f64[i] for i in perm], up1, 1)
                    p5 = call_bq(lib.run_vdsp_biquadD, [ell_f64[i] for i in perm], up5, 512)
                c1 = oracle.compare_f32(m2_1, p1)
                c5 = oracle.compare_f32(m2_512, p5)
                if c1["snr_db"] > b1[0]: b1 = (c1["snr_db"], perm, c1["max_ulp"])
                if c5["snr_db"] > b5[0]: b5 = (c5["snr_db"], perm, c5["max_ulp"])
            print(f"  LP={lp_eng:7s} AI={ai_eng:11s}: bs=1 {b1[0]:6.2f}dB (ulp={b1[2]:5d}, p={b1[1]}) | bs=512 {b5[0]:6.2f}dB (ulp={b5[2]:5d}, p={b5[1]})")


if __name__ == "__main__":
    main()
