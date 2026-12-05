import array
import ctypes
import math
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")


def build_vdsp_probe():
    c_src = SCRATCH / "vdsp_probe.c"
    dylib = SCRATCH / "libvdsp_probe.dylib"
    c_src.write_text(r"""
#include <Accelerate/Accelerate.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

void test_biquadm_f32(const double *coeffs, size_t M, const float *inL, const float *inR,
                      float *outL, float *outR, size_t N, size_t bs) {
    vDSP_biquadm_Setup setup = vDSP_biquadm_CreateSetup(coeffs, M, 2);
    for (size_t pos = 0; pos < N; pos += bs) {
        size_t n = (pos + bs <= N) ? bs : (N - pos);
        const float *ins[2] = { inL + pos, inR + pos };
        float *outs[2] = { outL + pos, outR + pos };
        vDSP_biquadm(setup, ins, 1, outs, 1, n);
    }
    vDSP_biquadm_DestroySetup(setup);
}

void test_deq22_f32(const float *coeffs5_per_sec, size_t M, const float *in, float *out, size_t N, size_t bs) {
    float *buf_a = (float *)calloc(N + 4, sizeof(float));
    float *buf_b = (float *)calloc(N + 4, sizeof(float));
    memcpy(buf_a + 2, in, N * sizeof(float));
    for (size_t m = 0; m < M; m++) {
        const float *B = coeffs5_per_sec + 5 * m;
        float x_hist[2] = {0, 0};
        float y_hist[2] = {0, 0};
        float *tmp_in = (float *)calloc(bs + 2, sizeof(float));
        float *tmp_out = (float *)calloc(bs + 2, sizeof(float));
        for (size_t pos = 0; pos < N; pos += bs) {
            size_t n = (pos + bs <= N) ? bs : (N - pos);
            tmp_in[0] = x_hist[0]; tmp_in[1] = x_hist[1];
            memcpy(tmp_in + 2, buf_a + 2 + pos, n * sizeof(float));
            tmp_out[0] = y_hist[0]; tmp_out[1] = y_hist[1];
            vDSP_deq22(tmp_in, 1, B, tmp_out, 1, n);
            memcpy(buf_b + 2 + pos, tmp_out + 2, n * sizeof(float));
            x_hist[0] = tmp_in[n]; x_hist[1] = tmp_in[n + 1];
            y_hist[0] = tmp_out[n]; y_hist[1] = tmp_out[n + 1];
        }
        free(tmp_in); free(tmp_out);
        float *t = buf_a; buf_a = buf_b; buf_b = t;
    }
    memcpy(out, buf_a + 2, N * sizeof(float));
    free(buf_a); free(buf_b);
}
""")
    subprocess.run(["clang", "-O2", "-fPIC", "-shared", str(c_src), "-framework", "Accelerate", "-o", str(dylib)], check=True)
    lib = ctypes.CDLL(str(dylib))
    _f32p = ctypes.POINTER(ctypes.c_float)
    _f64p = ctypes.POINTER(ctypes.c_double)
    lib.test_biquadm_f32.argtypes = [_f64p, ctypes.c_size_t, _f32p, _f32p, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
    lib.test_deq22_f32.argtypes = [_f32p, ctypes.c_size_t, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]
    return lib


def butterworth_sos(fc, order, highpass, sr=48000.0):
    k = math.tan(math.pi * fc / sr)
    sos = []
    n = order
    if n % 2 == 1:
        norm = 1.0 / (1.0 + k)
        b = (norm, -norm, 0.0) if highpass else (k * norm, k * norm, 0.0)
        a = (1.0, (k - 1.0) * norm, 0.0)
        sos.append((b, a))
    for j in range(n // 2):
        alpha_p = 2.0 * math.sin((2 * j + 1) * math.pi / (2.0 * n))
        k2 = k * k
        norm = 1.0 / (1.0 + alpha_p * k + k2)
        b = (norm, -2.0 * norm, norm) if highpass else (k2 * norm, 2.0 * k2 * norm, k2 * norm)
        a = (1.0, 2.0 * (k2 - 1.0) * norm, (1.0 - alpha_p * k + k2) * norm)
        sos.append((b, a))
    return sos


def allpass_biquad(sos):
    return [((a[2], a[1], 1.0), (1.0, a[1], a[2])) for b, a in sos]


def main():
    lib = build_vdsp_probe()
    N = 1024
    params = oracle.get_box_params("AID37_general", "VirtBass")
    fc = float(params[2]["val"])
    f_hi = float(params[4]["val"])

    hp8 = butterworth_sos(fc, 4, True) * 2
    alo3 = allpass_biquad(butterworth_sos(fc, 3, True))
    ahi3 = allpass_biquad(butterworth_sos(f_hi, 3, True))
    sos = hp8 + alo3 + ahi3
    M = len(sos)

    # biquadm takes M * 2 * 5 doubles: for each section, ch0 (5) then ch1 (5)
    c_m = (ctypes.c_double * (M * 2 * 5))()
    c_d = (ctypes.c_float * (M * 5))()
    for i, (b, a) in enumerate(sos):
        for ch in (0, 1):
            base = (i * 2 + ch) * 5
            c_m[base + 0] = b[0]; c_m[base + 1] = b[1]; c_m[base + 2] = b[2]
            c_m[base + 3] = a[1]; c_m[base + 4] = a[2]
        c_d[5 * i + 0] = b[0]; c_d[5 * i + 1] = b[1]; c_d[5 * i + 2] = b[2]
        c_d[5 * i + 3] = a[1]; c_d[5 * i + 4] = a[2]

    inL = array.array("f", [1.0] + [0.0] * (N - 1))
    inR = array.array("f", [-1.0] + [0.0] * (N - 1))

    print("=== 1. vDSP_biquadm block-size behavior ===")
    refL = array.array("f", [0.0]) * N
    refR = array.array("f", [0.0]) * N
    lib.test_biquadm_f32(c_m, M, mp.as_f32_ptr(inL), mp.as_f32_ptr(inR), mp.as_f32_ptr(refL), mp.as_f32_ptr(refR), N, 512)
    for bs in (1, 2, 3, 4, 8):
        oL = array.array("f", [0.0]) * N
        oR = array.array("f", [0.0]) * N
        lib.test_biquadm_f32(c_m, M, mp.as_f32_ptr(inL), mp.as_f32_ptr(inR), mp.as_f32_ptr(oL), mp.as_f32_ptr(oR), N, bs)
        c = oracle.compare_f32(refL, oL)
        print(f"  vDSP_biquadm bs={bs:3d} vs 512: exact={c['exact']} diffs={c['diffs']} max_ulp={c['max_ulp']} first={c['first_diff']}")

    print("\n=== 2. vDSP_deq22 block-size behavior ===")
    dref = array.array("f", [0.0]) * N
    lib.test_deq22_f32(c_d, M, mp.as_f32_ptr(inL), mp.as_f32_ptr(dref), N, 512)
    for bs in (1, 2, 3, 4, 8):
        do = array.array("f", [0.0]) * N
        lib.test_deq22_f32(c_d, M, mp.as_f32_ptr(inL), mp.as_f32_ptr(do), N, bs)
        c = oracle.compare_f32(dref, do)
        print(f"  vDSP_deq22   bs={bs:3d} vs 512: exact={c['exact']} diffs={c['diffs']} max_ulp={c['max_ulp']} first={c['first_diff']}")

    print("\n=== 3. Compare vDSP_biquadm and vDSP_deq22 against oracle stock Pure Side! ===")
    imp_side = array.array("f", [0.0] * (N * 2))
    imp_side[0] = 1.0
    imp_side[1] = -1.0
    h_st512 = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=512), 2)[0]
    h_st1 = oracle.deinterleave(oracle.run_box("VirtBass", imp_side, block_size=1), 2)[0]

    oL1 = array.array("f", [0.0]) * N
    oR1 = array.array("f", [0.0]) * N
    lib.test_biquadm_f32(c_m, M, mp.as_f32_ptr(inL), mp.as_f32_ptr(inR), mp.as_f32_ptr(oL1), mp.as_f32_ptr(oR1), N, 1)

    d1 = array.array("f", [0.0]) * N
    lib.test_deq22_f32(c_d, M, mp.as_f32_ptr(inL), mp.as_f32_ptr(d1), N, 1)

    print("  vDSP_biquadm(512) vs oracle(512):", oracle.fmt_cmp("", oracle.compare_f32(h_st512, refL)))
    print("  vDSP_biquadm(1)   vs oracle(1):  ", oracle.fmt_cmp("", oracle.compare_f32(h_st1, oL1)))
    print("  vDSP_deq22(512)   vs oracle(512):", oracle.fmt_cmp("", oracle.compare_f32(h_st512, dref)))
    print("  vDSP_deq22(1)     vs oracle(1):  ", oracle.fmt_cmp("", oracle.compare_f32(h_st1, d1)))


if __name__ == "__main__":
    main()
