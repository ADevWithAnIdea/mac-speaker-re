import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.signal import sosfilt

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff

lib_v = ctypes.CDLL(str(SCRATCH / "libvdsp_bq1_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib_v.run_vdsp_biquadm1.argtypes = [_f64p, ctypes.c_int, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def run_vdsp(sos, x_arr, bs):
    n = len(x_arr)
    flat = array.array("d", [float(f32(v)) for s in sos for v in s])
    out = array.array("f", [0.0] * n)
    lib_v.run_vdsp_biquadm1(
        (ctypes.c_double * len(flat)).from_buffer(flat), len(sos),
        (ctypes.c_float * n).from_buffer(x_arr),
        (ctypes.c_float * n).from_buffer(out), n, bs
    )
    return np.array(out, dtype=np.float32)


def run_m2_ora(x_mono, fc=230.0, p3=4.0, bs=1):
    n = len(x_mono)
    inter = array.array("f", [0.0] * (2 * n))
    for i in range(n): inter[2*i] = x_mono[i]; inter[2*i+1] = x_mono[i]
    out = oracle.run_box("VirtBass", inter, block_size=bs, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3))
    ])
    return np.array(oracle.deinterleave(out, 2)[0], dtype=np.float32)


def main():
    lp4 = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    b0_lp = lp4[0][0]
    rng = np.random.default_rng(777)
    amps = [f32(float(v)) for v in rng.uniform(0.5, 2.0, 40)]

    # Measure h_AI[0..5] = m2[0..5] / (6 * yl0) averaged over 40 random mantissas at bs=1, 4, 8!
    for bs in (1, 4, 8):
        hs = []
        for a in amps:
            x = [0.0] * 16; x[0] = a
            m = run_m2_ora(x, 230.0, 4.0, bs)
            yl0 = float(f32(f32(a * b0_lp) * b0_lp))
            hs.append(m[:6].astype(np.float64) / (6.0 * yl0))
        h_mean = np.mean(hs, axis=0)
        h_std = np.std(hs, axis=0)
        print(f"\n=== Oracle h_AI[0..5] at bs={bs} (mean over 40 mantissas) ===")
        for k in range(6):
            print(f"  h[{k}] = {h_mean[k]:+.12e} ({f32hex(h_mean[k])})  std={h_std[k]:.2e}")
        print(f"  h[1]/h[0] = {h_mean[1]/h_mean[0]:+.12f}")
        print(f"  h[2]/h[0] = {h_mean[2]/h_mean[0]:+.12f}")
        print(f"  h[3]/h[0] = {h_mean[3]/h_mean[0]:+.12f}")
        print(f"  h[4]/h[0] = {h_mean[4]/h_mean[0]:+.12f}")
        print(f"  h[5]/h[0] = {h_mean[5]/h_mean[0]:+.12f}")

    # Compare against Antoniou naive (f32 coeffs) and Antoniou exact (f32 coeffs)!
    for nm, naive in [("Antoniou naive (f32 coeffs)", True), ("Antoniou exact (f32 coeffs)", False)]:
        _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=naive, q_terms=8)
        g = f32(math.prod(s[0] for s in sd))
        sos_d = np.array([
            [1.0, f32(sd[2][1]/sd[2][0]), 1.0, 1.0, f32(sd[2][3]), f32(sd[2][4])],
            [1.0, f32(sd[3][1]/sd[3][0]), 1.0, 1.0, f32(sd[3][3]), f32(sd[3][4])],
            [1.0, f32(sd[1][1]/sd[1][0]), 1.0, 1.0, f32(sd[1][3]), f32(sd[1][4])],
            [g,   g,                      0.0, 1.0, f32(sd[0][3]), 0.0],
        ], dtype=np.float64)
        imp = np.zeros(6, dtype=np.float64); imp[0] = 1.0
        hm = sosfilt(sos_d, imp)
        print(f"\n=== {nm} ===")
        for k in range(6):
            print(f"  h[{k}] = {hm[k]:+.12e} ({f32hex(hm[k])})  ratio_to_h0 = {hm[k]/hm[0]:+.12f}")


if __name__ == "__main__":
    main()
