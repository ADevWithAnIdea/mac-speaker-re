import array
import ctypes
import math
import sys
from pathlib import Path
import numpy as np
from scipy.signal import sosfilt

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff

lib_v = ctypes.CDLL(str(SCRATCH / "libvdsp_bq1_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib_v.run_vdsp_biquadm1.argtypes = [_f64p, ctypes.c_int, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def snr_db(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    err = np.sum((a - b) ** 2)
    return float("inf") if err == 0.0 else 10.0 * math.log10(np.sum(b ** 2) / err)


def run_m2_oracle(x_mono, fc=230.0, p3=4.0, bs=1):
    n = len(x_mono)
    inter = array.array("f", [0.0] * (2 * n))
    for i in range(n):
        inter[2 * i] = x_mono[i]
        inter[2 * i + 1] = x_mono[i]
    out = oracle.run_box("VirtBass", inter, block_size=bs, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3))
    ])
    return np.array(oracle.deinterleave(out, 2)[0], dtype=np.float32)


def run_vdsp(sos, x_arr, bs):
    n = len(x_arr)
    flat = array.array("d")
    for s in sos:
        for v in s:
            flat.append(float(f32(v)))
    out = array.array("f", [0.0] * n)
    c_in = (ctypes.c_float * n).from_buffer(x_arr)
    c_out = (ctypes.c_float * n).from_buffer(out)
    c_c = (ctypes.c_double * len(flat)).from_buffer(flat)
    lib_v.run_vdsp_biquadm1(c_c, len(sos), c_in, c_out, n, bs)
    return np.array(out, dtype=np.float32)


def main():
    rng = np.random.default_rng(123)
    wn = array.array("f", [f32(float(v)) for v in rng.standard_normal(4096) * 0.25])

    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    sos_on0 = [
        (1.0, sd[2][1]/sd[2][0], 1.0, sd[2][3], sd[2][4]),
        (1.0, sd[3][1]/sd[3][0], 1.0, sd[3][3], sd[3][4]),
        (1.0, sd[1][1]/sd[1][0], 1.0, sd[1][3], sd[1][4]),
        (g_tot, g_tot, 0.0, sd[0][3], 0.0),
    ]

    # 1. Compare bs=1, 4, 8 across fc = 60, 119.65, 230!
    print("=== 1. Monitor=2 SNR across fc=60, 119.65, 230 and bs=1, 4, 8 ===")
    for fc in [60.0, 119.65323638916016, 230.0]:
        lp4 = butt_lp_exact(fc, 2) * 2
        outs_o = {bs: run_m2_oracle(wn, fc, 4.0, bs) for bs in (1, 4, 8)}
        outs_m = {}
        for bs in (1, 4, 8):
            yl = run_vdsp(lp4, wn, bs)
            up = array.array("f", [0.0] * len(wn))
            for i in range(0, len(wn), 6): up[i] = f32(6.0 * float(yl[i]))
            outs_m[bs] = run_vdsp(sos_on0, up, bs)
        e1 = outs_m[1].astype(np.float64) - outs_o[1].astype(np.float64)
        e4 = outs_m[4].astype(np.float64) - outs_o[4].astype(np.float64)
        e8 = outs_m[8].astype(np.float64) - outs_o[8].astype(np.float64)
        # Also check error difference (e8 - e1) vs (e4 - e1)!
        print(
            f"  fc={fc:7.2f} | bs1={snr_db(outs_m[1], outs_o[1]):7.2f} bs4={snr_db(outs_m[4], outs_o[4]):7.2f} bs8={snr_db(outs_m[8], outs_o[8]):7.2f} "
            f"| rms(e1)={np.sqrt(np.mean(e1**2)):.2e} rms(e4-e1)={np.sqrt(np.mean((e4-e1)**2)):.2e} rms(e8-e1)={np.sqrt(np.mean((e8-e1)**2)):.2e}"
        )

    # 2. Check Monitor=2 with DC step x[n] = 1.0 (pure DC steady state at bs=1, 4, 8!)
    print("\n=== 2. Monitor=2 DC step x[n]=1.0 steady-state check (n=3000..4096) ===")
    dc = array.array("f", [1.0] * 4096)
    lp4 = butt_lp_exact(230.0, 2) * 2
    for bs in (1, 4, 8):
        o = run_m2_oracle(dc, 230.0, 4.0, bs)
        yl = run_vdsp(lp4, dc, bs)
        up = array.array("f", [0.0] * 4096)
        for i in range(0, 4096, 6): up[i] = f32(6.0 * float(yl[i]))
        m = run_vdsp(sos_on0, up, bs)
        # Check mean over last 600 samples (100 periods of 6)
        mo = float(np.mean(o[-600:].astype(np.float64)))
        mm = float(np.mean(m[-600:].astype(np.float64)))
        # Also check peak-to-peak 8 kHz image ripple!
        ro = float(np.ptp(o[-600:].astype(np.float64)))
        rm = float(np.ptp(m[-600:].astype(np.float64)))
        print(f"  bs={bs}: mean_ora={mo:.10f} mean_mod={mm:.10f} diff={(mm-mo)*1e6:+.4f} ppm | ripple_ora={ro:.3e} ripple_mod={rm:.3e}")

    # 3. Check 8 kHz image suppression directly! A DC step zero-stuffed x6 has impulses at 8 kHz, 16 kHz, 24 kHz!
    # Wait: FFT of o[-3072:] at 8 kHz, 16 kHz, 24 kHz directly measures |H_AI(8k)|, |H_AI(16k)|, |H_AI(24k)|!
    print("\n=== 3. Direct measurement of H_AI(8 kHz) and H_AI(16 kHz) from DC step image ripple ===")
    o1 = run_m2_oracle(dc, 230.0, 4.0, 1)
    yl1 = run_vdsp(lp4, dc, 1)
    up1 = array.array("f", [0.0] * 4096)
    for i in range(0, 4096, 6): up1[i] = f32(6.0 * float(yl1[i]))
    m1 = run_vdsp(sos_on0, up1, 1)
    # 6-sample periodic average over last 3000 samples (500 periods of 6):
    po = np.mean(o1[-3000:].astype(np.float64).reshape(-1, 6), axis=0)
    pm = np.mean(m1[-3000:].astype(np.float64).reshape(-1, 6), axis=0)
    fo = np.fft.rfft(po) / 6.0
    fm = np.fft.rfft(pm) / 6.0
    for k, freq in enumerate([0, 8000, 16000, 24000]):
        print(f"  f={freq:5d} Hz: ora={fo[k]:+.6e} (|.|={abs(fo[k]):.4e}) | mod={fm[k]:+.6e} (|.|={abs(fm[k]):.4e}) | ratio={abs(fo[k])/(abs(fm[k])+1e-30):.6f}")


if __name__ == "__main__":
    main()
