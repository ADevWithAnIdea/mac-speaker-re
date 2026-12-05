import array
import ctypes
import math
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from explore33 import butt_lp_exact
from polish22_antoniou_ellip import design_antoniou_ellip
from polish29_wet_alc0_alc1 import design_butt_hp_exact1, design_butt_lp_exact1
from polish38_u_clamp import lib_cl, flat_f32


def main():
    fc = 119.65323638916016; f_hi = 374.98126220703125
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    g_tot = math.prod(s[0] for s in sd)
    ell = [(f32(1.0), f32(s[1] / s[0]), f32(1.0), f32(s[3]), f32(s[4])) for s in [sd[3], sd[2], sd[1]]] + [
        (f32(g_tot), f32(g_tot), f32(0.0), f32(sd[0][3]), f32(0.0))
    ]
    lp4_48 = butt_lp_exact(fc, 2) * 2
    hp8_2 = design_butt_hp_exact1(fc, 2, 8000.0)
    lp8_2 = design_butt_lp_exact1(f_hi, 2, 8000.0)
    ba_f = libm.expf(ctypes.c_float(-2.5)); aa_f = f32(1.0 - ba_f)
    br_f = libm.expf(ctypes.c_float(f32(-1.0 / 4000.0))); ar_f = f32(1.0 - br_f)
    fl = flat_f32(lp4_48); fpr = flat_f32(hp8_2 + hp8_2 + lp8_2); fpo = flat_f32(lp8_2); fel = flat_f32(ell)

    N = 48000
    for amp in [0.299, 0.300]:
        s = array.array("f", [0.0] * (N * 2))
        for i in range(N):
            v = f32(amp * math.sin(2.0 * math.pi * 60.0 * i / 48000.0))
            s[2 * i] = v; s[2 * i + 1] = v
        out = array.array("f", [0.0]) * N
        tr = array.array("f", [0.0]) * (8000 * 5)
        lib_cl.run_clamp(
            (ctypes.c_float * len(s)).from_buffer(s), (ctypes.c_float * N).from_buffer(out), N, 48,
            (ctypes.c_float * len(fl)).from_buffer(fl), len(lp4_48),
            (ctypes.c_float * len(fpr)).from_buffer(fpr), len(hp8_2) * 2 + len(lp8_2),
            (ctypes.c_float * len(fpo)).from_buffer(fpo), len(lp8_2),
            (ctypes.c_float * len(fel)).from_buffer(fel), len(ell),
            1, 0, 0, aa_f, ar_f, 4001, 0.9, 0.001, 0.05, 1.2, 0,
            (ctypes.c_float * len(tr)).from_buffer(tr), 8000,
        )
        tr_np = np.array(tr, dtype=np.float64).reshape(-1, 5)
        win = np.hanning(3200); sc = 2.0 / np.sum(win)
        freqs = np.fft.rfftfreq(3200, 1.0 / 8000.0)
        print(f"=== amp={amp:.3f}: FFT of y, ei, u, sp, eo on k=[4800:8000] ===")
        for col, cname in [(0, "y "), (1, "ei"), (2, "u "), (3, "sp"), (4, "eo")]:
            X = np.fft.rfft((tr_np[4800:, col] - np.mean(tr_np[4800:, col])) * win)
            vals = [f"{f}Hz:{abs(X[np.argmin(np.abs(freqs-f))])*sc:.2e}" for f in [60, 100, 120, 150, 180]]
            print(f"  {cname}: " + "  ".join(vals))
        # Also check s_out = sp * (ei/eo)!
        sg = tr_np[4800:, 3] * (tr_np[4800:, 1] / tr_np[4800:, 4])
        X = np.fft.rfft((sg - np.mean(sg)) * win)
        vals = [f"{f}Hz:{abs(X[np.argmin(np.abs(freqs-f))])*sc:.2e}" for f in [60, 100, 120, 150, 180]]
        print(f"  sg: " + "  ".join(vals))
        # Check where eo[k] jumps or decays!
        deo = np.diff(tr_np[4800:, 4])
        print(f"  deo[4800:8000]: min={np.min(deo):+.3e} max={np.max(deo):+.3e}")
        print(f"  dei[4800:8000]: min={np.min(np.diff(tr_np[4800:,1])):+.3e} max={np.max(np.diff(tr_np[4800:,1])):+.3e}")


if __name__ == "__main__":
    main()
