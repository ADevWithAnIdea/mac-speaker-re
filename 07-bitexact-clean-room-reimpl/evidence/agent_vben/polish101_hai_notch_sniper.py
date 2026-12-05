import array
import math
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32, design_elliptic_ai_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import f32hex
from polish93_hai_fullband_tf import run_vdsp


def f2u(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def u2f(h): return struct.unpack("<f", struct.pack("<I", h))[0]


def main():
    sr = 48000.0
    ai = design_elliptic_ai_f32()  # [s2, s3, s1, s0]
    # Exact notch frequencies from b1: cos(w) = -b1/2
    notches = [
        ("s3", 1, ai[1][1], 10000.0),  # ~3778 Hz (direct tone at 3778 Hz, or 8000-3778 = 4222 Hz!)
        ("s2", 0, ai[0][1], 10000.0),  # ~4559 Hz -> alias at 8000 - 4559 = 3441 Hz!
        ("s1", 2, ai[2][1], 100.0),    # ~7509 Hz -> alias at 8000 - 7509 = 491 Hz!
    ]
    N = 16384
    lp4 = design_butt_lp_f32(230.0, 2, sr) * 2
    t = np.arange(N, dtype=np.float64) / sr

    for name, sec_idx, b1_ref, amp in notches:
        w_n = math.acos(-float(b1_ref) / 2.0)
        f_n = w_n * sr / (2.0 * math.pi)
        # Drive frequency f_drive: pick |8000 - f_n| if < 4000, else f_n (wait: 3778 < 4000, 8000-4559=3441 < 4000, 8000-7509=491 < 4000!)
        # Actually pick exact FFT bin near f_n so zero spectral leakage on steady-state window [4096:16384] (L=12288)!
        L = 12288
        k_n = int(round(f_n / (sr / L)))
        f_bin = k_n * (sr / L)
        # Alias drive freq into [0, 4000]:
        f_drv = f_bin if f_bin < 4000.0 else (8000.0 - f_bin)
        print(f"\n=== SNIPING {name} NOTCH: f_notch={f_n:.4f} Hz, b1_ref={b1_ref:.9f} ({f32hex(b1_ref)}), drive={f_drv:.4f} Hz -> bin={f_bin:.4f} Hz ===")

        x = array.array("f", [f32(amp * math.sin(2.0 * math.pi * f_drv * ti)) for ti in t])
        inter = array.array("f", [0.0] * (2 * N))
        for i in range(N): inter[2*i] = x[i]; inter[2*i+1] = x[i]

        ora = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=1, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 230.0), ("VirtBass", 3, 4.0)
        ]), 2)[0], dtype=np.float64)
        yl = run_vdsp(lp4, x, 1)
        up = array.array("f", [0.0] * N)
        for i in range(0, N, 6): up[i] = f32(6.0 * yl[i])

        # Measure complex tone amplitude at exact bin k_n in steady state [4096:16384]!
        e_vec = np.exp(-2j * np.pi * k_n * np.arange(L) / L) / L
        c_ora = complex(np.dot(ora[4096:], e_vec))
        print(f"  ORACLE tone @ {f_bin:.2f} Hz: {c_ora:+.6e} (|.|={abs(c_ora):.6e})")

        # Sweep b1 of this section by +-10 ULPs (and also check +-3 ULPs around!)
        best = (1e30, 0)
        for d in range(-10, 11):
            cand = [list(s) for s in ai]
            cand[sec_idx][1] = u2f(f2u(b1_ref) + d)
            mod = np.array(run_vdsp(cand, up, 1), dtype=np.float64)
            c_mod = complex(np.dot(mod[4096:], e_vec))
            err = abs(c_mod - c_ora)
            if err < best[0]:
                best = (err, d)
            if abs(d) <= 4:
                print(f"    d={d:+3d} ({f32hex(cand[sec_idx][1])}): {c_mod:+.6e} (|.|={abs(c_mod):.6e}) |err|={err:.3e}")
        print(f"  --> BEST {name}.b1 ULP delta = {best[1]:+d} (0x{f2u(b1_ref)+best[1]:08x}), min |err| = {best[0]:.3e}")


if __name__ == "__main__":
    main()
