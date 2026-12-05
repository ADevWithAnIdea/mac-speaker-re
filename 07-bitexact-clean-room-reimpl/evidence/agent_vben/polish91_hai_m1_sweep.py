import array
import math
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32


def f32_to_hex(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def hex_to_f32(h): return struct.unpack("<f", struct.pack("<I", h))[0]


def main():
    base_a = f32_to_hex(1.0)
    amps = [hex_to_f32(base_a + k) for k in range(129)]
    m0_ora = []
    for a in amps:
        inter = array.array("f", [0.0] * 32)
        inter[0] = a; inter[1] = a
        out = oracle.run_box("VirtBass", inter, block_size=1, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, 60.0), ("VirtBass", 3, 4.0)
        ])
        m0_ora.append(out[0])
    h_ora = np.array([f32_to_hex(v) for v in m0_ora], dtype=np.int64)
    dm_ora = np.diff(h_ora)

    lp4 = design_butt_lp_f32(60.0, 2, 48000.0) * 2
    b0_lp = lp4[0][0]
    yl0s = np.array([f32(f32(a * b0_lp) * b0_lp) for a in amps], dtype=np.float32)

    g6 = 6.0 * 2.0610585558e-5
    # Vectorized sweep of M1 in [1.0, 2.0) (20000 points!)
    m1_grid = np.linspace(1.0001, 1.9999, 20000, dtype=np.float64)
    best = []
    dm_ora_f = dm_ora.astype(np.float64)
    dm_ora_n = dm_ora_f - dm_ora_f.mean()
    norm_o = np.linalg.norm(dm_ora_n)

    for m1 in m1_grid:
        c1 = np.float32(m1)
        c2 = np.float32(g6 / float(c1))
        v = np.float32(np.float32(yl0s * c1) * c2)
        hv = v.view(np.int32).astype(np.int64)
        dm = np.diff(hv).astype(np.float64)
        s = np.std(dm)
        if s == 0: continue
        c = float(np.dot(dm - dm.mean(), dm_ora_n) / (np.linalg.norm(dm - dm.mean()) * norm_o))
        if c > 0.35:
            best.append((c, m1, int(np.sum(hv == h_ora))))
    best.sort(reverse=True)
    print("=== Top 15 matches for 2-mul yl0 * M1 * M2 (M1 in [1, 2)) ===")
    for c, m1, ex in best[:15]:
        print(f"  M1={m1:.6f} (M2={g6/m1:.10e}, M2_mant={math.frexp(g6/m1)[0]*2:.6f}): corr={c:+.4f}, m0_exact={ex}/129")

    # Also test 3-mul where first mul is 6.0 (pre6): (6 * yl0) * M1 * M2!
    up0s = np.float32(np.float32(6.0) * yl0s)
    g1 = 2.0610585558e-5
    best2 = []
    for m1 in m1_grid:
        c1 = np.float32(m1)
        c2 = np.float32(g1 / float(c1))
        v = np.float32(np.float32(up0s * c1) * c2)
        hv = v.view(np.int32).astype(np.int64)
        dm = np.diff(hv).astype(np.float64)
        if np.std(dm) == 0: continue
        c = float(np.dot(dm - dm.mean(), dm_ora_n) / (np.linalg.norm(dm - dm.mean()) * norm_o))
        if c > 0.35:
            best2.append((c, m1, int(np.sum(hv == h_ora))))
    best2.sort(reverse=True)
    print("\n=== Top 15 matches for pre6 + 2-mul: (6 * yl0) * M1 * M2 ===")
    for c, m1, ex in best2[:15]:
        print(f"  M1={m1:.6f} (M2_mant={math.frexp(g1/m1)[0]*2:.6f}): corr={c:+.4f}, m0_exact={ex}/129")

    # Also test post6 + 2-mul: (yl0 * M1 * M2) * 6.0!
    best3 = []
    for m1 in m1_grid:
        c1 = np.float32(m1)
        c2 = np.float32(g1 / float(c1))
        v = np.float32(np.float32(np.float32(yl0s * c1) * c2) * np.float32(6.0))
        hv = v.view(np.int32).astype(np.int64)
        dm = np.diff(hv).astype(np.float64)
        if np.std(dm) == 0: continue
        c = float(np.dot(dm - dm.mean(), dm_ora_n) / (np.linalg.norm(dm - dm.mean()) * norm_o))
        if c > 0.35:
            best3.append((c, m1, int(np.sum(hv == h_ora))))
    best3.sort(reverse=True)
    print("\n=== Top 15 matches for post6 + 2-mul: (yl0 * M1 * M2) * 6 ===")
    for c, m1, ex in best3[:15]:
        print(f"  M1={m1:.6f} (M2_mant={math.frexp(g1/m1)[0]*2:.6f}): corr={c:+.4f}, m0_exact={ex}/129")


if __name__ == "__main__":
    main()
