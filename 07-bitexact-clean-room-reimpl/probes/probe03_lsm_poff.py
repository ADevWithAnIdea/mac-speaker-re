"""Probe 03: Black-box characterization & verification of 10a_LSM (Poff).

Clean-room probing via `oracle.run_box("LSM", ..., protection="off", pilot="off")`:
  1) Impulse response & inverse-bilinear fit verifying unwarped float64 bilinear
     coefficients quantized to IEEE-754 float32.
  2) Multi-block-size sweep (bs = 1, 3, 4, 5, 7, 8, 9, 12, 16, 256, 512) verifying
     the 3-tier vectorized TDF-II biquad (8-wide -> 4-wide -> scalar tail),
     pre-delay biquad placement, 352-sample delay across all 4 channels, and
     -0.0 -> +0.0 canonicalization.
"""

from __future__ import annotations

import array
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import oracle
from stages.stage10a_lsm_poff import Stage10aLSMPoff


def inv_bilin(c0: float, c1: float, c2: float, fs: float = 48000.0):
    K = 2.0 * fs
    p2 = c0 - c1 + c2
    p1 = 2.0 * K * (c0 - c2)
    p0 = K * K * (c0 + c1 + c2)
    w = math.sqrt(p0 / p2)
    Q = w / (p1 / p2)
    return w / (2.0 * math.pi), Q


def fit_biquad_from_impulse(h):
    s11 = s12 = s22 = r1 = r2 = 0.0
    for n in range(3, min(600, len(h))):
        x1, x2, tgt = h[n - 1], h[n - 2], -h[n]
        s11 += x1 * x1
        s12 += x1 * x2
        s22 += x2 * x2
        r1 += x1 * tgt
        r2 += x2 * tgt
    det = s11 * s22 - s12 * s12
    a1 = (s22 * r1 - s12 * r2) / det
    a2 = (-s12 * r1 + s11 * r2) / det
    b0 = h[0]
    b1 = h[1] + a1 * h[0]
    b2 = h[2] + a1 * h[1] + a2 * h[0]
    return (b0, b1, b2), (1.0, a1, a2)


def main() -> None:
    params = oracle.get_box_params("AID37_general", "LSM")
    stage = Stage10aLSMPoff.from_lsm_params(params)
    hex_c = [hex(struct.unpack("I", struct.pack("f", c))[0]) for c in stage.coeffs_L]
    print("Derived AID37_general LSM coeffs (L/R):", hex_c)

    # 1) Impulse check across bs = 1, 4, 8, 512
    imp = array.array("f", [0.0] * (1024 * 2))
    imp[0] = 1.0
    imp[1] = -0.5
    for bs in (1, 4, 8, 512):
        ref = oracle.run_box("LSM", imp, in_ch=2, mvsc=0.75, block_size=bs, protection="off", pilot="off")
        stage.reset()
        pred = stage.process_interleaved(imp, block_size=bs)
        res = oracle.compare_f32(ref, pred)
        print(oracle.fmt_cmp(f"impulse bs={bs:3d} (4ch)", res))
        if bs == 1:
            h = [ref[i * 4] for i in range(352, 1024)]
            b, a = fit_biquad_from_impulse(h)
            fz, Qz = inv_bilin(b[0], b[1], b[2])
            fp, Qp = inv_bilin(a[0], a[1], a[2])
            print(f"  inv_bilin: fz={fz:.6f} Qz={Qz:.6f} | fp={fp:.6f} Qp={Qp:.6f}")

    # 2) Multi-block-size real audio check (non-multiple-of-8 length: 1031 frames)
    in_sys = oracle.read_f32(oracle.CAPTURES_DIR / "system_sounds_v075_Poff" / "00_in.f32")
    seg = in_sys[: 1031 * 2]
    for bs in (1, 3, 4, 5, 7, 8, 9, 12, 16, 256, 512):
        ref = oracle.run_box("LSM", seg, in_ch=2, mvsc=0.75, block_size=bs, protection="off", pilot="off")
        stage.reset()
        pred = stage.process_interleaved(seg, block_size=bs)
        res = oracle.compare_f32(ref, pred)
        print(oracle.fmt_cmp(f"sys1031 bs={bs:3d} (4ch)", res))


if __name__ == "__main__":
    main()
