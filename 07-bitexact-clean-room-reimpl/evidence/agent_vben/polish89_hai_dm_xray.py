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

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex


def f32_to_hex(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def hex_to_f32(h): return struct.unpack("<f", struct.pack("<I", h))[0]


def run_m2_ora_batch(amps, fc=60.0, p3=4.0, bs=1):
    # Each amp needs 1 fresh oracle run? Let's just run 16-sample impulse per amp (fast! ~1ms each)
    m0s = []
    for a in amps:
        inter = array.array("f", [0.0] * 32)
        inter[0] = a; inter[1] = a
        out = oracle.run_box("VirtBass", inter, block_size=bs, overrides=[
            ("VirtBass", 1, 2.0), ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3))
        ])
        m0s.append(out[0])
    return m0s


def main():
    # 1. Measure m0 for a = 1.0 + k * 2^-23 (k = 0..128) at fc=60, p3=4, bs=1!
    base_a = f32_to_hex(1.0)
    amps = [hex_to_f32(base_a + k) for k in range(129)]
    m0s = run_m2_ora_batch(amps, 60.0, 4.0, 1)
    hexes = [f32_to_hex(v) for v in m0s]
    dm = np.array([hexes[i+1] - hexes[i] for i in range(128)], dtype=np.int32)
    print("dm[0..127] =", dm.tolist())
    print(f"Counts of dm values: { {int(v): int(np.sum(dm==v)) for v in sorted(set(dm))} }")
    print(f"Indices where dm==0: {np.where(dm==0)[0].tolist()}")
    print(f"Indices where dm==2: {np.where(dm==2)[0].tolist()}")
    print(f"Indices where dm>=3: {np.where(dm>=3)[0].tolist()}")

    # FFT of (dm - mean(dm)) to reveal exact multiplier mantissas!
    x = dm.astype(np.float64) - np.mean(dm)
    F = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(128, 1.0)
    top = np.argsort(F)[-8:][::-1]
    print("\nTop 8 FFT frequencies of dm (freq f => mantissa M = 1+f or 2-f):")
    for idx in top:
        f = freqs[idx]
        print(f"  f={f:.5f} (period={1/f if f>0 else 0:6.2f}) amp={F[idx]:6.2f} => M_lo={1+f:.5f} or M_hi={2-f:.5f}")

    # 2. Also do a dense scan of a in [1.0, 2.0) with 128 exact 7-bit points (Wait: at fc=60, b0_lp^2 is 19 bits,
    # so let's check where r(a) = m0/(6*yl0) jumps across [1.0, 2.0)!)
    lp4 = design_butt_lp_f32(60.0, 2, 48000.0) * 2
    b0_lp = lp4[0][0]
    amps2 = [f32((128 + k) / 128.0) for k in range(128)]
    m0s2 = run_m2_ora_batch(amps2, 60.0, 4.0, 1)
    rs = []
    for a, m0 in zip(amps2, m0s2):
        yl0 = f32(f32(a * b0_lp) * b0_lp)
        rs.append(m0 / (6.0 * yl0))
    rs = np.array(rs, dtype=np.float64)
    # Find points where |r[i+1] - r[i]| is largest!
    dr = np.diff(rs) / 1.8189894e-12  # in ULPs of g_tot
    big = np.where(np.abs(dr) > 0.9)[0]
    print(f"\nBig jumps in r(a) across [1.0, 2.0) (128 pts):")
    for i in big:
        # Product a * 1.0078125 = yl0_mantissa
        ym_lo = amps2[i] * (1.0 + 2**-8 + 2**-18)
        ym_hi = amps2[i+1] * (1.0 + 2**-8 + 2**-18)
        print(f"  k={i:3d} a=[{amps2[i]:.5f},{amps2[i+1]:.5f}] ym=[{ym_lo:.5f},{ym_hi:.5f}] 2/ym={2.0/(0.5*(ym_lo+ym_hi)):.5f} dr={dr[i]:+.3f} ULP")


if __name__ == "__main__":
    main()
