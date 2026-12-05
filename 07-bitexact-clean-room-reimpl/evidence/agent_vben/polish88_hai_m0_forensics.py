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
from polish22_antoniou_ellip import f32hex, ulp_diff


def f32_to_hex(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def hex_to_f32(h): return struct.unpack("<f", struct.pack("<I", h))[0]


def run_m2_ora(x_mono, fc=60.0, p3=4.0, bs=1):
    n = len(x_mono)
    inter = array.array("f", [0.0] * (2 * n))
    for i in range(n): inter[2*i] = x_mono[i]; inter[2*i+1] = x_mono[i]
    out = oracle.run_box("VirtBass", inter, block_size=bs, overrides=[
        ("VirtBass", 1, 2.0), ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3))
    ])
    return np.array(oracle.deinterleave(out, 2)[0], dtype=np.float32)


def main():
    print("=== 1. Anti-denormal / linearity / symmetry check on Monitor=2 (fc=60 & fc=230, p3=4, bs=1) ===")
    for fc in [60.0, 230.0]:
        for a in [0.0, 1e-10, 1e-5, 1.0, -1.0, 2.0, 100.0, 1024.0]:
            x = [0.0] * 16; x[0] = f32(a)
            m = run_m2_ora(x, fc, 4.0, 1)
            print(f"  fc={fc:5.1f} a={a:+10.3e}: m[0]={m[0]:+.10e} ({f32hex(m[0])}) m[1]={m[1]:+.10e} m[5]={m[5]:+.10e}")

    print("\n=== 2. Check exact power-of-2 scaling invariance: m(2*a) == 2*m(a)? ===")
    for fc in [60.0, 230.0]:
        x1 = [0.0] * 16; x1[0] = 1.0
        x2 = [0.0] * 16; x2[0] = 2.0
        x8 = [0.0] * 16; x8[0] = 1024.0
        m1 = run_m2_ora(x1, fc, 4.0, 1)
        m2 = run_m2_ora(x2, fc, 4.0, 1)
        m8 = run_m2_ora(x8, fc, 4.0, 1)
        print(f"  fc={fc:5.1f}: diffs(m(2)-2*m(1))={int(np.sum(m2 != 2.0*m1))}/16, diffs(m(1024)-1024*m(1))={int(np.sum(m8 != 1024.0*m1))}/16")

    print("\n=== 3. Dense mantissa scan at fc=60, p3=4, bs=1: find exact exponent-crossing breakpoints! ===")
    lp4 = design_butt_lp_f32(60.0, 2, 48000.0) * 2
    b0_lp = lp4[0][0]
    # 64 exact 6-bit mantissas a = (64+k)/64 in [1.0, 2.0)
    # Wait: b0_lp = 0x37808000 = (1 + 2^-9)*2^-16 -> b0_lp^2 = (1 + 2^-8 + 2^-18)*2^-32 (19 bits)
    # So for 5-bit mantissas (k=0..31, a=(32+k)/32), a*b0_lp^2 is EXACT to 24 bits!
    amps = [f32((32 + k) / 32.0) for k in range(32)]
    m0s = []
    yl0s = []
    for a in amps:
        x = [0.0] * 16; x[0] = a
        m = run_m2_ora(x, 60.0, 4.0, 1)
        yl0 = f32(f32(a * b0_lp) * b0_lp)
        m0s.append(float(m[0]))
        yl0s.append(yl0)

    # Check exactness of yl0
    ex_err = max(abs(y - float(a)*float(b0_lp)*float(b0_lp)) for a, y in zip(amps, yl0s))
    print(f"  Max yl0 rounding error on 32 5-bit mantissas: {ex_err:.3e}")

    # Check consecutive hex diffs of m0!
    hexes = [f32_to_hex(v) for v in m0s]
    diffs = [hexes[i+1] - hexes[i] for i in range(len(hexes)-1)]
    print(f"  Mean hex step = {np.mean(diffs):.2f}, min={min(diffs)}, max={max(diffs)}")
    for i in range(len(diffs)):
        du = diffs[i] - np.mean(diffs)
        r = m0s[i] / (6.0 * yl0s[i])
        flag = " <--- BIG!" if abs(du) > 0.7 else ""
        print(f"  k={i:2d} a={amps[i]:.5f} m0=0x{hexes[i]:08x} step=0x{diffs[i]:x} ({du:+.2f}) r={r:.12e}{flag}")

    # 4. ALSO CHECK: does LR4_LP(60) actually have b0_lp = 0x37808000, OR slightly different?!
    # Compare m0 at a=1.0 vs a=1.0+2^-23 (1 ULP step in a!)
    print("\n=== 4. Micro-step probe: a = 1.0 + k * 2^-23 (k = 0..15) at fc=60, p3=4, bs=1 ===")
    base_a = f32_to_hex(1.0)
    m_micro = []
    for k in range(16):
        a = hex_to_f32(base_a + k)
        x = [0.0] * 16; x[0] = a
        m = run_m2_ora(x, 60.0, 4.0, 1)
        m_micro.append(f32_to_hex(float(m[0])))
    dm = [m_micro[i+1] - m_micro[i] for i in range(15)]
    print("  m0 hexes:", [f"0x{h:08x}" for h in m_micro[:8]])
    print("  dm (+1 ULP in a):", dm)
    # Compare with our single-mul and 4-mul models!
    for nm, seq in [
        ("pre6 (1+1 mul)", [b0_lp, b0_lp, f32(6.0), hex_to_f32(0x37ace4e5)]),
        ("fold6 (1 mul)",  [b0_lp, b0_lp, hex_to_f32(0x3901abac)]),
    ]:
        hm = []
        for k in range(16):
            v = hex_to_f32(base_a + k)
            for c in seq: v = f32(v * c)
            hm.append(f32_to_hex(v))
        print(f"  {nm:16s} dm:", [hm[i+1] - hm[i] for i in range(15)])


if __name__ == "__main__":
    main()
