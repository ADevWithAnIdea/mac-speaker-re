import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32, libm
from stages.stage02_virtbass import design_butt_lp_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")


def f2u(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def u2f(h): return struct.unpack("<f", struct.pack("<I", h))[0]


def design_butt_lp_f64_to_f32(fc, order, sr):
    w0 = 2.0 * math.pi * fc / sr
    sn = math.sin(w0); cs = math.cos(w0)
    sos = []
    for j in range(order // 2):
        ang = (2 * j + 1) * math.pi / (2 * order)
        d = 2.0 * math.sin(ang)
        alpha = 0.5 * sn * d
        a2 = (1.0 - alpha) / (1.0 + alpha)
        a1 = -cs * (1.0 + a2)
        b0 = (1.0 - cs) * 0.5 / (1.0 + alpha)
        sos.append((f32(b0), f32(2.0 * b0), f32(b0), f32(a1), f32(a2)))
    if order % 2 == 1:
        k = math.tan(math.pi * fc / sr)
        a1 = (k - 1.0) / (k + 1.0)
        b0 = k / (k + 1.0)
        sos.append((f32(b0), f32(b0), 0.0, f32(a1), 0.0))
    return sos


def main():
    sr = 48000.0
    print("=== 1. Check Oracle m2[0] / (6 * yl0) across fc and p3 (H_AI is constant!) ===")
    rng = np.random.default_rng(42)
    amps = [f32(float(v)) for v in rng.uniform(0.5, 2.0, 16)]

    configs = [
        (40.0, 4), (60.0, 4), (80.0, 4), (100.0, 4), (119.65323638916016, 4),
        (150.0, 4), (200.0, 4), (230.0, 4),
        (60.0, 8), (119.65323638916016, 8), (230.0, 8),
        (119.65323638916016, 2), (119.65323638916016, 6),
    ]
    for fc, p3 in configs:
        oh = (p3 + 1) // 2
        lp_bg = design_butt_lp_f32(fc, oh, sr) * 2
        lp_64 = design_butt_lp_f64_to_f32(fc, oh, sr) * 2
        ratios_bg = []
        ratios_64 = []
        for a in amps:
            inter = array.array("f", [0.0] * 32); inter[0] = a; inter[1] = a
            out = oracle.run_box("VirtBass", inter, block_size=1, overrides=[
                ("VirtBass", 1, 2.0), ("VirtBass", 2, fc), ("VirtBass", 3, float(p3))
            ])
            v_bg = a
            for s in lp_bg: v_bg = f32(v_bg * s[0])
            v_64 = a
            for s in lp_64: v_64 = f32(v_64 * s[0])
            sign = -1.0 if (oh % 2 == 1) else 1.0
            ratios_bg.append(out[0] / (6.0 * sign * v_bg))
            ratios_64.append(out[0] / (6.0 * sign * v_64))
        m_bg = float(np.mean(ratios_bg)); s_bg = float(np.std(ratios_bg))
        m_64 = float(np.mean(ratios_64)); s_64 = float(np.std(ratios_64))
        ulp = math.ldexp(1.0, -39)  # 1 ULP near 2.06e-5 (2^-16 * 2^-23 = 2^-39)
        ref = u2f(0x37ace4e5)
        print(f"  fc={fc:7.2f} p3={p3} (oh={oh}): bg_h0={m_bg:.10e} ({(m_bg-ref)/ulp:+7.2f}u, std={s_bg/ulp:.2f}u) | f64_h0={m_64:.10e} ({(m_64-ref)/ulp:+7.2f}u)")

    # 2. Check bs=1 vs bs=4 vs bs=8 on m2[0] across 16 amps!
    print("\n=== 2. Check m2[0] bs=1 vs bs=4 vs bs=8 across 16 amps (fc=60 p3=4 and fc=119.653 p3=8) ===")
    for fc, p3 in [(60.0, 4), (119.65323638916016, 8)]:
        d14 = 0; d18 = 0
        for a in amps:
            inter = array.array("f", [0.0] * 32); inter[0] = a; inter[1] = a
            o1 = oracle.run_box("VirtBass", inter, block_size=1, overrides=[("VirtBass",1,2.0),("VirtBass",2,fc),("VirtBass",3,float(p3))])[0]
            o4 = oracle.run_box("VirtBass", inter, block_size=4, overrides=[("VirtBass",1,2.0),("VirtBass",2,fc),("VirtBass",3,float(p3))])[0]
            o8 = oracle.run_box("VirtBass", inter, block_size=8, overrides=[("VirtBass",1,2.0),("VirtBass",2,fc),("VirtBass",3,float(p3))])[0]
            if f2u(o1) != f2u(o4): d14 += 1
            if f2u(o1) != f2u(o8): d18 += 1
        print(f"  fc={fc:7.2f} p3={p3}: diffs(bs1 vs bs4)={d14}/16, diffs(bs1 vs bs8)={d18}/16")

    # 3. Check Monitor=3 ALC=1 NLD=0 (or 1) with x[0]=100.0, p3=4, p5=4, p6=4!
    print("\n=== 3. Check Monitor=3 ALC=1 NLD=0 with x[0]=100.0 (u[0]=1.2f clamped!) ===")
    for nld in [0, 1, 3]:
        inter = array.array("f", [0.0] * 64); inter[0] = 100.0; inter[1] = 100.0
        out = oracle.run_box("VirtBass", inter, block_size=1, overrides=[
            ("VirtBass", 0, 1.0), ("VirtBass", 1, 3.0), ("VirtBass", 2, 100.0),
            ("VirtBass", 3, 4.0), ("VirtBass", 4, 400.0), ("VirtBass", 5, 4.0),
            ("VirtBass", 6, 4.0), ("VirtBass", 9, float(nld)),
        ])
        print(f"  nld={nld}: out[0..5] = {[f'{out[2*i]:.8e}' for i in range(6)]}")


if __name__ == "__main__":
    main()
