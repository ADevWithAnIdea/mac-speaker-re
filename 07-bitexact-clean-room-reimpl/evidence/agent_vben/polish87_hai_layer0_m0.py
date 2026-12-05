import array
import ctypes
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
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff


def f32_to_hex(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def hex_to_f32(h): return struct.unpack("<f", struct.pack("<I", h))[0]


def run_m2_ora(x_mono, fc=60.0, p3=4.0, bs=1, extra_ov=()):
    n = len(x_mono)
    inter = array.array("f", [0.0] * (2 * n))
    for i in range(n): inter[2*i] = x_mono[i]; inter[2*i+1] = x_mono[i]
    ov = [("VirtBass", 1, 2.0), ("VirtBass", 2, float(fc)), ("VirtBass", 3, float(p3))] + list(extra_ov)
    out = oracle.run_box("VirtBass", inter, block_size=bs, overrides=ov)
    return np.array(oracle.deinterleave(out, 2)[0], dtype=np.float32)


def main():
    # 0. Verify H_AI is completely independent of p4, p5, p6, p7, p8, p9!
    x0 = [0.0] * 16; x0[0] = 1.0
    ref = run_m2_ora(x0, 60.0, 4.0, 1)
    for nm, ov in [
        ("p4=200", [("VirtBass", 4, 200.0)]),
        ("p5=2",   [("VirtBass", 5, 2.0)]),
        ("p6=2",   [("VirtBass", 6, 2.0)]),
        ("p7=-20", [("VirtBass", 7, -20.0)]),
        ("p8=-20", [("VirtBass", 8, -20.0)]),
    ]:
        o = run_m2_ora(x0, 60.0, 4.0, 1, extra_ov=ov)
        print(f"  Mon=2 invariance ({nm:6s}): diffs={int(np.sum(o != ref))}/16")

    # 1. Probe m2[0] on 16 exact 4-bit mantissas + 40 random mantissas at fc=60, p3=4, bs=1!
    lp4 = design_butt_lp_f32(60.0, 2, 48000.0) * 2
    b0_lp = lp4[0][0]
    print(f"\nLR4_LP(60 Hz) b0_lp = {b0_lp:.10e} ({f32hex(b0_lp)})")

    exact_amps = [f32((16 + k) / 16.0) for k in range(16)]
    rng = np.random.default_rng(101)
    rand_amps = [f32(float(v)) for v in rng.uniform(0.5, 2.0, 40)]
    amps = exact_amps + rand_amps

    obs = []
    for a in amps:
        x = [0.0] * 16; x[0] = a
        m = run_m2_ora(x, 60.0, 4.0, 1)
        yl0 = f32(f32(a * b0_lp) * b0_lp)
        up0 = f32(6.0 * yl0)
        obs.append((a, yl0, up0, float(m[0])))

    # Check exactness of yl0 for first 16 amps!
    exact_err = [abs(yl0 - float(a) * float(b0_lp) * float(b0_lp)) for (a, yl0, _, _) in obs[:16]]
    print(f"Max rounding err in yl0 on first 16 amps: {max(exact_err):.3e}")

    print("\n=== 1. Test 1-mul & 2-mul models on ALL 56 mantissas (and first 16 exact mantissas) ===")
    # 1a) pre6: f32(up0 * g)
    for dg in range(-3, 4):
        g = hex_to_f32(0x37ace4e6 + dg)
        u_all = [ulp_diff(f32(up0 * g), m0) for (_, _, up0, m0) in obs]
        u_ex = u_all[:16]
        if max(abs(u) for u in u_all) <= 2:
            print(f"  pre6  g=0x{0x37ace4e6+dg:08x}: exact16 zero={u_ex.count(0):2d}/16 max={max(abs(u) for u in u_ex)} | all56 zero={u_all.count(0):2d}/56 max={max(abs(u) for u in u_all)}")
    # 1b) post6: f32(f32(yl0 * g) * 6.0)
    for dg in range(-3, 4):
        g = hex_to_f32(0x37ace4e6 + dg)
        u_all = [ulp_diff(f32(f32(yl0 * g) * 6.0), m0) for (_, yl0, _, m0) in obs]
        u_ex = u_all[:16]
        if max(abs(u) for u in u_all) <= 2:
            print(f"  post6 g=0x{0x37ace4e6+dg:08x}: exact16 zero={u_ex.count(0):2d}/16 max={max(abs(u) for u in u_ex)} | all56 zero={u_all.count(0):2d}/56 max={max(abs(u) for u in u_all)}")
    # 1c) fold6: f32(yl0 * g6)
    for dg in range(-3, 4):
        g6 = hex_to_f32(0x3901abac + dg)
        u_all = [ulp_diff(f32(yl0 * g6), m0) for (_, yl0, _, m0) in obs]
        u_ex = u_all[:16]
        if max(abs(u) for u in u_all) <= 2:
            print(f"  fold6 g=0x{0x3901abac+dg:08x}: exact16 zero={u_ex.count(0):2d}/16 max={max(abs(u) for u in u_ex)} | all56 zero={u_all.count(0):2d}/56 max={max(abs(u) for u in u_all)}")

    # 2. Check the EXACT rational ratio m0 / yl0 for ALL 56 mantissas!
    ratios = np.array([m0 / yl0 for (_, yl0, _, m0) in obs], dtype=np.float64)
    print(f"\n=== 2. Exact ratio m0 / (6 * yl0) across all 56 mantissas ===")
    r6 = ratios / 6.0
    print(f"  mean = {np.mean(r6):.14e} ({f32hex(np.mean(r6))}), std = {np.std(r6):.3e}")
    print(f"  exact16 mean = {np.mean(r6[:16]):.14e}, std = {np.std(r6[:16]):.3e}")
    print("  First 16 exact mantissas (a, yl0_hex, m0_hex, m0/(6*yl0)):")
    for (a, yl0, up0, m0), rv in zip(obs[:16], r6[:16]):
        print(f"    a={a:.6f} yl0={f32hex(yl0)} m0={f32hex(m0)} r={rv:.12e} (du_vs_e5={(rv - hex_to_f32(0x37ace4e5))/1.8189894e-12:+.3f})")

    # 3. Test 4-multiply unity_DC & raw_antoniou with +-2 ULP search on (b0_0, b0_1, b0_2, b0_3)!
    print("\n=== 3. Exhaustive +-2 ULP search on 4-section b0_i (unity_DC, pre6 / post6 / fold6) ===")
    _, sd = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    b0_base = [f32_to_hex(sd[i][0]) for i in range(4)]  # s0, s1, s2, s3
    print("  Antoniou unity_DC b0 hexes (s0,s1,s2,s3):", [f"0x{h:08x}" for h in b0_base])

    # Check if ANY 4-tuple within +-2 ULP of unity_DC hits 56/56 zeros on pre6 or post6!
    for mode in ["pre6", "post6"]:
        for perm in [(2, 3, 1, 0), (3, 2, 1, 0), (0, 1, 2, 3), (1, 2, 3, 0)]:
            best = (0, None)
            # Only search tuples whose product is within +-2 ULP of target 2.06105855e-5!
            for d0 in range(-2, 3):
                c0 = hex_to_f32(b0_base[0] + d0)
                for d1 in range(-2, 3):
                    c1 = hex_to_f32(b0_base[1] + d1)
                    for d2 in range(-2, 3):
                        c2 = hex_to_f32(b0_base[2] + d2)
                        for d3 in range(-2, 3):
                            c3 = hex_to_f32(b0_base[3] + d3)
                            prod = c0 * c1 * c2 * c3
                            if abs(prod - 2.06105855e-5) > 2.5e-12:
                                continue
                            cs = [c0, c1, c2, c3]
                            seq = [cs[i] for i in perm]
                            zc = 0
                            for (_, yl0, up0, m0) in obs:
                                v = up0 if mode == "pre6" else yl0
                                for c in seq:
                                    v = f32(v * c)
                                if mode == "post6":
                                    v = f32(v * 6.0)
                                if v == m0:
                                    zc += 1
                            if zc > best[0]:
                                best = (zc, (d0, d1, d2, d3))
            print(f"  unity_DC {mode:5s} perm={perm}: best={best[0]:2d}/56 at deltas={best[1]}")

    # 4. Also check 2-mul (b0_a * b0_b) or 3-mul? Wait: what about f32(yl0 * b0_0 * b0_1 * b0_2 * b0_3) with 6 folded into s0/s1/s2/s3!
    print("\n=== 4. Test fold6 into one of the 4 unity_DC b0_i (+-2 ULP) ===")
    for fold_idx in range(4):
        b0_f = [f32_to_hex(sd[i][0] * (6.0 if i == fold_idx else 1.0)) for i in range(4)]
        best = (0, None, None)
        for perm in [(2, 3, 1, 0), (3, 2, 1, 0), (0, 1, 2, 3)]:
            for d0 in range(-2, 3):
                c0 = hex_to_f32(b0_f[0] + d0)
                for d1 in range(-2, 3):
                    c1 = hex_to_f32(b0_f[1] + d1)
                    for d2 in range(-2, 3):
                        c2 = hex_to_f32(b0_f[2] + d2)
                        for d3 in range(-2, 3):
                            c3 = hex_to_f32(b0_f[3] + d3)
                            prod = c0 * c1 * c2 * c3
                            if abs(prod - 6.0 * 2.06105855e-5) > 1.5e-11:
                                continue
                            cs = [c0, c1, c2, c3]
                            seq = [cs[i] for i in perm]
                            zc = 0
                            for (_, yl0, _, m0) in obs:
                                v = yl0
                                for c in seq:
                                    v = f32(v * c)
                                if v == m0:
                                    zc += 1
                            if zc > best[0]:
                                best = (zc, perm, (d0, d1, d2, d3))
        print(f"  fold6 on s{fold_idx}: best={best[0]:2d}/56 perm={best[1]} deltas={best[2]}")


if __name__ == "__main__":
    main()
