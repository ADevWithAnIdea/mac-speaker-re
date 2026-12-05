import array
import ctypes
import math
import struct
import sys
from pathlib import Path
import numpy as np
from scipy import signal

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32
from stages.stage02_virtbass import design_butt_lp_f32, design_elliptic_ai_f32

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish22_antoniou_ellip import design_antoniou_ellip, f32hex, ulp_diff

lib_v = ctypes.CDLL(str(SCRATCH / "libvdsp_bq1_test.dylib"))
_f32p = ctypes.POINTER(ctypes.c_float)
_f64p = ctypes.POINTER(ctypes.c_double)
lib_v.run_vdsp_biquadm1.argtypes = [_f64p, ctypes.c_int, _f32p, _f32p, ctypes.c_size_t, ctypes.c_size_t]


def hex_to_f32(h):
    return struct.unpack("<f", struct.pack("<I", h))[0]


def f32_to_hex(x):
    return struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def add_ulp(x, d):
    return hex_to_f32(f32_to_hex(x) + d)


def snr_db(a, b):
    e = np.sum((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if e == 0 else 10.0 * math.log10(np.sum(b.astype(np.float64) ** 2) / e)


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
    # === PART 1: Check m2[0] on 20 mantissas for post6 (yl0 * g * 6) and f32-normalized unity_DC ===
    print("=== 1. Check m2[0] across 20 random mantissas (fc=230, p3=4, bs=1) ===")
    lp4 = design_butt_lp_f32(230.0, 2, 48000.0) * 2
    b0_lp = lp4[0][0]
    rng = np.random.default_rng(42)
    amps = [f32(float(v)) for v in rng.uniform(0.5, 2.0, 20)]
    obs = []
    for a in amps:
        x = [0.0] * 16; x[0] = a
        m0 = float(run_m2_ora(x, 230.0, 4.0, 1)[0])
        yl0 = f32(f32(a * b0_lp) * b0_lp)
        obs.append((a, yl0, f32(6.0 * yl0), m0))

    for dg in range(-3, 3):
        g = hex_to_f32(0x37ace4e6 + dg)
        ulps = [ulp_diff(f32(f32(yl0 * g) * 6.0), m0) for (_, yl0, _, m0) in obs]
        print(f"  post6 g=0x{0x37ace4e6+dg:08x}: max|ulp|={max(abs(u) for u in ulps)}, zero={ulps.count(0):2d}/20, ulps={ulps}")

    # Test scipy ellip unity_dc & all_on_s0 too!
    sos_sp = signal.ellip(7, 1.0, 100.0, 2000.0 / 24000.0, output="sos")
    # Also check Antoniou exact (use_naive_u=False) vs naive (use_naive_u=True)!
    _, sd_naive = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=True, q_terms=8)
    _, sd_exact = design_antoniou_ellip(7, 1.0, 100.0, 2000.0, 48000.0, use_naive_u=False, q_terms=8)
    print(f"\n  g_tot naive = {math.prod(s[0] for s in sd_naive):.12e} ({f32hex(math.prod(s[0] for s in sd_naive))})")
    print(f"  g_tot exact = {math.prod(s[0] for s in sd_exact):.12e} ({f32hex(math.prod(s[0] for s in sd_exact))})")
    print("  Diff exact vs naive (ULPs):")
    for i in range(4):
        s1, s2 = sd_exact[i], sd_naive[i]
        print(f"    s{i}: db0={ulp_diff(s1[0], s2[0]):+3d}, db1n={ulp_diff(s1[1]/s1[0], s2[1]/s2[0]):+3d}, da1={ulp_diff(s1[3], s2[3]):+3d}, da2={ulp_diff(s1[4], s2[4]):+3d}")

    # === PART 2: Compare naive vs exact vs scipy on Monitor=2 (wn bs=1, 4, 8) and DC step (bs=8)! ===
    print("\n=== 2. Compare Antoniou naive vs exact vs scipy on wn (bs=1, 4, 8) ===")
    rng2 = np.random.default_rng(123)
    wn = array.array("f", [f32(float(v)) for v in rng2.standard_normal(4096) * 0.25])
    o1 = run_m2_ora(wn, 230.0, 4.0, 1)
    o4 = run_m2_ora(wn, 230.0, 4.0, 4)
    o8 = run_m2_ora(wn, 230.0, 4.0, 8)
    ups = {}
    for bs in (1, 4, 8):
        yl = run_vdsp(lp4, wn, bs)
        up = array.array("f", [0.0] * len(wn))
        for i in range(0, len(wn), 6): up[i] = f32(6.0 * float(yl[i]))
        ups[bs] = up

    def mk_on0(sd):
        g = math.prod(s[0] for s in sd)
        return [
            (1.0, f32(sd[2][1]/sd[2][0]), 1.0, f32(sd[2][3]), f32(sd[2][4])),
            (1.0, f32(sd[3][1]/sd[3][0]), 1.0, f32(sd[3][3]), f32(sd[3][4])),
            (1.0, f32(sd[1][1]/sd[1][0]), 1.0, f32(sd[1][3]), f32(sd[1][4])),
            (f32(g), f32(g), 0.0, f32(sd[0][3]), 0.0),
        ]

    for nm, sd in [("Antoniou naive", sd_naive), ("Antoniou exact", sd_exact)]:
        sos = mk_on0(sd)
        print(f"  {nm:16s} on_s0    | bs1={snr_db(run_vdsp(sos, ups[1], 1), o1):7.2f} bs4={snr_db(run_vdsp(sos, ups[4], 4), o4):7.2f} bs8={snr_db(run_vdsp(sos, ups[8], 8), o8):7.2f}")
        sos_u = [tuple(f32(v) for v in sd[i]) for i in (2, 3, 1, 0)]
        print(f"  {nm:16s} unity_dc | bs1={snr_db(run_vdsp(sos_u, ups[1], 1), o1):7.2f} bs4={snr_db(run_vdsp(sos_u, ups[4], 4), o4):7.2f} bs8={snr_db(run_vdsp(sos_u, ups[8], 8), o8):7.2f}")

    # === PART 3: 1D ULP scan of EVERY coefficient of H_AI (on_s0 AND unity_dc) on bs=1 and bs=8! ===
    print("\n=== 3. 1D ULP coordinate scan (+-4 ULPs) around Antoniou naive on_s0 ===")
    base = [list(s) for s in mk_on0(sd_naive)]
    sec_names = ["s2", "s3", "s1", "s0"]
    c_names = ["b0", "b1", "b2", "a1", "a2"]
    for si in range(4):
        for ci in range(5):
            if base[si][ci] == 0.0 or (si < 3 and ci in (0, 2)):
                continue
            if si == 3 and ci == 1:
                continue  # move b0 & b1 together for s0!
            best1 = (-1, 0)
            best8 = (-1, 0)
            row1, row8 = [], []
            for d in range(-4, 5):
                cand = [list(s) for s in base]
                cand[si][ci] = add_ulp(base[si][ci], d)
                if si == 3 and ci == 0:
                    cand[si][1] = cand[si][0]
                s1 = snr_db(run_vdsp(cand, ups[1], 1), o1)
                s8 = snr_db(run_vdsp(cand, ups[8], 8), o8)
                row1.append(s1); row8.append(s8)
                if s1 > best1[0]: best1 = (s1, d)
                if s8 > best8[0]: best8 = (s8, d)
            print(f"  {sec_names[si]}.{c_names[ci]} | bs1 best={best1[0]:6.2f} (d={best1[1]:+2d}) | bs8 best={best8[0]:6.2f} (d={best8[1]:+2d}) | bs8: " + " ".join(f"{v:5.1f}" for v in row8))

    # === PART 4: 2D ULP scan along constant-DC-gain valley (d_a1 = +k, d_a2 = -2k) for s1, s2, s3! ===
    print("\n=== 4. Scan constant-DC-gain valley (da1=+k, da2=-2k, k=-4..+4) for s2, s3, s1 ===")
    for si in range(3):
        print(f"  Section {sec_names[si]}:")
        for k in range(-4, 5):
            for da2_off in (-1, 0, 1):
                cand = [list(s) for s in base]
                cand[si][3] = add_ulp(base[si][3], k)
                cand[si][4] = add_ulp(base[si][4], -2 * k + da2_off)
                s1 = snr_db(run_vdsp(cand, ups[1], 1), o1)
                s4 = snr_db(run_vdsp(cand, ups[4], 4), o4)
                s8 = snr_db(run_vdsp(cand, ups[8], 8), o8)
                if s1 > 120.5 or s8 > 116.5:
                    print(f"    da1={k:+2d}, da2={-2*k+da2_off:+3d}: bs1={s1:7.2f} bs4={s4:7.2f} bs8={s8:7.2f}")


if __name__ == "__main__":
    main()
