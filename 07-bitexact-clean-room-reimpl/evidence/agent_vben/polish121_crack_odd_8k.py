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
from stages.stage02_virtbass import (
    design_butt_hp_f32, design_butt_lp_f32, design_elliptic_ai_f32
)

SCRATCH = Path("/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_vben")
sys.path.insert(0, str(SCRATCH))
from polish93_hai_fullband_tf import run_vdsp, snr_db


def f2u(x): return struct.unpack("<I", struct.pack("<f", f32(x)))[0]
def u2f(h): return struct.unpack("<f", struct.pack("<I", h))[0]


def run_mon3_alc0_nld0(xn, lp48, wet_sos, ai48, bs=1, post_delay=0, pol=1.0):
    N = len(xn)
    yl = run_vdsp(lp48, xn, bs)
    y8 = array.array("f", [yl[i] for i in range(0, N, 6)])
    u8 = array.array("f", [v if v > 0.0 else 0.0 for v in y8])
    w8 = run_vdsp(wet_sos, u8, bs)
    if pol < 0.0:
        w8 = array.array("f", [-v for v in w8])
    if post_delay:
        w8 = array.array("f", [0.0] * post_delay + list(w8[:-post_delay]))
    up = array.array("f", [0.0] * N)
    for idx, i in enumerate(range(0, N, 6)):
        up[i] = w8[idx]
    return np.array(run_vdsp(ai48, up, bs), dtype=np.float32)


def main():
    sr = 48000.0; sr8 = 8000.0; N = 4096
    rng = np.random.default_rng(77)
    xn = array.array("f", [f32(float(v)) for v in rng.uniform(-0.4, 0.4, N)])
    inter = array.array("f", [0.0] * (2 * N))
    for i, v in enumerate(xn): inter[2*i] = v; inter[2*i+1] = v

    fc = 119.65323638916016
    f_hi = 374.98126220703125
    lp48 = design_butt_lp_f32(fc, 4, sr) * 2
    ai48 = design_elliptic_ai_f32(7, 1.0, 100.0, 2000.0, sr)

    # 1. Crack ODD_LP (p5=6 -> oh5=3, p6=4 -> oh6=2)!
    print("=== 1. Crack ODD_LP (p5=6, p6=4, Mon=3, ALC=0, NLD=0) @ bs=1 and bs=512 ===")
    ora_lp1 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=1, overrides=[
        ("VirtBass",0,0.0),("VirtBass",1,3.0),("VirtBass",5,6.0),("VirtBass",6,4.0),("VirtBass",9,0.0)
    ]), 2)[0], dtype=np.float32)
    ora_lp5 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=512, overrides=[
        ("VirtBass",0,0.0),("VirtBass",1,3.0),("VirtBass",5,6.0),("VirtBass",6,4.0),("VirtBass",9,0.0)
    ]), 2)[0], dtype=np.float32)

    hp8_2 = design_butt_hp_f32(fc, 2, sr8)
    lp8_3 = design_butt_lp_f32(f_hi, 3, sr8)  # [2nd, 1st]
    s2_lp, s1_lp = lp8_3[0], lp8_3[1]
    b0_1, _, _, a1_1, _ = s1_lp

    # Wait: test ALL combinations for 1st-order LP section + section ordering + a1/b0 +-2 ULP!
    # Also test: what if Butt3_LP 1st-order is a1 = f32((k-1)/(k+1)) vs (sin-1)/cos vs b = [0, b0, b0] vs [b0, b0, 0] + z^-1!
    # Also test: LR6_LP = 2 x Butt3_LP -> [2nd, 1st, 2nd, 1st] vs [2nd, 2nd, 1st, 1st] vs [2nd, 2nd, 2nd_combined_1st_pair]!!
    # WHOA!! WAIT A SECOND!!
    # WHAT IF TWO 1ST-ORDER SECTIONS (1+z^-1)/(1+a1 z^-1) ARE COMBINED INTO A SINGLE 2ND-ORDER BIQUAD:
    #   (b0^2 * (1 + 2 z^-1 + z^-2)) / (1 + 2*a1 z^-1 + a1^2 z^-2) ?!?!
    # AND WHAT ABOUT LR6_HP = TWO 1ST-ORDER HP SECTIONS COMBINED INTO ONE BIQUAD?!
    # TEST THAT TOO!!
    b0_sq = f32(b0_1 * b0_1)
    s1_pair_lp = (b0_sq, f32(2.0 * b0_sq), b0_sq, f32(2.0 * a1_1), f32(a1_1 * a1_1))
    s1_lp_d1 = (0.0, b0_1, b0_1, a1_1, 0.0)

    lp_cands = [
        ("cur: hp2+hp2+[2nd,1st]+[2nd,1st] + d1", hp8_2*2 + [s2_lp, s1_lp, s2_lp, s1_lp], 1),
        ("ord: hp2+hp2+[2nd,2nd,1st,1st] + d1",   hp8_2*2 + [s2_lp, s2_lp, s1_lp, s1_lp], 1),
        ("ord: hp2+hp2+[1st,2nd,1st,2nd] + d1",   hp8_2*2 + [s1_lp, s2_lp, s1_lp, s2_lp], 1),
        ("d1-in-1stB: [2nd,1st,2nd,1st_d1]",      hp8_2*2 + [s2_lp, s1_lp, s2_lp, s1_lp_d1], 0),
        ("d1-in-1stA: [2nd,1st_d1,2nd,1st]",      hp8_2*2 + [s2_lp, s1_lp_d1, s2_lp, s1_lp], 0),
        ("d1-in-2211: [2nd,2nd,1st,1st_d1]",      hp8_2*2 + [s2_lp, s2_lp, s1_lp, s1_lp_d1], 0),
        ("paired-1st: [2nd,2nd,pair] + d1",       hp8_2*2 + [s2_lp, s2_lp, s1_pair_lp], 1),
        ("2nd-order a1/b0 check: da1=+1",         hp8_2*2 + [s2_lp, (f32(0.5*(1+u2f(f2u(a1_1)-1))), f32(0.5*(1+u2f(f2u(a1_1)-1))), 0.0, u2f(f2u(a1_1)-1), 0.0)]*2, 1),
        ("2nd-order a1/b0 check: da1=-1",         hp8_2*2 + [s2_lp, (f32(0.5*(1+u2f(f2u(a1_1)+1))), f32(0.5*(1+u2f(f2u(a1_1)+1))), 0.0, u2f(f2u(a1_1)+1), 0.0)]*2, 1),
    ]
    for nm, wsos, pd in lp_cands:
        m1 = run_mon3_alc0_nld0(xn, lp48, wsos, ai48, 1, pd, 1.0)
        m5 = run_mon3_alc0_nld0(xn, lp48, wsos, ai48, 512, pd, 1.0)
        d1 = int(np.sum(np.frombuffer(m1.tobytes(), np.uint32) != np.frombuffer(ora_lp1.tobytes(), np.uint32)))
        d5 = int(np.sum(np.frombuffer(m5.tobytes(), np.uint32) != np.frombuffer(ora_lp5.tobytes(), np.uint32)))
        print(f"  {nm:40s}: bs1={snr_db(m1.astype(np.float64), ora_lp1.astype(np.float64)):7.2f} dB ({d1:4d}) | bs512={snr_db(m5.astype(np.float64), ora_lp5.astype(np.float64)):7.2f} dB ({d5:4d})")

    # Also test Butt3_LP 2nd-order section using f32(d = 2*sinf(pi/6)) vs exact d = 1.0f!!
    # WAIT A SECOND!! CHECK 2.0f * sinf(pi/6)!!
    w0 = f32(f32(f32(2.0 * f32(math.pi)) * f32(f_hi)) / f32(sr8))
    sn = libm.sinf(ctypes.c_float(w0)); cs = libm.cosf(ctypes.c_float(w0))
    ang = f32(f32(math.pi) / f32(6.0))
    d_sin = f32(2.0 * libm.sinf(ctypes.c_float(ang)))
    print(f"\n  CHECK 2*sinf(pi/6) = {d_sin:.10f} ({f2u(d_sin):#010x}) vs 1.0f ({f2u(1.0):#010x})")
    # Check 2nd-order s2_lp with d = 1.0f exact vs 2*sinf(pi/6)!
    alpha_1 = f32(0.5 * sn)
    a2_1 = f32(f32(1.0 - alpha_1) / f32(1.0 + alpha_1))
    a1_2 = f32(-cs * f32(1.0 + a2_1))
    b0_2 = f32(f32(f32(1.0 + a2_1) + a1_2) * 0.25)
    s2_d1 = (b0_2, f32(2.0 * b0_2), b0_2, a1_2, a2_1)
    print(f"  s2_lp (sinf): {[hex(f2u(v)) for v in s2_lp]}")
    print(f"  s2_lp (d=1) : {[hex(f2u(v)) for v in s2_d1]}")
    for nm, wsos, pd in [
        ("s2(d=1) + s1 + d1",            hp8_2*2 + [s2_d1, s1_lp, s2_d1, s1_lp], 1),
        ("s2(d=1) + s1 + s1_d1",         hp8_2*2 + [s2_d1, s1_lp, s2_d1, s1_lp_d1], 0),
        ("s2(d=1) + s2(d=1) + s1 + s1d1",hp8_2*2 + [s2_d1, s2_d1, s1_lp, s1_lp_d1], 0),
    ]:
        m1 = run_mon3_alc0_nld0(xn, lp48, wsos, ai48, 1, pd, 1.0)
        m5 = run_mon3_alc0_nld0(xn, lp48, wsos, ai48, 512, pd, 1.0)
        d1 = int(np.sum(np.frombuffer(m1.tobytes(), np.uint32) != np.frombuffer(ora_lp1.tobytes(), np.uint32)))
        d5 = int(np.sum(np.frombuffer(m5.tobytes(), np.uint32) != np.frombuffer(ora_lp5.tobytes(), np.uint32)))
        print(f"  {nm:40s}: bs1={snr_db(m1.astype(np.float64), ora_lp1.astype(np.float64)):7.2f} dB ({d1:4d}) | bs512={snr_db(m5.astype(np.float64), ora_lp5.astype(np.float64)):7.2f} dB ({d5:4d})")

    # 2. Crack ODD_HP (p5=4 -> oh5=2, p6=6 -> oh6=3)!
    print("\n=== 2. Crack ODD_HP (p5=4, p6=6, Mon=3, ALC=0, NLD=0) @ bs=1 and bs=512 ===")
    ora_hp1 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=1, overrides=[
        ("VirtBass",0,0.0),("VirtBass",1,3.0),("VirtBass",5,4.0),("VirtBass",6,6.0),("VirtBass",9,0.0)
    ]), 2)[0], dtype=np.float32)
    ora_hp5 = np.array(oracle.deinterleave(oracle.run_box("VirtBass", inter, block_size=512, overrides=[
        ("VirtBass",0,0.0),("VirtBass",1,3.0),("VirtBass",5,4.0),("VirtBass",6,6.0),("VirtBass",9,0.0)
    ]), 2)[0], dtype=np.float32)

    lp8_2 = design_butt_lp_f32(f_hi, 2, sr8)
    hp8_3 = design_butt_hp_f32(fc, 3, sr8)  # [2nd, 1st]
    s2_hp, s1_hp = hp8_3[0], hp8_3[1]
    bh0, _, _, ah1, _ = s1_hp
    s1_hp_d1 = (0.0, bh0, f32(-bh0), ah1, 0.0)
    s1_hp_neg = (f32(-bh0), bh0, 0.0, ah1, 0.0)
    s1_hp_d1_neg = (0.0, f32(-bh0), bh0, ah1, 0.0)
    bh_sq = f32(bh0 * bh0)
    s1_pair_hp = (bh_sq, f32(-2.0 * bh_sq), bh_sq, f32(2.0 * ah1), f32(ah1 * ah1))
    s1_pair_hp_neg = (f32(-bh_sq), f32(2.0 * bh_sq), f32(-bh_sq), f32(2.0 * ah1), f32(ah1 * ah1))

    hp_cands = [
        ("cur: [2nd,1st,2nd,1st]+lp2+lp2 -d1",  [s2_hp, s1_hp, s2_hp, s1_hp] + lp8_2*2, 1, -1.0),
        ("d1-in-1stB: [2nd,1st,2nd,1st_d1] -1", [s2_hp, s1_hp, s2_hp, s1_hp_d1] + lp8_2*2, 0, -1.0),
        ("d1neg-1stB: [2nd,1st,2nd,1st_d1n]",   [s2_hp, s1_hp, s2_hp, s1_hp_d1_neg] + lp8_2*2, 0, 1.0),
        ("d1-in-1stA: [2nd,1st_d1,2nd,1st] -1", [s2_hp, s1_hp_d1, s2_hp, s1_hp] + lp8_2*2, 0, -1.0),
        ("ord: [2nd,2nd,1st,1st_d1] -1",        [s2_hp, s2_hp, s1_hp, s1_hp_d1] + lp8_2*2, 0, -1.0),
        ("paired-1st: [2nd,2nd,pair] -d1",      [s2_hp, s2_hp, s1_pair_hp] + lp8_2*2, 1, -1.0),
        ("paired-1st-neg: [2nd,2nd,pair_n] d1", [s2_hp, s2_hp, s1_pair_hp_neg] + lp8_2*2, 1, 1.0),
    ]
    for da in [-1, 0, 1]:
        a1t = u2f(f2u(ah1) + da)
        b0t = f32(f32(1.0 - a1t) * 0.5)
        st1 = (b0t, f32(-b0t), 0.0, a1t, 0.0)
        st1d = (0.0, f32(-b0t), b0t, a1t, 0.0)
        hp_cands.append((f"da1={da:+d} [2nd,1st,2nd,1st_d1n]", [s2_hp, st1, s2_hp, st1d] + lp8_2*2, 0, 1.0))
        hp_cands.append((f"da1={da:+d} cur -d1",               [s2_hp, st1, s2_hp, st1] + lp8_2*2, 1, -1.0))

    for nm, wsos, pd, pol in hp_cands:
        m1 = run_mon3_alc0_nld0(xn, lp48, wsos, ai48, 1, pd, pol)
        m5 = run_mon3_alc0_nld0(xn, lp48, wsos, ai48, 512, pd, pol)
        d1 = int(np.sum(np.frombuffer(m1.tobytes(), np.uint32) != np.frombuffer(ora_hp1.tobytes(), np.uint32)))
        d5 = int(np.sum(np.frombuffer(m5.tobytes(), np.uint32) != np.frombuffer(ora_hp5.tobytes(), np.uint32)))
        print(f"  {nm:40s}: bs1={snr_db(m1.astype(np.float64), ora_hp1.astype(np.float64)):7.2f} dB ({d1:4d}) | bs512={snr_db(m5.astype(np.float64), ora_hp5.astype(np.float64)):7.2f} dB ({d5:4d})")


if __name__ == "__main__":
    main()
