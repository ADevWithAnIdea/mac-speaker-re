import array
import cmath
import ctypes
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp


def f32(x): return ctypes.c_float(x).value
def u32(x): return struct.unpack("I", struct.pack("f", float(x)))[0]


def eval_ir_freq(h, f, sr=48000.0):
    w = -2.0 * math.pi * f / sr
    re = im = 0.0
    for n, x in enumerate(h):
        ang = w * n
        re += x * math.cos(ang)
        im += x * math.sin(ang)
    return complex(re, im)


def main():
    # 0. Quick check on 1st-order a1 formula at all 8 frequencies including 119.65323638916016!
    print("=== 0. Check 1st-order a1 formula across all 8 frequencies ===")
    targets_1st = [
        (20.0, 0xbf7f54a7),
        (50.0, 0xbf7e5477),
        (100.0, 0xbf7cabb4),
        (119.65323638916016, 0xbf7c057f),
        (200.0, 0xbf796258),
        (300.0, 0xbf7623a6),
        (374.98126220703125, 0xbf73bb9d),
        (500.0, 0xbf6fc52a),
    ]
    sr = 48000.0
    sr_f = f32(sr)
    pi_f = f32(math.pi)
    for name, fn in [
        ("f64 (tan-1)/(tan+1)", lambda f: f32((math.tan(math.pi * f / sr) - 1.0) / (math.tan(math.pi * f / sr) + 1.0))),
        ("f32 (tanf-1)/(tanf+1)", lambda f: f32(f32(mp.libm.tanf(f32(pi_f * f32(f) / sr_f)) - 1.0) / f32(mp.libm.tanf(f32(pi_f * f32(f) / sr_f)) + 1.0))),
        ("f32 (1-cot)/(1+cot)", lambda f: (lambda c: f32(f32(1.0 - c) / f32(1.0 + c)))(f32(1.0 / mp.libm.tanf(f32(pi_f * f32(f) / sr_f))))),
        ("f32 -cosf(w)/(1+sinf(w))", lambda f: (lambda w: f32(-mp.libm.cosf(w) / f32(1.0 + mp.libm.sinf(w))))(f32(f32(2.0 * pi_f) * f32(f) / sr_f))),
        ("f32 (sinf(w)-1)/cosf(w)", lambda f: (lambda w: f32(f32(mp.libm.sinf(w) - 1.0) / mp.libm.cosf(w)))(f32(f32(2.0 * pi_f) * f32(f) / sr_f))),
        ("f32 (tanf(w/2)-1)/(tanf(w/2)+1)", lambda f: (lambda k: f32(f32(k - 1.0) / f32(k + 1.0)))(mp.libm.tanf(f32(f32(f32(2.0 * pi_f) * f32(f) / sr_f) * f32(0.5))))),
        ("f64 -(1-sin(w))/cos(w)", lambda f: f32(-(1.0 - math.sin(2.0 * math.pi * f / sr)) / math.cos(2.0 * math.pi * f / sr))),
        ("f64 -cos(w)/(1+sin(w))", lambda f: f32(-math.cos(2.0 * math.pi * f / sr) / (1.0 + math.sin(2.0 * math.pi * f / sr)))),
        ("f32 -(1-k)/(1+k) with f64 k", lambda f: (lambda k: f32(-f32(1.0 - k) / f32(1.0 + k)))(f32(math.tan(math.pi * f / sr)))),
        ("f32 (k-1)/(k+1) with k=sinf(w/2)/cosf(w/2)", lambda f: (lambda h: (lambda k: f32(f32(k - 1.0) / f32(k + 1.0)))(f32(mp.libm.sinf(h) / mp.libm.cosf(h))))(f32(pi_f * f32(f) / sr_f))),
        ("f32 -exp(-2*pi*f/sr)", lambda f: f32(-math.exp(-2.0 * math.pi * f / sr))),
        ("f32 -expf(-2*pi*f/sr)", lambda f: f32(-mp.libm.expf(f32(-f32(2.0 * pi_f) * f32(f) / sr_f)))),
    ]:
        diffs = [u32(fn(f)) - t for f, t in targets_1st]
        tot = sum(abs(d) for d in diffs)
        print(f"  [tot={tot:3d}] {name:42s}: {diffs}")

    N = 4096
    imp_mid = array.array("f", [0.0] * (N * 2))
    imp_mid[0] = 1.0
    imp_mid[1] = 1.0

    print("\n=== 1. Monitor=2 dependence on params 2,3,4,5,6 ===")
    m2_base = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=[("VirtBass", 1, 2.0)]), 2)[0]
    for pid, val, name in [
        (3, 4.0, "HP_Order=4"),
        (3, 6.0, "HP_Order=6"),
        (4, 200.0, "BP_Upper_Freq=200"),
        (5, 2.0, "BP_Upper_Order=2"),
        (6, 2.0, "BP_Lower_Order=2"),
    ]:
        m2_o = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=[("VirtBass", 1, 2.0), ("VirtBass", pid, val)]), 2)[0]
        c = oracle.compare_f32(m2_base, m2_o)
        print(f"  Mon=2 {name:20s}: exact={c['exact']} max_abs={c['max_abs']:.3e}")

    print("\n=== 2. Monitor=2 block-size dependence (bs=1,2,3,4,5,6,7,8,12,16,24,48,512) ===")
    for bs in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 48):
        m2_b = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid[:1024 * 2], block_size=bs, overrides=[("VirtBass", 1, 2.0)]), 2)[0]
        c = oracle.compare_f32(m2_base[:1024], m2_b)
        print(f"  Mon=2 bs={bs:3d} vs 512: exact={c['exact']} diffs={c['diffs']:4d} max_ulp={c['max_ulp']:9d} max_abs={c['max_abs']:.3e} first={c['first_diff']}")

    print("\n=== 3. Monitor=2 frequency response vs LR8_LP(fc) ===")
    params = oracle.get_box_params("AID37_general", "VirtBass")
    fc = float(params[2]["val"])
    for f in (20, 40, 60, 80, 100, 119.653236, 150, 200, 300, 500, 1000, 4000, 8000):
        H = eval_ir_freq(m2_base, f)
        print(f"  f={f:8.2f} Hz: |H_m2|={20*math.log10(max(1e-30, abs(H))):+8.3f} dB, ph={math.degrees(cmath.phase(H)):+8.2f} deg")

    print("\n=== 4. Monitor=2 exact first 30 samples for p3=4 (LR4 LP!) and p3=8 (stock) ===")
    m2_p4 = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid[:512 * 2], block_size=512, overrides=[("VirtBass", 1, 2.0), ("VirtBass", 3, 4.0)]), 2)[0]
    print("  p3=4 m2[0..29]:")
    for i in range(0, 30, 6):
        print(f"    [{i:2d}..{i+5:2d}]: " + " ".join(f"{x:+.6e}" for x in m2_p4[i:i + 6]))
    print("  stock m2[0..29]:")
    for i in range(0, 30, 6):
        print(f"    [{i:2d}..{i+5:2d}]: " + " ".join(f"{x:+.6e}" for x in m2_base[i:i + 6]))

    print("\n=== 5. Check lp_m (Dry_full - HP_side) vs Monitor=2 passed through AP3_lo + AP3_hi + delay! ===")
    # Also check for p3=4, p5=4, p6=4 (ZERO latency!)
    imp_s = array.array("f", [0.0] * (N * 2))
    imp_s[0] = 1.0; imp_s[1] = -1.0
    dry_44 = oracle.deinterleave(oracle.run_box("VirtBass", imp_mid, block_size=512, overrides=[
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 7, -100.0), ("VirtBass", 8, 0.0)
    ]), 2)[0]
    hp_44 = oracle.deinterleave(oracle.run_box("VirtBass", imp_s, block_size=512, overrides=[
        ("VirtBass", 3, 4.0), ("VirtBass", 5, 4.0), ("VirtBass", 6, 4.0), ("VirtBass", 7, -100.0), ("VirtBass", 8, 0.0)
    ]), 2)[0]
    lp_44 = array.array("f", [a - b for a, b in zip(dry_44, hp_44)])
    nz_lp44 = [i for i, v in enumerate(lp_44) if abs(v) > 0][:10]
    print(f"  p3=4,p5=4,p6=4 lp_44 first_nz={nz_lp44}")
    print(f"  lp_44[0..23]: " + " ".join(f"{x:+.3e}" for x in lp_44[:24]))


if __name__ == "__main__":
    main()
