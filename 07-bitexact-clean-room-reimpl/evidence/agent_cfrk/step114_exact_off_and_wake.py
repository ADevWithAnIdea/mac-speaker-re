import array, math, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

box = "ControlFreakLF"
T_eff = 0.9999976754188538 * (10.0 ** (-3.0 / 20.0))

def eval_case(tp, L):
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box, sig, 2, block_size=512, overrides=[(box, 16, 0), (box, 6, tp)])
    def mg(blk, o0, o1):
        m = 10.0
        for off in range(o0, o1):
            f = blk * 512 + off
            if f >= 24 and abs(L[f - 24]) > 1e-4:
                g = out[2 * f] / L[f - 24]
                if g < m: m = g
        return m
    return mg(2, 0, 512), mg(3, 0, 100), mg(6, 0, 100), out

print("=== 1. TP=0 single sample ratio=1.005, sweep off in block 2 ===")
for off in [430, 440, 450, 460, 470, 480, 485, 486, 487, 488, 489, 490, 500, 511]:
    L = [0.1] * (8 * 512)
    L[2*512 + off] = T_eff * 1.005
    for i in range(6*512 + 400, 6*512 + 420): L[i] = 0.95
    g2, g3, g6, _ = eval_case(0, L)
    st = "FROZEN" if (g3 > 0.99999 and g6 < 0.9999) else ("drained" if g3 < 0.9999 else "done_in_b2")
    print(f"  off={off:3d} (512-off={512-off:2d}): g2={g2:.6f} g3={g3:.6f} g6s={g6:.6f} -> {st}")

print("\n=== 2. Smooth-ramp wake-up threshold in block 6 (both TP=1 and TP=0) ===")
for tp in [0, 1]:
    # Freeze in block 2:
    # For TP=0: single sample at off=450, ratio=1.005
    # For TP=1: [-0.45, 0.45, 0.45, -0.45] at off=501..504
    lo, hi = 0.40, 0.80
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        L = [0.1] * (8 * 512)
        if tp == 0:
            L[2*512 + 450] = T_eff * 1.005
        else:
            for k, v in enumerate([-0.45, 0.45, 0.45, -0.45]):
                L[2*512 + 501 + k] = v
        # Smooth cosine ramp in block 6 from off=200..450 peaking at mid
        for k in range(200):
            L[6*512 + 200 + k] = 0.1 + (mid - 0.1) * 0.5 * (1.0 - math.cos(2.0 * math.pi * k / 200.0))
        _, g3, g6, _ = eval_case(tp, L)
        woke = (g6 < 0.9999)
        if woke:
            hi = mid
        else:
            lo = mid
    print(f"  TP={tp}: stays_asleep={lo:.8f} (lo/T={lo/T_eff:.6f}), wakes_up={hi:.8f} (hi/T={hi/T_eff:.6f}, hi*1.084148/T={hi*1.084148/T_eff:.6f})")

print("\n=== 3. Inspect idle-block tail count after a big spike in block 2 (TP=0 and TP=1) ===")
for tp in [0, 1]:
    # Put big spike at block 2 off=100 (fully drained inside block 2! off 100..198)
    # Check which blocks run vDSP_conv (output != exact delayed input)!
    L = [0.1234567] * (10 * 512)
    L[2*512 + 100] = 1.0
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    out = oracle.run_box(box, sig, 2, block_size=512, overrides=[(box, 16, 0), (box, 6, tp)])
    flags = []
    for b in range(10):
        neq = sum(1 for off in range(512) if (b*512+off) >= 24 and out[2*(b*512+off)] != sig[2*(b*512+off-24)])
        flags.append(f"b{b}:{neq}")
    print(f"  TP={tp} spike@b2.100: " + " ".join(flags))

print("\n=== 4. Inspect stepped_pink TP=0 loc 3..8 ===")
cap_dir = oracle.CAPTURES_DIR / "stepped_pink_v100_Pdef"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
s0, s1 = 708096, 743936
sub = oracle.interleave([chs_in[0][s0:s1], chs_in[1][s0:s1]])
o_sat = oracle.run_box(box, sub, 2, block_size=512, overrides=[(box, 14, 0)])
o_tp0 = oracle.run_box(box, o_sat, 2, block_size=512, overrides=[(box, 16, 0), (box, 6, 0)])
for b in range(3, 10):
    f0 = b * 512
    pk = max(max(abs(o_sat[2*f]), abs(o_sat[2*f+1])) for f in range(f0, f0+512))
    # find min gain and exact eq count
    neq = 0
    mg = 10.0
    last_lt1 = -1
    for off in range(512):
        f = f0 + off
        if f < 24: continue
        iL, iR = o_sat[2*(f-24)], o_sat[2*(f-24)+1]
        oL, oR = o_tp0[2*f], o_tp0[2*f+1]
        if oL != iL or oR != iR: neq += 1
        if abs(iL) >= abs(iR) and abs(iL) > 1e-4: g = oL / iL
        elif abs(iR) > 1e-4: g = oR / iR
        else: continue
        if g < mg: mg = g
        if g < 0.99999: last_lt1 = off
    print(f"  loc {b:2d} (gblk {(s0//512)+b}): pk_sat={pk:.6f} min_g={mg:.6f} last_lt1={last_lt1:3d} neq={neq}/512")
