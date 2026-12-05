import array, math, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

box = "ControlFreakLF"
T_eff = 0.9999976754188538 * (10.0 ** (-3.0 / 20.0))

def eval_fsm(name, tp, L, R=None, bs=512):
    if R is None: R = L
    sig = oracle.interleave([array.array("f", L), array.array("f", R)])
    out = oracle.run_box(box, sig, 2, block_size=bs, overrides=[(box, 16, 0), (box, 6, tp)])
    def mg(blk, o0, o1):
        m = 10.0
        for off in range(o0, o1):
            f = blk * bs + off
            if f >= 24 and abs(L[f - 24]) > 1e-4:
                g = out[2 * f] / L[f - 24]
                if g < m: m = g
        return m
    g2_min = mg(2, 0, bs)
    g2_last = out[2 * (2*bs + bs - 1)] / L[2*bs + bs - 1 - 24]
    g3_min = mg(3, 0, 100)
    g6_min = mg(6, 0, 100)
    st = "FROZEN!" if (g3_min > 0.99999 and g6_min < 0.9999) else "drained"
    print(f"  {name:52s}: g2m={g2_min:.6f} g2l={g2_last:.6f} g3m={g3_min:.6f} g6s={g6_min:.6f} -> {st}")
    return out

def make_base(n_blk=8, bg=0.1, wake_blk=6, wake_amp=0.95):
    N = n_blk * 512
    L = [bg] * N
    if wake_blk is not None:
        for i in range(wake_blk * 512 + 400, wake_blk * 512 + 420):
            L[i] = wake_amp
    return L

print("=== TEST 1: min(g_sm) vs g_sm[last] (big spike at off=100 + tiny TP spike at off=505) ===")
L = make_base()
for k, v in enumerate([-0.45, 0.45, 0.45, -0.45]):
    L[2*512 + 501 + k] = v
eval_fsm("No early spike (control, should FREEZE)", 1, list(L))
L2 = list(L)
for i in range(2*512 + 100, 2*512 + 110):
    L2[i] = 1.0  # huge spike at off=100, recovered long before off=505!
eval_fsm("Big spike at off=100 + tiny TP at off=505", 1, L2)

print("\n=== TEST 2: TP=0 with g2_last > 0.99 at off=450, 490, 505, 511 ===")
for off, ratio in [(450, 1.005), (490, 1.005), (505, 1.005), (511, 1.005), (450, 1.002), (505, 1.009), (505, 1.015)]:
    L = make_base()
    L[2*512 + off] = T_eff * ratio
    eval_fsm(f"TP=0 single samp off={off} ratio={ratio:.4f}", 0, L)

print("\n=== TEST 3: TP=1 with raw > T_eff AND g2_last > 0.99 (single sample at off=511) ===")
for ratio in [1.001, 1.01, 1.05, 1.2]:
    L = make_base()
    L[2*512 + 511] = T_eff * ratio
    eval_fsm(f"TP=1 single samp off=511 ratio={ratio:.4f}", 1, L)

print("\n=== TEST 4: TP=1 with raw > T_eff at off=500 AND g2_last > 0.99 ===")
# Use single sample [0.71] surrounded by 0.0 -> TP overshoot is small? Check!
for a in [0.71, 0.72, 0.75]:
    L = make_base(bg=0.05)
    L[2*512 + 505] = a
    eval_fsm(f"TP=1 single samp off=505 a={a:.3f} (raw>T)", 1, L)

print("\n=== TEST 5: What wakes up a FROZEN limiter in block 6? ===")
for desc, wake_sig in [
    ("raw=0.95 (loud)", [0.95]*10),
    ("TP-only a=0.45 (raw<T, TP>T, g>0.99)", [-0.45, 0.45, 0.45, -0.45]),
    ("TP-only a=0.60 (raw<T, TP>T, g<0.99)", [-0.60, 0.60, 0.60, -0.60]),
    ("raw=0.65 DC (raw<T, TP<T? No, 0.65*1.084=0.705<T)", [0.65]*20),
    ("raw=0.66 DC (raw<T, TP=0.715>T)", [0.66]*20),
    ("raw=0.60 DC (raw<T, TP=0.65<T)", [0.60]*20),
    ("raw=0.50 DC (raw<T, TP=0.54<T)", [0.50]*20),
]:
    L = make_base(wake_blk=None)
    for k, v in enumerate([-0.45, 0.45, 0.45, -0.45]):
        L[2*512 + 501 + k] = v
    for k, v in enumerate(wake_sig):
        L[6*512 + 400 + k] = v
    eval_fsm(f"Wake test: {desc}", 1, L)

print("\n=== TEST 6: Does block 3 freeze if block 1 was loud (so block 2 was NOT preceded by idle)? ===")
L = make_base()
for i in range(1*512 + 100, 1*512 + 110):
    L[i] = 1.0  # block 1 loud!
for k, v in enumerate([-0.45, 0.45, 0.45, -0.45]):
    L[2*512 + 501 + k] = v
eval_fsm("Block 1 loud, block 2 tiny TP at off=505", 1, L)
L2 = make_base()
for i in range(1*512 + 490, 1*512 + 500):
    L2[i] = 1.0  # block 1 loud at very end, drains into start of block 2!
for k, v in enumerate([-0.45, 0.45, 0.45, -0.45]):
    L2[2*512 + 501 + k] = v
eval_fsm("Block 1 loud at end (drains in blk2) + tiny TP at 505", 1, L2)

print("\n=== TEST 7: Inspect TP=0 768 diffs on stepped_pink ===")
cap_dir = oracle.CAPTURES_DIR / "stepped_pink_v100_Pdef"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
s0, s1 = 708096, 743936
sub = oracle.interleave([chs_in[0][s0:s1], chs_in[1][s0:s1]])
o_sat = oracle.run_box(box, sub, 2, block_size=512, overrides=[(box, 14, 0)])
o_tp0 = oracle.run_box(box, o_sat, 2, block_size=512, overrides=[(box, 16, 0), (box, 6, 0)])
m_tp0 = Stage09ControlFreak.from_introspect(box, enable_sat=0, true_peak=0).process_interleaved(o_sat, 2, 512)
for b in range((s1 - s0) // 512):
    i0, i1 = b * 1024, (b + 1) * 1024
    nd = sum(1 for i in range(i0, i1) if o_tp0[i] != m_tp0[i])
    if nd > 0:
        pk = max(abs(o_sat[i]) for i in range(i0, i1))
        # check if o_tp0 == delayed o_sat (bypassed!) vs m_tp0 == delayed o_sat
        f0 = b * 512
        n_eq_o = sum(1 for f in range(f0, f0+512) if f >= 24 and o_tp0[2*f] == o_sat[2*(f-24)])
        n_eq_m = sum(1 for f in range(f0, f0+512) if f >= 24 and m_tp0[2*f] == o_sat[2*(f-24)])
        print(f"  TP=0 diff loc {b:2d} (gblk {(s0//512)+b}): nd={nd:4d} pk_sat={pk:.6f} | eq_delayed: oracle={n_eq_o}/512 model={n_eq_m}/512")
