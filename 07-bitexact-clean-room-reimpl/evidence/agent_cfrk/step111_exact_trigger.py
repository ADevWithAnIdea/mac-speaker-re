import array, math, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

box = "ControlFreakLF"
T_eff = 0.9999976754188538 * (10.0 ** (-3.0 / 20.0))

# First, check exact peak locations and amplitudes in loc 45, 59, 64 of stepped_pink
cap_dir = oracle.CAPTURES_DIR / "stepped_pink_v100_Pdef"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
s0, s1 = 708096, 743936
sub = oracle.interleave([chs_in[0][s0:s1], chs_in[1][s0:s1]])
o_sat = oracle.run_box(box, sub, 2, block_size=512, overrides=[(box, 14, 0)])

# Compute exact raw peak and TP peak per sample in loc 45, 59, 64 using our model's TP taps
# Actually, let's test BOTH synthetic TP=1 with small peak AND test truncating/scaling o_sat around loc 45!
def run_probe(name, tp, blk2_sig, end_off=505, n_idle_before=2, blk3_amp=0.1, blk6_amp=0.9):
    N = (n_idle_before + 6) * 512
    L = [0.1] * N
    R = [0.1] * N
    b2 = n_idle_before
    start = b2 * 512 + end_off - len(blk2_sig)
    for k, v in enumerate(blk2_sig):
        L[start + k] = v
        R[start + k] = v
    for b in (b2+1, b2+2, b2+3):
        for i in range(b * 512, (b + 1) * 512):
            L[i] = blk3_amp; R[i] = blk3_amp
    for i in range((b2+4) * 512, (b2+5) * 512):
        L[i] = blk3_amp; R[i] = blk3_amp
    for i in range((b2+4) * 512 + 400, (b2+4) * 512 + 420):
        L[i] = blk6_amp; R[i] = blk6_amp

    sig = oracle.interleave([array.array("f", L), array.array("f", R)])
    out = oracle.run_box(box, sig, 2, block_size=512, overrides=[(box, 16, 0), (box, 6, tp)])
    def min_g(blk, off0, off1):
        mg = 10.0
        for off in range(off0, off1):
            f = blk * 512 + off
            inp = L[f - 24]
            if abs(inp) > 1e-4:
                g = out[2 * f] / inp
                if g < mg: mg = g
        return mg
    g2 = min_g(b2, 400, 512)
    g3 = min_g(b2+1, 0, 100)
    g6 = min_g(b2+4, 0, 100)
    frozen = (g3 > 0.99999 and g6 < 0.9999)
    print(f"  {name:44s}: g_b2={g2:.6f}  g_b3={g3:.6f}  g_b6s={g6:.6f}  {'FROZEN!' if frozen else 'drained'}")

print("=== Test A: TP=1 intersample small peaks (end_off=505) ===")
for a in [0.43, 0.45, 0.46, 0.47, 0.48, 0.49, 0.50, 0.52]:
    run_probe(f"TP=1 a={a:.3f}", 1, [-a, a, a, -a])

print("\n=== Test B: TP=1 DC pulse (0.653..0.720) — DC gain of TP is 1.084148! ===")
# Notice: DC = 0.653 * 1.084148 = 0.70795!
for a in [0.654, 0.656, 0.660, 0.670, 0.680, 0.690, 0.700, 0.705, 0.707, 0.708, 0.709, 0.715]:
    run_probe(f"TP=1 DC pulse a={a:.3f} (raw/T={a/T_eff:.4f})", 1, [a]*16)

print("\n=== Test C: Actual o_sat blocks 45..60 scaled by scale factor ===")
for sc in [0.995, 1.0, 1.02, 1.05, 1.07, 1.077, 1.078, 1.08, 1.10]:
    # take blocks 43..50 (8 blocks) where block 45 is index 2, block 46 is index 3, and put a loud spike in block 49 (index 6)
    chunk = array.array("f", o_sat[43*1024 : 51*1024])
    for i in range(len(chunk)):
        chunk[i] *= sc
    # Add wake-up spike in block 6 (loc 49) off 400..410
    for off in range(400, 410):
        chunk[(6*512 + off)*2] = 0.9
        chunk[(6*512 + off)*2 + 1] = 0.9
    out = oracle.run_box(box, chunk, 2, block_size=512, overrides=[(box, 16, 0)])
    # check loc 45 (blk 2), loc 46 (blk 3), loc 49 (blk 6)
    pk2 = max(abs(chunk[i]) for i in range(2*1024, 3*1024))
    def mg(blk, o0, o1):
        m = 10.0
        for off in range(o0, o1):
            f = blk * 512 + off
            iL, iR = chunk[2*(f-24)], chunk[2*(f-24)+1]
            if abs(iL) >= abs(iR) and abs(iL) > 1e-3:
                g = out[2*f] / iL
            elif abs(iR) > 1e-3:
                g = out[2*f+1] / iR
            else: continue
            if g < m: m = g
        return m
    g2 = mg(2, 480, 512)
    g3 = mg(3, 0, 80)
    g6 = mg(6, 0, 80)
    print(f"  o_sat*sc={sc:.3f} (pk_blk45={pk2:.5f}): g_b45={g2:.6f}  g_b46={g3:.6f}  g_b49s={g6:.6f}  {'FROZEN!' if (g3 > 0.99999 and g6 < 0.9999) else 'drained'}")
