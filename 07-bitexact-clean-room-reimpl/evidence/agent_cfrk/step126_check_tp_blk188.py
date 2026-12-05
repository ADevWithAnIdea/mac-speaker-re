import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage09_cfrk import Stage09ControlFreak

def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

p18_old = [-0.008985052, 0.016120173, -0.028804940, 0.051531751,
           -0.110726977, 1.052304268, 0.148649097, -0.064348511,
            0.035940055, -0.021273397, 0.011891911, 0.001849819]
p38_old = [-0.020480744, 0.035808526, -0.063027567, 0.109933159,
           -0.216828023, 0.844061378, 0.503425050, -0.180230121,
            0.096458769, -0.056024095, 0.031711332, -0.031579370]

p18_new = [-0.0089852773, 0.0161200315, -0.0288048126, 0.0515317880,
           -0.1107270345, 1.0523042679, 0.1486493498, -0.0643485412,
            0.0359401815, -0.0212733652, 0.0118919024, 0.0018494299]
p38_new = [-0.0204805918, 0.0358079597, -0.0630271882, 0.1099342480,
           -0.2168296576, 0.8440634012, 0.5034250617, -0.1802290976,
            0.0964567065, -0.0560242422, 0.0317117572, -0.0315798596]

# CHECK! Run a pure DC=0.80 block through TP=1 oracle!
# Wait: on pure DC=0.80, EVERY phase outputs 0.80 * Sum(phase)!
# Since Sum(p18)=1.084148 > Sum(p38)=1.053228, p18 wins!
N = 4 * 512
L = [0.0] * N
for i in range(2*512 + 180, 2*512 + 220): L[i] = 0.8
for i in range(2*512 + 230, 2*512 + 250): L[i] = 0.5
sig = oracle.interleave([array.array("f", L), array.array("f", L)])
out = oracle.run_box("ControlFreakLF", sig, 2, block_size=512, overrides=[("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)])
T_eff = u2f(0x3f353bd4)
g_dc = out[2*(2*512 + 256)] / 0.5
pk_dc = T_eff / g_dc
print(f"DC=0.80: pk_oracle = {pk_dc:.10f}, pk/0.8 = {pk_dc/0.8:.10f}")
print(f"  Sum(p18_old) = {sum(p18_old):.10f}")
print(f"  Sum(p18_new) = {sum(p18_new):.10f}")

# Now inspect blk 188 of system_sounds LF lim_only TP=1!
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
lf_in = oracle.interleave([chs_in[0], chs_in[1]])
ref_tp1 = oracle.run_box("ControlFreakLF", lf_in, 2, block_size=512, overrides=[("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)])

# Find the exact peak frames in blk 188 (frames 96256..96768)
print("\n=== Analyzing blk 188 peaks (frames 96350..96620) ===")
def eval_tp_at(f, p18, p38):
    phases = [list(reversed(p18)), list(reversed(p38)), p38, p18]
    names = ["p18_rev", "p38_rev", "p38", "p18"]
    best = (0.0, "raw", -1)
    for c in (0, 1):
        v = abs(chs_in[c][f])
        if v > best[0]: best = (v, f"raw_c{c}", -1)
        for pi, ph in enumerate(phases):
            s = 0.0
            for m in range(12):
                s += ph[m] * chs_in[c][f - m]
            if abs(s) > best[0]:
                best = (abs(s), f"{names[pi]}_c{c}", pi)
    return best

# Find local maxima > T_eff in 96350..96620
for f in range(96380, 96610):
    b_old = eval_tp_at(f, p18_old, p38_old)
    b_new = eval_tp_at(f, p18_new, p38_new)
    if b_old[0] > 0.78 or b_new[0] > 0.78:
        print(f"  f={f}: old=({b_old[0]:.9f}, {b_old[1]})  new=({b_new[0]:.9f}, {b_new[1]})  diff={b_new[0]-b_old[0]:+.3e}")

# WAIT A SECOND! Check WHICH direction our p18/p38 is reversed in step125 vs stage09_cfrk.c!
# Test on oracle: put a 3-sample asymmetric pulse [0.5, 1.0, 0.2] at [199, 200, 201] and compare oracle vs old vs new!
print("\n=== Direct check: 12-tap random test vectors on oracle vs old vs new ===")
import random
rng = random.Random(42)
for trial in range(10):
    vec = [rng.uniform(-0.8, 0.8) for _ in range(12)]
    L = [0.0] * N
    for k, v in enumerate(vec): L[2*512 + 195 + k] = v
    for k in range(230, 250): L[2*512 + k] = 0.5
    sig = oracle.interleave([array.array("f", L), array.array("f", L)])
    o_ref = oracle.run_box("ControlFreakLF", sig, 2, block_size=512, overrides=[("ControlFreakLF", 16, 0), ("ControlFreakLF", 6, 1)])
    g_ref = min(o_ref[2*(2*512 + o)] / 0.5 for o in range(254, 270))
    if g_ref > 0.999: continue
    pk_ref = T_eff / g_ref
    # Compute max over all n of L using p18_old/p38_old vs p18_new/p38_new
    def max_pk(p18, p38):
        phs = [list(reversed(p18)), list(reversed(p38)), p38, p18]
        best = 0.0
        best_info = ""
        for n in range(195, 220):
            if abs(L[2*512+n]) > best: best = abs(L[2*512+n]); best_info = f"raw@{n}"
            for pi, ph in enumerate(phs):
                s = sum(ph[m] * L[2*512 + n - m] for m in range(12))
                if abs(s) > best: best = abs(s); best_info = f"ph{pi}@{n}"
        return best, best_info
    pk_o, info_o = max_pk(p18_old, p38_old)
    pk_n, info_n = max_pk(p18_new, p38_new)
    print(f"  trial {trial}: ref={pk_ref:.9f} | old-ref={pk_o-pk_ref:+.3e} ({info_o}) | new-ref={pk_n-pk_ref:+.3e} ({info_n})")
