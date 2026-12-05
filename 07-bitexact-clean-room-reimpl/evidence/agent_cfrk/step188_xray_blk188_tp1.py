import array, struct, sys, math
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def u2f(u): return struct.unpack("<f", struct.pack("<I", u))[0]

cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
chs_in = oracle.deinterleave(oracle.read_f32(cap_dir / "08_Tone3.f32"), 4)
lf_in = oracle.interleave([chs_in[0], chs_in[1]])

box = "ControlFreakLF"
# Run ONLY blocks 185..192 (4096 frames around blk 188 = frames 94720..98816) at bs=512 AND bs=1!
f0 = 185 * 512
f1 = 193 * 512
seg = lf_in[2*f0 : 2*f1]
o512 = oracle.run_box(box, seg, 2, block_size=512, overrides=[(box, 16, 0), (box, 6, 1)])
o1   = oracle.run_box(box, seg, 2, block_size=1,   overrides=[(box, 16, 0), (box, 6, 1)])
o512_tp0 = oracle.run_box(box, seg, 2, block_size=512, overrides=[(box, 16, 0), (box, 6, 0)])

# Compare o512 vs o1!
d15 = [(i, o512[i], o1[i], f2u(o512[i])-f2u(o1[i])) for i in range(len(seg)) if f2u(o512[i]) != f2u(o1[i])]
print(f"Oracle bs=512 vs bs=1 on seg (8 blks around blk188): {len(d15)} diffs")
if d15:
    print("  first 10:", [(f0+i//2, i%2, f"{f2u(a):08x}", f"{f2u(b):08x}", du) for i,a,b,du in d15[:10]])

# Where does o512 differ from delayed input (i.e. where is limiting active)?
# Delayed input at frame k is seg[2*(k-24)]!
lim_frames = []
for k in range(24, len(seg)//2):
    xL, yL = seg[2*(k-24)], o512[2*k]
    if abs(xL) > 0.05:
        g = yL / xL
        if g < 0.99999:
            lim_frames.append((f0 + k, g, yL, xL))
print(f"Limiting active frames in seg: {len(lim_frames)}, range={lim_frames[0][0]}..{lim_frames[-1][0]}, min_g={min(x[1] for x in lim_frames):.9f}")

# Check exact peak frames around 96380..96620 using P18_old and P38_new!
p18_old = [-0.008985052, 0.016120173, -0.028804940, 0.051531751,
           -0.110726977, 1.052304268, 0.148649097, -0.064348511,
            0.035940055, -0.021273397, 0.011891911, 0.001849819]
p38_new = [-0.0204805918, 0.0358079597, -0.0630271882, 0.1099342480,
           -0.2168296576, 0.8440634012, 0.5034250617, -0.1802290976,
            0.0964567065, -0.0560242422, 0.0317117572, -0.0315798596]
T_eff = u2f(0x3f353bd4)
phs = [list(reversed(p18_old)), list(reversed(p38_new)), p38_new, p18_old]
pnames = ["p78(rev18)", "p58(rev38)", "p38", "p18"]

print("\nTop TP peaks > T_eff in 96350..96650:")
for f in range(96350, 96650):
    best = (0.0, "")
    for c in (0, 1):
        v = abs(chs_in[c][f])
        if v > best[0]: best = (v, f"raw_c{c}")
        for pi, ph in enumerate(phs):
            s = sum(ph[m] * chs_in[c][f - m] for m in range(12))
            if abs(s) > best[0]: best = (abs(s), f"{pnames[pi]}_c{c}")
    if best[0] > T_eff:
        print(f"  f={f} (f%512={f%512:3d}, f%16={f%16:2d}): pk={best[0]:.9f} ({best[1]}) g_inst={T_eff/best[0]:.9f}")
