"""Step 14: Diagnose the two saturator discrepancies (Section 2 x in [-1,1] and Section 3 system_sounds)."""
import array
import math
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from mac_primitives import f32

ov = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0), ("ControlFreakLF", 10, 1), ("ControlFreakLF", 17, 20.0)]

print("=== 1. CHECK SYMMETRY y(-x) vs -y(x) AND RAMP [-1, +1] ===")
xs = [0.001 * k for k in range(-1000, 1001, 5)]
sig = array.array("f", [0.0] * (len(xs) * 2))
for i, x in enumerate(xs):
    sig[i*2] = x; sig[i*2+1] = x
ref = oracle.run_box("ControlFreakLF", sig, in_ch=2, block_size=len(xs), overrides=ov)
for idx in [0, 50, 100, 150, 199, 200, 201, 250, 300, 350, 400]:
    x = xs[idx]
    y = ref[idx*2]
    y_neg = ref[(400 - idx)*2]
    print(f"  idx={idx:3d} x={x:+7.3f}: y={y:+12.9f}  y(-x)={y_neg:+12.9f}  y+y(-x)={y+y_neg:+.3e}")

print("\n=== 2. CHECK ACTUAL c3 PER BLOCK ON system_sounds LF sat_only_os0 ===")
cap_dir = oracle.CAPTURES_DIR / "system_sounds_v100_Poff"
tone3 = oracle.read_f32(cap_dir / "08_Tone3.f32")
chs_in = oracle.deinterleave(tone3, 4)
N_ss = 16384
lf_sub = oracle.interleave([chs_in[0][:N_ss], chs_in[1][:N_ss]])
ov_lf = [("ControlFreakLF", 14, 0), ("ControlFreakLF", 16, 1), ("ControlFreakLF", 1, 0), ("ControlFreakLF", 19, 0)]
ref_lf = oracle.run_box("ControlFreakLF", lf_sub, in_ch=2, block_size=512, overrides=ov_lf)

c1 = 1.0117267370223999
c3_max = 0.1534217000
for pos in range(0, N_ss, 512):
    # Pick sample with largest |x| in block
    bi = max(range(pos, pos + 512), key=lambda k: abs(chs_in[0][k]))
    x = chs_in[0][bi]
    y = ref_lf[bi*2]
    if abs(x) > 0.05:
        c3_obs = (c1 * x - y) / (x**3)
        sdb_obs = 10.0 * math.log10(max(c3_obs / c3_max, 1e-12))
    else:
        c3_obs = float("nan"); sdb_obs = float("nan")
    # Also check first and last loud sample in block to see if c3 is constant across block!
    print(f"  blk {pos//512:2d} (pos={pos:5d}): max|x|={abs(x):.5f} at k={bi} -> c3_obs={c3_obs:.7f}, S_dB_obs={sdb_obs:+8.4f}")

# Check if c3 varies WITHIN block 9 (pos=4608..5119)
print("\n  Check within block 9 (pos=4608..5119):")
for k in range(4608, 5120, 32):
    x = chs_in[0][k]
    y = ref_lf[k*2]
    if abs(x) > 0.05:
        c3_obs = (c1 * x - y) / (x**3)
        sdb_obs = 10.0 * math.log10(max(c3_obs / c3_max, 1e-12))
        print(f"    k={k:4d}: x={x:+9.6f} y={y:+9.6f} c3={c3_obs:.7f} S_dB={sdb_obs:+8.4f}")
