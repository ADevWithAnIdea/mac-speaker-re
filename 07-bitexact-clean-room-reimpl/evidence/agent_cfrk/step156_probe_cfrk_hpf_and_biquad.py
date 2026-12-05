import array, math, struct, sys
from pathlib import Path

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

def f2u(x): return struct.unpack("<I", struct.pack("<f", x))[0]

box = "ControlFreakHF"
N = 512
imp = array.array("f", [0.0] * (N * 2))
imp[0] = 1.0

print("=== 1. Probe AUControlFreak built-in HPF (param 12=1, 13=7000, 21=order) ===")
for order in [2, 4]:
    outs = {}
    for bs in [1, 2, 4, 8, 512]:
        outs[bs] = oracle.run_box(box, imp, 2, block_size=bs,
                                  overrides=[(box, 14, 0), (box, 16, 0), (box, 12, 1), (box, 13, 7000.0), (box, 21, order)])
    d12 = sum(1 for a, b in zip(outs[1], outs[2]) if a != b)
    d24 = sum(1 for a, b in zip(outs[2], outs[4]) if a != b)
    d48 = sum(1 for a, b in zip(outs[4], outs[8]) if a != b)
    d85 = sum(1 for a, b in zip(outs[8], outs[512]) if a != b)
    print(f"  HPF order={order} @ 7000 Hz: bs diffs (1v2={d12}, 2v4={d24}, 4v8={d48}, 8v512={d85})")
    print(f"    y[0..5] = {[f'{outs[512][2*i]:+.10f} ({hex(f2u(outs[512][2*i]))})' for i in range(6)]}")

# Compare order=2 @ 7000 Hz against bilinear Butterworth 2nd-order!
K = math.tan(math.pi * 7000.0 / 48000.0)
q = 1.0 / math.sqrt(2.0)
norm = 1.0 / (1.0 + K / q + K * K)
b0 = norm; b1 = -2*norm; b2 = norm; a1 = 2*(K*K - 1)*norm; a2 = (1 - K/q + K*K)*norm
print(f"\n  Bilinear Butter2 @ 7000 Hz: b0={b0:+.10f} ({hex(f2u(b0))}), y[1]={b1-a1*b0:+.10f}")
# Compute exact 4th-order Butter4 @ 7000 Hz y[0] = b0_1 * b0_2!
b0_tot = 1.0
for k in (1, 3):
    qk = 1.0 / (2.0 * math.cos(math.pi * k / 8.0))
    b0_tot *= 1.0 / (1.0 + K / qk + K * K)
print(f"  Bilinear Butter4 @ 7000 Hz: y[0]=b0_1*b0_2={b0_tot:+.10f} ({hex(f2u(b0_tot))})")

print("\n=== 2. Check L=+10k, R=-10k (out-of-phase!) on HF sat_only os=0 de=0 ===")
# Does detector sum L+R or compute stereo energy (eL+eR)?
M = 40 * 512
L_in = array.array("f", [0.0] * (M * 2))
L_out = array.array("f", [0.0] * (M * 2))
for i in range(M):
    lo = 0.5 * math.sin(2*math.pi*200.0*i/48000.0)
    hi = 0.01 * math.sin(2*math.pi*10000.0*i/48000.0)
    L_in[2*i] = lo + hi; L_in[2*i+1] = lo + hi
    L_out[2*i] = lo + hi; L_out[2*i+1] = lo - hi
r_in  = oracle.run_box(box, L_in,  2, block_size=512, overrides=[(box, 14, 0), (box, 1, 0), (box, 19, 0)])
r_out = oracle.run_box(box, L_out, 2, block_size=512, overrides=[(box, 14, 0), (box, 1, 0), (box, 19, 0)])
# Compare ch0 of block 35!
b = 35
diff_ch0 = max(abs(r_in[2*(b*512+i)] - r_out[2*(b*512+i)]) for i in range(512))
print(f"  In-phase vs Out-of-phase ch0 max_diff at blk 35 = {diff_ch0:.3e} (0 => stereo energy, large => mono sum!)")
