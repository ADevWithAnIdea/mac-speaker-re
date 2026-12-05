import array
import math
import random
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
sys.path.insert(0, "/Users/user/.gemini/antigravity-cli/brain/a1686700-e1ea-4d6f-a46f-b0fc0dbcbb01/scratch/agent_norm")
import oracle
import p31_test_full_model_5clips as m
import p33_fix_b3_bugs as m33

SR = 48000
DC_PROBE = 1.0 / 65536.0
k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = struct.unpack("f", struct.pack("f", k200 / (1.0 + k200)))[0]
a1_200 = struct.unpack("f", struct.pack("f", (k200 - 1.0) / (1.0 + k200)))[0]

# 1. Test deadband_up = 0.0 and small offsets on all 5 real clips!
print("=== 1. TEST deadband_up = 0.0 (pure L_I = 10log10(pg/wg) - b3_off) ON 5 REAL CLIPS ===")
for b3_off in (0.691, 1.0, 1.25, 1.5, 2.0):
    for hist_dec in (0.975, 0.985, 0.992, 1.000):
        res = m33.eval_clean(W_init=14.0, hist_dec=hist_dec, rel_gate=18.0,
                             b3_off=b3_off, deadband_up=0.0, deadband_dn=0.0)
        avg = sum(v[0] for v in res.values()) / len(res)
        if avg > 34.0:
            s = " | ".join(f"{c[:5]}:{res[c][0]:5.2f}({res[c][1]:.2f})" for c in m.CLIPS)
            print(f"  off={b3_off:5.3f} dec={hist_dec:.3f}: avg={avg:5.2f} dB || {s}")

# 2. Check steady white/gaussian noise at t=6s: what is L_ref - 10*log10(p) on NOISE vs SINE?!
print("\n=== 2. STEADY GAUSSIAN NOISE vs 12 kHz SINE AT t = 6.0 s (rising & falling!) ===")
rng = random.Random(42)
n = 6 * SR
# Generate steady white noise at RMS = 0.1 (-20 dBFS) on L, DC_PROBE on R
x = array.array("f", [0.0] * (2 * n))
xL = []
for i in range(n):
    s = 0.1 * rng.gauss(0.0, 1.0)
    x[2 * i] = s
    x[2 * i + 1] = DC_PROBE
    xL.append(s)

# Compute exact BS.1770 filtered power of xL (sc_hp=0)
b1_0, b1_1, b1_2 = 1.53512485958697, -2.69169618940638, 1.19839281085285
a1_1, a1_2 = -1.69065929318241, 0.73248077421585
b2_0, b2_1, b2_2 = 1.0, -2.0, 1.0
a2_1, a2_2 = -1.99004745483398, 0.99007225036621
z1 = z2 = z3 = z4 = 0.0
p_sum = 0.0
for i in range(n):
    xi = xL[i]
    t = b1_0*xi + z1; z1 = b1_1*xi - a1_1*t + z2; z2 = b1_2*xi - a1_2*t
    w = b2_0*t + z3; z3 = b2_1*t - a2_1*w + z4; z4 = b2_2*t - a2_2*w
    if i >= SR:
        p_sum += w * w
p_mean = p_sum / (5 * SR)
L_10logp = 10.0 * math.log10(p_mean)

for Li in (-35.0, -6.0):
    ref = oracle.run_box("Norm", x, 2, block_size=512, overrides=[("Norm", 6, 0.0), ("Norm", 10, 0.0), ("Norm", 28, Li)])
    i0 = (n // 512 - 1) * 512
    g1 = ref[2 * (i0 + 511) + 1] / DC_PROBE
    g2 = ref[2 * (i0 + 510) + 1] / DC_PROBE
    u = (g1 + a1_200 * g2) / (2.0 * b0_200)
    Lr = m.inv_curve(20.0 * math.log10(u))
    print(f"  White noise (Li={Li:5.1f}): L_6s={Lr:10.5f}, 10log10(p)={L_10logp:10.5f}, diff={Lr - L_10logp:+10.5f} dB")
