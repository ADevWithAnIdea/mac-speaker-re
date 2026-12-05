import sys, math, struct, array, ctypes
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
import mac_primitives as mp

SR = 48000
dc = 1.0 / 65536.0

def f2u(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]

def f2h(x):
    return hex(f2u(x))

# === 1. Why did bs=1 give 0x3fb12b21 while bs=16 gave 0x3fb12b1c on constant g_init? ===
print("=== 1. Constant g_init across bs=1, 2, 3, 4, 7, 8, 16, 64, 512 ===")
x512 = array.array("f", [dc]) * (2 * 512)
for bs in [1, 2, 3, 4, 7, 8, 16, 64, 512]:
    y = oracle.run_box("Norm", x512, block_size=bs)
    g144 = y[2*144] / dc
    g150 = y[2*150] / dc
    g511 = y[2*511] / dc
    print(f"  bs={bs:3d}: g[144]={g144:.9f} ({f2h(g144)}) g[150]={g150:.9f} ({f2h(g150)}) g[511]={g511:.9f} ({f2h(g511)})")

# Also check L = -40 (where exact gain = +8.000000 dB = 10^(8/20) = 2.5118864315 -> f32 = 0x4020c2bf!)
print("\n=== 1b. L=-40 (exact +8 dB) across bs=1, 4, 8, 16, 512 ===")
g8_exact = 10.0 ** (8.0 / 20.0)
print(f"  exact 10^(8/20) = {g8_exact:.9f} ({f2h(g8_exact)})")
for bs in [1, 4, 8, 16, 512]:
    y = oracle.run_box("Norm", x512, block_size=bs, overrides=[("Norm", 28, -40.0)])
    g144 = y[2*144] / dc
    g511 = y[2*511] / dc
    print(f"  bs={bs:3d}: g[144]={g144:.9f} ({f2h(g144)}) g[511]={g511:.9f} ({f2h(g511)})")

# Test 200 Hz bilinear 1st-order LPF in 3-tier TDF-II (f32 coeffs) on constant g8_exact!
k = math.tan(math.pi * 200.0 / SR)
b0_d = k / (1.0 + k)
b1_d = b0_d
a1_d = (k - 1.0) / (1.0 + k)
print(f"\n  f64 200Hz coeffs: b0={b0_d:.12f} ({f2h(b0_d)}), a1={a1_d:.12f} ({f2h(a1_d)})")
b0 = mp.f32(b0_d); b1 = mp.f32(b1_d); a1 = mp.f32(a1_d)
# Check DC gain of float32 biquad: (b0 + b1) / (1 + a1)!
dc_gain_f32 = (float(b0) + float(b1)) / (1.0 + float(a1))
print(f"  float32 biquad DC gain = {dc_gain_f32:.12f}, g8 * dc_gain = {g8_exact * dc_gain_f32:.9f} ({f2h(g8_exact * dc_gain_f32)})")
# Simulate scalar TDF-II in f32 starting from z1 = g8 * (1 - b0)
def sim_tdf2_f32_scalar(u_val, n):
    z1 = mp.f32(u_val * (1.0 - b0))
    out = 0.0
    for _ in range(n):
        out = mp.f32(b0 * u_val + z1)
        z1 = mp.f32(b1 * u_val - a1 * out)
    return out
print(f"  scalar TDF-II f32 after 512 steps: {sim_tdf2_f32_scalar(mp.f32(g8_exact), 512):.9f} ({f2h(sim_tdf2_f32_scalar(mp.f32(g8_exact), 512))})")

# === 2. Check upper knee asymmetry for different M, U, T! ===
print("\n=== 2. Upper knee shape when varying M and U (T=-12, D=10) ===")
x256 = array.array("f", [dc]) * (2 * 256)
for label, ov_base, knee_L in [
    ("M=8, U=9 (knee=-29)",  [], -29.0),
    ("M=8, U=18 (knee=-38)", [("Norm", 9, 18.0)], -38.0),
    ("M=16, U=9 (knee=-37)", [("Norm", 4, 16.0)], -37.0),
    ("M=4, U=9 (knee=-25)",  [("Norm", 4, 4.0)],  -25.0),
    ("M=8, U=4 (knee=-24)",  [("Norm", 9, 4.0)],  -24.0),
    ("M=8, U=0 (knee=-20)",  [("Norm", 9, 0.0)],  -20.0),
]:
    M = dict((pid, val) for _, pid, val in ov_base).get(4, 8.0)
    U = dict((pid, val) for _, pid, val in ov_base).get(9, 9.0)
    sl = -M / (M + U)
    print(f"\n  {label} (slope={sl:.6f}):")
    Ls = [knee_L + d for d in range(-12, 9)]
    gdbs = []
    for L in Ls:
        y = oracle.run_box("Norm", x256, block_size=256, overrides=ov_base + [("Norm", 28, L)])
        gdbs.append(20.0 * math.log10(y[2*144] / dc))
    for i, (L, gdb) in enumerate(zip(Ls, gdbs)):
        x_rel = L - knee_L
        asym = M if x_rel < 0 else M + sl * x_rel
        d2 = (gdbs[i+1] - 2*gdbs[i] + gdbs[i-1]) if 0 < i < len(Ls)-1 else 0.0
        if abs(gdb - asym) > 1e-4 or abs(x_rel) <= 2:
            print(f"    x={x_rel:+4.0f} (L={L:5.1f}): gdb={gdb:+10.6f} diff={gdb-asym:+10.6f} d2/(-sl)={d2/(-sl):+.6f}")
