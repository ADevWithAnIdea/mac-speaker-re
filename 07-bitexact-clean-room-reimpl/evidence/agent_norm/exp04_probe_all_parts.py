import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dc = 1.0 / 65536.0

def f2h(x):
    return hex(struct.unpack("<I", struct.pack("<f", x))[0])

# === 1. Exact static gain curve f(L) via expected_loudness_after_reset (id=28) ===
print("=== 1. Exact static gain curve f(L) via param 28 (T=-12, M=8, U=9, D=10) ===")
x_short = array.array("f", [dc]) * (2 * 256)
for L in range(-42, 1, 2):
    y = oracle.run_box("Norm", x_short, block_size=256, overrides=[("Norm", 28, float(L))])
    g = y[2*144] / dc
    gdb = 20.0 * math.log10(g)
    # Also compute asymptote prediction
    if L < -12:
        asym = min(8.0, (-12.0 - L) * 8.0 / 17.0)
    else:
        asym = -(L - (-12.0)) * 2.0 / 12.0
    print(f"  L={L:3d}: g={g:.9f} ({f2h(g)}) gdb={gdb:+10.6f} dB | asym={asym:+10.6f} | diff={gdb-asym:+.6f}")

# Also test around L=-12 finely (every 1 dB from -32 to -4)
print("\n=== 1b. Fine sweep around knees (L=-32..-24 and L=-18..-6) ===")
for L in list(range(-33, -22)) + list(range(-17, -7)):
    y = oracle.run_box("Norm", x_short, block_size=256, overrides=[("Norm", 28, float(L))])
    g = y[2*144] / dc
    gdb = 20.0 * math.log10(g)
    print(f"  L={L:3d}: gdb={gdb:+11.7f} dB")

# === 2. Block-size cadence with strong burst (amp=10.0 starting at n=512) ===
print("\n=== 2. Block-size cadence (amp=10.0 sine starting at n=512) ===")
n_frames = 4096
x_burst = array.array("f", [0.0]) * (2 * n_frames)
for i in range(n_frames):
    x_burst[2*i] = 10.0 * math.sin(2.0 * math.pi * 1000.0 * i / SR) if i >= 512 else 0.0
    x_burst[2*i+1] = dc

for bs in [1, 16, 32, 48, 64, 96, 100, 128, 192, 256, 300, 512, 1024]:
    y = oracle.run_box("Norm", x_burst, block_size=bs)
    g = [y[2*i+1] / dc for i in range(n_frames)]
    fc = next((i for i in range(145, n_frames) if g[i] != g[144]), None)
    # Find update intervals by looking at where ratio (g[n]-g[n-1])/(g[n-1]-g[n-2]) deviates from 0.974157
    jumps = []
    if fc:
        jumps.append(fc)
        for i in range(fc + 2, min(fc + 1024, n_frames)):
            dprev = g[i-1] - g[i-2]
            dcur = g[i] - g[i-1]
            if abs(dprev) > 1e-8:
                r = dcur / dprev
                if abs(r - 0.974157) > 0.01:
                    if not jumps or i - jumps[-1] > 2:
                        jumps.append(i)
    diffs = [jumps[k+1] - jumps[k] for k in range(min(6, len(jumps)-1))]
    print(f"  bs={bs:4d}: fc={fc:4d} (delta={fc-512:4d}), jumps[:7]={jumps[:7]}, steps={diffs}")
