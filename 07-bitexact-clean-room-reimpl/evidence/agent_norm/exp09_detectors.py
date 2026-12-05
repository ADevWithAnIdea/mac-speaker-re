import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dc = 1.0 / 65536.0

# Build precise f(L) inverter using 0.5 dB grid
x_short = array.array("f", [dc]) * (2 * 256)
L_grid = [-50.0 + 0.5 * k for k in range(101)]
g_grid = []
for L in L_grid:
    y = oracle.run_box("Norm", x_short, block_size=256, overrides=[("Norm", 28, L)])
    g_grid.append(20.0 * math.log10(y[2*144] / dc))

def inv_f(gdb):
    if gdb >= g_grid[0]: return L_grid[0]
    if gdb <= g_grid[-1]: return L_grid[-1]
    for i in range(len(L_grid) - 1):
        if g_grid[i] >= gdb >= g_grid[i+1]:
            if g_grid[i] == g_grid[i+1]: return L_grid[i]
            t = (g_grid[i] - gdb) / (g_grid[i] - g_grid[i+1])
            return L_grid[i] + t * (L_grid[i+1] - L_grid[i])
    return 0.0

# Test 1: Does the 0.5s / 1.2s / 3.0s pattern repeat when sine starts at t = 2.0 s (after 2 s of silence)?
# Also test a step from -12 dBFS (after 5 s steady) to 0 dBFS!
print("=== 1. Sine starting after 2.0 s silence (start_block = 188, bs=512) ===")
n_blocks = 550
x = array.array("f", [0.0]) * (2 * n_blocks * 512)
start_s = 188 * 512
for i in range(n_blocks * 512):
    x[2*i] = 1.0 * math.sin(2.0 * math.pi * 1000.0 * i / SR) if i >= start_s else 0.0
    x[2*i+1] = dc
y = oracle.run_box("Norm", x, block_size=512)
for rel_b in [0, 1, 2, 4, 8, 16, 32, 48, 49, 50, 51, 52, 60, 70, 80, 100, 112, 120, 128, 136, 144, 160, 200, 250, 280, 300, 350]:
    b = 188 + rel_b
    g = y[2*(b*512 + 511) + 1] / dc
    gdb = 20.0 * math.log10(g)
    print(f"  rel_b={rel_b:3d} (b={b:3d}, dt={(rel_b+1)*512/SR*1000:7.1f}ms): gdb={gdb:+9.5f} L_est={inv_f(gdb):+8.4f}")

# Test 2: Steady -12 dBFS for 300 blocks (3.2 s), then step UP to 0 dBFS!
print("\n=== 2. Step UP from -12 dBFS (300 blocks) to 0 dBFS ===")
n_blocks = 700
x = array.array("f", [0.0]) * (2 * n_blocks * 512)
a_lo = 10.0 ** (-12.0 / 20.0)
for i in range(n_blocks * 512):
    a = a_lo if i < 300 * 512 else 1.0
    x[2*i] = a * math.sin(2.0 * math.pi * 1000.0 * i / SR)
    x[2*i+1] = dc
y = oracle.run_box("Norm", x, block_size=512)
for rel_b in [-1, 0, 1, 2, 4, 8, 16, 32, 48, 49, 50, 51, 52, 60, 70, 80, 100, 112, 120, 128, 136, 144, 160, 200, 250, 280, 300, 350]:
    b = 300 + rel_b
    g = y[2*(b*512 + 511) + 1] / dc
    gdb = 20.0 * math.log10(g)
    print(f"  rel_b={rel_b:3d} (b={b:3d}, dt={(rel_b+1)*512/SR*1000:7.1f}ms): gdb={gdb:+9.5f} L_est={inv_f(gdb):+8.4f}")

# Test 3: Steady 0 dBFS for 300 blocks (3.2 s), then step DOWN to -12 dBFS, then to -40 dBFS!
print("\n=== 3. Step DOWN from 0 dBFS (300 blocks) to -12 dBFS ===")
x = array.array("f", [0.0]) * (2 * n_blocks * 512)
for i in range(n_blocks * 512):
    a = 1.0 if i < 300 * 512 else a_lo
    x[2*i] = a * math.sin(2.0 * math.pi * 1000.0 * i / SR)
    x[2*i+1] = dc
y = oracle.run_box("Norm", x, block_size=512)
for rel_b in [-1, 0, 1, 4, 8, 16, 32, 48, 64, 80, 100, 120, 140, 160, 200, 240, 280, 320, 360, 399]:
    b = 300 + rel_b
    g = y[2*(b*512 + 511) + 1] / dc
    gdb = 20.0 * math.log10(g)
    print(f"  rel_b={rel_b:3d} (b={b:3d}, dt={(rel_b+1)*512/SR*1000:7.1f}ms): gdb={gdb:+9.5f} L_est={inv_f(gdb):+8.4f}")

# Test 4: Check steady-state L for L=1, R=1 vs L=1, R=0 at 1 kHz and 500 Hz (w=0, hp=0)
print("\n=== 4. Exact steady-state L calibration (w=0, hp=0, 4s = 380 blocks) ===")
n_4s = 380 * 512
for label, freq, aL, aR in [
    ("1kHz L=1, R=0",   1000.0, 1.0, 0.0),
    ("1kHz L=1, R=1",   1000.0, 1.0, 1.0),
    ("500Hz L=1, R=0",   500.0, 1.0, 0.0),
    ("500Hz L=1, R=1",   500.0, 1.0, 1.0),
    ("4kHz L=1, R=0",   4000.0, 1.0, 0.0),
]:
    x = array.array("f", [0.0]) * (2 * n_4s)
    for i in range(n_4s):
        s = math.sin(2.0 * math.pi * freq * i / SR)
        x[2*i] = aL * s
        x[2*i+1] = aR * s if aR > 0 else dc
    y = oracle.run_box("Norm", x, block_size=512, overrides=[("Norm", 10, 0.0)])
    idx = n_4s - 1
    g = (y[2*idx+1] / dc) if aR == 0 else (y[2*idx] / x[2*(idx-144)])
    gdb = 20.0 * math.log10(g)
    print(f"  {label:18s}: gdb={gdb:+9.5f} -> L_est={inv_f(gdb):+9.5f}")
