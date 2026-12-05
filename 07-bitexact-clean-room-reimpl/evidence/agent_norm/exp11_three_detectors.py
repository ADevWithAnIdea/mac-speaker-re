import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dc = 1.0 / 65536.0

# Build precise f(L) inverter using 0.5 dB grid
x_short = array.array("f", [dc]) * (2 * 256)
L_grid = [-50.0 + 0.5 * k for k in range(101)]
g_grid = [20.0 * math.log10(oracle.run_box("Norm", x_short, block_size=256, overrides=[("Norm", 28, L)])[2*144] / dc) for L in L_grid]
def inv_f(gdb):
    if gdb >= g_grid[0]: return L_grid[0]
    if gdb <= g_grid[-1]: return L_grid[-1]
    for i in range(len(L_grid) - 1):
        if g_grid[i] >= gdb >= g_grid[i+1]:
            t = (g_grid[i] - gdb) / (g_grid[i] - g_grid[i+1]) if g_grid[i] != g_grid[i+1] else 0.0
            return L_grid[i] + t * (L_grid[i+1] - L_grid[i])
    return 0.0

# 1. Compare algorithm versions 1, 2, 3, 4 and loudness meter state input 0, 1, 2, 3 on 0 dBFS sine (4s)
print("=== 1. Parameter sweep: algo version (13), meter state (7), hold (40), reset mode (12) ===")
n_4s = 512 * 380
x_4s = array.array("f", [0.0]) * (2 * n_4s)
for i in range(n_4s):
    x_4s[2*i] = math.sin(2.0 * math.pi * 1000.0 * i / SR)
    x_4s[2*i+1] = dc

pts = [0, 4, 20, 48, 52, 70, 128, 200, 280, 379]
for label, ov in [
    ("stock (algo=3,m=2)", None),
    ("algo=2",             [("Norm", 13, 2.0)]),
    ("algo=4",             [("Norm", 13, 4.0)]),
    ("meter_in=0",         [("Norm", 7, 0.0)]),
    ("meter_in=1",         [("Norm", 7, 1.0)]),
    ("meter_in=3",         [("Norm", 7, 3.0)]),
    ("hold=1",             [("Norm", 40, 1.0)]),
    ("resetMode=0",        [("Norm", 12, 0.0)]),
    ("resetMode=15",       [("Norm", 12, 15.0)]),
    ("resetTimeout=2",     [("Norm", 29, 2.0)]),
]:
    y = oracle.run_box("Norm", x_4s, block_size=512, overrides=ov)
    gs = [20.0 * math.log10(y[2*(b*512+511)+1] / dc) for b in pts]
    print(f"  {label:20s}: " + " ".join(f"b{b}:{v:+.3f}" for b, v in zip(pts, gs)))

# 2. Trace decay after 100 ms pulse (Detector 1 only!) and 700 ms pulse (Detector 2!) and 4000 ms pulse (Detector 3!)
print("\n=== 2a. Decay after 100 ms 0 dBFS pulse (Detector 1 only, bs=512) ===")
n_3s = 512 * 300
x = array.array("f", [0.0]) * (2 * n_3s)
for i in range(n_3s):
    x[2*i] = math.sin(2.0 * math.pi * 1000.0 * i / SR) if i < 4800 else 0.0
    x[2*i+1] = dc
y = oracle.run_box("Norm", x, block_size=512)
for b in [8, 9, 10, 12, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280]:
    g = 20.0 * math.log10(y[2*(b*512+511)+1] / dc)
    print(f"  b={b:3d} ({(b+1)*512/SR*1000:6.1f}ms): gdb={g:+8.4f} L={inv_f(g):+8.4f}")

print("\n=== 2b. Decay after 700 ms 0 dBFS pulse (Detector 2, bs=512) ===")
x = array.array("f", [0.0]) * (2 * n_3s)
for i in range(n_3s):
    x[2*i] = math.sin(2.0 * math.pi * 1000.0 * i / SR) if i < 33600 else 0.0
    x[2*i+1] = dc
y = oracle.run_box("Norm", x, block_size=512)
for b in [64, 65, 70, 80, 90, 100, 110, 115, 118, 120, 125, 130, 140, 160, 180, 200, 240, 280]:
    g = 20.0 * math.log10(y[2*(b*512+511)+1] / dc)
    print(f"  b={b:3d} ({(b+1)*512/SR*1000:6.1f}ms): gdb={g:+8.4f} L={inv_f(g):+8.4f}")

print("\n=== 2c. Decay after 4.0 s 0 dBFS pulse into SILENCE (check reset timeout = 8s! run 14s) ===")
n_14s = 512 * 1320
x = array.array("f", [0.0]) * (2 * n_14s)
for i in range(n_14s):
    x[2*i] = math.sin(2.0 * math.pi * 1000.0 * i / SR) if i < 4 * SR else 0.0
    x[2*i+1] = dc
y = oracle.run_box("Norm", x, block_size=512)
for b in [374, 375, 400, 450, 500, 600, 700, 800, 900, 1000, 1100, 1120, 1124, 1125, 1126, 1130, 1150, 1200, 1300]:
    g = 20.0 * math.log10(y[2*(b*512+511)+1] / dc)
    print(f"  b={b:4d} (t={(b+1)*512/SR:6.3f}s, silence={(b+1)*512/SR - 4.0:+6.3f}s): gdb={g:+8.4f} L={inv_f(g):+8.4f}")
