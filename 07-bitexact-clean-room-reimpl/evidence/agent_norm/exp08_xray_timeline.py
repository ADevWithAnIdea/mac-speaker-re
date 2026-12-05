import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dc = 1.0 / 65536.0

# First, build a dense table of f(L) for L in [-50, 0] in 0.5 dB steps via param 28
x_short = array.array("f", [dc]) * (2 * 256)
L_grid = [-50.0 + 0.5 * k for k in range(101)]
g_grid = []
for L in L_grid:
    y = oracle.run_box("Norm", x_short, block_size=256, overrides=[("Norm", 28, L)])
    g_grid.append(20.0 * math.log10(y[2*144] / dc))

def inv_f(gdb):
    # g_grid is monotonically decreasing from L=-50 (+8 dB) to L=0 (-2 dB)
    if gdb >= g_grid[0]:
        return L_grid[0]
    if gdb <= g_grid[-1]:
        return L_grid[-1]
    for i in range(len(L_grid) - 1):
        if g_grid[i] >= gdb >= g_grid[i+1]:
            if g_grid[i] == g_grid[i+1]:
                return L_grid[i]
            t = (g_grid[i] - gdb) / (g_grid[i] - g_grid[i+1])
            return L_grid[i] + t * (L_grid[i+1] - L_grid[i])
    return 0.0

# Trace L_est[b] every block for 0, -6, -12, -24, -36 dBFS (bs=512, 400 blocks = 4.267 s)
n_blocks = 400
n_frames = n_blocks * 512
print("=== 1. Exact block-by-block transition points (bs=512) ===")
for amp_db in [0, -6, -12, -24, -36]:
    amp = 10.0 ** (amp_db / 20.0)
    x = array.array("f", [0.0]) * (2 * n_frames)
    for i in range(n_frames):
        x[2*i] = amp * math.sin(2.0 * math.pi * 1000.0 * i / SR)
        x[2*i+1] = dc
    y = oracle.run_box("Norm", x, block_size=512)
    Ls = []
    gdbs = []
    for b in range(n_blocks):
        g = y[2*(b*512 + 511) + 1] / dc
        gdb = 20.0 * math.log10(g)
        gdbs.append(gdb)
        Ls.append(inv_f(gdb))
    # Find blocks where dL changes abruptly (jump in slope!)
    print(f"\n  amp={amp_db:+3d} dBFS (L_rms_Lonly={amp_db-3.0103:+.2f} dBFS):")
    for b in range(n_blocks):
        dL = Ls[b] - Ls[b-1] if b > 0 else 0.0
        dL_prev = Ls[b-1] - Ls[b-2] if b > 1 else 0.0
        # Print interesting blocks: first 10, any sudden jump in dL, and selected milestones
        if (b < 8 or b in (15, 20, 30, 35, 36, 37, 38, 39, 40, 41, 45, 50, 60, 70, 80, 100, 140, 141, 142, 143, 144, 150, 180, 185, 186, 187, 188, 189, 190, 200, 250, 280, 281, 282, 283, 300, 350, 399)
            or (b > 2 and abs(dL - dL_prev) > 0.08)):
            t_ms = (b + 1) * 512 / SR * 1000.0
            print(f"    b={b:3d} (end={(b+1)*512:6d}, {t_ms:7.2f}ms): gdb={gdbs[b]:+9.5f} L_est={Ls[b]:+8.4f} dL={dL:+.5f}")

# Check steady state at 20 seconds for 0, -6, -12, -24 dBFS!
print("\n=== 2. Steady-state loudness at 15 seconds (1 kHz L-only sine, stock vs hp=0) ===")
n_15s = 512 * 1400 # 716800 samples = 14.93 s
for amp_db in [0, -6, -12, -24]:
    amp = 10.0 ** (amp_db / 20.0)
    x = array.array("f", [0.0]) * (2 * n_15s)
    for i in range(n_15s):
        x[2*i] = amp * math.sin(2.0 * math.pi * 1000.0 * i / SR)
        x[2*i+1] = dc
    y_st = oracle.run_box("Norm", x, block_size=512)
    y_hp0 = oracle.run_box("Norm", x, block_size=512, overrides=[("Norm", 10, 0.0)])
    g_st = 20.0 * math.log10(y_st[2*(n_15s-1)+1] / dc)
    g_hp0 = 20.0 * math.log10(y_hp0[2*(n_15s-1)+1] / dc)
    L_st = inv_f(g_st)
    L_hp0 = inv_f(g_hp0)
    print(f"  amp={amp_db:+3d}: stock gdb={g_st:+.5f} -> L={L_st:+.4f} (L - amp_db = {L_st - amp_db:+.4f}) | hp0 gdb={g_hp0:+.5f} -> L={L_hp0:+.4f} (L - amp_db = {L_hp0 - amp_db:+.4f})")
