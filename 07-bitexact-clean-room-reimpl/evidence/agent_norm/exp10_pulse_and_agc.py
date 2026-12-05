import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dc = 1.0 / 65536.0

# === 1. AGC-only test (enAGC=1, enComp=0, target=-12) to read exact internal LKFS calibration ===
print("=== 1. AGC-only (enAGC=1, enComp=0, target=-12, maxGain=40, dnRange=40) ===")
n_6s = 512 * 560 # ~6 s
ov_agc = [("Norm", 30, 1.0), ("Norm", 31, 0.0), ("Norm", 4, 40.0), ("Norm", 5, 40.0), ("Norm", 10, 0.0)]
for label, freq, aL, aR in [
    ("1kHz L=1, R=0",  1000.0, 1.0, 0.0),
    ("1kHz L=1, R=1",  1000.0, 1.0, 1.0),
    ("500Hz L=1, R=0",  500.0, 1.0, 0.0),
    ("500Hz L=1, R=1",  500.0, 1.0, 1.0),
    ("1kHz L=0.5,R=0", 1000.0, 0.5, 0.0),
]:
    x = array.array("f", [0.0]) * (2 * n_6s)
    for i in range(n_6s):
        s = math.sin(2.0 * math.pi * freq * i / SR)
        x[2*i] = aL * s
        x[2*i+1] = aR * s if aR > 0 else dc
    y = oracle.run_box("Norm", x, block_size=512, overrides=ov_agc)
    idx = n_6s - 1
    g = (y[2*idx+1] / dc) if aR == 0 else (y[2*idx] / x[2*(idx-144)])
    gdb = 20.0 * math.log10(g)
    # With AGC targeting -12 LKFS, L_meas = -12 - gdb!
    print(f"  {label:16s}: gdb={gdb:+9.5f} dB -> L_meas = {-12.0 - gdb:+9.5f} LKFS")

# Also check with stock HPF=80!
ov_agc_st = [("Norm", 30, 1.0), ("Norm", 31, 0.0), ("Norm", 4, 40.0), ("Norm", 5, 40.0)]
x = array.array("f", [0.0]) * (2 * n_6s)
for i in range(n_6s):
    x[2*i] = math.sin(2.0 * math.pi * 1000.0 * i / SR)
    x[2*i+1] = dc
y = oracle.run_box("Norm", x, block_size=512, overrides=ov_agc_st)
gdb = 20.0 * math.log10(y[2*(n_6s-1)+1] / dc)
print(f"  {'1kHz L=1 stock':16s}: gdb={gdb:+9.5f} dB -> L_meas = {-12.0 - gdb:+9.5f} LKFS")

# === 2. Check exact bs=64 trace of 0 dBFS onset for first 1.5 seconds (0..72000 samples) ===
print("\n=== 2. Exact 64-sample-hop trace of 0 dBFS onset (stock, bs=64, 0..1.5s) ===")
# Build fast inverter for L > -10 (linear slope -1/6! gdb = -(L+12)/6 -> L = -12 - 6*gdb for L >= -6)
# Use exact 0.5 dB table from earlier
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

n_15 = 72000 # 1.5 s = 1125 blocks of 64
x = array.array("f", [0.0]) * (2 * n_15)
for i in range(n_15):
    x[2*i] = math.sin(2.0 * math.pi * 1000.0 * i / SR)
    x[2*i+1] = dc
y = oracle.run_box("Norm", x, block_size=64)
# For each 64-sample block k, recover exact target gain g_tgt[k] by inverting the 200 Hz LPF!
# y[n] = b0*(u[n] + u[n-1]) - a1*y[n-1] => for constant u in block, u = (y[n] + a1*y[n-1]) / (2*b0) for n >= start+1!
k_tan = math.tan(math.pi * 200.0 / SR)
b0 = k_tan / (1.0 + k_tan)
a1 = (k_tan - 1.0) / (1.0 + k_tan)
g_raw = [y[2*i+1] / dc for i in range(n_15)]
u_blk = []
for blk in range(3, n_15 // 64):
    # sample near end of block to avoid transition, e.g. offset 50
    n = blk * 64 + 50
    u = (g_raw[n] + a1 * g_raw[n-1]) / (2.0 * b0)
    u_blk.append((blk, (blk+1)*64, 20.0*math.log10(u), inv_f(20.0*math.log10(u))))

print("  First 35 blocks (k=3..37) and blocks around 500ms (k=360..410) and 1.0s (k=740..960):")
for idx, (blk, end_s, udb, L) in enumerate(u_blk):
    prev_L = u_blk[idx-1][3] if idx > 0 else -18.0
    dL = L - prev_L
    if (blk < 35 or (365 <= blk <= 410) or (blk >= 740 and abs(dL) > 1e-4)):
        print(f"    blk={blk:4d} (end={end_s:6d}, {end_s/SR*1000:7.2f}ms): u_db={udb:+9.5f} L={L:+8.4f} dL={dL:+.5f}")

# === 3. Pulse duration test: 0 dBFS sine for D ms, then silence ===
print("\n=== 3. Pulse duration test (0 dBFS for D ms, then silence, bs=512) ===")
for dur_ms in [100, 300, 480, 520, 600, 800, 1200]:
    n_tot = 512 * 250 # 2.67 s
    dur_s = int(dur_ms * SR / 1000)
    x = array.array("f", [0.0]) * (2 * n_tot)
    for i in range(n_tot):
        x[2*i] = math.sin(2.0 * math.pi * 1000.0 * i / SR) if i < dur_s else 0.0
        x[2*i+1] = dc
    y = oracle.run_box("Norm", x, block_size=512)
    Ls = [inv_f(20.0 * math.log10(y[2*(b*512+511)+1] / dc)) for b in range(250)]
    max_L = max(Ls)
    max_b = Ls.index(max_L)
    print(f"  dur={dur_ms:4d}ms: max_L={max_L:+8.4f} at b={max_b:3d} ({(max_b+1)*512/SR*1000:6.1f}ms) | L@1.0s={Ls[93]:+8.4f} | L@2.5s={Ls[234]:+8.4f}")
