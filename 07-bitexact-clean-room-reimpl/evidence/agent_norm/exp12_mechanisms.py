import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
dc = 1.0 / 65536.0

# Build precise f(L) inverter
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

# === 1. Detector 2 gapped-pulse test: 300ms ON, G ms OFF, 400ms ON ===
print("=== 1. Detector 2 gapped-pulse test (300ms ON, gap G ms OFF, 400ms ON, bs=512) ===")
for gap_ms in [0, 20, 50, 100, 200]:
    n_b = 120
    x = array.array("f", [0.0]) * (2 * n_b * 512)
    t1 = int(0.300 * SR)
    t2 = int((0.300 + gap_ms/1000.0) * SR)
    t3 = int((0.700 + gap_ms/1000.0) * SR)
    for i in range(n_b * 512):
        on = (i < t1) or (t2 <= i < t3)
        x[2*i] = math.sin(2.0 * math.pi * 1000.0 * i / SR) if on else 0.0
        x[2*i+1] = dc
    y = oracle.run_box("Norm", x, block_size=512)
    Ls = [inv_f(20.0 * math.log10(y[2*(b*512+511)+1] / dc)) for b in range(n_b)]
    # Find first block where L > -10.0 (crosses above Detector 1 plateau -10.33!)
    cross = next((b for b in range(n_b) if Ls[b] > -10.0), None)
    print(f"  gap={gap_ms:3d}ms: max_L={max(Ls):+8.4f}, cross(-10.0) at b={cross} ({(cross+1)*512/SR*1000 if cross else 0:6.1f}ms), L@b60={Ls[60]:+.3f}, L@b80={Ls[80]:+.3f}")

# === 2. Detector 3 gating threshold test ===
# Run 4.0 s of 0 dBFS (so L_det3 = -4.3326), then step DOWN to level X dBFS for 4.0 s!
print("\n=== 2. Detector 3 relative/absolute gate test (4s @ 0 dBFS, then 4s @ X dBFS, bs=512) ===")
n_8s = 512 * 750
for x_db in [-6, -10, -12, -14, -16, -18, -20, -24, -30, -50, -90]:
    a2 = 10.0 ** (x_db / 20.0)
    x = array.array("f", [0.0]) * (2 * n_8s)
    for i in range(n_8s):
        a = 1.0 if i < 375 * 512 else a2
        x[2*i] = a * math.sin(2.0 * math.pi * 1000.0 * i / SR)
        x[2*i+1] = dc
    y = oracle.run_box("Norm", x, block_size=512)
    L_mid = inv_f(20.0 * math.log10(y[2*(374*512+511)+1] / dc))
    L_end = inv_f(20.0 * math.log10(y[2*(749*512+511)+1] / dc))
    print(f"  step 0 -> {x_db:+3d} dBFS: L@4s={L_mid:+8.4f} -> L@8s={L_end:+8.4f} (dL={L_end - L_mid:+8.4f})")

# === 3. True-zero silence reset timeout test (4s @ 0 dBFS, then 10s of TRUE 0.0, then 1 block of dc probe!) ===
print("\n=== 3. Reset timeout test with TRUE 0.0 silence (resetTimeout=2s vs 8s) ===")
for rto, sil_s in [(2.0, 1.5), (2.0, 2.5), (2.0, 4.0), (8.0, 7.5), (8.0, 8.5), (8.0, 10.0)]:
    n_on = 512 * 380 # ~4.05 s
    n_sil = int(sil_s * SR) // 512 * 512
    n_probe = 512 * 2
    n_tot = n_on + n_sil + n_probe
    x = array.array("f", [0.0]) * (2 * n_tot)
    for i in range(n_on):
        x[2*i] = math.sin(2.0 * math.pi * 1000.0 * i / SR)
    for i in range(n_on + n_sil, n_tot):
        x[2*i+1] = dc
    y = oracle.run_box("Norm", x, block_size=512, overrides=[("Norm", 29, rto)])
    g_end = y[2*(n_tot - 1) + 1] / dc
    gdb_end = 20.0 * math.log10(g_end)
    print(f"  resetTimeout={rto:3.1f}s, sil={sil_s:4.1f}s: gdb_after={gdb_end:+9.5f} L_after={inv_f(gdb_end):+8.4f}")

# === 4. Check AGC steady state at 20s to settle calibration ===
print("\n=== 4. Long (20s) AGC-only vs Comp-only calibration (hp=0, 1 kHz & 500 Hz) ===")
n_20s = 512 * 1875
ov_agc = [("Norm", 30, 1.0), ("Norm", 31, 0.0), ("Norm", 4, 40.0), ("Norm", 5, 40.0), ("Norm", 10, 0.0)]
for label, freq, aL, aR in [
    ("1kHz L=1, R=0",  1000.0, 1.0, 0.0),
    ("1kHz L=0.5,R=0", 1000.0, 0.5, 0.0),
    ("1kHz L=1, R=1",  1000.0, 1.0, 1.0),
    ("500Hz L=1, R=0",  500.0, 1.0, 0.0),
]:
    x = array.array("f", [0.0]) * (2 * n_20s)
    for i in range(n_20s):
        s = math.sin(2.0 * math.pi * freq * i / SR)
        x[2*i] = aL * s
        x[2*i+1] = aR * s if aR > 0 else dc
    y_agc = oracle.run_box("Norm", x, block_size=512, overrides=ov_agc)
    y_cmp = oracle.run_box("Norm", x, block_size=512, overrides=[("Norm", 10, 0.0)])
    idx = n_20s - 1
    g_agc = (y_agc[2*idx+1]/dc) if aR == 0 else (y_agc[2*idx]/x[2*(idx-144)])
    g_cmp = (y_cmp[2*idx+1]/dc) if aR == 0 else (y_cmp[2*idx]/x[2*(idx-144)])
    gdb_agc = 20.0 * math.log10(g_agc)
    gdb_cmp = 20.0 * math.log10(g_cmp)
    print(f"  {label:16s}: AGC gdb={gdb_agc:+9.5f} (L={-12-gdb_agc:+9.5f}) | Comp gdb={gdb_cmp:+9.5f} (L={inv_f(gdb_cmp):+9.5f})")
