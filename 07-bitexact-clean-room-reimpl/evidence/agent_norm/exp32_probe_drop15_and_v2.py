import sys, math, struct, array
sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from exp29_benchmark_v1 import eval_bspline_curve, SR

dc = 1.0 / 65536.0
k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = k200 / (1.0 + k200); a1_200 = (k200 - 1.0) / (1.0 + k200)

def inv_bspline(gdb):
    lo, hi = -60.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if eval_bspline_curve(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

# === 1. Probe exact trigger of the -1.50000 dB drop after silence! ===
print("=== 1. Probe -1.50000 dB drop: 2s @ 0 dBFS -> T_sil silence -> 0.5s @ L_quiet ===")
# First test varying T_sil (100, 200, 300, 400, 500, 800, 1000 ms) with L_quiet = -30 dBFS!
a30 = 10.0 ** (-30.0 / 20.0)
for t_sil_ms in [100, 200, 300, 400, 500, 600, 800, 1000]:
    n1 = 512 * 200 # 2.13s @ 0 dBFS (Wait: make it 4s so Det3 is settled at -4.33!)
    n1 = 512 * 380
    n2 = (int(t_sil_ms * SR / 1000) // 512) * 512
    n3 = 512 * 60
    n_tot = n1 + n2 + n3
    x = array.array("f", [0.0]) * (2 * n_tot)
    for i in range(n1): x[2*i] = math.sin(2*math.pi*1000*i/SR)
    for i in range(n1 + n2, n_tot): x[2*i] = a30 * math.sin(2*math.pi*1000*i/SR)
    for i in range(n_tot): x[2*i+1] = dc
    y = oracle.run_box("Norm", x, block_size=512)
    b0 = (n1 + n2) // 512
    L_pre = inv_bspline(20.0 * math.log10(y[2*((b0-1)*512+511)+1] / dc))
    jumps = []
    prev = L_pre
    for b in range(b0, b0 + 20):
        L = inv_bspline(20.0 * math.log10(y[2*(b*512+511)+1] / dc))
        if abs(L - prev) > 0.05:
            jumps.append((b - b0, round(L - prev, 5)))
        prev = L
    print(f"  T_sil={t_sil_ms:4d}ms: L_pre={L_pre:+.4f}, jumps(rel_b, dL)={jumps[:5]}")

# Also test varying L_quiet after 1000 ms silence from t=0 (like stepped_pink!)
print("\n=== 2. From t=0: 1.0s silence -> 0.5s @ L_quiet (varying L_quiet = -15..-60 dBFS) ===")
n1 = 512 * 94 # ~1.003 s silence
n2 = 512 * 30
for q_db in [-15, -20, -25, -30, -40, -50, -55, -60, -70]:
    aq = 10.0 ** (q_db / 20.0)
    x = array.array("f", [0.0]) * (2 * (n1 + n2))
    for i in range(n1, n1 + n2): x[2*i] = aq * math.sin(2*math.pi*1000*i/SR)
    for i in range(n1 + n2): x[2*i+1] = dc
    y = oracle.run_box("Norm", x, block_size=512)
    jumps = []
    prev = -18.0
    for b in range(94, 94 + 15):
        L = inv_bspline(20.0 * math.log10(y[2*(b*512+511)+1] / dc))
        if abs(L - prev) > 0.01:
            jumps.append((b - 94, round(L - prev, 5)))
        prev = L
    print(f"  q_db={q_db:+3d}: jumps={jumps[:4]}")

# Also test: what if silence is 1.0s, 2.0s, 4.0s from t=0 -> -40 dBFS? Does the jump size scale with silence duration?!
print("\n=== 3. From t=0: T_sil silence -> -40 dBFS (does jump size scale with T_sil?) ===")
a40 = 10.0 ** (-40.0 / 20.0)
for t_sil_ms in [200, 400, 500, 600, 800, 1000, 1500, 2000, 4000]:
    n1 = (int(t_sil_ms * SR / 1000) // 512) * 512
    n2 = 512 * 20
    x = array.array("f", [0.0]) * (2 * (n1 + n2))
    for i in range(n1, n1 + n2): x[2*i] = a40 * math.sin(2*math.pi*1000*i/SR)
    for i in range(n1 + n2): x[2*i+1] = dc
    y = oracle.run_box("Norm", x, block_size=512)
    b0 = n1 // 512
    jumps = []
    prev = -18.0
    for b in range(b0, b0 + 15):
        L = inv_bspline(20.0 * math.log10(y[2*(b*512+511)+1] / dc))
        if abs(L - prev) > 0.01:
            jumps.append((b - b0, round(L - prev, 5)))
        prev = L
    print(f"  T_sil={t_sil_ms:4d}ms: jumps={jumps[:4]}")
