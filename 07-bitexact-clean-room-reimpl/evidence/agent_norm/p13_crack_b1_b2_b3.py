import array
import math
import struct
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle

SR = 48000
DC_PROBE = 1.0 / 65536.0
k200 = math.tan(math.pi * 200.0 / SR)
b0_200 = struct.unpack("f", struct.pack("f", k200 / (1.0 + k200)))[0]
a1_200 = struct.unpack("f", struct.pack("f", (k200 - 1.0) / (1.0 + k200)))[0]

def bspline3(u):
    a = abs(u)
    if a < 1.0: return (2.0 / 3.0) - a * a + 0.5 * a * a * a
    elif a < 2.0: t = 2.0 - a; return (t * t * t) / 6.0
    return 0.0

def pwl_gain(L, T=-12.0, M=8.0, U=9.0, D=10.0):
    if L <= T - (M + U): return M
    elif L <= T: return -(M / (M + U)) * (L - T)
    else: return -((abs(T) - D) / abs(T)) * (L - T)

def eval_curve(L):
    k0 = math.floor((L + 12.0) / 5.5)
    return sum(pwl_gain(-12.0 + k * 5.5) * bspline3((L - (-12.0 + k * 5.5)) / 5.5) for k in range(k0 - 1, k0 + 3))

def inv_curve(gdb):
    lo, hi = -45.0, 20.0
    if gdb >= 8.0 - 1e-12: return -45.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if eval_curve(mid) > gdb: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def run_and_extract_L(x, bs=64, L_init=-35.0, sc_hp=0):
    ref = oracle.run_box("Norm", x, 2, block_size=bs, overrides=[("Norm", 6, 0.0), ("Norm", 10, float(sc_hp)), ("Norm", 28, L_init)])
    n = len(x) // 2
    L_arr = []
    for b in range(n // bs):
        i0 = b * bs
        g1 = ref[2 * (i0 + bs - 1) + 1] / DC_PROBE
        g2 = ref[2 * (i0 + bs - 2) + 1] / DC_PROBE
        u = (g1 + a1_200 * g2) / (2.0 * b0_200)
        L_arr.append(inv_curve(20.0 * math.log10(u)))
    return L_arr

dt = 64.0 / SR

# 1. Continuous 0 dBFS 12 kHz tone for 6.0 s (bs=64, sc_hp=0, L_init=-35)
print("=== 1. CONTINUOUS 0 dBFS 12 kHz TONE (0 .. 6.0 s, bs=64, sc_hp=0, L_init=-35) ===")
n = 6 * SR
x = array.array("f", [0.0] * (2 * n))
for i in range(n):
    x[2 * i] = math.sin(2.0 * math.pi * 12000.0 * i / SR)
    x[2 * i + 1] = DC_PROBE
L_cont = run_and_extract_L(x, bs=64, L_init=-35.0, sc_hp=0)
# Print every 50 ms from 0 to 1.5s, and every 250 ms from 1.5s to 6.0s, plus exact jump locations!
for t_ms in list(range(0, 1500, 50)) + list(range(1500, 6000, 250)):
    b = int(round((t_ms / 1000.0) / dt))
    if b < len(L_cont):
        dL = L_cont[b] - L_cont[b-1] if b > 0 else 0.0
        print(f"  t={t_ms:4d}ms (blk={b:4d}): L={L_cont[b]:10.5f}  dL/blk={dL:+9.6f}")

# Find exact blocks where L jumps above -6.95 and above -3.95!
b_j2 = next((b for b in range(len(L_cont)) if L_cont[b] > -6.95), -1)
b_j3 = next((b for b in range(len(L_cont)) if L_cont[b] > -3.95), -1)
print(f"\n  Exact jump > -6.95 at blk={b_j2} (samp={b_j2*64}, t={b_j2*dt*1000:.2f}ms)")
for b in range(max(0, b_j2 - 4), min(len(L_cont), b_j2 + 12)):
    print(f"    blk={b:4d} (samp={b*64:6d}, t={b*dt*1000:7.2f}ms): L={L_cont[b]:10.6f}")
print(f"  Exact jump > -3.95 at blk={b_j3} (samp={b_j3*64}, t={b_j3*dt*1000:.2f}ms)")
for b in range(max(0, b_j3 - 4), min(len(L_cont), b_j3 + 12)):
    print(f"    blk={b:4d} (samp={b*64:6d}, t={b*dt*1000:7.2f}ms): L={L_cont[b]:10.6f}")

# 2. Steady-state offset at t=6s for 200 Hz, 1 kHz, 4 kHz, 12 kHz (at -10 dBFS, sc_hp=0)
print("\n=== 2. STEADY-STATE (t=6.0s) OFFSET ACROSS FREQUENCIES (-10 dBFS, sc_hp=0) ===")
for freq in (200.0, 1000.0, 4000.0, 12000.0):
    amp = 10.0 ** (-10.0 / 20.0)
    n6 = 6 * SR
    xx = array.array("f", [0.0] * (2 * n6))
    for i in range(n6):
        xx[2 * i] = amp * math.sin(2.0 * math.pi * freq * i / SR)
        xx[2 * i + 1] = DC_PROBE
    La = run_and_extract_L(xx, bs=512, L_init=-15.0, sc_hp=0)
    w = 2.0 * math.pi * freq / SR
    ejw = complex(math.cos(-w), math.sin(-w))
    ej2w = ejw * ejw
    H1 = (1.53512485958697 - 2.69169618940638*ejw + 1.19839281085285*ej2w) / (1.0 - 1.69065929318241*ejw + 0.73248077421585*ej2w)
    H2 = (1.0 - 2.0*ejw + 1.0*ej2w) / (1.0 - 1.99004745483398*ejw + 0.99007225036621*ej2w)
    p_th = 0.5 * (amp ** 2) * (abs(H1 * H2) ** 2)
    L_p = 10.0 * math.log10(p_th)
    print(f"  f={freq:7.1f} Hz: L_6s={La[-1]:10.6f}  10log10(p)={L_p:10.6f}  diff={La[-1]-L_p:+10.6f} dB")

# 3. DOUBLE BURST TEST: Does tau reset on Burst 2, or stay fast after a 3s -20dB tone?!
print("\n=== 3. DOUBLE BURST TEST (does adaptive tau reset on burst 2 or keep state?) ===")
# Case A: 0.2s @ 0dB -> 3.0s @ -20dB -> 0.2s @ 0dB -> 2.0s @ -20dB
# Case B: 0.2s @ 0dB -> 3.0s @ silence -> 0.2s @ 0dB -> 2.0s @ -20dB
for label, mid_amp in [("mid=-20dB", 0.1), ("mid=silence", 0.0)]:
    n_tot = int(5.4 * SR)
    xx = array.array("f", [0.0] * (2 * n_tot))
    for i in range(n_tot):
        t = i / SR
        if t < 0.2: a = 1.0
        elif t < 3.2: a = mid_amp
        elif t < 3.4: a = 1.0
        else: a = 0.1
        xx[2 * i] = a * math.sin(2.0 * math.pi * 12000.0 * i / SR)
        xx[2 * i + 1] = DC_PROBE
    La = run_and_extract_L(xx, bs=64, L_init=-35.0, sc_hp=0)
    b1 = int(round(0.2 / dt))
    b2 = int(round(3.4 / dt))
    print(f"\n  --- {label} ---")
    d1 = [f"@{ms}ms:{La[b1+int(round(ms/1000/dt))]-La[b1]:+.4f}" for ms in (200, 500, 1000, 1500)]
    d2 = [f"@{ms}ms:{La[b2+int(round(ms/1000/dt))]-La[b2]:+.4f}" for ms in (200, 500, 1000, 1500)]
    print(f"    After Burst 1 (L={La[b1]:.4f}): " + " ".join(d1))
    print(f"    After Burst 2 (L={La[b2]:.4f}): " + " ".join(d2))
